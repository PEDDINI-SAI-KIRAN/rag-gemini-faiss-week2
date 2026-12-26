"""Streamlit front-end for the Gemini + FAISS hybrid RAG system.   Run:  streamlit run app.py"""
from __future__ import annotations

from dataclasses import replace
import hashlib
import logging
from pathlib import Path
import re
import sqlite3

import streamlit as st

from rag.config import Settings
from rag.gemini_client import GeminiClient, GeminiClientError
from rag.loaders import SUPPORTED_EXTENSIONS
from rag.pipeline import (
    IngestionPipeline,
    RAGPipeline,
    compare_retrieval_methods,
)
from rag.store import VectorStore
from rag.evaluation import (
    ChunkIdentity,
    JudgmentState,
    RelevanceJudgment,
    RelevanceSet,
    aggregate_evaluation,
    aggregate_evaluation_by_method,
    EvaluationRecord,
    evaluate_query,
)
from rag.upload_security import (
    MAX_UPLOAD_BYTES,
    sanitize_upload_filename,
    sanitize_server_diagnostic,
    validate_upload_size,
    temporary_uploaded_file,
)
from rag.privacy import (
    GEMINI_ACKNOWLEDGEMENT_TEXT,
    GeminiConsentRequired,
)
from rag.app_reliability import (
    delete_document_safely,
    public_gemini_error,
    public_store_error,
    reload_store_safely,
)

st.set_page_config(page_title="Gemini RAG", page_icon="📚", layout="wide")
try:
    BASE = Settings.from_env()
except Exception as exc:
    log = logging.getLogger(__name__)
    log.error(
        "Application configuration initialization failed exception=%s",
        type(exc).__name__,
    )
    st.error("The application configuration is invalid. Check server settings and retry.")
    st.stop()

log = logging.getLogger(__name__)


def _server_diagnostic(exc: Exception, secrets: tuple[str, ...] = ()) -> str:
    return sanitize_server_diagnostic(exc, secrets)


def _public_upload_error(exc: Exception) -> str:
    if isinstance(exc, ValueError):
        message = str(exc)
        if "upload" in message.lower() or "filename" in message.lower():
            return message
    return "The uploaded file could not be processed."


def _public_store_error(exc: Exception) -> str:
    return public_store_error(exc)


def _public_gemini_error(exc: Exception) -> str:
    return public_gemini_error(exc)


def initialize_store_safely() -> VectorStore | None:
    try:
        return get_store(str(BASE.index_dir), BASE.embed_dim)
    except Exception as exc:
        log.error(
            "Vector store initialization failed exception=%s diagnostic=%s",
            type(exc).__name__,
            _server_diagnostic(exc),
        )
        st.error(_public_store_error(exc))
        st.caption("Check storage permissions and disk space, then reload the application.")
        st.stop()
        return None


def initialize_gemini_safely(
    api_key: str,
    gen_model: str,
    acknowledged: bool,
) -> GeminiClient | None:
    if not api_key:
        st.warning("Enter a Gemini API key to ingest and chat.")
        return None
    if not acknowledged:
        st.warning("Acknowledge Gemini data processing to enable ingestion and chat.")
        return None
    try:
        return get_client(
            api_key,
            BASE.embed_model,
            gen_model,
            BASE.embed_dim,
            acknowledged,
        )
    except Exception as exc:
        log.error(
            "Gemini initialization failed exception=%s",
            type(exc).__name__,
        )
        st.error(_public_gemini_error(exc))
        return None


# --------------------------------------------------------------------------- cached resources
@st.cache_resource(show_spinner=False)
def get_store(index_dir: str, dim: int) -> VectorStore:
    return VectorStore(
        Path(index_dir),
        dim,
        data_root=BASE.data_dir,
    )  # loads persisted FAISS index from disk


def get_client(
    api_key: str,
    embed_model: str,
    gen_model: str,
    dim: int,
    acknowledged: bool = False,
) -> GeminiClient:
    return GeminiClient(
        replace(
            BASE,
            api_key=api_key,
            embed_model=embed_model,
            gen_model=gen_model,
            embed_dim=dim,
            gemini_data_processing_acknowledged=acknowledged,
        )
    )


def render_sources(sources: list[dict]) -> None:
    with st.expander(f"📎 Sources ({len(sources)})"):
        for s in sources:
            page = f" · page {s['page']}" if s.get("page") else ""
            ranks = f"dense #{s['dense_rank'] or '–'} · bm25 #{s['bm25_rank'] or '–'}"
            dense_score = s.get("dense_score")
            bm25_score = s.get("bm25_score")
            score_details = f"dense={dense_score:.4f}" if isinstance(dense_score, (int, float)) else "dense=–"
            score_details += f" · bm25={bm25_score:.4f}" if isinstance(bm25_score, (int, float)) else " · bm25=–"
            st.markdown(
                f"**[{s['n']}] {s['source']}**{page}  \n"
                f"`fused={s['score']}` · `{score_details}` · {ranks}"
            )
            st.caption(
                f"chunk_id={s.get('chunk_id', '–')} · "
                f"doc_id={s.get('doc_id', '–')} · "
                f"chunk_idx={s.get('chunk_idx', '–')}"
            )
            st.caption(s["text"][:700] + ("…" if len(s["text"]) > 700 else ""))
            st.divider()


# --------------------------------------------------------------------------- state
ss = st.session_state
ss.setdefault("messages", [])
ss.setdefault("uploader_key", 0)
ss.setdefault("ingest_log", [])
ss.setdefault("gemini_data_processing_acknowledged", False)
ss.setdefault("relevance_labels", {})
ss.setdefault("comparison_results", {})
ss.setdefault("comparison_query", "")
ss.setdefault("comparison_signature", None)
ss.setdefault("comparison_config", {})
ss.setdefault("evaluation_records", [])
ss.setdefault("stale_label_review", {})
ss.setdefault("comparison_corpus_fingerprint", None)

store = initialize_store_safely()


def corpus_signature() -> tuple[int, int]:
    return store.signature()


def corpus_fingerprint_identity() -> str:
    try:
        fingerprint = store._corpus_fingerprint()
        generation = store._meta_int("index_generation")
        return f"{generation}:{fingerprint}"
    except Exception:
        digest = hashlib.sha256()
        for chunk_id, text in store.all_texts():
            chunk = store.get_chunks([chunk_id]).get(chunk_id)
            fields = (
                str(chunk_id),
                "" if chunk is None else str(chunk.doc_id),
                "" if chunk is None else str(chunk.chunk_idx),
                "" if chunk is None else str(chunk.page),
                "" if chunk is None else chunk.doc_name,
                text,
            )
            for field in fields:
                encoded = field.encode("utf-8", errors="replace")
                digest.update(len(encoded).to_bytes(8, "big"))
                digest.update(encoded)
        return digest.hexdigest()


def invalidate_corpus_state(store_changed: bool = True) -> None:
    ss.comparison_results = {}
    ss.comparison_signature = corpus_signature()
    ss.comparison_corpus_fingerprint = corpus_fingerprint_identity()
    if store_changed:
        for label_set in ss.relevance_labels.values():
            label_set["stale"] = True


def label_key(
    query: str,
    experiment_id: str,
    signature: tuple[int, int],
    top_k: int,
    candidate_k: int,
    rrf_k: int,
    alpha: float,
    corpus_fingerprint: str = "",
) -> str:
    normalized_query = " ".join(query.strip().lower().split())
    return (
        f"{experiment_id}|{normalized_query}|"
        f"{signature[0]}:{signature[1]}|{top_k}|"
        f"{candidate_k}|{rrf_k}|{alpha:.2f}|{corpus_fingerprint}"
    )

# --------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("📚 Gemini RAG")

    st.subheader("🔑 API")
    api_key = st.text_input(
        "Gemini API key", type="password", placeholder="loaded from .env" if BASE.api_key else "paste key",
        help="Free key: https://aistudio.google.com/apikey",
    ) or BASE.api_key
    st.caption(
        "Privacy: document text and the text of user questions may be sent to Google's Gemini API "
        "for embedding or generation. Local filenames and source metadata are not added to requests."
    )
    st.warning(
        "Uploaded document text may be sent to Google's Gemini API to generate embeddings. "
        "User questions, conversation history, and retrieved document content may be sent to "
        "Gemini to generate answers. Avoid uploading sensitive or confidential information."
    )
    ss.gemini_data_processing_acknowledged = st.checkbox(
        GEMINI_ACKNOWLEDGEMENT_TEXT,
        value=ss.gemini_data_processing_acknowledged,
        key="gemini_data_processing_acknowledgement",
    )
    gen_model = st.text_input("Generation model", BASE.gen_model)
    client = initialize_gemini_safely(
        api_key,
        gen_model,
        ss.gemini_data_processing_acknowledged,
    )

    st.subheader("📥 Ingest documents")
    files = st.file_uploader(
        "PDF, DOCX, TXT, MD",
        type=[e.lstrip(".") for e in sorted(SUPPORTED_EXTENSIONS)],
        accept_multiple_files=True,
        key=f"uploader_{ss.uploader_key}",
    )
    with st.expander("Semantic chunking settings"):
        chunking_strategy = st.selectbox(
            "Chunking strategy",
            ["semantic", "recursive", "sentence", "fixed"],
            index=["semantic", "recursive", "sentence", "fixed"].index(BASE.chunking_strategy)
            if BASE.chunking_strategy in {"semantic", "recursive", "sentence", "fixed"} else 0,
        )
        pct = st.slider("Breakpoint percentile", 50, 99, int(BASE.breakpoint_percentile),
                        help="Higher = fewer, larger chunks.")
        min_c, max_c = st.slider("Chunk size range (chars)", 100, 4000, (BASE.min_chunk_chars, BASE.max_chunk_chars), step=50)
        overlap = st.slider("Overlap (sentences)", 0, 3, BASE.overlap_sentences)
        force = st.checkbox("Force re-ingest unchanged files", False)

    if st.button(
        "Ingest",
        type="primary",
        disabled=not (
            files
            and client
            and ss.gemini_data_processing_acknowledged
        ),
        use_container_width=True,
    ):
        if not ss.gemini_data_processing_acknowledged:
            st.error("Gemini data-processing acknowledgement is required.")
            st.stop()
        cfg = replace(
            BASE,
            api_key=api_key,
            gemini_data_processing_acknowledged=True,
            breakpoint_percentile=float(pct),
            min_chunk_chars=min_c,
                      max_chunk_chars=max_c, overlap_sentences=overlap,
                      chunking_strategy=chunking_strategy)
        ingestor = IngestionPipeline(store, client, cfg)
        BASE.uploads_dir.mkdir(parents=True, exist_ok=True)
        bar = st.progress(0.0)
        ingest_messages = []
        corpus_changed = False
        for f in files:
            try:
                safe_name = sanitize_upload_filename(f.name)
                validate_upload_size(f)
            except ValueError as e:
                ingest_messages.append(
                    f"❌ Upload: {_public_upload_error(e)}"
                )
                ss.ingest_log = ingest_messages
                continue

            try:
                with temporary_uploaded_file(
                    f,
                    BASE.uploads_dir,
                    safe_name,
                ) as dest:
                    res = ingestor.ingest_path(
                        dest,
                        name=safe_name,
                        force=force,
                        progress=lambda stage, frac, n=safe_name: bar.progress(
                            min(max(frac, 0.0), 1.0),
                            text=f"{n}: {stage}",
                        ),
                    )
                if res.status == "ingested":
                    corpus_changed = True
                ingest_messages.append(
                    f"{'✅' if res.status == 'ingested' else '⏭️'} "
                    f"{res.name}: {res.status} ({res.n_chunks} chunks)"
                )
            except Exception as e:
                diagnostic = _server_diagnostic(e, (api_key,))
                log.error(
                    "Upload ingestion failed name=%r exception=%s diagnostic=%s",
                    safe_name,
                    type(e).__name__,
                    diagnostic,
                )
                ingest_messages.append(
                    f"❌ {safe_name}: {_public_upload_error(e)}"
                )
        ss.ingest_log = ingest_messages
        if corpus_changed:
            invalidate_corpus_state(store_changed=True)
        ss.uploader_key += 1
        st.rerun()

    for line in ss.ingest_log:
        st.caption(line)

    st.subheader("🗂️ Indexed documents")
    stats = store.stats()
    st.caption(f"{stats['documents']} docs · {stats['chunks']} chunks · dim {stats['dim']} · persisted in `{BASE.index_dir.name}/`")
    for d in store.list_documents():
        c1, c2 = st.columns([5, 1])
        c1.markdown(f"**{d['name']}**  \n<small>{d['n_chunks']} chunks</small>")
        if c2.button("🗑", key=f"del_{d['doc_id']}", help="Delete from index"):
            deleted, message = delete_document_safely(store, d["name"])
            if deleted:
                invalidate_corpus_state(store_changed=True)
                st.success(message)
                st.rerun()
            else:
                st.error(message)
    if st.button("↻ Reload index from disk", use_container_width=True):
        reloaded, message = reload_store_safely(store)
        if reloaded:
            invalidate_corpus_state(store_changed=True)
            st.success(message)
            st.rerun()
        else:
            st.error(message)

    st.subheader("🔎 Retrieval")
    top_k = st.slider("Top-K chunks", 1, 15, BASE.top_k)
    candidate_k = st.number_input(
        "Candidate-K",
        min_value=1,
        max_value=1000,
        value=max(top_k * BASE.candidate_multiplier, 20),
        step=1,
        help="Number of candidates fetched from dense/BM25 retrieval.",
    )
    rrf_k = st.number_input(
        "RRF-K",
        min_value=1,
        max_value=1000,
        value=BASE.rrf_k,
        step=1,
        help="Applied only to Reciprocal Rank Fusion.",
    )
    alpha = st.slider("Dense ↔ BM25 weight", 0.0, 1.0, BASE.alpha, 0.05,
                      help="1.0 = semantic only, 0.0 = keyword only")
    fusion = st.selectbox("Fusion", ["rrf", "weighted"], help="RRF = Reciprocal Rank Fusion")
    rewrite = st.checkbox("Rewrite follow-ups (+1 LLM call)", True)

    if st.button("Clear chat", use_container_width=True):
        ss.messages = []
        st.rerun()

# --------------------------------------------------------------------------- main tabs
retrieve_tab, compare_tab, evaluate_tab, chat_tab = st.tabs(
    ["Retrieve", "Compare", "Evaluate", "Chat"]
)

def hit_rows(hits) -> list[dict]:
    return [
        {
            "rank": rank,
            "chunk_id": hit.chunk.id,
            "doc_id": hit.chunk.doc_id,
            "document": hit.chunk.doc_name,
            "page": hit.chunk.page,
            "chunk_idx": hit.chunk.chunk_idx,
            "fused_score": round(hit.score, 6),
            "dense_score": hit.dense_score,
            "dense_rank": hit.dense_rank,
            "bm25_score": hit.bm25_score,
            "bm25_rank": hit.bm25_rank,
            "text": hit.chunk.text,
        }
        for rank, hit in enumerate(hits, 1)
    ]

with retrieve_tab:
    st.header("Retrieve")
    st.caption("Run one retrieval method without generating an answer.")
    retrieve_query = st.text_input("Query", key="retrieve_query")
    method = st.selectbox(
        "Retrieval method",
        ["Dense", "BM25", "Hybrid RRF", "Hybrid Weighted"],
        key="retrieve_method",
    )
    retrieve_top_k = st.number_input("Top-K", 1, 15, int(top_k), 1, key="retrieve_top_k")
    retrieve_candidate_k = st.number_input(
        "Candidate-K", 1, 1000, int(candidate_k), 1, key="retrieve_candidate_k"
    )
    retrieve_rrf_k = st.number_input(
        "RRF-K", 1, 1000, int(rrf_k), 1, key="retrieve_rrf_k"
    )
    retrieve_alpha = st.slider(
        "Dense ↔ BM25 weight", 0.0, 1.0, float(alpha), 0.05, key="retrieve_alpha"
    )

    dense_required = method in {"Dense", "Hybrid RRF", "Hybrid Weighted"}
    retrieve_disabled = not (
        retrieve_query.strip()
        and stats["chunks"] > 0
        and (not dense_required or (client and ss.gemini_data_processing_acknowledged))
    )
    if st.button("Retrieve", type="primary", disabled=retrieve_disabled):
        cfg = replace(
            BASE,
            api_key=api_key,
            gen_model=gen_model,
            gemini_data_processing_acknowledged=ss.gemini_data_processing_acknowledged,
        )
        rag = RAGPipeline(store, client, cfg)
        method_config = {
            "Dense": {"alpha": 1.0, "fusion": "rrf"},
            "BM25": {"alpha": 0.0, "fusion": "rrf"},
            "Hybrid RRF": {"alpha": retrieve_alpha, "fusion": "rrf"},
            "Hybrid Weighted": {"alpha": retrieve_alpha, "fusion": "weighted"},
        }[method]
        try:
            hits = rag.retrieve(
                retrieve_query,
                top_k=int(retrieve_top_k),
                candidate_k=int(retrieve_candidate_k),
                rrf_k=int(retrieve_rrf_k),
                **method_config,
            )
            ss.retrieve_results = hits
            ss.retrieve_query_last = retrieve_query
        except Exception as exc:
            log.error("Retrieve tab retrieval failed exception=%s", type(exc).__name__)
            ss.retrieve_results = []
            st.error("Relevant chunks could not be retrieved. Please try again.")

    retrieve_results = ss.get("retrieve_results", [])
    if retrieve_results:
        st.subheader("Results")
        st.dataframe(hit_rows(retrieve_results), use_container_width=True)
        for rank, hit in enumerate(retrieve_results, 1):
            page = f" · page {hit.chunk.page}" if hit.chunk.page else ""
            with st.expander(f"[{rank}] {hit.chunk.doc_name}{page}"):
                st.caption(
                    f"chunk_id={hit.chunk.id} · doc_id={hit.chunk.doc_id} · "
                    f"chunk_idx={hit.chunk.chunk_idx}"
                )
                st.caption(
                    f"fused={hit.score:.6f} · dense_rank={hit.dense_rank or '–'} · "
                    f"bm25_rank={hit.bm25_rank or '–'}"
                )
                st.write(hit.chunk.text)
    elif ss.get("retrieve_query_last"):
        st.info("No chunks were returned.")

with compare_tab:
    st.header("Compare Retrieval Methods")
    st.caption("Run Dense, BM25, RRF, and Weighted retrieval once for the same query.")
    compare_query = st.text_input("Comparison query", key="comparison_query_input")
    compare_top_k = st.number_input("Top-K", 1, 15, int(top_k), 1, key="compare_top_k")
    compare_candidate_k = st.number_input(
        "Candidate-K", 1, 1000, int(candidate_k), 1, key="compare_candidate_k"
    )
    compare_rrf_k = st.number_input(
        "RRF-K", 1, 1000, int(rrf_k), 1, key="compare_rrf_k"
    )
    compare_alpha = st.slider(
        "Hybrid Dense ↔ BM25 weight",
        0.0,
        1.0,
        float(alpha),
        0.05,
        key="compare_alpha",
    )
    compare_disabled = not (
        compare_query.strip()
        and stats["chunks"] > 0
        and client
        and ss.gemini_data_processing_acknowledged
    )

    if st.button("Compare", type="primary", disabled=compare_disabled):
        cfg = replace(
            BASE,
            api_key=api_key,
            gen_model=gen_model,
            gemini_data_processing_acknowledged=True,
        )
        rag = RAGPipeline(store, client, cfg)
        signature = corpus_signature()
        method_results = compare_retrieval_methods(
            rag,
            compare_query,
            top_k=int(compare_top_k),
            alpha=float(compare_alpha),
            candidate_k=int(compare_candidate_k),
            rrf_k=int(compare_rrf_k),
        )
        ss.comparison_results = method_results
        ss.comparison_query = compare_query
        ss.comparison_signature = signature
        ss.comparison_corpus_fingerprint = corpus_fingerprint_identity()
        ss.comparison_config = {
            "top_k": int(compare_top_k),
            "candidate_k": int(compare_candidate_k),
            "rrf_k": int(compare_rrf_k),
            "alpha": float(compare_alpha),
        }

    method_results = ss.comparison_results
    if method_results:
        columns = st.columns(4)
        method_names = ["dense", "bm25", "hybrid_rrf", "hybrid_weighted"]
        union_hits = {}
        for column, method_name in zip(columns, method_names):
            with column:
                st.subheader(method_name.replace("_", " ").title())
                result = method_results.get(method_name)
                if result is None:
                    st.warning("No result.")
                elif result.error:
                    st.warning(result.error)
                elif not result.hits:
                    st.info("No chunks returned.")
                else:
                    for rank, hit in enumerate(result.hits, 1):
                        union_hits[hit.chunk.id] = hit
                        page = f" · p.{hit.chunk.page}" if hit.chunk.page else ""
                        with st.expander(f"#{rank} · {hit.chunk.doc_name}{page}"):
                            st.caption(
                                f"chunk_id={hit.chunk.id} · "
                                f"chunk_idx={hit.chunk.chunk_idx}"
                            )
                            st.caption(
                                f"fused={hit.score:.6f} · "
                                f"dense_rank={hit.dense_rank or '–'} · "
                                f"bm25_rank={hit.bm25_rank or '–'}"
                            )
                            st.write(hit.chunk.text)

        if union_hits:
            signature = ss.comparison_signature or corpus_signature()
            config = ss.comparison_config
            active_key = label_key(
                ss.comparison_query,
                "comparison",
                signature,
                config.get("top_k", top_k),
                config.get("candidate_k", candidate_k),
                config.get("rrf_k", rrf_k),
                config.get("alpha", alpha),
                ss.comparison_corpus_fingerprint or corpus_fingerprint_identity(),
            )
            record = ss.relevance_labels.setdefault(
                active_key,
                {
                    "query": ss.comparison_query,
                    "experiment_id": "comparison",
                    "signature": list(signature),
                    "corpus_fingerprint": (
                        ss.comparison_corpus_fingerprint
                        or corpus_fingerprint_identity()
                    ),
                    "judgments": {},
                    "complete_relevant_set": False,
                    "recall_complete": False,
                    "recall_confirmed_for": None,
                    "stale": False,
                },
            )
            if record.get("corpus_fingerprint") != corpus_fingerprint_identity():
                record["stale"] = True

            st.subheader("Manual Relevance Judgments")
            if record["stale"]:
                st.warning("The corpus changed. Review these judgments before evaluation.")

            options = ["Not yet judged", "Relevant", "Not relevant"]
            display_states = {
                "not_yet_judged": "Not yet judged",
                "relevant": "Relevant",
                "not_relevant": "Not relevant",
            }
            reverse_states = {
                "Not yet judged": "not_yet_judged",
                "Relevant": "relevant",
                "Not relevant": "not_relevant",
            }
            for chunk_id, hit in union_hits.items():
                state = record["judgments"].get(str(chunk_id), "not_yet_judged")
                page = f" · page {hit.chunk.page}" if hit.chunk.page else ""
                selected = st.radio(
                    f"{hit.chunk.doc_name}{page} · chunk_id={chunk_id}",
                    options,
                    index=options.index(display_states[state]),
                    horizontal=True,
                    key=f"judgment_{active_key}_{chunk_id}",
                )
                record["judgments"][str(chunk_id)] = reverse_states[selected]

            unjudged_count = sum(
                1
                for state in record["judgments"].values()
                if state == "not_yet_judged"
            )
            record["complete_relevant_set"] = st.checkbox(
                "I have established the complete relevant chunk set",
                value=record["complete_relevant_set"],
                key=f"complete_{active_key}",
                disabled=unjudged_count > 0,
            )
            if st.button("Reset judgments", key=f"reset_{active_key}"):
                record["judgments"] = {}
                record["complete_relevant_set"] = False
                record["recall_complete"] = False
                record["recall_confirmed_for"] = None
                record["stale"] = False
                st.rerun()

        stale_records = [
            (key, value)
            for key, value in ss.relevance_labels.items()
            if value.get("stale")
        ]
        if stale_records:
            with st.expander("Stale Judgment Review"):
                st.warning(
                    "Old labels are preserved but are not active for the current corpus."
                )
                for key, old_record in stale_records:
                    st.markdown(
                        f"**Query:** {old_record.get('query', 'Unknown')}  \n"
                        f"**Experiment:** {old_record.get('experiment_id', 'Unknown')}"
                    )
                    st.caption(
                        f"Judgments: {len(old_record.get('judgments', {}))} · "
                        f"Old corpus: {old_record.get('corpus_fingerprint', 'unknown')}"
                    )
                    confirm_key = f"reactivate_{abs(hash(key))}"
                    reviewed = st.checkbox(
                        "I reviewed these old judgments for the current corpus",
                        value=False,
                        key=confirm_key,
                    )
                    if reviewed and st.button(
                        "Reset stale label set",
                        key=f"reset_stale_{abs(hash(key))}",
                    ):
                        old_record["judgments"] = {}
                        old_record["complete_relevant_set"] = False
                        old_record["recall_complete"] = False
                        old_record["recall_confirmed_for"] = None
                        old_record["stale"] = False
                        st.rerun()

with evaluate_tab:
    st.header("Retrieval Evaluation")
    st.caption("Precision@K, Recall@K and MRR require known relevance judgments.")
    if not ss.comparison_results or not ss.comparison_query:
        st.info("Run a comparison first.")
    else:
        signature = ss.comparison_signature or corpus_signature()
        config = ss.comparison_config
        active_key = label_key(
            ss.comparison_query,
            "comparison",
            signature,
            config.get("top_k", top_k),
            config.get("candidate_k", candidate_k),
            config.get("rrf_k", rrf_k),
            config.get("alpha", alpha),
            ss.comparison_corpus_fingerprint or corpus_fingerprint_identity(),
        )
        record = ss.relevance_labels.get(active_key)
        if record is None:
            st.warning("No relevance judgments are available for this comparison.")
        else:
            if record.get("corpus_fingerprint") != corpus_fingerprint_identity():
                record["stale"] = True
            union_ids = set(
                hit.chunk.id
                for result in ss.comparison_results.values()
                if result and not result.error
                for hit in result.hits
            )
            judged_count = sum(
                state != "not_yet_judged"
                for chunk_id_text, state in record["judgments"].items()
                if int(chunk_id_text) in union_ids
            )
            unjudged_count = sum(
                state == "not_yet_judged"
                for state in record["judgments"].values()
            )
            st.caption(
                f"Judged chunks: {judged_count} · Unjudged chunks: {unjudged_count}"
            )
            if record["stale"]:
                st.error("Labels are stale because the corpus changed.")

            corpus_fingerprint = corpus_fingerprint_identity()
            with st.expander("Corpus-wide Relevant-Set Selection"):
                st.caption(
                    "This read-only selection establishes the relevant set for the entire "
                    "current corpus. It does not infer relevance from retrieval scores."
                )
                all_rows = store.all_texts()
                chunk_lookup = store.get_chunks([chunk_id for chunk_id, _ in all_rows])
                corpus_options = []
                option_labels = {}
                for chunk_id, _ in all_rows:
                    chunk = chunk_lookup.get(chunk_id)
                    if chunk is None:
                        continue
                    page = f" · page {chunk.page}" if chunk.page else ""
                    option_labels[str(chunk_id)] = (
                        f"{chunk.doc_name}{page} · chunk_id={chunk_id} · "
                        f"chunk_idx={chunk.chunk_idx}"
                    )
                    corpus_options.append(str(chunk_id))

                selected_relevant = st.multiselect(
                    "Select every known relevant chunk in the entire corpus",
                    corpus_options,
                    default=[
                        str(chunk_id)
                        for chunk_id in record.get("corpus_relevant_chunk_ids", [])
                        if str(chunk_id) in corpus_options
                    ],
                    format_func=lambda value: option_labels.get(value, value),
                    key=f"corpus_relevant_{active_key}",
                )
                record["corpus_relevant_chunk_ids"] = [
                    int(value) for value in selected_relevant
                ]

                imported_ids = st.text_area(
                    "Supported relevance import (comma-separated chunk IDs)",
                    value=record.get("imported_relevant_ids_text", ""),
                    key=f"import_relevant_{active_key}",
                )
                record["imported_relevant_ids_text"] = imported_ids
                try:
                    imported = {
                        int(value.strip())
                        for value in imported_ids.split(",")
                        if value.strip()
                    }
                    imported_invalid = False
                except ValueError:
                    imported = set()
                    imported_invalid = True
                if imported_invalid:
                    st.error("Imported relevance IDs must be comma-separated integers.")
                known_corpus_ids = {
                    int(value) for value in corpus_options
                }
                unknown_imported = imported - known_corpus_ids
                if unknown_imported:
                    st.error(
                        "Imported chunk IDs outside the current corpus: "
                        + ", ".join(str(chunk_id) for chunk_id in sorted(unknown_imported))
                    )
                    imported = imported & known_corpus_ids

                merged_relevant_ids = sorted(
                    set(record["corpus_relevant_chunk_ids"]) | imported
                )
                if imported and not imported_invalid:
                    st.caption(
                        "Imported chunk IDs: "
                        + ", ".join(str(chunk_id) for chunk_id in sorted(imported))
                    )
                record["corpus_relevant_chunk_ids"] = merged_relevant_ids

                recall_confirmed = st.checkbox(
                    "I confirm this is the complete relevant set for the entire current corpus",
                    value=(
                        record.get("recall_complete", False)
                        and record.get("recall_confirmed_for") == corpus_fingerprint
                    ),
                    key=f"recall_complete_{active_key}",
                    disabled=record["stale"],
                )
                if recall_confirmed:
                    record["recall_complete"] = True
                    record["recall_confirmed_for"] = corpus_fingerprint
                else:
                    record["recall_complete"] = False
                    record["recall_confirmed_for"] = None

                if record["recall_complete"]:
                    st.success(
                        "Complete relevant-set confirmation is bound to the current corpus."
                    )
                else:
                    st.warning(
                        "Recall is unavailable until a complete relevant set is explicitly "
                        "confirmed for the current corpus."
                    )
            if (
                not record["complete_relevant_set"]
                or record["stale"]
                or unjudged_count > 0
            ):
                st.info(
                    "Metrics are not reliable until the relevant set is complete "
                    "and the labels match the current corpus."
                )
            else:
                relevance_set = RelevanceSet(
                    query=ss.comparison_query,
                    experiment_id="comparison",
                    complete_relevant_set=True,
                    stale=False,
                    recall_complete=bool(record.get("recall_complete", False)),
                    corpus_fingerprint=corpus_fingerprint,
                    completeness_confirmed_for=record.get(
                        "recall_confirmed_for"
                    ),
                )
                judgment_types = {
                    "not_yet_judged": JudgmentState.NOT_YET_JUDGED,
                    "relevant": JudgmentState.RELEVANT,
                    "not_relevant": JudgmentState.NOT_RELEVANT,
                }
                for chunk_id_text, state in record["judgments"].items():
                    identity = ChunkIdentity(chunk_id=int(chunk_id_text))
                    relevance_set.judgments[identity.key] = RelevanceJudgment(
                        identity=identity,
                        state=judgment_types[state],
                    )
                relevance_set.corpus_relevant_chunk_ids = {
                    ChunkIdentity(chunk_id=chunk_id)
                    for chunk_id in record.get("corpus_relevant_chunk_ids", [])
                }

                eval_k = int(config.get("top_k", top_k))
                ss.evaluation_records = [
                    record
                    for record in ss.evaluation_records
                    if not (
                        record.query == ss.comparison_query
                        and record.experiment_id == "comparison"
                        and record.corpus_fingerprint == corpus_fingerprint
                        and record.k == eval_k
                    )
                ]
                rows = []
                for method_name, result in ss.comparison_results.items():
                    hits = [] if result is None or result.error else result.hits
                    evaluation = evaluate_query(
                        query=ss.comparison_query,
                        retrieved_chunk_ids=[hit.chunk.id for hit in hits],
                        k=eval_k,
                        relevance_set=relevance_set,
                    )
                    rows.append({
                        "method": method_name,
                        "Precision@K": evaluation.precision_at_k,
                        "Recall@K": evaluation.recall_at_k,
                        "MRR": evaluation.reciprocal_rank,
                    })
                    ss.evaluation_records.append(
                        EvaluationRecord(
                            query=ss.comparison_query,
                            method=method_name,
                            experiment_id="comparison",
                            corpus_fingerprint=corpus_fingerprint,
                            k=eval_k,
                            precision_at_k=evaluation.precision_at_k,
                            recall_at_k=evaluation.recall_at_k,
                            reciprocal_rank=evaluation.reciprocal_rank,
                            evaluated=evaluation.evaluated,
                        )
                    )
                st.dataframe(rows, use_container_width=True)
                method_aggregates = aggregate_evaluation_by_method(
                    ss.evaluation_records
                )
                aggregate_rows = [
                    {
                        "method": aggregate.method,
                        "included_queries": aggregate.included_queries,
                        "Mean Precision@K": aggregate.precision_at_k,
                        "Mean Recall@K": aggregate.recall_at_k,
                        "Mean MRR": aggregate.mean_reciprocal_rank,
                    }
                    for aggregate in method_aggregates.values()
                ]
                st.subheader("Per-Method Aggregates")
                st.dataframe(aggregate_rows, use_container_width=True)
                if not record.get("recall_complete"):
                    st.caption(
                        "Recall@K is unavailable until the complete corpus-wide "
                        "relevant set is confirmed."
                    )

with chat_tab:
    st.header("Chat with your documents")
    st.caption("Hybrid retrieval (Gemini embeddings + FAISS + BM25) · semantic chunking · persistent index")
    for m in ss.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m.get("sources"):
                render_sources(m["sources"])

    has_docs = stats["chunks"] > 0
    if not has_docs:
        st.info("No documents indexed yet. Upload files in the sidebar (try `data/sample/rag_overview.md`).")
    question = st.chat_input(
        "Ask a question about your documents…",
        disabled=not (
            client
            and has_docs
            and ss.gemini_data_processing_acknowledged
        ),
    )
    if question:
        if not ss.gemini_data_processing_acknowledged:
            st.error("Gemini data-processing acknowledgement is required.")
            st.stop()
        history = [{"role": m["role"], "content": m["content"]} for m in ss.messages]
        ss.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            try:
                cfg = replace(
                    BASE,
                    api_key=api_key,
                    gen_model=gen_model,
                    gemini_data_processing_acknowledged=True,
                )
                rag = RAGPipeline(store, client, cfg)
                search_q = question
                try:
                    with st.spinner("Retrieving…"):
                        search_q = rag.condense_question(question, history) if rewrite else question
                        hits = rag.retrieve(
                            search_q,
                            top_k=top_k,
                            alpha=alpha,
                            fusion=fusion,
                            candidate_k=int(candidate_k),
                            rrf_k=int(rrf_k),
                        )
                except Exception as exc:
                    log.error("Chat retrieval failed exception=%s", type(exc).__name__)
                    st.error("Relevant documents could not be retrieved. Please try again.")
                    st.stop()
                if search_q != question:
                    st.caption(f"🔍 Searched for: *{search_q}*")
                try:
                    answer = st.write_stream(rag.stream_answer(question, hits, history))
                except GeminiClientError as exc:
                    log.error("Chat generation failed exception=%s", type(exc).__name__)
                    st.error(str(exc))
                    st.stop()
                except Exception as exc:
                    log.error("Chat generation failed exception=%s", type(exc).__name__)
                    st.error("The answer could not be generated. Please try again.")
                    st.stop()
                sources = [h.to_dict(i) for i, h in enumerate(hits, 1)]
                if sources:
                    render_sources(sources)
                ss.messages.append({"role": "assistant", "content": answer, "sources": sources})
            except Exception as exc:
                diagnostic = _server_diagnostic(exc, (api_key,))
                log.error(
                    "RAG request failed exception=%s diagnostic=%s",
                    type(exc).__name__,
                    diagnostic,
                )
                st.error("The request could not be completed.")
                st.caption("On the free tier this is often a rate limit (429). Wait a minute, or use a lighter model such as gemini-2.5-flash-lite.")
