"""Pure Python retrieval evaluation and relevance-label structures."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Iterable, Mapping, Optional, Sequence


class UnknownRelevanceSetError(ValueError):
    """Raised when metrics require relevance labels that are not complete."""


class JudgmentState(str, Enum):
    RELEVANT = "relevant"
    NOT_RELEVANT = "not_relevant"
    NOT_YET_JUDGED = "not_yet_judged"


@dataclass(frozen=True)
class ChunkIdentity:
    chunk_id: Optional[int] = None
    doc_id: Optional[int] = None
    chunk_idx: Optional[int] = None

    def __post_init__(self) -> None:
        if self.chunk_id is not None:
            if (
                isinstance(self.chunk_id, bool)
                or not isinstance(self.chunk_id, int)
                or self.chunk_id <= 0
            ):
                raise ValueError("chunk_id must be a positive integer")
            return
        if self.chunk_id is None:
            if not isinstance(self.doc_id, int) or isinstance(self.doc_id, bool):
                raise ValueError("Fallback chunk identity requires doc_id")
            if not isinstance(self.doc_id, int) or self.doc_id <= 0:
                raise ValueError("Fallback doc_id must be a positive integer")
            if not isinstance(self.chunk_idx, int) or isinstance(self.chunk_idx, bool):
                raise ValueError("Fallback chunk identity requires chunk_idx")
            if self.chunk_idx < 0:
                raise ValueError("Fallback chunk_idx must be non-negative")

    @property
    def key(self) -> str:
        if self.chunk_id is not None:
            return f"chunk:{self.chunk_id}"
        return f"doc_chunk:{self.doc_id}:{self.chunk_idx}"


@dataclass(frozen=True)
class RelevanceJudgment:
    identity: ChunkIdentity
    state: JudgmentState
    stale: bool = False


@dataclass
class RelevanceSet:
    query: str
    experiment_id: str
    judgments: dict[str, RelevanceJudgment] = field(default_factory=dict)
    complete_relevant_set: bool = False
    corpus_relevant_chunk_ids: set[ChunkIdentity] = field(default_factory=set)
    recall_complete: bool = False
    corpus_fingerprint: Optional[str] = None
    completeness_confirmed_for: Optional[str] = None
    stale: bool = False

    def set_judgment(
        self,
        identity: ChunkIdentity,
        state: JudgmentState,
    ) -> None:
        if not isinstance(state, JudgmentState):
            if isinstance(state, str):
                state = JudgmentState(state)
            else:
                raise ValueError("Invalid relevance judgment state")
        self.judgments[identity.key] = RelevanceJudgment(
            identity=identity,
            state=state,
            stale=self.stale,
        )

    def reset(self) -> None:
        self.judgments.clear()
        self.complete_relevant_set = False
        self.stale = False

    def relevant_chunk_identities(self) -> set[ChunkIdentity]:
        relevant = {
            judgment.identity
            for judgment in self.judgments.values()
            if judgment.state == JudgmentState.RELEVANT
        }
        relevant.update(self.corpus_relevant_chunk_ids)
        return relevant

    def has_unjudged_entries(self) -> bool:
        return any(
            judgment.state == JudgmentState.NOT_YET_JUDGED
            for judgment in self.judgments.values()
        )


@dataclass(frozen=True)
class QueryEvaluation:
    query: str
    k: int
    precision_at_k: Optional[float]
    recall_at_k: Optional[float]
    reciprocal_rank: Optional[float]
    evaluated: bool
    status: str


@dataclass(frozen=True)
class AggregateEvaluation:
    precision_at_k: Optional[float]
    recall_at_k: Optional[float]
    mean_reciprocal_rank: Optional[float]
    evaluated_queries: int


@dataclass(frozen=True)
class MethodAggregateEvaluation:
    method: str
    precision_at_k: Optional[float]
    recall_at_k: Optional[float]
    mean_reciprocal_rank: Optional[float]
    included_queries: int


@dataclass(frozen=True)
class EvaluationRecord:
    query: str
    method: str
    experiment_id: str
    corpus_fingerprint: str
    k: int
    precision_at_k: Optional[float]
    recall_at_k: Optional[float]
    reciprocal_rank: Optional[float]
    evaluated: bool


def _validate_k(k: int) -> None:
    if isinstance(k, bool) or not isinstance(k, int):
        raise ValueError("k must be a positive integer")
    if k <= 0:
        raise ValueError("k must be a positive integer")


def normalize_chunk_identity(
    value,
) -> ChunkIdentity:
    if isinstance(value, ChunkIdentity):
        return value
    if isinstance(value, int) and not isinstance(value, bool):
        return ChunkIdentity(chunk_id=value)
    if isinstance(value, Mapping):
        chunk_id = value.get("chunk_id")
        if isinstance(chunk_id, int) and not isinstance(chunk_id, bool):
            return ChunkIdentity(chunk_id=chunk_id)
        doc_id = value.get("doc_id")
        chunk_idx = value.get("chunk_idx")
        return ChunkIdentity(doc_id=doc_id, chunk_idx=chunk_idx)
    if hasattr(value, "chunk"):
        chunk = value.chunk
        return ChunkIdentity(
            chunk_id=chunk.id,
            doc_id=chunk.doc_id,
            chunk_idx=chunk.chunk_idx,
        )
    raise ValueError("Unsupported chunk identity")


def deduplicate_chunk_identities(
    values: Iterable,
) -> list[ChunkIdentity]:
    identities: list[ChunkIdentity] = []
    seen: set[str] = set()
    for value in values:
        identity = normalize_chunk_identity(value)
        if identity.key in seen:
            continue
        seen.add(identity.key)
        identities.append(identity)
    return identities


def precision_at_k(
    retrieved_chunk_ids: Optional[Sequence],
    relevant_chunk_ids: Optional[Iterable],
    k: int,
) -> float:
    _validate_k(k)
    if relevant_chunk_ids is None:
        raise UnknownRelevanceSetError(
            "Complete relevant chunk judgments are required"
        )

    retrieved = deduplicate_chunk_identities(retrieved_chunk_ids or [])
    relevant = deduplicate_chunk_identities(relevant_chunk_ids)
    relevant_keys = {identity.key for identity in relevant}
    hits = sum(
        1
        for identity in retrieved[:k]
        if identity.key in relevant_keys
    )
    return float(hits) / float(k)


def recall_at_k(
    retrieved_chunk_ids: Optional[Sequence],
    relevant_chunk_ids: Optional[Iterable],
    k: int,
) -> float:
    _validate_k(k)
    if relevant_chunk_ids is None:
        raise UnknownRelevanceSetError(
            "Complete relevant chunk judgments are required"
        )

    retrieved = deduplicate_chunk_identities(retrieved_chunk_ids or [])
    relevant = deduplicate_chunk_identities(relevant_chunk_ids)
    if not relevant:
        return 0.0

    relevant_keys = {identity.key for identity in relevant}
    hits = sum(
        1
        for identity in retrieved[:k]
        if identity.key in relevant_keys
    )
    return float(hits) / float(len(relevant))


def reciprocal_rank(
    retrieved_chunk_ids: Optional[Sequence],
    relevant_chunk_ids: Optional[Iterable],
) -> float:
    if relevant_chunk_ids is None:
        raise UnknownRelevanceSetError(
            "Complete relevant chunk judgments are required"
        )

    retrieved = deduplicate_chunk_identities(retrieved_chunk_ids or [])
    relevant = deduplicate_chunk_identities(relevant_chunk_ids)
    relevant_keys = {identity.key for identity in relevant}
    for rank, identity in enumerate(retrieved, start=1):
        if identity.key in relevant_keys:
            return 1.0 / float(rank)
    return 0.0


def mean_reciprocal_rank(
    reciprocal_ranks: Iterable[float],
) -> float:
    values = list(reciprocal_ranks)
    if not values:
        return 0.0
    return sum(values) / float(len(values))


def evaluate_query(
    *,
    query: str,
    retrieved_chunk_ids: Optional[Sequence],
    k: int,
    relevance_set: Optional[RelevanceSet],
) -> QueryEvaluation:
    if relevance_set is None:
        return QueryEvaluation(
            query=query,
            k=k,
            precision_at_k=None,
            recall_at_k=None,
            reciprocal_rank=None,
            evaluated=False,
            status="Unknown relevance: no label set has been provided.",
        )
    if relevance_set.stale:
        return QueryEvaluation(
            query=query,
            k=k,
            precision_at_k=None,
            recall_at_k=None,
            reciprocal_rank=None,
            evaluated=False,
            status="Stale labels: review relevance judgments for the current corpus.",
        )
    if not relevance_set.complete_relevant_set:
        return QueryEvaluation(
            query=query,
            k=k,
            precision_at_k=None,
            recall_at_k=None,
            reciprocal_rank=None,
            evaluated=False,
            status="Incomplete: mark the complete relevant set before evaluation.",
        )
    if relevance_set.has_unjudged_entries():
        return QueryEvaluation(
            query=query,
            k=k,
            precision_at_k=None,
            recall_at_k=None,
            reciprocal_rank=None,
            evaluated=False,
            status="Incomplete: resolve every NOT_YET_JUDGED entry.",
        )
    if (
        relevance_set.complete_relevant_set
        and relevance_set.completeness_confirmed_for is not None
        and relevance_set.completeness_confirmed_for != relevance_set.corpus_fingerprint
    ):
        return QueryEvaluation(
            query=query,
            k=k,
            precision_at_k=None,
            recall_at_k=None,
            reciprocal_rank=None,
            evaluated=False,
            status="Incomplete: completeness confirmation is not for the current corpus.",
        )

    relevant = list(relevance_set.relevant_chunk_identities())
    precision = precision_at_k(retrieved_chunk_ids, relevant, k)
    rr = reciprocal_rank(retrieved_chunk_ids, relevant)
    recall: Optional[float] = None
    recall_confirmed = (
        relevance_set.recall_complete
        and relevance_set.completeness_confirmed_for
        == relevance_set.corpus_fingerprint
    )
    if recall_confirmed:
        recall = recall_at_k(retrieved_chunk_ids, relevant, k)
    return QueryEvaluation(
        query=query,
        k=k,
        precision_at_k=precision,
        recall_at_k=recall,
        reciprocal_rank=rr,
        evaluated=True,
        status=(
            "Complete"
            if recall_confirmed
            else "Complete for Precision@K/MRR; Recall unavailable"
        ),
    )


def aggregate_evaluation(
    evaluations: Sequence[QueryEvaluation],
) -> AggregateEvaluation:
    evaluated = [item for item in evaluations if item.evaluated]
    if not evaluated:
        return AggregateEvaluation(
            precision_at_k=None,
            recall_at_k=None,
            mean_reciprocal_rank=None,
            evaluated_queries=0,
        )

    precision_values = [
        item.precision_at_k
        for item in evaluated
        if item.precision_at_k is not None
    ]
    recall_values = [
        item.recall_at_k
        for item in evaluated
        if item.recall_at_k is not None
    ]
    rr_values = [
        item.reciprocal_rank
        for item in evaluated
        if item.reciprocal_rank is not None
    ]
    return AggregateEvaluation(
        precision_at_k=(
            sum(precision_values) / len(precision_values)
            if precision_values else None
        ),
        recall_at_k=(
            sum(recall_values) / len(recall_values)
            if recall_values else None
        ),
        mean_reciprocal_rank=(
            mean_reciprocal_rank(rr_values)
            if rr_values else None
        ),
        evaluated_queries=len(evaluated),
    )


def aggregate_evaluation_by_method(
    records: Iterable[EvaluationRecord],
) -> dict[str, MethodAggregateEvaluation]:
    grouped: dict[str, list[EvaluationRecord]] = {}
    distinct: dict[str, set[str]] = {}
    for record in records:
        if not record.evaluated:
            continue
        key = f"{record.query}|{record.experiment_id}|{record.corpus_fingerprint}|{record.k}"
        if key not in distinct.setdefault(record.method, set()):
            distinct[record.method].add(key)
            grouped.setdefault(record.method, []).append(record)

    aggregates: dict[str, MethodAggregateEvaluation] = {}
    for method, method_records in grouped.items():
        precision = [
            record.precision_at_k
            for record in method_records
            if record.precision_at_k is not None
        ]
        recall = [
            record.recall_at_k
            for record in method_records
            if record.recall_at_k is not None
        ]
        rr = [
            record.reciprocal_rank
            for record in method_records
            if record.reciprocal_rank is not None
        ]
        aggregates[method] = MethodAggregateEvaluation(
            method=method,
            precision_at_k=(
                sum(precision) / len(precision)
                if precision else None
            ),
            recall_at_k=(
                sum(recall) / len(recall)
                if recall else None
            ),
            mean_reciprocal_rank=(
                mean_reciprocal_rank(rr)
                if rr else None
            ),
            included_queries=len(method_records),
        )
    return aggregates
