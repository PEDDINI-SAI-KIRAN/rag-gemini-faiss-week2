import unittest
from dataclasses import replace
from unittest.mock import Mock, patch

import numpy as np

from rag.config import Settings
from rag.pipeline import RAGPipeline
from rag.retrieval import Hit, HybridRetriever
from rag.store import Chunk


class RetrievalParameterValidationTests(unittest.TestCase):
    def make_retriever(self):
        store = Mock()
        store.stats.return_value = {"vectors": 0}
        settings = replace(
            Settings(),
            top_k=5,
            alpha=0.5,
            fusion="rrf",
            candidate_multiplier=4,
        )
        return HybridRetriever(store, Mock(), settings)

    def test_invalid_top_k_values_are_rejected(self):
        retriever = self.make_retriever()
        for top_k in (True, False, 0, -1, 1.5, "5", None):
            if top_k is None:
                continue
            with self.subTest(top_k=top_k):
                with self.assertRaisesRegex(ValueError, "top_k"):
                    retriever.retrieve("query", top_k=top_k)

    def test_invalid_alpha_values_are_rejected(self):
        retriever = self.make_retriever()
        for alpha in (
            True,
            False,
            "0.5",
            float("nan"),
            float("inf"),
            float("-inf"),
            -0.1,
            1.1,
        ):
            with self.subTest(alpha=alpha):
                with self.assertRaisesRegex(ValueError, "alpha"):
                    retriever.retrieve("query", alpha=alpha)

    def test_invalid_fusion_values_are_rejected(self):
        retriever = self.make_retriever()
        for fusion in (True, 123, "", "unsupported"):
            with self.subTest(fusion=fusion):
                with self.assertRaisesRegex(ValueError, "fusion"):
                    retriever.retrieve("query", fusion=fusion)

    def test_valid_retrieval_parameters_are_preserved(self):
        retriever = self.make_retriever()
        retriever.store.stats.return_value = {"vectors": 0}
        retriever.store.signature.return_value = (0, 0)
        retriever.store.all_texts.return_value = []
        retriever.store.get_chunks.return_value = {}

        result = retriever.retrieve(
            "query",
            top_k=3,
            alpha=0.0,
            fusion="weighted",
        )
        self.assertEqual(result, [])

    def test_hit_serialization_includes_existing_and_new_fields(self):
        chunk = Chunk(
            id=42,
            doc_id=7,
            doc_name="guide.pdf",
            chunk_idx=3,
            page=5,
            text="Relevant text.",
        )
        hit = Hit(
            chunk=chunk,
            score=0.75,
            dense_score=0.91,
            dense_rank=2,
            bm25_score=None,
            bm25_rank=None,
        )

        serialized = hit.to_dict(1)

        self.assertEqual(serialized["n"], 1)
        self.assertEqual(serialized["source"], "guide.pdf")
        self.assertEqual(serialized["page"], 5)
        self.assertEqual(serialized["text"], "Relevant text.")
        self.assertEqual(serialized["score"], 0.75)
        self.assertEqual(serialized["dense_rank"], 2)
        self.assertIsNone(serialized["bm25_rank"])
        self.assertEqual(serialized["chunk_id"], 42)
        self.assertEqual(serialized["doc_id"], 7)
        self.assertEqual(serialized["chunk_idx"], 3)
        self.assertEqual(serialized["dense_score"], 0.91)
        self.assertIsNone(serialized["bm25_score"])

    def test_default_candidate_formula_is_preserved(self):
        retriever = self.make_retriever()
        retriever.store.get_chunks.return_value = {}

        with (
            patch.object(retriever, "_dense", return_value=[] ) as dense,
            patch.object(retriever, "_sparse", return_value=[] ) as sparse,
        ):
            retriever.retrieve("query", top_k=3, alpha=0.5)
            dense.assert_called_once_with("query", 20)
            sparse.assert_called_once_with("query", 20)

        with (
            patch.object(retriever, "_dense", return_value=[] ) as dense,
            patch.object(retriever, "_sparse", return_value=[] ) as sparse,
        ):
            retriever.retrieve("query", top_k=10, alpha=0.5)
            dense.assert_called_once_with("query", 40)
            sparse.assert_called_once_with("query", 40)

    def test_explicit_candidate_k_is_exact_and_independent_of_top_k(self):
        retriever = self.make_retriever()
        retriever.store.get_chunks.return_value = {}

        with (
            patch.object(retriever, "_dense", return_value=[] ) as dense,
            patch.object(retriever, "_sparse", return_value=[] ) as sparse,
        ):
            retriever.retrieve(
                "query",
                top_k=10,
                alpha=0.5,
                candidate_k=2,
            )
            dense.assert_called_once_with("query", 2)
            sparse.assert_called_once_with("query", 2)

        with (
            patch.object(retriever, "_dense", return_value=[] ) as dense,
            patch.object(retriever, "_sparse", return_value=[] ) as sparse,
        ):
            retriever.retrieve(
                "query",
                top_k=2,
                alpha=0.5,
                candidate_k=50,
            )
            dense.assert_called_once_with("query", 50)
            sparse.assert_called_once_with("query", 50)

    def test_invalid_candidate_k_values_are_rejected(self):
        retriever = self.make_retriever()

        for candidate_k in (True, False, 1.5, "5", None, 0, -1):
            with self.subTest(candidate_k=candidate_k):
                with self.assertRaisesRegex(ValueError, "candidate_k"):
                    retriever.retrieve("query", candidate_k=candidate_k)

    def test_invalid_rrf_k_values_are_rejected(self):
        retriever = self.make_retriever()

        for rrf_k in (True, False, 1.5, "60", None, 0, -1):
            with self.subTest(rrf_k=rrf_k):
                with self.assertRaisesRegex(ValueError, "rrf_k"):
                    retriever.retrieve("query", fusion="rrf", rrf_k=rrf_k)

    def test_explicit_rrf_k_affects_rrf_without_mutating_settings(self):
        retriever = self.make_retriever()
        original_rrf_k = retriever.s.rrf_k
        retriever.store.get_chunks.return_value = {
            1: Chunk(1, 1, "one.txt", 0, None, "One"),
            2: Chunk(2, 2, "two.txt", 0, None, "Two"),
        }

        with (
            patch.object(retriever, "_dense", return_value=[(1, 0.9), (2, 0.8)]),
            patch.object(retriever, "_sparse", return_value=[(1, 3.0), (2, 2.0)]),
        ):
            default_hits = retriever.retrieve(
                "query",
                top_k=2,
                alpha=0.5,
                fusion="rrf",
            )

        with (
            patch.object(retriever, "_dense", return_value=[(1, 0.9), (2, 0.8)]),
            patch.object(retriever, "_sparse", return_value=[(1, 3.0), (2, 2.0)]),
        ):
            explicit_hits = retriever.retrieve(
                "query",
                top_k=2,
                alpha=0.5,
                fusion="rrf",
                rrf_k=1,
            )

        self.assertGreater(explicit_hits[0].score, default_hits[0].score)
        self.assertEqual(retriever.s.rrf_k, original_rrf_k)

    def test_weighted_fusion_and_shared_settings_ignore_explicit_rrf_k(self):
        retriever = self.make_retriever()
        original_rrf_k = retriever.s.rrf_k
        retriever.store.get_chunks.return_value = {
            1: Chunk(1, 1, "one.txt", 0, None, "One"),
        }

        with (
            patch.object(retriever, "_dense", return_value=[(1, 0.9)]),
            patch.object(retriever, "_sparse", return_value=[(1, 3.0)]),
        ):
            weighted_hits = retriever.retrieve(
                "query",
                top_k=1,
                alpha=0.5,
                fusion="weighted",
                rrf_k=1,
            )

        self.assertEqual(len(weighted_hits), 1)
        self.assertEqual(retriever.s.rrf_k, original_rrf_k)

    def test_pipeline_forwards_candidate_and_rrf_parameters(self):
        pipeline = RAGPipeline.__new__(RAGPipeline)
        pipeline.retriever = Mock()
        pipeline.retriever.retrieve.return_value = []

        result = pipeline.retrieve(
            "query",
            top_k=3,
            alpha=0.5,
            fusion="rrf",
            candidate_k=25,
            rrf_k=12,
        )

        self.assertEqual(result, [])
        pipeline.retriever.retrieve.assert_called_once_with(
            "query",
            top_k=3,
            alpha=0.5,
            fusion="rrf",
            candidate_k=25,
            rrf_k=12,
        )

    def test_pipeline_existing_retrieve_call_remains_backward_compatible(self):
        pipeline = RAGPipeline.__new__(RAGPipeline)
        pipeline.retriever = Mock()
        pipeline.retriever.retrieve.return_value = []

        result = pipeline.retrieve("existing-call")

        self.assertEqual(result, [])
        pipeline.retriever.retrieve.assert_called_once_with("existing-call")


if __name__ == "__main__":
    unittest.main()
