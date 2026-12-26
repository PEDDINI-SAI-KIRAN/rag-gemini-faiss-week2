import unittest

from rag.evaluation import (
    ChunkIdentity,
    JudgmentState,
    RelevanceSet,
    UnknownRelevanceSetError,
    deduplicate_chunk_identities,
    evaluate_query,
    mean_reciprocal_rank,
    aggregate_evaluation_by_method,
    EvaluationRecord,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)


class RetrievalEvaluationTests(unittest.TestCase):
    def test_precision_at_k_uses_fixed_k_denominator(self):
        relevant = [1, 2]
        self.assertEqual(
            precision_at_k([1], relevant, k=3),
            1 / 3,
        )
        self.assertEqual(
            precision_at_k([1, 1, 2], relevant, k=3),
            2 / 3,
        )

    def test_recall_at_k_uses_complete_relevant_set(self):
        self.assertEqual(
            recall_at_k([1, 9], [1, 2], k=5),
            1 / 2,
        )
        self.assertEqual(recall_at_k([9], [1, 2], k=2), 0.0)

    def test_mrr_uses_first_relevant_one_based_rank(self):
        self.assertEqual(reciprocal_rank([8, 3, 4], [3, 4]), 1 / 2)
        self.assertEqual(reciprocal_rank([8, 9], [3, 4]), 0.0)

    def test_unknown_relevance_set_is_not_treated_as_zero_relevance(self):
        with self.assertRaises(UnknownRelevanceSetError):
            precision_at_k([1], None, k=5)
        with self.assertRaises(UnknownRelevanceSetError):
            recall_at_k([1], None, k=5)
        with self.assertRaises(UnknownRelevanceSetError):
            reciprocal_rank([1], None)

    def test_duplicate_chunk_ids_are_deduplicated(self):
        identities = deduplicate_chunk_identities([1, 1, 2, 2])
        self.assertEqual(
            [identity.chunk_id for identity in identities],
            [1, 2],
        )

    def test_fallback_identity_uses_doc_id_and_chunk_idx(self):
        identities = deduplicate_chunk_identities([
            {"doc_id": 2, "chunk_idx": 4},
            {"doc_id": 2, "chunk_idx": 4},
            {"doc_id": 2, "chunk_idx": 5},
        ])
        self.assertEqual(len(identities), 2)
        self.assertEqual(identities[0].key, "doc_chunk:2:4")

    def test_empty_retrieval_is_safe(self):
        self.assertEqual(precision_at_k([], [1], k=3), 0.0)
        self.assertEqual(recall_at_k([], [1], k=3), 0.0)
        self.assertEqual(reciprocal_rank([], [1]), 0.0)

    def test_incomplete_and_stale_labels_are_not_evaluated(self):
        incomplete = RelevanceSet(
            query="query",
            experiment_id="experiment",
            complete_relevant_set=False,
        )
        result = evaluate_query(
            query="query",
            retrieved_chunk_ids=[1],
            k=3,
            relevance_set=incomplete,
        )
        self.assertFalse(result.evaluated)
        self.assertIsNone(result.precision_at_k)

        stale = RelevanceSet(
            query="query",
            experiment_id="experiment",
            complete_relevant_set=True,
            stale=True,
        )
        result = evaluate_query(
            query="query",
            retrieved_chunk_ids=[1],
            k=3,
            relevance_set=stale,
        )
        self.assertFalse(result.evaluated)
        self.assertIn("Stale", result.status)

    def test_complete_judgments_support_three_states(self):
        relevance_set = RelevanceSet(
            query="query",
            experiment_id="experiment",
            complete_relevant_set=True,
        )
        relevance_set.set_judgment(
            ChunkIdentity(chunk_id=1),
            JudgmentState.RELEVANT,
        )
        relevance_set.set_judgment(
            ChunkIdentity(chunk_id=2),
            JudgmentState.NOT_RELEVANT,
        )
        relevance_set.set_judgment(
            ChunkIdentity(chunk_id=3),
            JudgmentState.NOT_YET_JUDGED,
        )

        result = evaluate_query(
            query="query",
            retrieved_chunk_ids=[3, 2, 1],
            k=3,
            relevance_set=relevance_set,
        )
        self.assertFalse(result.evaluated)
        self.assertIn("NOT_YET_JUDGED", result.status)

        relevance_set.set_judgment(
            ChunkIdentity(chunk_id=3),
            JudgmentState.NOT_RELEVANT,
        )
        result = evaluate_query(
            query="query",
            retrieved_chunk_ids=[3, 2, 1],
            k=3,
            relevance_set=relevance_set,
        )
        self.assertTrue(result.evaluated)
        self.assertEqual(result.precision_at_k, 1 / 3)
        self.assertEqual(result.recall_at_k, None)
        self.assertEqual(result.reciprocal_rank, 1 / 3)

    def test_mean_reciprocal_rank(self):
        self.assertEqual(mean_reciprocal_rank([1.0, 0.5, 0.0]), 0.5)
        self.assertEqual(mean_reciprocal_rank([]), 0.0)

    def test_invalid_direct_chunk_ids_are_rejected(self):
        for chunk_id in (True, False, "1", 1.5, None, 0, -1):
            with self.subTest(chunk_id=chunk_id):
                if chunk_id is None:
                    continue
                else:
                    with self.assertRaises(ValueError):
                        ChunkIdentity(chunk_id=chunk_id)

    def test_recall_requires_explicit_corpus_confirmation(self):
        relevance_set = RelevanceSet(
            query="query",
            experiment_id="experiment",
            complete_relevant_set=True,
            corpus_fingerprint="generation-1",
        )
        relevance_set.set_judgment(
            ChunkIdentity(chunk_id=1),
            JudgmentState.RELEVANT,
        )
        result = evaluate_query(
            query="query",
            retrieved_chunk_ids=[1, 2],
            k=2,
            relevance_set=relevance_set,
        )
        self.assertTrue(result.evaluated)
        self.assertIsNone(result.recall_at_k)
        self.assertIn("Recall unavailable", result.status)

        relevance_set.recall_complete = True
        relevance_set.completeness_confirmed_for = "generation-1"
        result = evaluate_query(
            query="query",
            retrieved_chunk_ids=[1, 2],
            k=2,
            relevance_set=relevance_set,
        )
        self.assertTrue(result.evaluated)
        self.assertEqual(result.recall_at_k, 1.0)

    def test_aggregate_is_separate_by_method_and_distinct_query(self):
        records = [
            EvaluationRecord(
                query="q1", method="dense", experiment_id="comparison",
                corpus_fingerprint="fp", k=3, precision_at_k=0.5,
                recall_at_k=None, reciprocal_rank=1.0, evaluated=True,
            ),
            EvaluationRecord(
                query="q1", method="bm25", experiment_id="comparison",
                corpus_fingerprint="fp", k=3, precision_at_k=1.0,
                recall_at_k=None, reciprocal_rank=0.5, evaluated=True,
            ),
            EvaluationRecord(
                query="q2", method="dense", experiment_id="comparison",
                corpus_fingerprint="fp", k=3, precision_at_k=1.0,
                recall_at_k=None, reciprocal_rank=0.5, evaluated=True,
            ),
        ]
        aggregates = aggregate_evaluation_by_method(records)
        self.assertEqual(aggregates["dense"].included_queries, 2)
        self.assertEqual(aggregates["dense"].precision_at_k, 0.75)
        self.assertEqual(aggregates["bm25"].included_queries, 1)


if __name__ == "__main__":
    unittest.main()
