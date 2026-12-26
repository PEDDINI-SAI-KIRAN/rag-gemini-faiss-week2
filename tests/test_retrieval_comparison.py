import unittest
from unittest.mock import Mock

from rag.pipeline import ComparisonMethodResult, compare_retrieval_methods


class RetrievalComparisonTests(unittest.TestCase):
    def test_four_methods_are_called_once_with_shared_query_and_parameters(self):
        rag = Mock()
        rag.retrieve.side_effect = lambda query, **kwargs: []

        results = compare_retrieval_methods(
            rag,
            "shared query",
            top_k=7,
            alpha=0.25,
            candidate_k=40,
            rrf_k=12,
        )

        self.assertEqual(
            set(results),
            {"dense", "bm25", "hybrid_rrf", "hybrid_weighted"},
        )
        self.assertEqual(rag.retrieve.call_count, 4)
        for call in rag.retrieve.call_args_list:
            self.assertEqual(call.args, ("shared query",))
            self.assertEqual(call.kwargs["top_k"], 7)
            self.assertEqual(call.kwargs["candidate_k"], 40)
            self.assertEqual(call.kwargs["rrf_k"], 12)
        rag.stream_answer.assert_not_called()

        calls = {
            call.kwargs["fusion"]: call.kwargs
            for call in rag.retrieve.call_args_list
        }
        self.assertEqual(rag.retrieve.call_args_list[0].kwargs["alpha"], 1.0)
        self.assertEqual(rag.retrieve.call_args_list[1].kwargs["alpha"], 0.0)
        self.assertEqual(rag.retrieve.call_args_list[2].kwargs["alpha"], 0.25)
        self.assertEqual(rag.retrieve.call_args_list[3].kwargs["alpha"], 0.25)

    def test_empty_results_and_errors_are_preserved(self):
        rag = Mock()
        rag.retrieve.side_effect = [[], [], RuntimeError("mock failure"), []]

        results = compare_retrieval_methods(rag, "query")

        self.assertEqual(results["dense"].hits, ())
        self.assertEqual(results["bm25"].hits, ())
        self.assertIsInstance(results["hybrid_rrf"].error, str)
        self.assertEqual(results["hybrid_weighted"].hits, ())

    def test_comparison_method_result_preserves_hits(self):
        hit = object()
        rag = Mock()
        rag.retrieve.return_value = [hit]

        results = compare_retrieval_methods(rag, "query")

        for result in results.values():
            self.assertIsInstance(result, ComparisonMethodResult)
            self.assertEqual(result.hits, (hit,))

    def test_duplicate_chunk_identity_is_preserved_in_comparison_results(self):
        class MockChunk:
            def __init__(self):
                self.id = 42

        class MockHit:
            def __init__(self):
                self.chunk = MockChunk()

        duplicate_hit = MockHit()
        rag = Mock()
        rag.retrieve.return_value = [duplicate_hit, duplicate_hit]

        results = compare_retrieval_methods(rag, "query")

        for result in results.values():
            self.assertEqual(
                [hit.chunk.id for hit in result.hits],
                [42, 42],
            )


if __name__ == "__main__":
    unittest.main()
