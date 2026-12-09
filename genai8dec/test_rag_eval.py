import io
import json
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from load import load_documents
from rag_eval import (
    DEFAULT_DOCUMENTS,
    EVALUATION_CASES,
    contains_relevant_chunk,
    evaluate,
    groundedness_score,
    relevant_chunk_rank,
    token_f1,
)
from split import Chunk, split_documents


class RagEvaluationTests(unittest.TestCase):
    def test_token_f1_scores_partial_overlap(self):
        score = token_f1("cat sat on rug", "cat sat")

        self.assertAlmostEqual(score, 2 / 3)

    def test_token_f1_ignores_case_and_punctuation(self):
        score = token_f1("RAG retrieves passages!", "rag retrieves passages")

        self.assertEqual(score, 1.0)

    def test_relevant_chunk_match_normalizes_whitespace_and_case(self):
        passages = [Chunk("guide.md", "Relevant   evidence is here.")]

        self.assertTrue(
            contains_relevant_chunk(passages, "relevant evidence\nis here.")
        )
        self.assertFalse(contains_relevant_chunk(passages, "missing evidence"))

    def test_relevant_chunk_rank_is_one_based_or_missing(self):
        passages = [
            Chunk("first.md", "Introductory material."),
            Chunk("second.md", "The relevant evidence is here."),
        ]

        self.assertEqual(relevant_chunk_rank(passages, "relevant evidence"), 2)
        self.assertIsNone(relevant_chunk_rank(passages, "not present"))

    def test_groundedness_measures_answer_token_coverage_in_retrieved_passages(self):
        passages = [Chunk("guide.md", "RAG retrieves supporting passages.")]

        score = groundedness_score("RAG retrieves relevant passages", passages)

        self.assertAlmostEqual(score, 3 / 4)
        self.assertEqual(groundedness_score("an answer", []), 0.0)

    def test_evaluate_reports_metric_arrays_for_each_question(self):
        chunks = split_documents(load_documents(DEFAULT_DOCUMENTS))
        embedding_responses = [
            [[1.0, 0.0] for _ in chunks],
            [[1.0, 0.0] for _ in EVALUATION_CASES],
        ]
        output = io.StringIO()

        with (
            patch("rag_eval.embed_texts", side_effect=embedding_responses),
            patch(
                "rag_eval.generate_answer",
                side_effect=[case.reference_answer for case in EVALUATION_CASES],
            ),
            redirect_stdout(output),
        ):
            result = evaluate(
                api_key="test-key",
                top_k=len(chunks),
                min_token_f1=0,
                min_groundedness=0,
            )

        metrics_line = next(
            line
            for line in output.getvalue().splitlines()
            if line.startswith("Metric arrays (same question order): ")
        )
        metrics = json.loads(metrics_line.split(": ", maxsplit=1)[1])

        self.assertEqual(result, 0)
        self.assertEqual(len(metrics["ranks"]), len(EVALUATION_CASES))
        self.assertEqual(metrics["hits"], [True] * len(EVALUATION_CASES))
        self.assertEqual(
            metrics["reciprocal_ranks"],
            [round(1 / rank, 4) for rank in metrics["ranks"]],
        )
        self.assertEqual(len(metrics["groundedness"]), len(EVALUATION_CASES))
        self.assertEqual(metrics["correctness"], [1.0] * len(EVALUATION_CASES))
        self.assertEqual(len(metrics["response_times_seconds"]), len(EVALUATION_CASES))
        self.assertTrue(all(value >= 0 for value in metrics["response_times_seconds"]))
        for label in (
            "Reference answer:",
            "Generated answer:",
            "Retrieved context:",
            "Relevant context rank:",
            "Hit@",
            "Reciprocal rank:",
            "Groundedness token coverage:",
            "Correctness token F1:",
        ):
            self.assertIn(label, output.getvalue())


if __name__ == "__main__":
    unittest.main()
