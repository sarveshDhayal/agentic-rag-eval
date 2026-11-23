"""
Unit tests for the evaluation harness, bootstrap confidence intervals, and empirical results.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.bootstrap_ci import compute_bootstrap_ci
from src.evaluation.judge import EvaluationJudge


class TestEvaluation(unittest.TestCase):
    def test_bootstrap_ci_computation(self):
        scores = [1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0]
        res = compute_bootstrap_ci(scores, n_resamples=100, ci_level=0.95)
        self.assertAlmostEqual(res["mean"], 0.70, places=2)
        self.assertLessEqual(res["ci_lower"], res["mean"])
        self.assertGreaterEqual(res["ci_upper"], res["mean"])

    def test_evaluation_judge(self):
        judge = EvaluationJudge()
        eval_res = judge.evaluate_response(
            question="What is the attendance floor?",
            ground_truth="The minimum attendance required is 75.0% normally and 60.0% with medical condonation.",
            prediction="Students must maintain 75% attendance, with a hard floor of 60% for medical reasons.",
            category="simple_factual",
            answerable=True,
            retrieved_chunks=[{"text": "Students must maintain 75% attendance.", "section_title": "Section 3.1"}],
        )
        self.assertIsNotNone(eval_res.faithfulness)
        self.assertIsNotNone(eval_res.answer_correctness)

    def test_evaluation_artifacts_exist(self):
        summary_file = PROJECT_ROOT / "results/eval_summary.json"
        self.assertTrue(summary_file.is_file(), "eval_summary.json must exist")
        with open(summary_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.assertIn("systems", data)
        self.assertIn("System D (Agentic RAG)", data["systems"])

        ablations_file = PROJECT_ROOT / "results/ablations_summary.json"
        self.assertTrue(ablations_file.is_file(), "ablations_summary.json must exist")

        error_file = PROJECT_ROOT / "results/error_analysis.json"
        self.assertTrue(error_file.is_file(), "error_analysis.json must exist")


if __name__ == "__main__":
    unittest.main()
