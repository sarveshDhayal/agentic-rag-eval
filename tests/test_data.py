"""
Unit tests for data pipeline, chunking strategies, and anti-leakage audit.
"""

from __future__ import annotations

import json
import os
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.chunking import get_chunker
from src.utils.config_loader import load_config


class TestDataPipeline(unittest.TestCase):
    def setUp(self):
        self.config = load_config()
        self.handbook_path = PROJECT_ROOT / "data/raw/student_handbook.md"
        self.eval_path = PROJECT_ROOT / "data/eval/golden_eval_set.json"
        self.train_path = PROJECT_ROOT / "data/processed/train_qa_pairs.jsonl"
        self.leakage_report_path = PROJECT_ROOT / "results/leakage_report.json"

    def test_handbook_exists_and_content(self):
        self.assertTrue(self.handbook_path.is_file(), "Handbook file must exist")
        content = self.handbook_path.read_text(encoding="utf-8")
        self.assertGreater(len(content), 15000, "Handbook should be substantial (>15k chars)")
        self.assertIn("Apex Institute of Technology", content)
        self.assertIn("chapter 1", content.lower())
        self.assertIn("chapter 10", content.lower())

    def test_golden_eval_dataset(self):
        self.assertTrue(self.eval_path.is_file(), "Golden evaluation set must exist")
        with open(self.eval_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.assertGreaterEqual(len(data), 100, "Golden evaluation set must have >= 100 questions")

        categories = {item["category"] for item in data}
        expected_cats = {"simple_factual", "multi_hop", "numeric_calculation", "out_of_scope", "adversarial"}
        self.assertEqual(categories, expected_cats, "All 5 categories must be represented")

    def test_leakage_audit_zero_contamination(self):
        self.assertTrue(self.leakage_report_path.is_file(), "Leakage report must exist")
        with open(self.leakage_report_path, "r", encoding="utf-8") as f:
            report = json.load(f)
        self.assertEqual(report.get("exact_matches_count", 0), 0, "Must have zero exact matches")
        self.assertEqual(report.get("suspicious_fuzzy_matches_count", 0), 0, "Zero suspicious fuzzy matches")

    def test_section_aware_chunking(self):
        text = self.handbook_path.read_text(encoding="utf-8")
        chunker = get_chunker("section_aware", {"section_aware": {"min_chunk_length": 50, "max_chunk_length": 1500}})
        chunks = chunker.chunk(text)
        self.assertGreater(len(chunks), 10, "Section-aware chunking should produce > 10 chunks")
        table_chunks = [c for c in chunks if c.metadata.get("has_table")]
        self.assertGreaterEqual(len(table_chunks), 5, "Section-aware chunker must preserve table sections")

    def test_fixed_size_chunking(self):
        text = self.handbook_path.read_text(encoding="utf-8")
        chunker = get_chunker("fixed_size", {"fixed_size": {"chunk_size": 500, "chunk_overlap": 50}})
        chunks = chunker.chunk(text)
        self.assertGreater(len(chunks), 20, "Fixed-size chunking should produce > 20 chunks")


if __name__ == "__main__":
    unittest.main()
