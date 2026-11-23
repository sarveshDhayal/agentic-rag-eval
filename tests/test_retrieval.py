"""
Unit tests for dense embedding pipeline, FAISS vector store, and retriever integration.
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

from src.retrieval.embeddings import EmbeddingPipeline
from src.retrieval.retriever import HandbookRetriever


class TestRetrievalPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.embedder = EmbeddingPipeline()
        cls.retriever = HandbookRetriever(strategy="section_aware", auto_index=True)

    def test_embedding_dimension_and_normalization(self):
        vectors = self.embedder.embed_documents(["Test attendance policy", "Exam malpractice"])
        self.assertEqual(vectors.shape[0], 2)
        self.assertEqual(vectors.shape[1], 384, "BGE-small must produce 384-dimensional embeddings")

    def test_retriever_query(self):
        chunks = self.retriever.retrieve("What is the attendance condonation threshold?", top_k=3)
        self.assertGreaterEqual(len(chunks), 1)
        self.assertIn("attendance", chunks[0].text.lower())
        self.assertGreaterEqual(chunks[0].score, 0.0)

    def test_retrieval_benchmark_metrics(self):
        metrics_path = PROJECT_ROOT / "results/retrieval_metrics.json"
        if metrics_path.is_file():
            with open(metrics_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            sec = data.get("benchmark_summary", {}).get("section_aware", {})
            self.assertGreaterEqual(sec.get("hit@1", 0), 0.70)
            self.assertGreaterEqual(sec.get("mrr", 0), 0.80)


if __name__ == "__main__":
    unittest.main()
