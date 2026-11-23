"""
Unit tests for project documentation, academic reports, presentation slides, and viva guides.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


class TestDocumentation(unittest.TestCase):
    def test_readme_integrity(self):
        readme_file = PROJECT_ROOT / "README.md"
        self.assertTrue(readme_file.is_file(), "README.md must exist")
        content = readme_file.read_text(encoding="utf-8")
        self.assertGreater(len(content), 2000)

        # Check empirical metric consistency
        summary_file = PROJECT_ROOT / "results/eval_summary.json"
        with open(summary_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        sys_a_faith = f"{data['systems']['System A (Prompting)']['faithfulness']['mean'] * 100:.2f}"
        sys_d_faith = f"{data['systems']['System D (Agentic RAG)']['faithfulness']['mean'] * 100:.2f}"
        self.assertIn(sys_a_faith, content)
        self.assertIn(sys_d_faith, content)

    def test_final_report_sections(self):
        report_file = PROJECT_ROOT / "docs/final_report.md"
        self.assertTrue(report_file.is_file(), "docs/final_report.md must exist")
        content = report_file.read_text(encoding="utf-8").lower()
        for sec in ["abstract", "introduction", "related work", "methodology", "empirical results", "limitations", "references"]:
            self.assertIn(sec, content, f"docs/final_report.md missing section: {sec}")

    def test_presentation_slides(self):
        slides_file = PROJECT_ROOT / "docs/presentation_slides.md"
        self.assertTrue(slides_file.is_file(), "docs/presentation_slides.md must exist")
        content = slides_file.read_text(encoding="utf-8")
        for i in range(1, 13):
            self.assertIn(f"Slide {i}:", content, f"Missing Slide {i}")

    def test_viva_guides(self):
        viva_file = PROJECT_ROOT / "docs/viva_qa.md"
        viva_guide_file = PROJECT_ROOT / "docs/VIVA_VOCE_GUIDE.md"
        self.assertTrue(viva_file.is_file() or viva_guide_file.is_file(), "Viva Voce guide must exist")
        content = (viva_guide_file if viva_guide_file.is_file() else viva_file).read_text(encoding="utf-8")
        for i in range(1, 21):
            self.assertIn(f"Q{i}:", content, f"Missing question Q{i}")


if __name__ == "__main__":
    unittest.main()
