"""
Unit tests for Streamlit interactive dashboard structure and components.
"""

from __future__ import annotations

import ast
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


class TestStreamlitApp(unittest.TestCase):
    def test_app_syntax_and_structure(self):
        app_file = PROJECT_ROOT / "app/app.py" if (PROJECT_ROOT / "app/app.py").is_file() else PROJECT_ROOT / "app.py"
        self.assertTrue(app_file.is_file(), "Streamlit app.py must exist")

        code = app_file.read_text(encoding="utf-8")
        tree = ast.parse(code, filename="app.py")
        self.assertIsInstance(tree, ast.Module, "app.py must parse cleanly into an AST")

        required_features = [
            "st.set_page_config",
            "Single System Lab",
            "Side-by-Side Comparison",
            "Agentic ReAct Trace Inspector",
            "Evaluation Benchmark Dashboard",
            "Failure Case Taxonomy Explorer",
            "Student Handbook Browser",
            "load_systems",
        ]
        for feat in required_features:
            self.assertIn(feat, code, f"app.py missing essential component: {feat}")

    def test_root_entrypoint(self):
        root_app = PROJECT_ROOT / "app.py"
        self.assertTrue(root_app.is_file(), "Root app.py entrypoint must exist")
        content = root_app.read_text(encoding="utf-8")
        self.assertIn("app/app.py", content)


if __name__ == "__main__":
    unittest.main()
