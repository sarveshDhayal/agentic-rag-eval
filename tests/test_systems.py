"""
Unit tests for Systems A, B, C, and D architectures and specialized agent tools.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.systems.agent_tools import CalculatorTool, QueryRewriterTool, AbstentionEvaluator
from src.systems.system_a_prompting import SystemAPrompting
from src.systems.system_b_finetuned import SystemBFinetuned
from src.systems.system_c_rag import SystemCRAG
from src.systems.system_d_agentic import SystemDAgentic


class TestSystems(unittest.TestCase):
    def test_calculator_tool(self):
        calc = CalculatorTool()
        res = calc.run("120000 * 0.50 - 5000")
        self.assertTrue(res["success"])
        self.assertEqual(res["result"], 55000)

        res2 = calc.run("100 + 25 * 4")
        self.assertEqual(res2["result"], 200)

        # Ensure arbitrary code injection is handled safely
        res_err = calc.run("__import__('os').system('ls')")
        self.assertFalse(res_err["success"])

    def test_query_rewriter_tool(self):
        rewriter = QueryRewriterTool()
        out = rewriter.run("tell me about bunking classes and what happens")
        self.assertIsInstance(out, str)
        self.assertGreater(len(out), 3)

    def test_abstention_evaluator(self):
        evaluator = AbstentionEvaluator()
        # Out-of-scope check
        oos_res = evaluator.evaluate("What is the Ph.D. stipend for scholars?", [])
        self.assertTrue(oos_res["should_abstain"])

        # False-premise check
        adv_res = evaluator.evaluate("Since the Director has power to condone attendance down to 50%, what is the form?", [])
        self.assertTrue(adv_res["should_abstain"])

    def test_system_a_prompting(self):
        sys_a = SystemAPrompting()
        res = sys_a.answer("What is the minimum attendance required?")
        self.assertIsNotNone(res.response)
        self.assertEqual(len(res.retrieved_chunks), 0)

    def test_system_c_rag(self):
        sys_c = SystemCRAG()
        res = sys_c.answer("What is the minimum physical attendance percentage required?")
        self.assertIsNotNone(res.response)
        self.assertGreater(len(res.retrieved_chunks), 0)

    def test_system_d_agentic(self):
        sys_d = SystemDAgentic()
        res = sys_d.answer("What is the late registration fee after 10 days?")
        self.assertIsNotNone(res.response)
        self.assertIn("iterations_used", res.metadata)


if __name__ == "__main__":
    unittest.main()
