"""`/fl/round_status` reports the gate a pool actually goes through.

With no replay evaluator, `CROWDGPT_GATE_FALLBACK = "legacy"` sends pools through
the geometric cross-check, but `objectiveGate` used to say every delta is accepted
without being measured.
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import server  # noqa: E402


class GateStateFallbackTest(unittest.TestCase):
    def setUp(self):
        self._fallback = server.CROWDGPT_GATE_FALLBACK
        self._evaluate = server._REPLAY.get("evaluate")
        self._mode = os.environ.pop("CROWDGPT_CROSS_CHECK", None)
        server._REPLAY["evaluate"] = None

    def tearDown(self):
        server.CROWDGPT_GATE_FALLBACK = self._fallback
        server._REPLAY["evaluate"] = self._evaluate
        os.environ.pop("CROWDGPT_CROSS_CHECK", None)
        if self._mode is not None:
            os.environ["CROWDGPT_CROSS_CHECK"] = self._mode

    def test_legacy_fallback(self):
        server.CROWDGPT_GATE_FALLBACK = "legacy"
        state = server.objective_gate_state()
        self.assertEqual(state["level"], "unmeasured")
        self.assertEqual(state["crossCheck"], "legacy")
        self.assertNotIn("ACCEPTED", state["warning"])

    def test_accept_fallback(self):
        server.CROWDGPT_GATE_FALLBACK = "accept"
        state = server.objective_gate_state()
        self.assertEqual(state["crossCheck"], "objective")
        self.assertIn("ACCEPTED without being measured", state["warning"])

    def test_forced_legacy_mode(self):
        server.CROWDGPT_GATE_FALLBACK = "accept"
        os.environ["CROWDGPT_CROSS_CHECK"] = "legacy"
        state = server.objective_gate_state()
        self.assertEqual(state["crossCheck"], "legacy")
        self.assertNotIn("ACCEPTED", state["warning"])

    def test_dispatch_matches_reported_path(self):
        calls = []
        orig = (server._legacy_cross_check_cohort, server._objective_cross_check_cohort)
        server._legacy_cross_check_cohort = lambda p, n: calls.append("legacy") or ([], [], [], [])
        server._objective_cross_check_cohort = lambda p, n: calls.append("objective") or ([], [], [], [])
        try:
            for fallback in ("legacy", "accept"):
                server.CROWDGPT_GATE_FALLBACK = fallback
                server._cross_check_cohort([], 0)
                self.assertEqual(calls[-1], server.objective_gate_state()["crossCheck"])
        finally:
            server._legacy_cross_check_cohort, server._objective_cross_check_cohort = orig


if __name__ == "__main__":
    unittest.main()
