"""The server leaves the margin to select_by_objective when the operator set none, so
bf16_band widens the margin for a replay evaluator that returns one loss."""
from __future__ import annotations

import ast
import logging
import unittest
from types import SimpleNamespace
from typing import List

from crowdgpt_server import solo_check
from server_source import SERVER_PY

TREE = ast.parse(SERVER_PY.read_text(encoding="utf-8"), filename=str(SERVER_PY))


def _load(replay):
    body = [n for n in TREE.body if isinstance(n, ast.FunctionDef) and n.name == "_objective_cross_check_cohort"]
    ns = {
        "List": List, "log": logging.getLogger("test_replay_margin_band"),
        "_REPLAY": replay, "DEFAULT_FLOOR": solo_check.DEFAULT_FLOOR,
        "select_by_objective": solo_check.select_by_objective, "summarise": solo_check.summarise,
        "open_delta": lambda p, n: SimpleNamespace(path=p, tokens=10),
        "_announce_gate": lambda: {"level": "degraded"},
        "CROWDGPT_GATE_FALLBACK": "objective", "_LAST_OBJECTIVE_CHECK": {},
    }
    exec(compile(ast.Module(body=body, type_ignores=[]), str(SERVER_PY), "exec"), ns)
    return ns


class ReplayMarginBandTests(unittest.TestCase):
    def test_scalar_replay_uses_the_bf16_band_when_no_margin_is_set(self):
        # An honest bf16 delta that raises the loss by 0.002 from rounding alone.
        ns = _load({"evaluate": lambda p: 3.002, "base_loss": 3.0, "margin": None,
                    "base_windows": None, "bf16_band": 0.01})
        kept, _w, rejected, _u = ns["_objective_cross_check_cohort"](["d1"], 4)
        self.assertEqual((kept, rejected), (["d1"], []))
        self.assertEqual(ns["_LAST_OBJECTIVE_CHECK"]["margins"], [0.01])

    def test_operator_margin_still_wins(self):
        ns = _load({"evaluate": lambda p: 3.002, "base_loss": 3.0, "margin": 0.001,
                    "base_windows": None, "bf16_band": 0.01})
        kept, _w, rejected, _u = ns["_objective_cross_check_cohort"](["d1"], 4)
        self.assertEqual((kept, rejected), ([], ["d1"]))

    def test_no_band_keeps_the_floor(self):
        ns = _load({"evaluate": lambda p: 3.002, "base_loss": 3.0, "margin": None,
                    "base_windows": None, "bf16_band": 0.0})
        _k, _w, rejected, _u = ns["_objective_cross_check_cohort"](["d1"], 4)
        self.assertEqual(rejected, ["d1"])
        self.assertEqual(ns["_LAST_OBJECTIVE_CHECK"]["margins"], [solo_check.DEFAULT_FLOOR])


if __name__ == "__main__":
    unittest.main()
