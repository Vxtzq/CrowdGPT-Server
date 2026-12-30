"""Power-solo training: enabled by default and its delta is accepted without a peer."""

import ast
import os
import typing
import unittest
from pathlib import Path
from unittest import mock

from server_source import SERVER_PY as SERVER
TREE = ast.parse(SERVER.read_text(encoding="utf-8"))


class _Log:
    def __getattr__(self, name):
        return lambda *a, **k: None


def _definition(name):
    for node in TREE.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            node.decorator_list = []
            mod = ast.Module(body=[node], type_ignores=[])
            return compile(mod, str(SERVER), "exec")
        if isinstance(node, ast.Assign) and len(node.targets) == 1 \
                and isinstance(node.targets[0], ast.Name) and node.targets[0].id == name:
            mod = ast.Module(body=[node], type_ignores=[])
            return compile(mod, str(SERVER), "exec")
    raise AssertionError(f"not found in server.py: {name}")


def _load(name, extra=None):
    ns = {"os": os, "Optional": typing.Optional, "log": _Log(),
          "_env_float": lambda key, default: float(os.getenv(key, default))}
    exec(compile(ast.Module(body=[n for n in TREE.body if isinstance(n, ast.Assign)
                                  and getattr(n.targets[0], "id", "") in ("_ENV_TRUE", "_ENV_FALSE")],
                            type_ignores=[]), str(SERVER), "exec"), ns)
    exec(_definition("_env_bool"), ns)
    ns.update(extra or {})
    exec(_definition(name), ns)
    return ns


class PowerSolo(unittest.TestCase):
    def test_solo_is_enabled_by_default(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            ns = _load("POWER")
        self.assertTrue(ns["POWER"]["SOLO_ENABLED"])

    def test_solo_can_still_be_disabled(self):
        with mock.patch.dict(os.environ, {"CROWDGPT_POWER_SOLO_ENABLED": "0"}, clear=True):
            ns = _load("POWER")
        self.assertFalse(ns["POWER"]["SOLO_ENABLED"])

    def test_solo_accepts_true_and_false(self):
        with mock.patch.dict(os.environ, {"CROWDGPT_POWER_SOLO_ENABLED": "true"}, clear=True):
            self.assertTrue(_load("POWER")["POWER"]["SOLO_ENABLED"])
        with mock.patch.dict(os.environ, {"CROWDGPT_POWER_SOLO_ENABLED": "false"}, clear=True):
            self.assertFalse(_load("POWER")["POWER"]["SOLO_ENABLED"])

    def test_join_any_pool_is_off_by_default(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertFalse(_load("POWER")["POWER"]["JOIN_ANY_POOL"])

    def test_cross_check_routes_a_power_solo_pool_to_its_check(self):
        seen = []
        sentinel = [("/tmp/power.delta", 1.0)]
        pool = {"pool_id": "p1", "power": True, "clients": ["alice"],
                "deltas": {"alice": "/tmp/power.delta"}}
        ns = _load("_run_pool_cross_check", {
            "_run_power_solo_check": lambda p: (seen.append(p), sentinel)[1],
        })
        self.assertIs(ns["_run_pool_cross_check"](pool), sentinel)
        self.assertEqual(seen, [pool])

    def test_power_solo_check_accepts_a_finite_delta(self):
        ns = _load("_run_power_solo_check", {
            "MODEL_SIZE": 16,
            "_compute_norm_server": lambda path, size: 1.0,
            "users_lock": mock.MagicMock(),
            "users_db": {"users": {}},
            "_user_id_from_key": lambda key: None,
            "save_users_db": lambda: None,
        })
        pool = {"pool_id": "p1",
                "deltas": {"alice": "/tmp/power.delta"}}
        self.assertEqual(ns["_run_power_solo_check"](pool),
                         [("/tmp/power.delta", 1.0)])


if __name__ == "__main__":
    unittest.main()
