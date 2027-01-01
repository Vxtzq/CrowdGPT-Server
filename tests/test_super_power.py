"""Super power users always train solo and skip cross-checks."""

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
    raise AssertionError(f"not found in server.py: {name}")


def _load(names, extra=None):
    ns = {
        "Optional": typing.Optional,
        "log": _Log(),
        "Request": object,
        "datetime": __import__("datetime").datetime,
        "timezone": __import__("datetime").timezone,
        "HTTPException": type("HTTPException", (Exception,), {"__init__": lambda self, *a: Exception.__init__(self, *a)}),
    }
    ns.update(extra or {})
    mod = ast.Module(body=[n for n in TREE.body if isinstance(n, ast.FunctionDef) and n.name in names], type_ignores=[])
    for n in mod.body:
        n.decorator_list = []
    exec(compile(mod, str(SERVER), "exec"), ns)
    return ns


class SuperPower(unittest.TestCase):
    def _users(self, **fields):
        return {"users": {"u1": {"uuid": "u1", "username": "alice", "stats": {}, **fields}}}

    def test_super_power_implies_power(self):
        ns = _load(
            {"_is_power_client", "_is_super_power_client"},
            {
                "users_lock": mock.MagicMock(),
                "users_db": self._users(super_power=True),
                "_user_id_from_key": lambda ck: "u1",
            },
        )
        self.assertTrue(ns["_is_super_power_client"]("alice-key"))
        self.assertTrue(ns["_is_power_client"]("alice-key"))

    def test_plain_power_user_is_not_super(self):
        ns = _load(
            {"_is_power_client", "_is_super_power_client"},
            {
                "users_lock": mock.MagicMock(),
                "users_db": self._users(power=True),
                "_user_id_from_key": lambda ck: "u1",
            },
        )
        self.assertFalse(ns["_is_super_power_client"]("alice-key"))
        self.assertTrue(ns["_is_power_client"]("alice-key"))

    def test_super_solo_start_ignores_solo_flag_and_marks_pool(self):
        started = []
        pool = {"pool_id": "p1", "status": "forming", "clients": ["ck"]}
        ns = _load(
            {"_power_solo_start"},
            {
                "POWER": {"SOLO_ENABLED": False},
                "pools": {"p1": pool},
                "_activate_pool": lambda p: started.append(p),
            },
        )
        out = ns["_power_solo_start"]("ck", pool, super_power=True)
        self.assertIs(out, pool)
        self.assertTrue(pool["power"])
        self.assertTrue(pool["super_power"])
        self.assertEqual(started, [pool])

    def test_normal_power_solo_still_requires_solo_flag(self):
        started = []
        pool = {"pool_id": "p1", "status": "forming", "clients": ["ck"]}
        ns = _load(
            {"_power_solo_start"},
            {
                "POWER": {"SOLO_ENABLED": False},
                "pools": {"p1": pool},
                "_activate_pool": lambda p: started.append(p),
            },
        )
        ns["_power_solo_start"]("ck", pool)
        self.assertEqual(started, [])
        self.assertNotIn("super_power", pool)

    def test_super_power_pool_bypasses_cross_check(self):
        seen = []
        sentinel = [("/tmp/super.delta", 1.0)]
        pool = {"pool_id": "p1", "super_power": True, "clients": ["ck"],
                "deltas": {"ck": "/tmp/super.delta"}}
        ns = _load(
            {"_run_pool_cross_check"},
            {"_run_power_solo_check": lambda p: (seen.append(p), sentinel)[1]},
        )
        self.assertIs(ns["_run_pool_cross_check"](pool), sentinel)
        self.assertEqual(seen, [pool])

    def test_admin_super_power_user_grants_and_removes(self):
        users = self._users()
        saved = []
        statuses = []
        ns = _load(
            {"admin_super_power_user"},
            {
                "users_lock": mock.MagicMock(),
                "users_db": users,
                "_find_user_uuid": lambda uid, name: "u1" if name == "alice" else None,
                "save_users_db": lambda: saved.append(True),
                "_admin_ok": lambda secret: True,
                "_admin_secret": lambda request, secret="": secret,
                "update_and_save_status": lambda **kw: statuses.append(kw),
            },
        )
        out = ns["admin_super_power_user"](username="alice", note="22x L40S")
        self.assertEqual(out["status"], "super_power_enabled")
        self.assertTrue(users["users"]["u1"]["super_power"])
        self.assertEqual(users["users"]["u1"]["super_power_note"], "22x L40S")
        out = ns["admin_super_power_user"](username="alice", enabled=False)
        self.assertEqual(out["status"], "super_power_removed")
        self.assertNotIn("super_power", users["users"]["u1"])
        self.assertTrue(saved)

    def test_matchmake_force_solo_condition_checks_super_power(self):
        src = TREE
        fn = next(n for n in src.body if isinstance(n, ast.FunctionDef) and n.name == "_matchmake")
        text = ast.get_source_segment(SERVER.read_text(encoding="utf-8"), fn) or ""
        self.assertIn("super_power: bool = False", text)
        self.assertIn("(power and super_power)", text)


if __name__ == "__main__":
    unittest.main()
