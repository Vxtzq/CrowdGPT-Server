"""Bans survive a restart: they are saved to bans.json and loaded back, minus the expired ones."""
from __future__ import annotations

import ast
import json
import logging
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

from server_source import SERVER_PY
TREE = ast.parse(SERVER_PY.read_text(encoding="utf-8"))


def _load_funcs(names, ns):
    body = [n for n in TREE.body if isinstance(n, ast.FunctionDef) and n.name in names]
    for n in body:
        n.decorator_list = []
    exec(compile(ast.Module(body=body, type_ignores=[]), str(SERVER_PY), "exec"), ns)
    return ns


FUNCS = ("_write_json_atomic", "_num", "save_bans", "load_bans", "ban_subnet", "get_subnet",
         "is_blacklisted", "admin_ban_user", "admin_unban_user", "admin_clear_subnet_bans",
         "_is_user_banned")


def _ns(bans_file):
    ns = {
        "os": os, "json": json, "time": time, "Path": Path, "Optional": Optional,
        "ipaddress": __import__("ipaddress"),
        "datetime": __import__("datetime").datetime, "timezone": __import__("datetime").timezone,
        "HTTPException": Exception, "Request": object,
        "BANS_FILE": bans_file, "_bans_save_lock": threading.Lock(),
        "_subnet_ban_lock": threading.Lock(), "users_lock": threading.Lock(),
        "user_countries_lock": threading.Lock(), "shard_lock": threading.Lock(),
        "pool_lock": threading.Lock(),
        "banned_users": {}, "banned_client_keys": {}, "blacklisted_subnets": {},
        "byzantine_flag_counts": {},
        "users_db": {"users": {"u1": {"username": "mallory"}}, "tokens": {}},
        "user_countries": {"user:u1": {"last_ip": "203.0.113.7"}},
        "save_users_db": lambda: None, "update_and_save_status": lambda **k: None,
        "_admin_ok": lambda s: True, "_admin_secret": lambda r, s="": s,
        "round_state": {"pending_deltas": []}, "pools": {}, "client_pool_map": {},
        "_user_id_from_key": lambda k: k.split(":", 1)[1],
        "PUB": SimpleNamespace(event=lambda *a, **k: None, who=lambda u: u),
        "log": logging.getLogger("test_bans_persist"),
    }
    return _load_funcs(FUNCS, ns)


class BansPersistTest(unittest.TestCase):
    def test_permanent_user_ban_and_subnet_survive_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "bans.json"
            ns = _ns(f)
            ns["admin_ban_user"](secret="ok", user_id="u1", hours=0, ban_ip=True)
            self.assertTrue(f.exists())
            self.assertEqual(list(Path(tmp).glob("*.tmp")), [])

            fresh = _ns(f)
            fresh["load_bans"]()
            self.assertTrue(fresh["_is_user_banned"]("u1"))
            self.assertEqual(fresh["banned_client_keys"], {"user:u1": 0.0})
            self.assertTrue(fresh["is_blacklisted"]("203.0.113.99"))

            fresh["admin_unban_user"](secret="ok", user_id="u1")
            fresh["admin_clear_subnet_bans"](secret="ok")
            again = _ns(f)
            again["load_bans"]()
            self.assertEqual(again["banned_users"], {})
            self.assertEqual(again["banned_client_keys"], {})
            self.assertEqual(again["blacklisted_subnets"], {})

    def test_load_drops_expired_and_bad_entries(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "bans.json"
            now = time.time()
            f.write_text(json.dumps({
                "users": {"live": {"username": "a", "until": now + 3600},
                          "perm": {"username": "b", "until": 0},
                          "old": {"username": "c", "until": now - 10},
                          "bad": "x"},
                "client_keys": {"user:live": now + 3600, "user:perm": 0, "user:old": now - 10,
                                "user:bad": "soon"},
                "subnets": {"198.51.100.0/24": now + 60, "192.0.2.0/24": now - 1,
                            "10.0.0.0/24": 0},
            }), encoding="utf-8")
            ns = _ns(f)
            ns["load_bans"]()
            self.assertEqual(set(ns["banned_users"]), {"live", "perm"})
            self.assertEqual(set(ns["banned_client_keys"]), {"user:live", "user:perm"})
            self.assertEqual(set(ns["blacklisted_subnets"]), {"198.51.100.0/24"})

    def test_missing_or_broken_file_means_no_bans(self):
        with tempfile.TemporaryDirectory() as tmp:
            ns = _ns(Path(tmp) / "bans.json")
            ns["load_bans"]()
            self.assertEqual(ns["banned_users"], {})
            broken = Path(tmp) / "broken.json"
            broken.write_text("{not json", encoding="utf-8")
            ns = _ns(broken)
            ns["load_bans"]()
            self.assertEqual(ns["blacklisted_subnets"], {})
            odd = Path(tmp) / "odd.json"
            odd.write_text(json.dumps({"users": [], "client_keys": "x", "subnets": None}), encoding="utf-8")
            ns = _ns(odd)
            ns["load_bans"]()
            self.assertEqual((ns["banned_users"], ns["banned_client_keys"], ns["blacklisted_subnets"]), ({}, {}, {}))

    def test_startup_loads_bans(self):
        start = next(n for n in TREE.body if isinstance(n, ast.AsyncFunctionDef) and n.name == "startup")
        called = {c.func.id for c in ast.walk(start) if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)}
        self.assertIn("load_bans", called)


if __name__ == "__main__":
    unittest.main()
