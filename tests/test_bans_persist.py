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

    def test_ban_purge_cleans_online_queue_ready_pools_and_active_uploads(self):
        import shutil
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            d_u1_online = root / "u1_online.bin"; d_u1_online.write_bytes(b"bad1")
            d_u1_mixed = root / "u1_mixed.bin"; d_u1_mixed.write_bytes(b"bad2")
            d_u2_mixed = root / "u2_mixed.bin"; d_u2_mixed.write_bytes(b"good")
            d_u1_ready = root / "u1_ready.bin"; d_u1_ready.write_bytes(b"bad3")
            d_u2_ready = root / "u2_ready.bin"; d_u2_ready.write_bytes(b"good2")
            up_u1_dir = root / "up_u1"; up_u1_dir.mkdir()
            up_u2_dir = root / "up_u2"; up_u2_dir.mkdir()

            owners = {
                str(d_u1_online): {"nodeKey": "user:u1"},
                str(d_u1_mixed): {"nodeKey": "user:u1"},
                str(d_u2_mixed): {"nodeKey": "user:u2"},
                str(d_u1_ready): {"nodeKey": "user:u1"},
                str(d_u2_ready): {"nodeKey": "user:u2"},
            }
            finished = []
            ns = _ns(root / "bans.json")
            ns["shutil"] = shutil
            ns["_delta_metadata"] = lambda p: owners.get(str(p))
            ns["_persist_agg_finished"] = lambda entries: finished.extend(e["pool_id"] for e in entries)
            ns["uploads_lock"] = threading.RLock()
            ns["_inflight_agg_deltas"] = {
                str(d_u1_online): 1,
                str(d_u1_mixed): 1,
                str(d_u2_mixed): 1,
            }
            ns["_online_agg_queue"] = [
                {"pool_id": "p-solo-u1", "deltas": [(str(d_u1_online), 1.0)]},
                {"pool_id": "p-mixed", "deltas": [(str(d_u1_mixed), 0.5), (str(d_u2_mixed), 0.5)]},
            ]
            ns["ready_pools"] = [
                {
                    "pool_id": "power_solo",
                    "deltas": [(str(d_u1_ready), 0.4), (str(d_u2_ready), 0.6)],
                    "_tokens": {str(d_u1_ready): 400, str(d_u2_ready): 600},
                    "tokens": 1000,
                },
            ]
            ns["_active_uploads"] = {
                "a" * 32: {"dir": str(up_u1_dir), "status": "open", "client_key": "user:u1", "user_uuid": "u1"},
                "b" * 32: {"dir": str(up_u2_dir), "status": "open", "client_key": "user:u2", "user_uuid": "u2"},
            }

            res = ns["admin_ban_user"](secret="ok", user_id="u1", hours=0, ban_ip=False, purge_pending=True)

            self.assertEqual(res["pending_deltas_purged"], 3)
            self.assertEqual([e["pool_id"] for e in ns["_online_agg_queue"]], ["p-mixed"])
            self.assertEqual(ns["_online_agg_queue"][0]["deltas"], [(str(d_u2_mixed), 1.0)])
            self.assertEqual(finished, ["p-solo-u1"])
            self.assertEqual(len(ns["ready_pools"]), 1)
            self.assertEqual(ns["ready_pools"][0]["deltas"], [(str(d_u2_ready), 1.0)])
            self.assertEqual(ns["ready_pools"][0]["_tokens"], {str(d_u2_ready): 600})
            self.assertEqual(ns["ready_pools"][0]["tokens"], 600)
            self.assertEqual(ns["_inflight_agg_deltas"], {str(d_u2_mixed): 1})
            self.assertFalse(d_u1_online.exists())
            self.assertFalse(d_u1_mixed.exists())
            self.assertFalse(d_u1_ready.exists())
            self.assertTrue(d_u2_mixed.exists())
            self.assertTrue(d_u2_ready.exists())
            self.assertEqual(list(ns["_active_uploads"].keys()), ["b" * 32])
            self.assertFalse(up_u1_dir.exists())
            self.assertTrue(up_u2_dir.exists())


if __name__ == "__main__":
    unittest.main()
