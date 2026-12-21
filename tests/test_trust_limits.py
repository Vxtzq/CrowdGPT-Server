"""Client identity and upload limits that a client must not be able to talk its way around."""

import ast
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

from server_source import SERVER_PY as SERVER
SOURCE = SERVER.read_text(encoding="utf-8")
TREE = ast.parse(SOURCE)


def _function(name):
    for node in TREE.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            node.decorator_list = []
            return node
    raise AssertionError(f"{name} not found in server.py")


def _load(names, ns):
    module = ast.Module(body=[_function(n) for n in names], type_ignores=[])
    exec(compile(module, str(SERVER), "exec"), ns)
    return ns


class _HTTPException(Exception):
    def __init__(self, status_code, detail=None):
        super().__init__(status_code, detail)
        self.status_code = status_code


class SourceChecksTest(unittest.TestCase):
    def test_local_steps_clamped_to_assigned_steps(self):
        self.assertIn('task_meta.get("targetLocalSteps")', SOURCE)

    def test_chunks_checked_against_declared_sizes(self):
        body = ast.unparse(_function("submit_chunk"))
        self.assertIn("Chunk larger than declared chunkSize", body)
        self.assertIn("Upload larger than declared totalBytes", body)

    def test_finalize_requires_granted_object_key(self):
        self.assertIn("object_key_mismatch", ast.unparse(_function("_finalize_upload")))


class BanUserTest(unittest.TestCase):
    def setUp(self):
        self.ns = {
            "time": time, "datetime": __import__("datetime").datetime,
            "timezone": __import__("datetime").timezone,
            "HTTPException": _HTTPException, "Request": object,
            "_admin_ok": lambda s: s == "ok", "_admin_secret": lambda r, s: s,
            "user_countries_lock": threading.Lock(),
            "USERS": SimpleNamespace(lock=threading.Lock(), save=lambda: None, db={
                "users": {"u1": {"username": "mallory"}, "u2": {"username": "alice"}},
                "tokens": {"t1": "u1", "t2": "u1", "t3": "u2"}}),
            "user_countries": {"user:u1": {"last_ip": "198.51.100.9"}},
            "banned_users": {}, "banned_client_keys": {}, "subnets": [],
            "PUB": SimpleNamespace(event=lambda *a, **k: None, who=lambda u: u),
            "log": SimpleNamespace(warning=lambda *a, **k: None),
        }
        self.ns["ban_subnet"] = lambda ip, why, hours: self.ns["subnets"].append(ip)
        _load(("admin_ban_user",), self.ns)

    def test_ban_revokes_tokens_and_bans_last_ip(self):
        out = self.ns["admin_ban_user"](secret="ok", user_id="u1", ban_ip=True, purge_pending=False)
        self.assertEqual(self.ns["USERS"].db["tokens"], {"t3": "u2"})
        self.assertEqual(self.ns["subnets"], ["198.51.100.9"])
        self.assertEqual(out["ips_banned"], ["198.51.100.9"])
        self.assertIn("u1", self.ns["banned_users"])


if __name__ == "__main__":
    unittest.main()
