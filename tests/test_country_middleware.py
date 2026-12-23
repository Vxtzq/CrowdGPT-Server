"""Tests for _stamp_country_middleware: single post-handler stamp and lock-free /health."""

import ast
import asyncio
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

SERVER = Path(__file__).resolve().parents[1] / "server.py"
TREE = ast.parse(SERVER.read_text(encoding="utf-8"))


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


def _fake_request(path, headers=None):
    return SimpleNamespace(
        url=SimpleNamespace(path=path),
        headers=headers or {},
        client=SimpleNamespace(host="127.0.0.1"),
    )


class CountryMiddlewareTest(unittest.TestCase):
    def test_normal_request_stamps_once_after_handler(self):
        events = []

        def stamp(req):
            events.append(("stamp", req.url.path))

        ns = _load(("_stamp_country_middleware",), {
            "Request": object,
            "stamp_client_country": stamp,
        })

        async def call_next(req):
            events.append(("handler", req.url.path))
            return "ok"

        res = asyncio.run(ns["_stamp_country_middleware"](_fake_request("/fl/task"), call_next))
        self.assertEqual(res, "ok")
        self.assertEqual(events, [("handler", "/fl/task"), ("stamp", "/fl/task")])

    def test_health_bypasses_country_stamping_completely(self):
        calls = []
        ns = _load(("_stamp_country_middleware",), {
            "Request": object,
            "stamp_client_country": lambda req: calls.append(req.url.path),
        })

        async def call_next(req):
            return {"status": "ok"}

        res = asyncio.run(ns["_stamp_country_middleware"](_fake_request("/health"), call_next))
        self.assertEqual(res, {"status": "ok"})
        self.assertEqual(calls, [])

    def test_first_request_stamps_newly_registered_hardware_in_single_pass(self):
        lookups = []
        saves = []
        client_hardware = {}
        user_countries = {}

        def fake_country(req):
            lookups.append(req.url.path)
            return "AT"

        ns = _load(("_record_user_country", "stamp_client_country", "_stamp_country_middleware"), {
            "Request": object,
            "Optional": Optional,
            "time": time,
            "client_hardware": client_hardware,
            "user_countries": user_countries,
            "user_countries_lock": threading.Lock(),
            "_canonical_country_id": lambda ck: ck,
            "_schedule_country_save": lambda: saves.append(1),
            "get_client_country": fake_country,
            "get_client_key": lambda req: "user:u1:dev:gpu0",
            "get_client_ip": lambda req: "198.51.100.7",
        })

        async def register_handler(req):
            client_hardware["user:u1:dev:gpu0"] = {"gpu": "W7800"}
            return "registered"

        res = asyncio.run(ns["_stamp_country_middleware"](_fake_request("/fl/task"), register_handler))
        self.assertEqual(res, "registered")
        self.assertEqual(lookups, ["/fl/task"])
        self.assertEqual(len(saves), 1)
        self.assertEqual(client_hardware["user:u1:dev:gpu0"]["country"], "AT")
        self.assertEqual(user_countries["user:u1:dev:gpu0"]["country"], "AT")

        # Subsequent /health probe triggers zero lookups, locks, or saves.
        async def health_handler(req):
            return {"status": "ok"}

        hres = asyncio.run(ns["_stamp_country_middleware"](_fake_request("/health"), health_handler))
        self.assertEqual(hres, {"status": "ok"})
        self.assertEqual(lookups, ["/fl/task"])
        self.assertEqual(len(saves), 1)


if __name__ == "__main__":
    unittest.main()
