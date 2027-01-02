"""The refusal ledger reads the reason out of the streamed response that call_next returns.

Behind @app.middleware("http") the response has only a body_iterator, no .body, so before this
every refusal was counted without its reason.
"""
from __future__ import annotations

import ast
import asyncio
import json
import unittest

from server_source import SERVER_PY

TREE = ast.parse(SERVER_PY.read_text(encoding="utf-8"), filename=str(SERVER_PY))


def _load():
    names = ("_refusal_body", "_refusal_detail")
    body = [n for n in TREE.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name in names]
    ns = {"json": json, "_REFUSAL_BODY_MAX": 64 * 1024}
    exec(compile(ast.Module(body=body, type_ignores=[]), str(SERVER_PY), "exec"), ns)
    return ns


class _Streamed:
    """What starlette's call_next hands back: headers and a body iterator, no .body."""
    def __init__(self, chunks, headers=None):
        async def _it():
            for c in chunks:
                yield c
        self.body_iterator = _it()
        self.headers = headers or {}


async def _drain(response):
    return b"".join([c async for c in response.body_iterator])


class RefusalBodyTests(unittest.TestCase):
    def setUp(self):
        self.ns = _load()

    def test_streamed_body_gives_the_reason_and_is_sent_unchanged(self):
        raw = json.dumps({"detail": "Not a member of this pool"}).encode()
        resp = _Streamed([raw[:10], raw[10:]])
        body = asyncio.run(self.ns["_refusal_body"](resp))
        self.assertEqual(self.ns["_refusal_detail"](body), "Not a member of this pool")
        self.assertEqual(asyncio.run(_drain(resp)), raw)

    def test_dict_detail_uses_its_reason(self):
        raw = json.dumps({"detail": {"reason": "engram_q4_required"}}).encode()
        body = asyncio.run(self.ns["_refusal_body"](_Streamed([raw])))
        self.assertEqual(self.ns["_refusal_detail"](body), "engram_q4_required")

    def test_plain_response_body_still_works(self):
        class _Plain:
            body = b'{"detail": "ticket expired"}'
        body = asyncio.run(self.ns["_refusal_body"](_Plain()))
        self.assertEqual(self.ns["_refusal_detail"](body), "ticket expired")

    def test_asgi_message_chunks_are_passed_through(self):
        raw = json.dumps({"detail": "Not a member of this pool"}).encode()
        msg = {"type": "http.response.pathsend", "path": "/x"}
        resp = _Streamed([raw, msg])
        body = asyncio.run(self.ns["_refusal_body"](resp))
        self.assertEqual(self.ns["_refusal_detail"](body), "Not a member of this pool")

        async def _all():
            return [c async for c in resp.body_iterator]
        self.assertEqual(asyncio.run(_all()), [raw, msg])

    def test_large_body_is_left_alone(self):
        resp = _Streamed([b"{}"], headers={"content-length": str(10 * 1024 * 1024)})
        self.assertEqual(asyncio.run(self.ns["_refusal_body"](resp)), b"")
        self.assertEqual(asyncio.run(_drain(resp)), b"{}")


if __name__ == "__main__":
    unittest.main()
