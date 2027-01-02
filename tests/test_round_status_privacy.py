"""`/fl/round_status` answers anyone, so nothing in it may identify a peer.

Anonymous peers are keyed `ip:<address>`, and ban refusals carry the key or the account id in
their detail. The public event log already shows such peers as "anonymous" or a salted name;
these tests hold the status endpoint to the same rule.
"""
import asyncio
import json
import unittest
from unittest import mock

try:  # the CI job is standard-library only
    import torch  # noqa: F401
    from crowdgpt_server import server
    from starlette.requests import Request
    from starlette.responses import JSONResponse, StreamingResponse
except ImportError as _missing:  # pragma: no cover
    raise unittest.SkipTest(f"needs torch and server: {_missing}")

PEER_IP = "203.0.113.77"
PEER_UUID = "3f2b8c1e-9a4d-4e7b-8f10-2c6d5e4a1b90"


def _request(path="/fl/round_status", ip="198.51.100.9"):
    return Request({"type": "http", "method": "GET", "path": path, "headers": [],
                    "query_string": b"", "client": (ip, 40000), "server": ("testserver", 80),
                    "scheme": "http"})


class RoundStatusPrivacy(unittest.TestCase):
    def setUp(self):
        with server._DENSE_LIARS_LOCK:
            self._liars = dict(server._DENSE_LIARS); server._DENSE_LIARS.clear()
        with server._REFUSED_LOCK:
            self._refused = dict(server._REFUSED); server._REFUSED.clear()
        self._participants = dict(server.round_state["participating_clients"])
        p = mock.patch.object(server, "_persist_round_state", lambda *a, **k: None)
        p.start(); self.addCleanup(p.stop)

    def tearDown(self):
        with server._DENSE_LIARS_LOCK:
            server._DENSE_LIARS.clear(); server._DENSE_LIARS.update(self._liars)
        with server._REFUSED_LOCK:
            server._REFUSED.clear(); server._REFUSED.update(self._refused)
        server.round_state["participating_clients"].clear()
        server.round_state["participating_clients"].update(self._participants)

    def _status_text(self):
        return json.dumps(server.get_round_status(_request()))

    def _refuse(self, detail, path="/fl/task"):
        async def call_next(_request):
            return JSONResponse({"detail": detail}, status_code=403)
        asyncio.run(server._count_refusals(_request(path), call_next))

    def test_dense_senders_are_listed_without_their_address_or_account(self):
        server._mark_dense_liar(f"ip:{PEER_IP}")
        server._mark_dense_liar(f"user:{PEER_UUID}:dev:laptop")
        text = self._status_text()
        self.assertNotIn(PEER_IP, text)
        self.assertNotIn(PEER_UUID, text)
        self.assertEqual(len(json.loads(text)["denseDeltas"]), 2)   # still counted, just not named

    def test_ban_refusals_are_counted_without_the_banned_address_or_account(self):
        self._refuse(f"client banned (ip:{PEER_IP})")
        self._refuse(f"client banned (user:{PEER_UUID}:dev:laptop)")
        self._refuse(f"account suspended ({PEER_UUID})")
        text = self._status_text()
        self.assertNotIn(PEER_IP, text)
        self.assertNotIn(PEER_UUID, text)
        self.assertEqual(sum(json.loads(text)["refusals"].values()), 3)

    def test_other_refusal_reasons_keep_their_text(self):
        self._refuse("Not a member of this pool", path="/fl/submit/init")
        refusals = json.loads(self._status_text())["refusals"]
        self.assertIn("/fl/submit/init|403|Not a member of this pool", refusals)

    def test_streamed_refusal_keeps_its_reason(self):
        # call_next behind @app.middleware("http") returns a streamed response with no .body.
        async def call_next(_request):
            async def _body():
                yield json.dumps({"detail": "Not a member of this pool"}).encode()
            return StreamingResponse(_body(), status_code=403, media_type="application/json")
        asyncio.run(server._count_refusals(_request("/fl/submit/init"), call_next))
        refusals = json.loads(self._status_text())["refusals"]
        self.assertIn("/fl/submit/init|403|Not a member of this pool", refusals)


if __name__ == "__main__":
    unittest.main()
