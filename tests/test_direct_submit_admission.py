"""`POST /fl/submit` stores the whole body before it can check the sender's ticket.

So the admission happens before the body is read: a body over the direct limit is refused from
its Content-Length, and one sender (an account, or an address for anonymous peers) gets a
bounded number of direct uploads at a time. The client answers 413/429 here by switching to the
chunked path, whose init checks pool membership first.
"""
import asyncio
import unittest
from unittest import mock

try:  # the CI job is standard-library only
    import torch  # noqa: F401
    from crowdgpt_server import server
    from crowdgpt_server.auth.store import session_key
    from fastapi import HTTPException
    from starlette.requests import Request
except ImportError as _missing:  # pragma: no cover
    raise unittest.SkipTest(f"needs torch and server: {_missing}")

PEER_IP = "203.0.113.77"


class _Body:
    """ASGI receive(): records whether the endpoint started reading the body."""
    def __init__(self):
        self.read = False

    async def __call__(self):
        self.read = True
        return {"type": "http.request", "body": b"x" * 1024, "more_body": False}


def _request(body, ip=PEER_IP, length=1024, token=None, device=None):
    headers = [(b"x-client-version", b"99.0"), (b"content-type", b"application/octet-stream"),
               (b"content-length", str(length).encode())]
    if token: headers.append((b"authorization", f"Bearer {token}".encode()))
    if device: headers.append((b"x-client-device", device.encode()))
    scope = {"type": "http", "method": "POST", "path": "/fl/submit", "headers": headers,
             "query_string": b"", "client": (ip, 40000), "server": ("testserver", 80), "scheme": "http"}
    return Request(scope, body)


class DirectSubmitAdmission(unittest.TestCase):
    def setUp(self):
        self.addCleanup(server._DIRECT_UPLOADS.clear)
        server._DIRECT_UPLOADS.clear()
        for p in (mock.patch.object(server, "_run_upload", self._fake_process),
                  mock.patch.object(server, "_check_upload_capacity", lambda: None),
                  mock.patch.dict(server.round_state, {"is_aggregating": False})):
            p.start(); self.addCleanup(p.stop)
        self.processed = 0

    async def _fake_process(self, *args):
        self.processed += 1
        return {"status": "success"}

    def _submit(self, request):
        return asyncio.run(server.submit_delta(request))

    def test_a_body_over_the_direct_limit_is_refused_before_it_is_read(self):
        body = _Body()
        with self.assertRaises(HTTPException) as cm:
            self._submit(_request(body, length=server.MAX_DIRECT_BODY_BYTES + 1))
        self.assertEqual(cm.exception.status_code, 413)
        self.assertFalse(body.read)

    def test_one_sender_cannot_hold_more_than_its_share_of_direct_uploads(self):
        actor = PEER_IP
        server._DIRECT_UPLOADS[actor] = server.HARDEN["DIRECT_UPLOADS_PER_SENDER"]   # already uploading
        body = _Body()
        with self.assertRaises(HTTPException) as cm:
            self._submit(_request(body))
        self.assertEqual(cm.exception.status_code, 429)
        self.assertFalse(body.read)
        self.assertEqual(self.processed, 0)

    def test_devices_of_one_account_share_the_same_allowance(self):
        token = "tok-" + "a" * 40
        uid = "3f2b8c1e-9a4d-4e7b-8f10-2c6d5e4a1b90"
        with mock.patch.dict(server.USERS.db["tokens"], {session_key(token): uid}):
            server._DIRECT_UPLOADS[uid] = server.HARDEN["DIRECT_UPLOADS_PER_SENDER"]
            body = _Body()
            with self.assertRaises(HTTPException) as cm:
                self._submit(_request(body, ip="198.51.100.20", token=token, device="another-device"))
        self.assertEqual(cm.exception.status_code, 429)
        self.assertFalse(body.read)

    def test_a_normal_upload_goes_through_and_gives_its_slot_back(self):
        body = _Body()
        self.assertEqual(self._submit(_request(body)), {"status": "success"})
        self.assertTrue(body.read)
        self.assertEqual(self.processed, 1)
        self.assertEqual(server._DIRECT_UPLOADS.get(PEER_IP, 0), 0)

    def test_a_failed_upload_also_gives_its_slot_back(self):
        async def boom(*args): raise HTTPException(status_code=403, detail="ticket_missing")
        with mock.patch.object(server, "_run_upload", boom):
            with self.assertRaises(HTTPException):
                self._submit(_request(_Body()))
        self.assertEqual(server._DIRECT_UPLOADS.get(PEER_IP, 0), 0)


if __name__ == "__main__":
    unittest.main()
