"""Session tokens: stored as hashes, revocable, and capped per account.

users.json used to keep every bearer token in clear, none ever went away, and a client had no
way to end its own session. Existing sessions keep working: UserStore.load() converts them.
"""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

try:  # the CI job is standard-library only
    import torch  # noqa: F401
    from crowdgpt_server import server
    from crowdgpt_server.auth import service
    from starlette.requests import Request
except ImportError as _missing:  # pragma: no cover
    raise unittest.SkipTest(f"needs torch and server: {_missing}")


def _bearer(token, path="/auth/me", method="GET"):
    return Request({"type": "http", "method": method, "path": path, "query_string": b"",
                    "headers": [(b"authorization", f"Bearer {token}".encode())],
                    "client": ("198.51.100.4", 40000), "server": ("testserver", 80), "scheme": "http"})


def _sha(token):
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


class SessionTokens(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        p = mock.patch.multiple(server.USERS, path=Path(tmp.name) / "users.json", db={"users": {}, "tokens": {}})
        p.start(); self.addCleanup(p.stop)
        reg = service.register_user(server.USERS, {"username": "tester_one", "email": "t1@example.com", "password": "correct horse"})
        self.uid, self.first = reg["uuid"], reg["token"]

    def _login(self):
        return service.login_user(server.USERS, {"username": "tester_one", "password": "correct horse"})["token"]

    def _owner(self, token):
        return server.get_client_key(_bearer(token))

    def test_tokens_are_stored_as_hashes(self):
        self.assertNotIn(self.first, server.USERS.db["tokens"])
        self.assertEqual(server.USERS.db["tokens"].get(_sha(self.first)), self.uid)
        self.assertEqual(self._owner(self.first), f"user:{self.uid}")
        self.assertEqual(server.get_current_user(_bearer(self.first), server.USERS)["uuid"], self.uid)

    def test_sessions_saved_in_clear_by_an_older_server_still_work(self):
        raw = "legacy-session-token-saved-before-the-upgrade-123"
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "users.json"
            path.write_text(json.dumps({"users": dict(server.USERS.db["users"]), "tokens": {raw: self.uid}}))
            with mock.patch.object(server.USERS, "path", path):
                server.USERS.load()
        self.assertNotIn(raw, server.USERS.db["tokens"])
        self.assertEqual(self._owner(raw), f"user:{self.uid}")

    def test_logout_ends_only_the_session_that_asks(self):
        second = self._login()
        self.assertEqual(service.end_sessions(server.USERS, self.first, False), {"status": "ok", "ended": 1})
        self.assertTrue(self._owner(self.first).startswith("ip:"))      # back to anonymous
        self.assertEqual(self._owner(second), f"user:{self.uid}")
        with self.assertRaises(server.HTTPException) as cm:             # the token is gone now
            service.end_sessions(server.USERS, self.first, False)
        self.assertEqual(cm.exception.status_code, 401)

    def test_logout_others_keeps_only_the_session_that_asks(self):
        other = service.register_user(server.USERS, {"username": "tester_two", "email": "t2@example.com", "password": "battery staple"})
        older = [self._login(), self._login()]
        self.assertEqual(service.end_sessions(server.USERS, self.first, True), {"status": "ok", "ended": 2})
        self.assertEqual(self._owner(self.first), f"user:{self.uid}")
        self.assertTrue(all(self._owner(t).startswith("ip:") for t in older))
        self.assertEqual(self._owner(other["token"]), f"user:{other['uuid']}")

    def test_logout_over_http_ends_the_session(self):
        from starlette.testclient import TestClient
        client = TestClient(server.app)   # no `with`: startup (model load) does not run
        auth = {"Authorization": f"Bearer {self.first}"}
        self.assertEqual(client.get("/auth/me", headers=auth).status_code, 200)
        self.assertEqual(client.post("/auth/logout", headers=auth, json={}).json(), {"status": "ok", "ended": 1})
        self.assertEqual(client.get("/auth/me", headers=auth).status_code, 401)
        self.assertEqual(client.post("/auth/logout", headers=auth, json={}).status_code, 401)

    def test_an_account_keeps_only_its_newest_sessions(self):
        cap = server.USERS.sessions_per_account
        tokens = [self.first] + [self._login() for _ in range(cap + 3)]
        mine = [k for k, owner in server.USERS.db["tokens"].items() if owner == self.uid]
        self.assertEqual(len(mine), cap)
        self.assertTrue(self._owner(tokens[0]).startswith("ip:"))       # the oldest went first
        self.assertEqual(self._owner(tokens[-1]), f"user:{self.uid}")
        self.assertEqual(self._owner(tokens[-cap]), f"user:{self.uid}")

    def test_the_cap_never_touches_other_accounts(self):
        other = service.register_user(server.USERS, {"username": "tester_two", "email": "t2@example.com", "password": "battery staple"})
        for _ in range(server.USERS.sessions_per_account + 2): self._login()
        self.assertEqual(self._owner(other["token"]), f"user:{other['uuid']}")


if __name__ == "__main__":
    unittest.main()
