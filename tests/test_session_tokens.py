"""Session tokens: stored as hashes, revocable, and capped per account.

users.json used to keep every bearer token in clear, none ever went away, and a client had no
way to end its own session. Existing sessions keep working: load_users_db() converts them.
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
        self.db = {"users": {}, "tokens": {}}
        tmp = tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        for p in (mock.patch.object(server, "users_db", self.db),
                  mock.patch.object(server, "USERS_DB_FILE", Path(tmp.name) / "users.json"),
                  mock.patch.object(server, "save_users_db", lambda: None),
                  mock.patch.object(server, "PBKDF2_ITERATIONS", 1),
                  mock.patch.object(server, "LEGACY_PBKDF2_ITERATIONS", 1)):
            p.start(); self.addCleanup(p.stop)
        reg = server._register_user({"username": "tester_one", "email": "t1@example.com", "password": "correct horse"})
        self.uid, self.first = reg["uuid"], reg["token"]

    def _login(self):
        return server._login_user({"username": "tester_one", "password": "correct horse"})["token"]

    def _owner(self, token):
        return server.get_client_key(_bearer(token))

    def test_tokens_are_stored_as_hashes(self):
        self.assertNotIn(self.first, server.users_db["tokens"])
        self.assertEqual(server.users_db["tokens"].get(_sha(self.first)), self.uid)
        self.assertEqual(self._owner(self.first), f"user:{self.uid}")
        self.assertEqual(server.get_current_user(_bearer(self.first))["uuid"], self.uid)

    def test_sessions_saved_in_clear_by_an_older_server_still_work(self):
        raw = "legacy-session-token-saved-before-the-upgrade-123"
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "users.json"
            path.write_text(json.dumps({"users": dict(self.db["users"]), "tokens": {raw: self.uid}}))
            with mock.patch.object(server, "USERS_DB_FILE", path):
                server.load_users_db()
        self.assertNotIn(raw, server.users_db["tokens"])
        self.assertEqual(self._owner(raw), f"user:{self.uid}")

    def test_logout_ends_only_the_session_that_asks(self):
        second = self._login()
        self.assertEqual(server._end_sessions(self.first, False), {"status": "ok", "ended": 1})
        self.assertTrue(self._owner(self.first).startswith("ip:"))      # back to anonymous
        self.assertEqual(self._owner(second), f"user:{self.uid}")
        with self.assertRaises(server.HTTPException) as cm:             # the token is gone now
            server._end_sessions(self.first, False)
        self.assertEqual(cm.exception.status_code, 401)

    def test_logout_others_keeps_only_the_session_that_asks(self):
        other = server._register_user({"username": "tester_two", "email": "t2@example.com", "password": "battery staple"})
        older = [self._login(), self._login()]
        self.assertEqual(server._end_sessions(self.first, True), {"status": "ok", "ended": 2})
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
        cap = server.SESSIONS_PER_ACCOUNT
        tokens = [self.first] + [self._login() for _ in range(cap + 3)]
        mine = [k for k, owner in server.users_db["tokens"].items() if owner == self.uid]
        self.assertEqual(len(mine), cap)
        self.assertTrue(self._owner(tokens[0]).startswith("ip:"))       # the oldest went first
        self.assertEqual(self._owner(tokens[-1]), f"user:{self.uid}")
        self.assertEqual(self._owner(tokens[-cap]), f"user:{self.uid}")

    def test_the_cap_never_touches_other_accounts(self):
        other = server._register_user({"username": "tester_two", "email": "t2@example.com", "password": "battery staple"})
        for _ in range(server.SESSIONS_PER_ACCOUNT + 2): self._login()
        self.assertEqual(self._owner(other["token"]), f"user:{other['uuid']}")


if __name__ == "__main__":
    unittest.main()
