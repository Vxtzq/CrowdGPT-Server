"""Login and password storage.

New passwords need 8 characters and are hashed with 600k PBKDF2 rounds; older accounts are moved
to the new count the next time they sign in. A suspended account is only reported as such to
someone who knows its password, and an unknown name costs the same hash as a known one.
"""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

try:  # the CI job is standard-library only
    import torch  # noqa: F401
    from crowdgpt_server import bans, server
    from crowdgpt_server.accounts import UserStore
    from fastapi import HTTPException
except ImportError as _missing:  # pragma: no cover
    raise unittest.SkipTest(f"needs torch and server: {_missing}")


class LoginChecks(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        for p in (mock.patch.object(server, "USERS", UserStore(Path(tmp.name) / "users.json")),
                  mock.patch.dict(bans.banned_users, clear=True),
                  mock.patch.dict(bans.banned_client_keys, clear=True)):
            p.start(); self.addCleanup(p.stop)

    def _register(self, name="tester_one", password="correct horse"):
        return server._register_user({"username": name, "email": f"{name}@example.com", "password": password})

    def _login(self, name="tester_one", password="correct horse"):
        return server._login_user({"username": name, "password": password})

    def _rejects(self, fn, *args):
        with self.assertRaises(HTTPException) as cm:
            fn(*args)
        return cm.exception

    def test_new_passwords_need_eight_characters(self):
        err = self._rejects(self._register, "tester_one", "seven77")
        self.assertEqual((err.status_code, err.detail), (400, "Password too short"))
        self.assertTrue(self._register("tester_two", "eight888")["token"])

    def test_new_accounts_use_the_current_hash_cost(self):
        uid = self._register()["uuid"]
        user = server.USERS.db["users"][uid]
        self.assertEqual(user["pbkdf2_iterations"], server.PBKDF2_ITERATIONS)
        self.assertEqual(server.PBKDF2_ITERATIONS, 600_000)
        self.assertEqual(user["password_hash"], server.hash_password("correct horse", user["salt"], 600_000))

    def test_an_older_account_is_upgraded_when_it_signs_in(self):
        uid = self._register()["uuid"]
        user = server.USERS.db["users"][uid]
        user["password_hash"] = server.hash_password("correct horse", user["salt"], 100_000)
        del user["pbkdf2_iterations"]                                   # what an older server wrote
        self.assertTrue(self._login()["token"])
        self.assertEqual(user["pbkdf2_iterations"], 600_000)
        self.assertEqual(user["password_hash"], server.hash_password("correct horse", user["salt"], 600_000))
        self.assertTrue(self._login()["token"])                         # and it still signs in

    def test_a_wrong_password_on_an_older_account_changes_nothing(self):
        uid = self._register()["uuid"]
        user = server.USERS.db["users"][uid]
        old = server.hash_password("correct horse", user["salt"], 100_000)
        user["password_hash"] = old; del user["pbkdf2_iterations"]
        self.assertEqual(self._rejects(self._login, "tester_one", "wrong").status_code, 401)
        self.assertEqual(user["password_hash"], old)
        self.assertNotIn("pbkdf2_iterations", user)

    def test_suspension_is_only_reported_with_the_right_password(self):
        uid = self._register()["uuid"]
        bans.banned_users[uid] = {"until": 0}
        self.assertEqual(self._rejects(self._login, "tester_one", "wrong").status_code, 401)
        self.assertEqual(self._rejects(self._login, "tester_one", "correct horse").status_code, 403)

    def test_an_unknown_name_runs_the_same_hash(self):
        self._register()
        seen = []
        real = server.hash_password
        with mock.patch.object(server, "hash_password", lambda p, s, n=100_000: seen.append(n) or real(p, s, n)):
            self.assertEqual(self._rejects(self._login, "nobody_here", "correct horse").status_code, 401)
        self.assertEqual(seen, [server.PBKDF2_ITERATIONS])


if __name__ == "__main__":
    unittest.main()
