"""The auth router on a bare app: no server import, no torch, no model startup.

Shows the pattern every router follows: the app owns its services on app.state, handlers reach them
through Depends(get_x), and a test builds its own app with its own services.
"""
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

from fastapi import FastAPI
from fastapi.testclient import TestClient

from crowdgpt_server import bans
from crowdgpt_server.auth import router as auth_router
from crowdgpt_server.auth.service import AttemptWindow, AuthLimits, ResetMail
from crowdgpt_server.auth.store import UserStore
from crowdgpt_server.password_recovery import RESET_PATH, ResetMailer


def make_app(users, reset_mail=None, limits=None):
    app = FastAPI()
    app.state.users = users
    app.state.reset_mail = reset_mail
    app.state.auth_limits = limits or AuthLimits()
    app.include_router(auth_router.router)
    return app


class AuthRouterTest(unittest.TestCase):
    def setUp(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(mock.patch.dict(bans.banned_users, clear=True))
        self.users = UserStore(tmp / "users.json")
        self.client = TestClient(make_app(self.users))

    def register(self, name="alice", password="correct horse"):
        return self.client.post("/auth/register", json={"username": name, "email": f"{name}@example.test",
                                                         "password": password})

    def test_register_login_me_logout(self):
        reg = self.register()
        self.assertEqual(reg.status_code, 200, reg.text)
        token = self.client.post("/auth/login", json={"username": "ALICE", "password": "correct horse"}).json()["token"]
        auth = {"Authorization": f"Bearer {token}"}
        me = self.client.get("/auth/me", headers=auth).json()
        self.assertEqual((me["username"], me["globalRank"], me["trustScore"]), ("alice", 1, 0.5))
        self.assertEqual(self.client.post("/auth/logout", headers=auth, json={}).json(), {"status": "ok", "ended": 1})
        self.assertEqual(self.client.get("/auth/me", headers=auth).status_code, 401)
        self.assertTrue(self.users.path.exists())

    def test_wrong_password_and_banned_account(self):
        uid = self.register().json()["uuid"]
        self.assertEqual(self.client.post("/auth/login", json={"username": "alice", "password": "nope"}).status_code, 401)
        bans.banned_users[uid] = {"until": 0}
        self.assertEqual(self.client.post("/auth/login", json={"username": "alice", "password": "correct horse"}).status_code, 403)

    def test_registration_is_rate_limited_per_ip(self):
        for i in range(3):
            self.assertEqual(self.register(f"user{i}").status_code, 200)
        self.assertEqual(self.register("user9").status_code, 429)

    def test_recovery_is_off_without_a_mailer(self):
        self.assertEqual(self.client.post("/auth/forgot-password", json={"email": "alice@example.test"}).status_code, 503)
        self.assertEqual(self.client.get(RESET_PATH).status_code, 200)

    def test_recovery_mail_goes_through_the_apps_reset_mail(self):
        mailer = mock.Mock(spec=ResetMailer)
        worker = ThreadPoolExecutor(max_workers=1); self.addCleanup(worker.shutdown)
        client = TestClient(make_app(self.users, ResetMail(mailer, executor=worker)))
        self.assertEqual(client.post("/auth/register", json={"username": "bob", "email": "bob@example.test",
                                                             "password": "correct horse"}).status_code, 200)
        self.assertEqual(client.post("/auth/forgot-password", json={"email": "Bob@example.test"}).status_code, 202)
        worker.submit(lambda: None).result(timeout=5)
        self.assertEqual(mailer.send.call_args.args[0].addr_spec, "bob@example.test")


class AttemptWindowTest(unittest.TestCase):
    def test_sliding_window_and_prune(self):
        w = AttemptWindow(2, 10)
        self.assertEqual([w.allow("ip", now=t) for t in (0, 1, 2)], [True, True, False])
        self.assertTrue(w.allow("ip", now=11))
        w.prune(now=100)
        self.assertEqual(w.attempts, {})


if __name__ == "__main__":
    unittest.main()
