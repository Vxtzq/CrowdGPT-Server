"""Exercise the coordinator's auth routes with temporary accounts and mail delivery."""

import hashlib
import json
import logging
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

from fastapi import HTTPException
from fastapi.testclient import TestClient

from crowdgpt_server import bans, server
from crowdgpt_server.auth import service, store
from crowdgpt_server.auth.dependencies import get_auth_limits, get_reset_mail
from crowdgpt_server.auth.service import AuthLimits, ResetMail
from crowdgpt_server.password_recovery import RESET_PATH, ResetMailer, mailbox

EMAIL = "Alice@example.test"
OLD_PASSWORD = "before-reset"
NEW_PASSWORD = "after-reset"


class PasswordRecoveryTests(unittest.TestCase):
    def setUp(self):
        path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "users.json"
        self.mailer = mock.Mock(spec=ResetMailer)
        self.mail_worker = ThreadPoolExecutor(max_workers=1)
        self.enterContext(mock.patch.dict(bans.banned_users, clear=True))
        self.enterContext(mock.patch.multiple(server.USERS, path=path, db={"users": {}, "tokens": {}}))
        self.addCleanup(self.mail_worker.shutdown)
        self.use_mail(ResetMail(self.mailer, executor=self.mail_worker))
        limits = AuthLimits()
        server.app.dependency_overrides[get_auth_limits] = lambda: limits
        self.addCleanup(server.app.dependency_overrides.clear)
        # Avoid the model and dataset startup hooks. The registered HTTP routes are unchanged.
        self.client = TestClient(server.app)
        response = self.client.post("/auth/register", json={
            "username": "Alice", "email": EMAIL, "password": OLD_PASSWORD,
        })
        self.assertEqual(response.status_code, 200)
        self.uid = response.json()["uuid"]
        self.session = response.json()["token"]

    def use_mail(self, mail):
        server.app.dependency_overrides[get_reset_mail] = lambda: mail

    def request_reset(self, email=EMAIL):
        response = self.client.post("/auth/forgot-password", json={"email": email})
        self.mail_worker.submit(lambda: None).result(timeout=5)
        return response

    def reset_token(self):
        self.assertEqual(self.request_reset().status_code, 202)
        return self.mailer.send.call_args.args[1]

    def confirm(self, token):
        return self.client.post(RESET_PATH, json={"token": token, "password": NEW_PASSWORD})

    def login(self, password):
        return self.client.post("/auth/login", json={"username": "Alice", "password": password})

    def me(self, token):
        return self.client.get("/auth/me", headers={"Authorization": f"Bearer {token}"})

    def test_request_response_is_generic_and_keeps_one_live_link(self):
        unknown = self.request_reset("absent@example.test")
        self.mailer.send.assert_not_called()
        known = self.request_reset("alice@EXAMPLE.test")
        self.assertEqual((known.status_code, known.json()), (202, unknown.json()))
        self.assertEqual(unknown.status_code, 202)
        self.assertEqual(self.request_reset().status_code, 202)
        self.mailer.send.assert_called_once()
        recipient, token = self.mailer.send.call_args.args
        self.assertEqual(recipient.addr_spec, EMAIL)
        on_disk = server.USERS.path.read_text(encoding="utf-8")
        self.assertNotIn(token, on_disk)
        self.assertEqual(json.loads(on_disk)["users"][self.uid]["password_reset"]["digest"],
                         hashlib.sha256(token.encode("ascii")).hexdigest())

    def test_mail_job_does_not_delay_the_http_response(self):
        sending = threading.Event()
        release = threading.Event()

        def send(*_):
            sending.set()
            self.assertTrue(release.wait(timeout=5))

        self.mailer.send.side_effect = send
        try:
            response = self.client.post("/auth/forgot-password", json={"email": EMAIL})
            self.assertEqual(response.status_code, 202)
            self.assertTrue(sending.wait(timeout=5))
            self.assertFalse(self.mail_worker.submit(lambda: None).done())
        finally:
            release.set()

    def test_reset_survives_reload_and_revokes_only_the_owners_sessions(self):
        second_session = self.login(OLD_PASSWORD).json()["token"]
        other = self.client.post("/auth/register", json={
            "username": "Bob", "email": "bob@example.test", "password": OLD_PASSWORD,
        }).json()["token"]
        server.USERS.db["users"][self.uid]["stats"]["totalTokens"] = 123
        token = self.reset_token()
        server.USERS.load()
        page = self.client.get(RESET_PATH)
        self.assertEqual(page.status_code, 200)
        self.assertEqual(page.headers["cache-control"], "no-store")
        self.assertEqual(page.headers["referrer-policy"], "no-referrer")
        self.assertEqual(self.confirm(token).status_code, 200)
        server.USERS.load()
        self.assertEqual(self.confirm(token).status_code, 400)
        self.assertEqual(self.me(self.session).status_code, 401)
        self.assertEqual(self.me(second_session).status_code, 401)
        self.assertEqual(self.me(other).status_code, 200)
        self.assertEqual(self.login(OLD_PASSWORD).status_code, 401)
        current = self.login(NEW_PASSWORD).json()
        self.assertEqual(current["uuid"], self.uid)
        self.assertEqual(self.me(current["token"]).json()["stats"]["totalTokens"], 123)

    def test_expired_link_is_rejected_and_can_be_replaced(self):
        token = self.reset_token()
        server.USERS.db["users"][self.uid]["password_reset"]["expires_at"] = 0
        self.assertEqual(self.confirm(token).status_code, 400)
        fresh = self.reset_token()
        self.assertNotEqual(fresh, token)
        self.assertEqual(self.confirm(fresh).status_code, 200)

    def test_account_suspended_after_link_was_issued_cannot_reset(self):
        token = self.reset_token()
        bans.banned_users[self.uid] = {"until": 0}
        self.assertEqual(self.confirm(token).status_code, 400)
        self.assertEqual(self.login(NEW_PASSWORD).status_code, 401)   # the reset was not applied
        self.assertEqual(self.login(OLD_PASSWORD).status_code, 403)

    def test_failed_delivery_allows_a_new_request(self):
        self.mailer.send.side_effect = OSError(EMAIL)
        with self.assertLogs(service.log, logging.WARNING) as logs:
            self.assertEqual(self.request_reset().status_code, 202)
        self.assertNotIn(EMAIL, "\n".join(logs.output))
        self.assertNotIn("password_reset", server.USERS.db["users"][self.uid])
        self.mailer.send.side_effect = None
        self.assertEqual(self.confirm(self.reset_token()).status_code, 200)

    def test_failed_save_preserves_password_sessions_and_reset_link(self):
        token = self.reset_token()
        with mock.patch.object(store, "write_json_atomic", side_effect=OSError):
            self.assertEqual(self.confirm(token).status_code, 503)
        self.assertEqual(self.me(self.session).status_code, 200)
        self.assertEqual(self.login(OLD_PASSWORD).status_code, 200)
        self.assertEqual(self.confirm(token).status_code, 200)

    def test_reset_during_login_blocks_a_session_from_the_old_password(self):
        token = self.reset_token()
        hashing = threading.Event()
        finish = threading.Event()
        original = service.hash_password

        def hash_password(password, salt, *iterations):
            if password == OLD_PASSWORD:
                hashing.set()
                self.assertTrue(finish.wait(timeout=5))
            return original(password, salt, *iterations)

        with mock.patch.object(service, "hash_password", side_effect=hash_password):
            with ThreadPoolExecutor(max_workers=1) as worker:
                login = worker.submit(service.login_user, server.USERS, {"username": "Alice", "password": OLD_PASSWORD})
                try:
                    self.assertTrue(hashing.wait(timeout=5))
                    self.assertEqual(self.confirm(token).status_code, 200)
                finally:
                    finish.set()
                with self.assertRaises(HTTPException) as raised:
                    login.result(timeout=5)
                self.assertEqual(raised.exception.status_code, 401)
        self.assertEqual(server.USERS.db["tokens"], {})

    def test_rate_and_payload_limits(self):
        self.assertEqual(self.client.post("/auth/forgot-password", json=[]).status_code, 400)
        self.assertEqual(self.client.post("/auth/forgot-password", data={"email": EMAIL}).status_code, 415)
        self.assertEqual(self.client.post("/auth/forgot-password", json={"email": "a" * 4096}).status_code, 413)
        self.assertEqual(self.request_reset().status_code, 202)
        self.assertEqual(self.request_reset().status_code, 202)
        self.assertEqual(self.request_reset().status_code, 429)

    def test_recovery_is_opt_in(self):
        self.use_mail(None)
        self.assertEqual(self.client.post("/auth/forgot-password", json={"email": EMAIL}).status_code, 503)
        page = self.client.get(RESET_PATH).text
        self.assertIn('data-enabled="true"', page)
        self.assertIn('data-mail-enabled="false"', page)
        self.assertEqual(self.login(OLD_PASSWORD).status_code, 200)

    def test_admin_password_reset_works_without_mailer(self):
        self.use_mail(None)
        with mock.patch.object(server, "ADMIN_SECRET", "test-secret"):
            self.assertEqual(self.client.get("/api/admin/password_reset", params={"username": "Alice"}).status_code, 403)
            first = self.client.get("/api/admin/password_reset",
                                    params={"secret": "test-secret", "username": "Alice"})
            self.assertEqual(first.status_code, 200)
            first_url = first.json()["reset_url"]
            self.assertIn(RESET_PATH + "#token=", first_url)
            self.assertEqual(first.json()["expires_in_seconds"], server.RESET_SECONDS)
            second = self.client.post("/api/admin/password_reset",
                                      params={"secret": "test-secret", "email": EMAIL})
            self.assertEqual(second.status_code, 200)
            second_token = second.json()["reset_url"].split("#token=", 1)[1]
            first_token = first_url.split("#token=", 1)[1]
            self.assertEqual(self.confirm(first_token).status_code, 400)
            self.assertEqual(self.confirm(second_token).status_code, 200)
            self.assertEqual(self.login(OLD_PASSWORD).status_code, 401)
            self.assertEqual(self.login(NEW_PASSWORD).status_code, 200)


class MailerTests(unittest.TestCase):
    def test_uses_tls_and_builds_link_from_the_configured_public_url(self):
        mailer = ResetMailer.from_env({
            "CROWDGPT_PUBLIC_URL": "https://node.example.test/",
            "CROWDGPT_SMTP_HOST": "mail.example.test",
            "CROWDGPT_SMTP_FROM": "reset@example.test",
            "CROWDGPT_SMTP_USERNAME": "account",
            "CROWDGPT_SMTP_PASSWORD": "synthetic-secret",
        })
        with mock.patch("crowdgpt_server.password_recovery.smtplib.SMTP") as connection:
            smtp = connection.return_value.__enter__.return_value
            mailer.send(mailbox(EMAIL), "z" * 43)
        self.assertEqual([call[0] for call in smtp.method_calls], ["starttls", "login", "send_message"])
        self.assertEqual(smtp.send_message.call_args.kwargs["to_addrs"], [EMAIL])
        message = smtp.send_message.call_args.args[0]
        self.assertIn(f"https://node.example.test{RESET_PATH}#token={'z' * 43}", message.get_content())

    def test_rejects_an_insecure_public_base_url(self):
        with self.assertRaises(ValueError):
            ResetMailer.from_env({
                "CROWDGPT_PUBLIC_URL": "http://node.example.test",
                "CROWDGPT_SMTP_HOST": "mail.example.test",
                "CROWDGPT_SMTP_FROM": "reset@example.test",
            })
