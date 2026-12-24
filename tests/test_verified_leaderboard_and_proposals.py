"""Verified ledger and proposal security regressions."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from crowdgpt_server.orchestrator import Orchestrator


def _hash(label: str) -> str:
    return hashlib.sha256(label.encode()).hexdigest()


class VerifiedLedgerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.orch = Orchestrator.open(Path(self.tmp.name) / "state.sqlite3")
        self.addCleanup(self.orch.close)

    def test_rejected_outlier_is_excluded_and_anonymous_ips_are_hidden(self):
        u1, _ = self.orch.submission.record_submission(
            client_key="user:u1:dev:laptop", round_no=1, content_sha256=_hash("u1"),
            delta_path="/tmp/u1.bin", tokens=100, user_uuid="u1")
        anon, _ = self.orch.submission.record_submission(
            client_key="ip:203.0.113.7", round_no=1, content_sha256=_hash("anon"),
            delta_path="/tmp/anon.bin", tokens=75)
        bad, _ = self.orch.submission.record_submission(
            client_key="ip:198.51.100.9", round_no=1, content_sha256=_hash("bad"),
            delta_path="/tmp/bad.bin", tokens=50)
        legacy, _ = self.orch.submission.record_submission(
            client_key="user:u3:dev:desk", round_no=2, content_sha256=_hash("u3"),
            delta_path="/tmp/u3.bin", tokens=40, user_uuid="u3")

        self.orch.verification.record(u1.submission_id, "accepted")
        self.orch.verification.record(anon.submission_id, "accepted")
        self.orch.verification.record(bad.submission_id, "rejected", reason="cross_check_outlier")
        self.assertEqual(self.orch.verification.get(bad.submission_id).verdict, "rejected")

        by_id = {s.submission_id: s for s in self.orch.submission.load_submissions()}
        self.assertEqual(by_id[bad.submission_id].status, "rejected")
        self.assertEqual(by_id[u1.submission_id].status, "accepted")
        self.assertEqual(by_id[legacy.submission_id].status, "accepted")

        board = self.orch.leaderboard.verified()
        rows = {e["actor"]: e for e in board["entries"]}
        self.assertEqual(rows["u1"]["tokens"], 100)
        self.assertEqual(rows["u3"]["tokens"], 40)  # historical row with no verification
        self.assertEqual(rows["anonymous"]["tokens"], 75)
        self.assertEqual(sum(r["tokens"] for r in rows.values()), 215)
        dump = json.dumps(board)
        self.assertNotIn("203.0.113.7", dump)
        self.assertNotIn("198.51.100.9", dump)

        self.assertEqual(self.orch.leaderboard.weight_for("u1"), 100)
        self.assertEqual(self.orch.leaderboard.weight_for("user:u1:dev:laptop"), 100)
        self.assertEqual(self.orch.leaderboard.weight_for("ip:203.0.113.7"), 75)
        self.assertEqual(self.orch.leaderboard.weight_for("client:ip:203.0.113.7"), 75)
        self.assertEqual(self.orch.leaderboard.weight_for("ip:198.51.100.9"), 0)

    def test_anonymous_vote_uses_anonymous_ledger_and_hides_ip(self):
        anon, _ = self.orch.submission.record_submission(
            client_key="ip:203.0.113.7", round_no=1, content_sha256=_hash("anon-vote"),
            delta_path="/tmp/anon-vote.bin", tokens=75)
        bad, _ = self.orch.submission.record_submission(
            client_key="ip:198.51.100.9", round_no=1, content_sha256=_hash("bad-vote"),
            delta_path="/tmp/bad-vote.bin", tokens=50)
        self.orch.verification.record(anon.submission_id, "accepted")
        self.orch.verification.record(bad.submission_id, "rejected")

        p = self.orch.proposals.create("Title", "Body", "u1")
        tally = self.orch.proposals.vote_with_ledger(p["proposalId"], "ip:203.0.113.7")
        self.assertEqual(tally["count"], 1)
        self.assertEqual(tally["weight"], 75)
        self.assertEqual(tally["voters"], ["anonymous"])
        with self.assertRaises(PermissionError):
            self.orch.proposals.vote_with_ledger(p["proposalId"], "ip:198.51.100.9")
        got = self.orch.proposals.get(p["proposalId"])
        self.assertNotIn("203.0.113.7", json.dumps(got))

        legacy = self.orch.proposals.create("Legacy", "Body", "ip:198.51.100.9")
        self.assertEqual(legacy["author"], "anonymous")
        with self.assertRaises(ValueError):
            self.orch.proposals.create(123, "Body", "u1")


try:
    from fastapi.testclient import TestClient
    from crowdgpt_server import server
except Exception as _missing:  # pragma: no cover
    TestClient = None
    server = None
    _SERVER_MISSING = _missing
else:
    _SERVER_MISSING = None


@unittest.skipIf(server is None, f"needs server dependencies: {_SERVER_MISSING}")
class ProposalRouteTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.orch = Orchestrator.open(Path(self.tmp.name) / "state.sqlite3")
        self.addCleanup(self.orch.close)
        for patcher in (
            mock.patch.object(server, "ORCH", self.orch),
            mock.patch.object(server, "_proposal_create_attempts", {}),
            mock.patch.object(server, "_proposal_vote_attempts", {}),
            mock.patch.object(
                server, "get_current_user",
                lambda req: {"uuid": "u1"} if req.headers.get("authorization") == "Bearer test" else None),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.client = TestClient(server.app)
        self.auth = {"Authorization": "Bearer test"}

    def test_create_requires_auth_and_valid_json_strings(self):
        r = self.client.post("/api/proposals", json={"title": "T", "body": "B"})
        self.assertEqual(r.status_code, 401)
        r = self.client.post("/api/proposals", content="[]",
                             headers={**self.auth, "Content-Type": "application/json"})
        self.assertEqual(r.status_code, 400)
        r = self.client.post("/api/proposals", json={"title": 123, "body": "B"}, headers=self.auth)
        self.assertEqual(r.status_code, 400)
        r = self.client.post("/api/proposals", content="not-json",
                             headers={**self.auth, "Content-Type": "application/json"})
        self.assertEqual(r.status_code, 400)
        r = self.client.post("/api/proposals", content='{"title":"T","body":"B"}',
                             headers={**self.auth, "Content-Type": "text/plain"})
        self.assertEqual(r.status_code, 415)
        r = self.client.post("/api/proposals", json={"title": "T", "body": "B"}, headers=self.auth)
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["author"], "u1")

    def test_create_is_rate_limited(self):
        for i in range(5):
            r = self.client.post("/api/proposals", json={"title": f"T{i}", "body": "B"}, headers=self.auth)
            self.assertEqual(r.status_code, 200)
        r = self.client.post("/api/proposals", json={"title": "T6", "body": "B"}, headers=self.auth)
        self.assertEqual(r.status_code, 429)

    def test_anonymous_vote_reaches_anonymous_ledger_and_hides_address(self):
        anon, _ = self.orch.submission.record_submission(
            client_key="ip:testclient", round_no=1, content_sha256=_hash("route-anon"),
            delta_path="/tmp/route-anon.bin", tokens=75)
        self.orch.verification.record(anon.submission_id, "accepted")
        p = self.orch.proposals.create("Title", "Body", "u1")
        r = self.client.post(f"/api/proposals/{p['proposalId']}/vote")
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(body["weight"], 75)
        self.assertNotIn("testclient", json.dumps(body))


if __name__ == "__main__":
    unittest.main()
