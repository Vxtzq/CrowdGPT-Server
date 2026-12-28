"""Verification verdicts attached to one submission."""
from __future__ import annotations

import json
import time
from typing import Optional

from .domain import VerificationView
from .state import StateStore


class VerificationService:
    def __init__(self, store: StateStore):
        self.store = store

    def record(self, submission_id: str, verdict: str, reason: Optional[str] = None,
               evidence: Optional[dict] = None) -> VerificationView:
        with self.store.transaction() as conn:
            return self.record_in_transaction(conn, submission_id, verdict, reason, evidence)

    @staticmethod
    def record_in_transaction(conn, submission_id: str, verdict: str, reason: Optional[str] = None,
                              evidence: Optional[dict] = None) -> VerificationView:
        """Share the caller's transaction when verification also enqueues a pool."""
        if verdict not in ("accepted", "rejected", "flagged", "unverified"):
            raise ValueError(f"invalid verdict: {verdict}")
        now = time.time()
        payload = json.dumps(evidence or {}, sort_keys=True, separators=(",", ":"))
        conn.execute(
            "INSERT INTO verifications(submission_id,verdict,reason,evidence,created_at) "
            "VALUES(?,?,?,?,?) ON CONFLICT(submission_id) DO UPDATE SET "
            "verdict=excluded.verdict, reason=excluded.reason, evidence=excluded.evidence, "
            "created_at=excluded.created_at",
            (submission_id, verdict, reason, payload, now),
        )
        conn.execute(
            "UPDATE submissions SET status=? WHERE submission_id=?",
            (verdict, submission_id),
        )
        conn.execute(
            "INSERT INTO events(ts,kind,payload) VALUES(?,?,?)",
            (now, "verification", json.dumps({"submission": submission_id,
                                              "verdict": verdict}, sort_keys=True)),
        )
        return VerificationView(submission_id, verdict, reason, evidence or {}, now)

    def get(self, submission_id: str) -> Optional[VerificationView]:
        row = self.store.query_one(
            "SELECT * FROM verifications WHERE submission_id=?", (submission_id,)
        )
        return _verification(row) if row else None

    def all(self) -> list[VerificationView]:
        return [_verification(r) for r in self.store.query(
            "SELECT * FROM verifications ORDER BY created_at")]

    def verified_count_for_user(self, user_uuid: str) -> int:
        """Count paired cross-check passes recorded for ``user_uuid``."""
        if not user_uuid:
            return 0
        row = self.store.query_one(
            "SELECT COUNT(*) AS n FROM verifications v "
            "JOIN submissions s ON s.submission_id = v.submission_id "
            "WHERE v.verdict = 'accepted' AND v.reason = 'cross_check_passed' "
            "AND s.user_uuid = ?",
            (str(user_uuid),),
        )
        return int(row["n"]) if row else 0


def _verification(row) -> VerificationView:
    try:
        evidence = json.loads(row["evidence"] or "{}")
    except ValueError:
        evidence = {}
    return VerificationView(row["submission_id"], row["verdict"], row["reason"],
                            evidence, row["created_at"])


__all__ = ["VerificationService"]
