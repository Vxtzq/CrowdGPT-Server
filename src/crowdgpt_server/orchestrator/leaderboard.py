"""Leaderboard derived from stored submissions, not self-reported profile totals.

A submission exists only after the coordinator accepted a finalized delta with
a content hash. Duplicate content is one row, so a client cannot inflate the
ledger by replaying the same bytes under a new upload id.
"""
from __future__ import annotations

from typing import Optional

from .state import StateStore


def _normalize_actor(actor: str) -> str:
    raw = str(actor or "")
    if raw.startswith("client:"):
        raw = raw[len("client:"):]
    if raw.startswith("user:"):
        return raw[5:].split(":dev:", 1)[0]
    return raw


def _actor_where(actor: str) -> tuple[str, tuple]:
    raw = _normalize_actor(actor)
    if raw.startswith("ip:"):
        return "s.user_uuid IS NULL AND s.client_key=?", (raw,)
    return "s.user_uuid=?", (raw,)


class LeaderboardService:
    def __init__(self, store: StateStore):
        self.store = store

    def verified(self, limit: int = 100) -> dict:
        rows = self.store.query(
            "SELECT CASE WHEN s.user_uuid IS NOT NULL THEN s.user_uuid ELSE 'anonymous' END AS actor, "
            "CASE WHEN s.user_uuid IS NULL THEN 'anonymous' ELSE 'account' END AS kind, "
            "COUNT(*) AS submissions, COALESCE(SUM(s.tokens), 0) AS tokens, "
            "COUNT(DISTINCT s.round) AS rounds, MIN(s.round) AS first_round, "
            "MAX(s.round) AS last_round "
            "FROM submissions s "
            "LEFT JOIN verifications v ON v.submission_id = s.submission_id "
            "WHERE s.status='accepted' AND (v.verdict IS NULL OR v.verdict='accepted') "
            "GROUP BY actor, kind ORDER BY tokens DESC, submissions DESC LIMIT ?",
            (max(1, min(int(limit), 500)),))
        entries = [{"actor": r["actor"], "identity": r["kind"],
                    "submissions": int(r["submissions"]), "tokens": int(r["tokens"]),
                    "rounds": int(r["rounds"]), "firstRound": int(r["first_round"]),
                    "lastRound": int(r["last_round"])} for r in rows]
        total = sum(e["tokens"] for e in entries)
        return {"source": "verified", "entries": entries,
                "totals": {"actors": len(entries), "tokens": total,
                           "submissions": sum(e["submissions"] for e in entries)}}

    def weight_for(self, actor: str) -> int:
        where, params = _actor_where(actor)
        row = self.store.query_one(
            "SELECT COALESCE(SUM(s.tokens), 0) AS tokens FROM submissions s "
            "LEFT JOIN verifications v ON v.submission_id = s.submission_id "
            "WHERE s.status='accepted' AND (v.verdict IS NULL OR v.verdict='accepted') "
            f"AND {where}", params)
        return int(row["tokens"]) if row else 0

    def legacy(self, entries: list[dict]) -> dict:
        """Wrap the old profile-total list so its provenance is explicit."""
        return {"source": "reported", "entries": entries,
                "note": "self-reported profile totals; not verified against submissions"}


__all__ = ["LeaderboardService"]
