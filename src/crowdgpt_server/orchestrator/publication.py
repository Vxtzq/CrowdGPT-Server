"""Append-only round publications.

The SQLite row is the source of truth; the JSONL file is the public mirror that
a static site or another orchestrator can consume without database access.

Each row carries ``merkle``, the Merkle construction the record's roots were
built with (see ``records.MERKLE_VERSION``). Rows and JSONL lines from older
servers have none and mean version 1.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Optional

from .records import MERKLE_V1, MERKLE_VERSION
from .state import StateStore


def _row(row) -> dict:
    # Rows written before the merkle column existed were built with version 1.
    merkle = row["merkle"] if "merkle" in row.keys() else None
    return {"round": row["round"], "record": json.loads(row["record"]),
            "published_at": row["published_at"],
            "merkle": int(merkle) if merkle is not None else MERKLE_V1}


class PublicationService:
    def __init__(self, store: StateStore, jsonl_path: Optional[str | Path] = None):
        self.store = store
        self.jsonl_path = Path(jsonl_path) if jsonl_path else None
        if self.jsonl_path:
            self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)

    def publish_round(self, round_no: int, record: dict,
                      merkle_version: int = MERKLE_VERSION) -> dict:
        encoded = json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        now = time.time()
        created = False
        with self.store.transaction() as conn:
            cur = conn.execute(
                "INSERT INTO publications(round,record,published_at,merkle) VALUES(?,?,?,?) "
                "ON CONFLICT(round) DO NOTHING",
                (int(round_no), encoded, now, int(merkle_version)),
            )
            created = cur.rowcount == 1
            if created:
                conn.execute(
                    "INSERT INTO events(ts,kind,payload) VALUES(?,?,?)",
                    (now, "round_published", json.dumps({"round": int(round_no)}, sort_keys=True)),
                )
        row = self.store.query_one("SELECT * FROM publications WHERE round=?", (int(round_no),))
        result = dict(_row(row), created=created)
        if self.jsonl_path and created:
            public = {k: result[k] for k in ("round", "record", "published_at", "merkle")}
            line = json.dumps(public, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
            fd = os.open(self.jsonl_path, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o644)
            try:
                os.write(fd, (line + "\n").encode("utf-8"))
                os.fsync(fd)
            finally:
                os.close(fd)
        return result

    def get_round(self, round_no: int) -> Optional[dict]:
        row = self.store.query_one("SELECT * FROM publications WHERE round=?", (int(round_no),))
        if not row:
            return None
        return _row(row)

    def last_round(self) -> Optional[int]:
        """The highest published round number, or None before the first publication."""
        row = self.store.query_one("SELECT MAX(round) AS last FROM publications")
        return int(row["last"]) if row and row["last"] is not None else None

    def all_rounds(self) -> list[dict]:
        return [_row(r) for r in self.store.query("SELECT * FROM publications ORDER BY round")]


__all__ = ["PublicationService"]
