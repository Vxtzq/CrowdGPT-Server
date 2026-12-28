"""Round, pool, and membership state.

Scheduling owns the durable lifecycle.  Matchmaking policy still lives in the
HTTP layer; this module records the decisions so a restart can reconstruct the
same view.
"""
from __future__ import annotations

import json
import time
from typing import Iterable, Optional

from .domain import PoolView, RoundView
from .state import StateStore
from .verification import VerificationService


class SchedulingService:
    def __init__(self, store: StateStore):
        self.store = store

    # ---- rounds ---------------------------------------------------------
    def save_round(self, round_no: int, state: str = "open", started_at: Optional[float] = None,
                   duration_hours: float = 4.0, last_aggregation_at: float = 0.0,
                   force_end_at: Optional[float] = None, global_step: int = 0,
                   participating: Optional[dict] = None) -> RoundView:
        now = time.time()
        started_at = now if started_at is None else float(started_at)
        view = RoundView(
            round=int(round_no), state=state, started_at=started_at,
            duration_hours=float(duration_hours), last_aggregation_at=float(last_aggregation_at),
            force_end_at=force_end_at, global_step=int(global_step),
            participating=dict(participating or {}),
        )
        with self.store.transaction() as conn:
            conn.execute(
                "INSERT INTO rounds(round,state,started_at,duration_hours,last_aggregation_at,"
                "force_end_at,global_step,participating,updated_at) VALUES(?,?,?,?,?,?,?,?,?) "
                "ON CONFLICT(round) DO UPDATE SET state=excluded.state,"
                "started_at=excluded.started_at,duration_hours=excluded.duration_hours,"
                "last_aggregation_at=excluded.last_aggregation_at,"
                "force_end_at=excluded.force_end_at,global_step=excluded.global_step,"
                "participating=excluded.participating,updated_at=excluded.updated_at",
                (view.round, view.state, view.started_at, view.duration_hours,
                 view.last_aggregation_at, view.force_end_at, view.global_step,
                 json.dumps(view.participating, sort_keys=True), now),
            )
        return view

    def load_round(self, round_no: Optional[int] = None) -> Optional[RoundView]:
        if round_no is None:
            row = self.store.query_one("SELECT * FROM rounds ORDER BY round DESC LIMIT 1")
        else:
            row = self.store.query_one("SELECT * FROM rounds WHERE round=?", (round_no,))
        if not row:
            return None
        try:
            participating = json.loads(row["participating"] or "{}")
        except ValueError:
            participating = {}
        return RoundView(
            round=row["round"], state=row["state"], started_at=row["started_at"],
            duration_hours=row["duration_hours"], last_aggregation_at=row["last_aggregation_at"],
            force_end_at=row["force_end_at"], global_step=row["global_step"],
            participating=participating,
        )

    # ---- pools ----------------------------------------------------------
    def create_pool(self, pool_id: str, round_no: int, client_key: str,
                    hardware_sig: Iterable = (), status: str = "forming",
                    created_at: Optional[float] = None) -> PoolView:
        now = time.time()
        created = now if created_at is None else float(created_at)
        with self.store.transaction() as conn:
            conn.execute(
                "INSERT INTO pools(pool_id,round,status,hardware_sig,created_at,last_activity,"
                "updated_at) VALUES(?,?,?,?,?,?,?) ON CONFLICT(pool_id) DO NOTHING",
                (pool_id, int(round_no), status, json.dumps(list(hardware_sig)),
                 created, now, now),
            )
            conn.execute(
                "INSERT INTO pool_members(pool_id,client_key,position,joined_at) "
                "VALUES(?,?,?,?) ON CONFLICT(pool_id,client_key) DO NOTHING",
                (pool_id, client_key, 0, now),
            )
        return self.get_pool(pool_id)

    def join_pool(self, pool_id: str, client_key: str, position: int) -> None:
        with self.store.transaction() as conn:
            conn.execute(
                "INSERT INTO pool_members(pool_id,client_key,position,joined_at) "
                "VALUES(?,?,?,?) ON CONFLICT(pool_id,client_key) DO UPDATE SET position=excluded.position",
                (pool_id, client_key, int(position), time.time()),
            )
            conn.execute("UPDATE pools SET last_activity=?, updated_at=? WHERE pool_id=?",
                         (time.time(), time.time(), pool_id))

    def leave_pool(self, pool_id: str, client_key: str) -> None:
        with self.store.transaction() as conn:
            conn.execute("DELETE FROM pool_members WHERE pool_id=? AND client_key=?",
                         (pool_id, client_key))

    def activate_pool(self, pool_id: str, *, chunk_idx: Optional[int] = None,
                      task_id: Optional[str] = None, target_seed: Optional[int] = None,
                      target_autocast: Optional[str] = None,
                      target_optimizer: Optional[str] = None,
                      target_steps: Optional[int] = None,
                      target_lr: Optional[float] = None,
                      target_warmup_steps: Optional[int] = None,
                      target_deltanet_kernel: Optional[str] = None,
                      base_step: Optional[int] = None, recovery: Optional[dict] = None) -> None:
        now = time.time()
        with self.store.transaction() as conn:
            conn.execute(
                "UPDATE pools SET status=CASE WHEN status='peer_starting' THEN 'peer_training' "
                "ELSE 'training' END, activated_at=?, last_activity=?, "
                "chunk_idx=?, task_id=?, target_seed=?, target_autocast=?, "
                "target_optimizer=?, target_steps=?, target_lr=?, target_warmup_steps=?, "
                "target_deltanet_kernel=?, base_step=?, recovery=?, updated_at=? WHERE pool_id=?",
                (now, now, chunk_idx, task_id, target_seed, target_autocast,
                 target_optimizer, target_steps, target_lr, target_warmup_steps,
                 target_deltanet_kernel, base_step, json.dumps(recovery) if recovery else None, now, pool_id),
            )

    def save_recovery(self, pool_id: str, clients: Iterable[str], recovery: dict) -> None:
        """Commit a seat transition and its complete membership in one transaction."""
        now = time.time()
        with self.store.transaction() as conn:
            updated = conn.execute("UPDATE pools SET recovery=?, updated_at=? "
                                   "WHERE pool_id=? AND status=?",
                                   (json.dumps(recovery, allow_nan=False), now, pool_id,
                                    "peer_training" if "async_peer" in recovery else "training"))
            if updated.rowcount != 1:
                raise ValueError("Pool is no longer training")
            members = list(clients)
            for row in conn.execute("SELECT client_key FROM pool_members WHERE pool_id=?", (pool_id,)).fetchall():
                if row["client_key"] not in members:
                    conn.execute("DELETE FROM pool_members WHERE pool_id=? AND client_key=?",
                                 (pool_id, row["client_key"]))
            conn.executemany("INSERT INTO pool_members(pool_id,client_key,position,joined_at) "
                             "VALUES(?,?,?,?) ON CONFLICT(pool_id,client_key) DO UPDATE SET position=excluded.position",
                             [(pool_id, key, i, now) for i, key in enumerate(members)])

    def set_pool_weight_step(self, pool_id: str, weight_step: int, pinned_hf: Optional[dict] = None) -> None:
        with self.store.transaction() as conn:
            conn.execute("UPDATE pools SET weight_step=?, pinned_hf=?, updated_at=? WHERE pool_id=?",
                         (int(weight_step), json.dumps(pinned_hf) if pinned_hf else None, time.time(), pool_id))

    def set_pool_status(self, pool_id: str, status: str, *, power: Optional[bool] = None,
                        adaptive_solo: Optional[bool] = None) -> None:
        sets = ["status=?", "last_activity=?", "updated_at=?"]
        now = time.time()
        params: list = [status, now, now]
        if power is not None:
            sets.append("power=?")
            params.append(1 if power else 0)
        if adaptive_solo is not None:
            sets.append("adaptive_solo=?")
            params.append(1 if adaptive_solo else 0)
        params.append(pool_id)
        with self.store.transaction() as conn:
            conn.execute(f"UPDATE pools SET {', '.join(sets)} WHERE pool_id=?", tuple(params))

    def remove_pool(self, pool_id: str) -> None:
        with self.store.transaction() as conn:
            conn.execute("DELETE FROM pool_members WHERE pool_id=?", (pool_id,))
            conn.execute("DELETE FROM pools WHERE pool_id=?", (pool_id,))

    def reset_run(self) -> None:
        """Clear durable round, pool, membership, ticket, and aggregation-queue state for a fresh run."""
        with self.store.transaction() as conn:
            conn.execute("DELETE FROM agg_queue")
            conn.execute("DELETE FROM pool_members")
            conn.execute("DELETE FROM pools")
            conn.execute("DELETE FROM tickets")
            conn.execute("DELETE FROM rounds")

    # ---- online aggregation queue ---------------------------------------
    def finish_peer_pool(self, pool_id: str, entry: Optional[dict]) -> Optional[int]:
        """One durable transition. A restart can restore the pool or the queue, never both."""
        if entry is not None and (entry.get("pool_id") != pool_id or len(entry.get("deltas", ())) != 2):
            raise ValueError("Invalid verified pair")
        with self.store.transaction() as conn:
            now = time.time()
            row = conn.execute("UPDATE pools SET status='completing', updated_at=? "
                               "WHERE pool_id=? AND status='peer_training'", (now, pool_id))
            if row.rowcount != 1:
                raise ValueError("Peer pool already closed")
            # Keep verdicts, trusted pass counts and the queue consistent even if
            # the process exits before public events or account statistics run.
            pending = conn.execute("SELECT submission_id, delta_path FROM submissions "
                                   "WHERE pool_id=? AND status='peer_pending'", (pool_id,)).fetchall()
            kept = {path for path, _ in entry["deltas"]} if entry else set()
            if entry is not None and (len(kept) != 2 or any(
                    sum(sub["delta_path"] == path for sub in pending) != 1 for path in kept)):
                raise ValueError("Missing or repeated peer submission")
            for sub in pending:
                # A missing partner is insufficient evidence to call a submission an outlier.
                accepted = sub["delta_path"] in kept
                VerificationService.record_in_transaction(
                    conn, sub["submission_id"], "accepted" if accepted else "unverified",
                    "cross_check_passed" if accepted else "async_unverified",
                    {"pool": pool_id, "survivors": len(kept)})
            if entry is None:
                return None
            cur = conn.execute("INSERT INTO agg_queue(entry,created_at) VALUES(?,?)",
                               (json.dumps(entry, allow_nan=False), now))
            return int(cur.lastrowid)

    def enqueue_aggregation(self, entry: dict) -> int:
        with self.store.transaction() as conn:
            cur = conn.execute("INSERT INTO agg_queue(entry,created_at) VALUES(?,?)",
                               (json.dumps(entry), time.time()))
            return int(cur.lastrowid)

    def start_aggregation(self, queue_ids: Iterable[int]) -> None:
        with self.store.transaction() as conn:
            conn.executemany("UPDATE agg_queue SET state='applying' WHERE queue_id=?",
                             [(int(q),) for q in queue_ids])

    def finish_aggregation(self, queue_ids: Iterable[int]) -> None:
        with self.store.transaction() as conn:
            conn.executemany("DELETE FROM agg_queue WHERE queue_id=?",
                             [(int(q),) for q in queue_ids])

    def load_aggregation_queue(self, state: str = "queued") -> list[dict]:
        rows = self.store.query("SELECT queue_id,entry FROM agg_queue WHERE state=? ORDER BY queue_id",
                                (state,))
        return [{**json.loads(r["entry"]), "queue_id": r["queue_id"]} for r in rows]

    def get_pool(self, pool_id: str) -> Optional[PoolView]:
        with self.store.read():
            row = self.store.query_one("SELECT * FROM pools WHERE pool_id=?", (pool_id,))
            return self._pool(row) if row else None

    def load_pools(self, round_no: Optional[int] = None,
                   statuses: Optional[Iterable[str]] = None) -> list[PoolView]:
        sql = "SELECT * FROM pools"
        params: list = []
        where = []
        if round_no is not None:
            where.append("round=?")
            params.append(int(round_no))
        if statuses is not None:
            status_list = list(statuses)
            if status_list:
                marks = ",".join("?" for _ in status_list)
                where.append(f"status IN ({marks})")
                params.extend(status_list)
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY created_at"
        with self.store.read() as conn:
            rows = list(conn.execute(sql, tuple(params)).fetchall())
            if not rows:
                return []
            pool_ids = [r["pool_id"] for r in rows]
            members_by_pool: dict[str, list[str]] = {}
            deltas_by_pool: dict[str, dict[str, str]] = {}
            for i in range(0, len(pool_ids), 500):
                chunk = pool_ids[i:i + 500]
                marks = ",".join("?" for _ in chunk)
                for m in conn.execute(
                    f"SELECT pool_id,client_key FROM pool_members "
                    f"WHERE pool_id IN ({marks}) ORDER BY position,rowid",
                    tuple(chunk),
                ).fetchall():
                    members_by_pool.setdefault(m["pool_id"], []).append(m["client_key"])
                for s in conn.execute(
                    f"SELECT pool_id,client_key,delta_path FROM submissions "
                    f"WHERE pool_id IN ({marks}) AND status='accepted' "
                    f"AND delta_path IS NOT NULL ORDER BY created_at,rowid",
                    tuple(chunk),
                ).fetchall():
                    deltas_by_pool.setdefault(s["pool_id"], {})[s["client_key"]] = s["delta_path"]
            return [
                self._pool_from_parts(
                    r,
                    members_by_pool.get(r["pool_id"], ()),
                    deltas_by_pool.get(r["pool_id"], {}),
                )
                for r in rows
            ]

    def pool_stats(self, round_no: Optional[int] = None) -> dict:
        if round_no is None:
            rows = self.store.query("SELECT status, COUNT(*) AS n FROM pools GROUP BY status")
        else:
            rows = self.store.query(
                "SELECT status, COUNT(*) AS n FROM pools WHERE round=? GROUP BY status",
                (int(round_no),),
            )
        counts = {r["status"]: int(r["n"]) for r in rows}
        return {
            "activePools": sum(counts.values()),
            "formingPools": counts.get("forming", 0),
            "trainingPools": counts.get("training", 0),
        }

    def _pool(self, row) -> PoolView:
        with self.store.read():
            members = self.store.query(
                "SELECT client_key,position FROM pool_members WHERE pool_id=? ORDER BY position,rowid",
                (row["pool_id"],),
            )
            submissions = self.store.query(
                "SELECT client_key,delta_path FROM submissions WHERE pool_id=? AND status='accepted' "
                "AND delta_path IS NOT NULL ORDER BY created_at,rowid",
                (row["pool_id"],),
            )
        return self._pool_from_parts(
            row,
            [m["client_key"] for m in members],
            {s["client_key"]: s["delta_path"] for s in submissions},
        )

    def _pool_from_parts(self, row, clients: Iterable[str], deltas: dict[str, str]) -> PoolView:
        try:
            hardware_sig = tuple(json.loads(row["hardware_sig"] or "[]"))
        except ValueError:
            hardware_sig = ()
        def optional_record(column):
            try:
                value = json.loads(row[column] or "null")
                return value if isinstance(value, dict) else None
            except ValueError:
                return None

        return PoolView(
            recovery=optional_record("recovery"), pinned_hf=optional_record("pinned_hf"),
            pool_id=row["pool_id"], round=row["round"], status=row["status"],
            clients=tuple(clients), hardware_sig=hardware_sig,
            created_at=row["created_at"], last_activity=row["last_activity"],
            activated_at=row["activated_at"], chunk_idx=row["chunk_idx"], task_id=row["task_id"],
            target_seed=row["target_seed"], target_autocast=row["target_autocast"],
            target_optimizer=row["target_optimizer"], target_steps=row["target_steps"],
            target_lr=row["target_lr"],
            target_warmup_steps=row["target_warmup_steps"],
            target_deltanet_kernel=row["target_deltanet_kernel"],
            base_step=row["base_step"], weight_step=row["weight_step"],
            power=bool(row["power"]),
            adaptive_solo=bool(row["adaptive_solo"]) if "adaptive_solo" in row.keys() else False,
            deltas=dict(deltas),
        )


__all__ = ["SchedulingService"]
