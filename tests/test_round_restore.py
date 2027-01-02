"""A restart in the middle of a round keeps the round and the pools that are training in it."""
from __future__ import annotations

import ast
import hashlib
import logging
import os
import sqlite3
import sys
import threading
import time
from pathlib import Path
from typing import Optional

import pytest

from crowdgpt_server.orchestrator import Orchestrator
from server_source import SERVER_PY

TREE = ast.parse(SERVER_PY.read_text(encoding="utf-8"))
FUNCS = ("_round_time_left_s", "_persist_rescue", "_pool_network_tag", "_client_ip_for", "_rescue_seat_fits",
         "_take_rescue_seat", "_pool_contains_same_actor", "_user_id_from_key", "_persist_round_state", "_persist_pool_created", "_persist_pool_join", "_persist_pool_activated",
         "_persist_pool_weight_step", "_persist_pool_removed", "_persist_submission", "_persist_pool_status",
         "_restore_orchestrator_state", "_build_task_payload", "_maybe_complete_pool", "_pool_cleanup_tick",
         "_task_alive_for", "_stale_pool_scale", "_after_member_left", "_open_rescue_seat", "_rescue_deadline")
A, B, C = "user:a:dev:1", "user:b:dev:1", "user:c:dev:1"


class Server:
    """The round and pool functions of server.py on a real SQLite store.

    Opening a second Server on the same directory is a restart: everything in memory is new.
    """

    def __init__(self, base: Path, *, step: int, round_no: int = 7):
        self.base = base
        self.orch = Orchestrator.open(base / "state.sqlite3", identity_path=base / "node.pem")
        self.completed: list = []
        self.ns = {
            "os": os, "time": time, "hashlib": hashlib, "Optional": Optional,
            "log": logging.getLogger("test_round_restore"), "ORCH": self.orch, "global_step": step,
            "pool_lock": threading.RLock(), "shard_lock": threading.RLock(),
            "pools": {}, "client_pool_map": {}, "ready_pools": [], "task_tickets": {}, "active_clients": {},
            "db": {"tasks": {}}, "LEGACY_CLIENT_LR": 1e-4, "HF_ENABLED": True, "HF_REPO_ID": "model",
            "BLOCK_COORDINATOR_WEIGHT_STREAMS": False, "MODEL_CONFIG": {"maxSeqLen": 4096},
            "client_hardware": {key: {"client_ip": f"192.0.2.{i}"} for i, key in enumerate((A, B, C), 1)},
            "_pools_compatible": lambda *a, **k: True, "_clear_waiting": lambda c: None,
            "_norm_opt": lambda o: o, "_client_opt_caps": lambda c: (True, True),
            "_measured_tok_s": lambda hw, ac: 3000,
            "round_state": {"current_round": round_no, "round_start_time": time.time() - 600,
                            "round_duration_hours": 3.0, "participating_clients": {}},
            "CROSS_CHECK": {"TARGET_LOCAL_STEPS": 500, "TARGET_BATCH_SIZE": 2, "TARGET_ACCUM_STEPS": 8,
                            "TARGET_AUTOCAST": "bf16", "TARGET_OPTIMIZER": "adamw8bit"},
            "MATCHMAKING": {"POOL_SIZE": 2, "POOL_COMPLETE_S": 4500, "FORMING_TIMEOUT_S": 60,
                            "BF16_SOLO_DISSOLVE_S": 600, "FP32_SOLO_DISSOLVE_S": 600,
                            "RESCUE_ENABLED": True, "RESCUE_MIN_LEFT_S": 900},
            "CROWDGPT_MAX_STALE_STEPS": 64, "ROUND_END_MARGIN_S": 300,
            "PUB": type("Pub", (), {"event": lambda *a, **k: None})(),
            "FL_CONFIG": {"IP_TIMEOUT_S": 900}, "STALE_DAMP_HALF_STEPS": 32.0,
            "_spawn_pool_completion": self.completed.append,
            "_note_pool_end": lambda *a, **k: None,
        }
        found = {n.name for n in TREE.body if isinstance(n, ast.FunctionDef)}
        assert not set(FUNCS) - found, f"server.py does not define {set(FUNCS) - found}"
        body = [n for n in TREE.body if isinstance(n, ast.FunctionDef) and n.name in FUNCS]
        exec(compile(ast.Module(body, []), "server.py", "exec"), self.ns)

    def __getattr__(self, name):
        try: return self.__dict__["ns"][name]
        except KeyError: raise AttributeError(name) from None

    def train(self, pid: str, *clients: str, base_step: Optional[int] = None,
              complete_s: Optional[float] = None) -> dict:
        """A pool that was paired and activated, as _matchmake and _activate_pool leave it."""
        now = time.time()
        pool = {"pool_id": pid, "clients": list(clients), "hardware_sig": ("CUDA", 2, "bf16", "adamw8bit"),
                "status": "forming", "created_at": now - 60, "last_activity": now,
                "round": self.round_state["current_round"], "deltas": {}}
        self._persist_pool_created(pool)
        pool.update(status="training", chunk_idx=11, task_id=f"task_{pid}", target_seed=3, target_steps=500,
                    target_autocast="bf16", target_optimizer="adamw8bit", target_lr=1e-4,
                    target_warmup_steps=0, activated_at=now)
        if base_step is not None: pool["base_step"] = base_step
        if complete_s is not None: pool["complete_s"] = complete_s
        self._persist_pool_activated(pool)
        self.pools[pid] = pool
        for c in clients: self.client_pool_map[c] = pid
        return pool

    def deliver(self, pool: dict, client: str) -> None:
        path = self.base / f"delta_{pool['pool_id']}_{client.replace(':', '_')}.bin"
        path.write_bytes(client.encode())
        pool["deltas"][client] = str(path)
        self._persist_submission(pool, client, str(path), {"checksum": pool["pool_id"] + client})


def restart(old: Server, *, step: int) -> Server:
    new = Server(old.base, step=step, round_no=0)
    new.restored = new._restore_orchestrator_state()
    return new


def test_in_flight_pool_keeps_scheduled_offer_on_restart(tmp_path):
    old = Server(tmp_path, step=100)
    old._persist_round_state()
    pool = old.train("p1", A, B)
    pool.update(target_lr=2.2e-4, target_warmup_steps=10)
    old._persist_pool_activated(pool)
    restored = restart(old, step=101).pools["p1"]
    assert restored["target_lr"] == 2.2e-4
    assert restored["target_warmup_steps"] == 10


def test_round_is_restored_after_the_step_advanced(tmp_path):
    """Online mode moves global_step once per batch of pools; the round stays the same."""
    old = Server(tmp_path, step=100)
    old._persist_round_state()
    old.train("p1", A, B)

    new = restart(old, step=103)

    assert new.restored is True
    assert new.round_state["current_round"] == 7
    assert new.pools["p1"]["status"] == "training"
    assert new._task_alive_for("task_p1", A) and new._task_alive_for("task_p1", B)


def test_round_from_a_later_step_is_not_restored(tmp_path):
    """The saved state went back (a reset, an older checkpoint): that round belongs to other weights."""
    old = Server(tmp_path, step=100)
    old._persist_round_state()
    old.train("p1", A, B)

    new = restart(old, step=99)

    assert new.restored is False
    assert new.pools == {}


def test_closed_round_is_not_restored(tmp_path):
    old = Server(tmp_path, step=100)
    old._persist_round_state("closed")
    assert restart(old, step=100).restored is False


def test_first_cleanup_after_a_restart_keeps_members_that_had_no_time_to_poll(tmp_path):
    """cleanup_loop starts at import, so its first pass can come before the port is open."""
    old = Server(tmp_path, step=100)
    old._persist_round_state()
    old.train("p1", A, B)

    new = restart(old, step=100)
    new._pool_cleanup_tick()

    assert new.pools["p1"]["clients"] == [A, B]
    assert new._task_alive_for("task_p1", A)


def test_member_that_never_comes_back_is_still_evicted(tmp_path):
    old = Server(tmp_path, step=100)
    old._persist_round_state()
    old.deliver(old.train("p1", A, B), A)

    new = restart(old, step=100)
    new.active_clients[B] -= 901
    new._pool_cleanup_tick()

    assert [p["pool_id"] for p in new.completed] == ["p1"]


def test_legacy_pool_with_unknown_rescue_history_cannot_get_an_extra_seat(tmp_path):
    old = Server(tmp_path, step=100)
    old._persist_round_state()
    old.deliver(old.train("p1", A, B, base_step=100), A)

    with old.orch.store.transaction() as conn:
        conn.execute("UPDATE pools SET recovery=NULL")
    new = restart(old, step=100)
    assert new.pools["p1"]["base_step"] == 100
    new.active_clients[B] -= 901
    new._pool_cleanup_tick()

    assert "rescue" not in new.pools["p1"]
    assert [p["pool_id"] for p in new.completed] == ["p1"]


def test_unused_open_and_claimed_rescue_survive_restarts(tmp_path):
    old = Server(tmp_path, step=100)
    old._persist_round_state()
    pool = old.train("p1", A, B, base_step=100)
    _payload_ns(old, 99)
    old.ns["_build_hf_weights_metadata"] = lambda *a, **kw: {"step": 99, "revision": "immutable", "repo": "model"}
    _hand_out_pinned(old, pool, A)
    old.deliver(pool, A)

    new = restart(old, step=101)
    new.active_clients[B] -= 901
    new._pool_cleanup_tick()
    seat = new.pools["p1"]["rescue"]
    assert seat["open"] and not new.completed

    reopened = restart(new, step=102)
    p = reopened.pools["p1"]
    assert p["clients"] == [A] and p["left"] == [B] and p["rescue"] == seat
    assert reopened._take_rescue_seat(B, (), None) is None
    # The first member has not polled again. Still enforce IP separation.
    reopened.client_hardware.pop(A)
    reopened.client_hardware[C]["client_ip"] = "192.0.2.1"
    assert reopened._take_rescue_seat(C, (), None) is None
    reopened.client_hardware[C]["client_ip"] = "192.0.2.3"
    assert reopened._take_rescue_seat(C, (), None) is p
    _hand_out(reopened, p, C, hf_step=102)
    assert p["pinned_hf"]["revision"] == "immutable"
    assert p["weight_step"] == 99

    claimed = restart(reopened, step=103)
    saved = claimed.pools["p1"]
    assert saved["clients"] == [A, C] and not saved["rescue"]["open"]
    assert saved["rescue"]["deadline"] == seat["deadline"]
    assert claimed._take_rescue_seat(B, (), None) is None
    assert not claimed._maybe_complete_pool(saved)
    claimed.deliver(saved, C)
    assert claimed._maybe_complete_pool(saved)
    assert set(saved["deltas"]) == {A, C}


@pytest.mark.parametrize("claimed", [False, True])
def test_first_cleanup_at_87_minutes_preserves_the_existing_rescue(tmp_path, claimed):
    # The incident had multiple pools past the 75-minute base deadline,
    # with a live rescue when the server restarted. The first cleanup must
    # not close them early or reset their one-use rescue clock.
    old = Server(tmp_path, step=100)
    old.round_state["round_start_time"] = time.time() - 90 * 60
    old._persist_round_state()
    pool = old.train("p1", A, B, base_step=100)
    pool.update(weight_step=100, pinned_hf={"step": 100, "revision": "immutable", "repo": "model"})
    old._persist_pool_weight_step(pool)
    old.deliver(pool, A)
    with old.orch.store.transaction() as conn:
        conn.execute("UPDATE pools SET activated_at=? WHERE pool_id='p1'", (time.time() - 87 * 60,))
    assert old._open_rescue_seat(pool, "deadline", time.time() - 12 * 60)
    if claimed:
        assert old._take_rescue_seat(C, (), None) is pool

    new = restart(old, step=102)
    new._pool_cleanup_tick()
    saved = new.pools["p1"]
    assert not new.completed and saved["status"] == "training"
    assert saved["rescue"] == pool["rescue"] and saved["clients"] == pool["clients"]
    assert set(saved["deltas"]) == {A}
    if not claimed:
        assert new._take_rescue_seat(C, (), None) is saved
    new.deliver(saved, C)
    assert new._maybe_complete_pool(saved)


def test_restored_seat_observes_earlier_admin_end_until_cancelled(tmp_path):
    old = Server(tmp_path, step=100)
    pool = old.train("p1", A, B, base_step=100)
    pool.update(weight_step=100, pinned_hf={"step": 100, "revision": "immutable", "repo": "model"})
    old._persist_pool_weight_step(pool)
    old.deliver(pool, A)
    assert old._open_rescue_seat(pool, "deadline", time.time())
    old.round_state["force_end_at"] = time.time() + 600
    old._persist_round_state()

    new = restart(old, step=101)
    assert new._take_rescue_seat(C, (), None) is None
    assert new.pools["p1"]["rescue"]["open"]
    new.round_state.pop("force_end_at")
    assert new._take_rescue_seat(C, (), None) is new.pools["p1"]


def test_two_results_saved_before_restart_complete_on_first_cleanup(tmp_path):
    old = Server(tmp_path, step=100)
    old._persist_round_state()
    pool = old.train("p1", A, B, base_step=100)
    for client in (A, B):
        old.deliver(pool, client)
    new = restart(old, step=101)
    new._pool_cleanup_tick()
    assert [pool["pool_id"] for pool in new.completed] == ["p1"]


def test_pool_completing_at_restart_is_completed_again(tmp_path):
    """The row says completing while the cross-check runs; a restart there must not drop the deltas."""
    old = Server(tmp_path, step=100)
    old._persist_round_state()
    pool = old.train("p1", A, B, base_step=100)
    for client in (A, B):
        old.deliver(pool, client)
    old._persist_pool_status(pool, "completing")

    new = restart(old, step=101)
    assert new.pools["p1"]["status"] == "training"
    assert set(new.pools["p1"]["deltas"]) == {A, B}
    assert new.client_pool_map == {}
    new._pool_cleanup_tick()
    assert [p["pool_id"] for p in new.completed] == ["p1"]


def test_completing_duo_closed_with_one_delta_is_completed_again(tmp_path):
    old = Server(tmp_path, step=100)
    old._persist_round_state()
    pool = old.train("p1", A, B, base_step=100)
    old.deliver(pool, A)
    old._persist_pool_status(pool, "completing")

    new = restart(old, step=101)
    assert B not in new.client_pool_map
    new._pool_cleanup_tick()
    assert [p["pool_id"] for p in new.completed] == ["p1"]


def test_completing_pool_already_queued_is_not_restored_twice(tmp_path):
    old = Server(tmp_path, step=100)
    old._persist_round_state()
    pool = old.train("p1", A, B, base_step=100)
    for client in (A, B):
        old.deliver(pool, client)
    old._persist_pool_status(pool, "completing")
    old.orch.scheduling.enqueue_aggregation(
        {"pool_id": "p1", "deltas": [[path, 0.5] for path in pool["deltas"].values()]})

    new = restart(old, step=101)
    assert "p1" not in new.pools
    assert new.orch.scheduling.load_pools(statuses=("completing",)) == []


def test_restored_solo_pool_with_its_delta_completes_on_first_cleanup(tmp_path):
    old = Server(tmp_path, step=100)
    old._persist_round_state()
    old.deliver(old.train("p1", A, base_step=100), A)

    new = restart(old, step=101)
    new._pool_cleanup_tick()
    assert [p["pool_id"] for p in new.completed] == ["p1"]


@pytest.mark.parametrize("member_left", [False, True])
def test_slow_pool_keeps_its_longer_deadline_after_a_restart(tmp_path, member_left):
    """_activate_pool gives a very slow pool more than POOL_COMPLETE_S; a restart must not take it back."""
    old = Server(tmp_path, step=100)
    old._persist_round_state()
    pool = old.train("p1", A, B, base_step=100, complete_s=7600.0)
    if member_left:                 # saves the recovery record again
        pool["clients"].remove(B)
        old._after_member_left(pool, "released", time.time())

    new = restart(old, step=101)
    new.pools["p1"].pop("rescue", None)     # a seat has its own deadline
    new.pools["p1"]["activated_at"] = time.time() - 5000      # past POOL_COMPLETE_S (4500), inside 7600
    new._pool_cleanup_tick()

    assert "p1" in new.pools and new.client_pool_map[A] == "p1"


def test_missing_original_checkpoint_blocks_restored_claim(tmp_path):
    old = Server(tmp_path, step=100)
    old._persist_round_state()
    p = old.train("p1", A, B, base_step=100)
    p["weight_step"] = 100
    old._persist_pool_weight_step(p)
    old.deliver(p, A)
    new = restart(old, step=105)
    new.active_clients[B] -= 901
    new._pool_cleanup_tick()
    assert "rescue" not in new.pools["p1"]
    assert new._take_rescue_seat(C, (), None) is None


def test_member_that_already_delivered_is_free_for_another_pool(tmp_path):
    """Submitting releases the client; mapping it again would hand it the task it just finished."""
    old = Server(tmp_path, step=100)
    old._persist_round_state()
    old.deliver(old.train("p1", A, B), A)

    new = restart(old, step=100)

    assert set(new.pools["p1"]["deltas"]) == {A}
    assert new.client_pool_map == {B: "p1"}


def test_client_in_two_pools_is_mapped_to_the_one_it_is_training_in(tmp_path):
    old = Server(tmp_path, step=100)
    old._persist_round_state()
    old.deliver(old.train("p1", A, B), A)
    old.train("p2", A, C)

    assert restart(old, step=100).client_pool_map == {A: "p2", B: "p1", C: "p2"}


def _payload_ns(server: Server, hf_step: int) -> None:
    """What _build_task_payload reads besides the pool, with Hugging Face serving `hf_step`."""
    server.ns.update({
        "_WEIGHT_SNAPSHOTS": {}, "MODEL_SIZE": 16, "ENG_PARAMS": 0, "MODEL_CONFIG": {},
        "_build_hf_weights_metadata": lambda fmt, target_step=None: {"step": hf_step, "asked": target_step},
    })


def _hand_out(server: Server, pool: dict, client: str, hf_step: int) -> None:
    _payload_ns(server, hf_step)
    _hand_out_pinned(server, pool, client)


def _hand_out_pinned(server, pool, client):
    try: server._build_task_payload(pool, client)
    except (KeyError, NameError): pass      # the rest of the payload does not matter here


def test_delta_trained_before_the_restart_is_still_damped_by_its_age(tmp_path):
    old = Server(tmp_path, step=100)
    old._persist_round_state()
    pool = old.train("p1", A, B, base_step=100)
    _hand_out(old, pool, A, hf_step=84)

    new = restart(old, step=116)

    restored = new.pools["p1"]
    assert (restored["base_step"], restored["weight_step"]) == (100, 84)
    assert new.db["tasks"]["task_p1"]["baseStep"] == 100
    assert new._stale_pool_scale(restored["weight_step"], 116) == pytest.approx(0.5)


def test_weight_step_is_written_only_when_it_changes(tmp_path):
    srv = Server(tmp_path, step=100)
    pool = srv.train("p1", A, B, base_step=100)
    writes = []
    srv.ns["_persist_pool_weight_step"] = lambda p: writes.append(p["weight_step"])
    _hand_out(srv, pool, A, hf_step=84)
    _hand_out(srv, pool, B, hf_step=84)
    _hand_out(srv, pool, B, hf_step=90)
    assert writes == [84]
    _hand_out(srv, pool, B, hf_step=80)
    assert writes == [84, 80]


def test_database_written_by_the_previous_version_is_still_restored(tmp_path):
    old = Server(tmp_path, step=100)
    old._persist_round_state()
    old.train("p1", A, B, base_step=100)
    old.orch.store.close()
    with sqlite3.connect(tmp_path / "state.sqlite3") as conn:
        have = {r[1] for r in conn.execute("PRAGMA table_info(pools)")}
        for column in {"base_step", "weight_step", "recovery", "pinned_hf"} & have:
            conn.execute(f"ALTER TABLE pools DROP COLUMN {column}")
    conn.close()

    new = restart(old, step=103)

    assert new.restored is True
    assert new.pools["p1"].get("weight_step") is None
    assert new._stale_pool_scale(None, 103) == 1.0
