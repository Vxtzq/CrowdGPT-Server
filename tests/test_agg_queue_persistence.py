"""Pools that passed the cross-check and wait for an online aggregation survive a restart."""
from __future__ import annotations

import ast
import asyncio
import builtins
import logging
import os
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional
from unittest import mock

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from orchestrator import Orchestrator  # noqa: E402

TREE = ast.parse((ROOT / "server.py").read_text(encoding="utf-8"))
FUNCS = ("_protect_agg_deltas", "_release_agg_deltas", "_persist_agg_queued", "_persist_agg_started",
         "_persist_agg_finished", "_restore_agg_queue", "_clear_pending_deltas",
         "_drain_online_agg_queue", "_drain_restored_agg_queue", "_complete_pool_sync")


class Server:
    """The queue functions of server.py on a real SQLite store, with the aggregation itself faked.

    Opening a second Server on the same directory is a restart: everything in memory is new.
    """

    def __init__(self, base: Path, *, step: int = 100, max_batch: int = 8, apply=None):
        self.deltas = base / "pending_deltas"
        self.deltas.mkdir(exist_ok=True)
        self.orch = Orchestrator.open(base / "state.sqlite3", identity_path=base / "node.pem")
        self.applied: list = []
        self.ns = {
            "os": os, "time": time, "threading": threading, "Path": Path,
            "Dict": Dict, "List": List, "Optional": Optional,
            "log": logging.getLogger("test_agg_queue"),
            "ORCH": self.orch, "DELTA_TEMP_DIR": self.deltas, "global_step": step,
            "pool_lock": threading.Lock(), "_apply_lock": threading.Lock(),
            "pools": {}, "ready_pools": [], "client_pool_map": {},
            "_inflight_agg_deltas": {}, "_online_agg_queue": [],
            "ONLINE_AGG_MAX_BATCH": max_batch, "CROWDGPT_AGG_MODE": "online",
            "CROSS_CHECK": {"TARGET_BATCH_SIZE": 2}, "POWER": {"SOLO_WEIGHT": 0.5},
            "POWER_POOL_ID": "power_solo", "MODEL_SIZE": 16,
            "PUB": SimpleNamespace(event=lambda *a, **k: None),
            "_persist_pool_status": lambda *a, **k: None,
            "_persist_pool_removed": lambda *a, **k: None,
            "_pub_pool_result": lambda *a, **k: None,
            "_run_pool_cross_check": lambda p: [(d, 1.0 / len(p["deltas"])) for d in p["deltas"].values()],
            "_pool_delta_stats": lambda s: {"tokens": 1000, "optimizerSteps": 10},
            "_any_sparse": lambda s: True,
            "_wait_no_serving": lambda: None,
            "apply_round_aggregation": apply or self._apply,
        }
        found = {n.name for n in TREE.body if isinstance(n, ast.FunctionDef)}
        missing = [f for f in FUNCS if f not in found]
        assert not missing, f"server.py does not define {missing}"
        body = [n for n in TREE.body if isinstance(n, ast.FunctionDef) and n.name in FUNCS]
        exec(compile(ast.Module(body, []), "server.py", "exec"), self.ns)

    def _apply(self, batch):
        self.applied.append([e["pool_id"] for e in batch])
        for entry in batch:
            for path, _weight in entry["deltas"]:
                os.remove(path)

    @property
    def queue(self):
        return self.ns["_online_agg_queue"]

    def pool(self, pid: str, *, weight_step: int = 95, power: bool = False) -> dict:
        paths = {}
        for client in (("a",) if power else ("a", "b")):
            path = self.deltas / f"delta_{pid}_{client}.bin"
            path.write_bytes(b"delta")
            paths[client] = str(path)
        return {"pool_id": pid, "chunk_idx": 7, "clients": list(paths), "deltas": paths,
                "target_steps": 500, "weight_step": weight_step, "hardware_sig": ("CUDA", 4),
                "power": power}

    def finish_behind_a_running_batch(self, *pools) -> list:
        """Complete pools while another aggregation holds _apply_lock, so they only get queued."""
        self.ns["_apply_lock"].acquire()
        threads = []
        for pool in pools:
            expected = len(self.queue) + 1
            t = threading.Thread(target=self.ns["_complete_pool_sync"], args=(pool,), daemon=True)
            t.start(); threads.append(t)
            deadline = time.time() + 5
            while len(self.queue) < expected and time.time() < deadline:
                time.sleep(0.005)
            assert len(self.queue) == expected
        return threads

    def stored(self, state: str) -> list:
        return [e["pool_id"] for e in self.orch.scheduling.load_aggregation_queue(state)]


@pytest.fixture
def boot(tmp_path):
    servers = []

    def _boot(**kw):
        servers.append(Server(tmp_path, **kw))
        return servers[-1]

    yield _boot
    for s in servers:
        s.orch.close()


def test_waiting_pools_are_applied_after_a_restart(boot):
    before = boot()
    before.finish_behind_a_running_batch(before.pool("p1"), before.pool("p2"), before.pool("p3"))

    after = boot()
    assert after.ns["_restore_agg_queue"]() == 3
    after.ns["_drain_online_agg_queue"]()

    assert after.applied == [["p1", "p2", "p3"]]
    assert after.queue == [] and after.ns["_inflight_agg_deltas"] == {}


def test_restored_entry_is_the_entry_that_was_queued(boot):
    before = boot()
    before.finish_behind_a_running_batch(before.pool("p1", weight_step=88))
    queued = before.queue[0]

    after = boot()
    after.ns["_restore_agg_queue"]()

    restored = after.queue[0]
    assert restored["weight_step"] == 88 and restored["target_bs"] == 2
    assert [tuple(d) for d in restored.pop("deltas")] == [tuple(d) for d in queued["deltas"]]
    assert restored == {k: v for k, v in queued.items() if k != "deltas"}


def test_pool_target_bs_prefers_strict_target_batch_size_over_hardware_bucket(boot):
    # A 48 GB GPU reports a large hardware batch bucket (e.g. 16), but strict mode
    # (TARGET_BATCH_SIZE > 0) forces every pool member to train at TARGET_BATCH_SIZE.
    srv = boot()
    duo = srv.pool("p_big")
    duo["hardware_sig"] = ("CUDA", 16)
    solo = srv.pool("u_big", power=True)
    solo["hardware_sig"] = ("CUDA", 32)

    srv.finish_behind_a_running_batch(duo, solo)

    assert [e["target_bs"] for e in srv.queue] == [2, 2]


def test_pool_target_bs_uses_hardware_bucket_only_in_per_client_bs_mode(boot):
    srv = boot()
    srv.ns["CROSS_CHECK"] = {"TARGET_BATCH_SIZE": 0}
    with_sig = srv.pool("p_per_client")
    with_sig["hardware_sig"] = ("CUDA", 8)
    without_sig = srv.pool("p_no_sig")
    without_sig["hardware_sig"] = None

    srv.finish_behind_a_running_batch(with_sig, without_sig)

    assert [e["target_bs"] for e in srv.queue] == [8, 0]


def test_applied_pools_are_not_applied_again(boot):
    before = boot()
    before.ns["_complete_pool_sync"](before.pool("p1"))
    assert before.applied == [["p1"]]

    after = boot()
    assert after.ns["_restore_agg_queue"]() == 0
    assert after.queue == []


def test_batch_cut_short_by_the_restart_is_not_applied_twice(boot, tmp_path):
    # The weights saved on shutdown may already hold part of the running batch.
    running, release = threading.Event(), threading.Event()

    def apply(batch):
        running.set()
        release.wait(5)

    before = boot(max_batch=2, apply=apply)
    threads = before.finish_behind_a_running_batch(
        before.pool("p1"), before.pool("p2"), before.pool("p3"))
    before.ns["_apply_lock"].release()
    assert running.wait(5)
    try:
        after = boot()
        assert after.ns["_restore_agg_queue"]() == 1
        assert [e["pool_id"] for e in after.queue] == ["p3"]
        assert after.stored("applying") == [], "the interrupted batch must not be kept for the next boot"
    finally:
        release.set()
        for t in threads:
            t.join(5)


def test_failed_batch_is_not_kept(boot):
    def apply(batch):
        raise RuntimeError("simulated aggregation failure")

    before = boot(apply=apply)
    before.ns["_complete_pool_sync"](before.pool("p1"))
    assert before.stored("queued") == [] and before.stored("applying") == []


def test_power_pools_share_an_id_and_are_both_kept(boot):
    before = boot()
    before.finish_behind_a_running_batch(before.pool("u1", power=True), before.pool("u2", power=True))

    after = boot()
    assert after.ns["_restore_agg_queue"]() == 2
    assert [e["pool_id"] for e in after.queue] == ["power_solo", "power_solo"]
    assert after.queue[0]["deltas"] != after.queue[1]["deltas"]


def test_pool_whose_delta_is_gone_is_dropped(boot):
    before = boot()
    lost = before.pool("lost")
    before.finish_behind_a_running_batch(lost, before.pool("p2"))
    os.remove(lost["deltas"]["b"])

    after = boot()
    assert after.ns["_restore_agg_queue"]() == 1
    assert [e["pool_id"] for e in after.queue] == ["p2"]
    assert after.stored("queued") == ["p2"]


def test_pool_trained_on_weights_newer_than_the_model_is_dropped(boot):
    # After an admin reset or a reload of an older checkpoint the queued deltas belong to another model.
    before = boot(step=100)
    before.finish_behind_a_running_batch(before.pool("old_run", weight_step=95))

    after = boot(step=0)
    assert after.ns["_restore_agg_queue"]() == 0
    assert after.stored("queued") == []


def test_clearing_pending_deltas_at_boot_keeps_the_restored_ones(boot):
    before = boot()
    waiting = before.pool("p1")
    before.finish_behind_a_running_batch(waiting)
    orphan = before.deltas / "delta_orphan.bin"
    orphan.write_bytes(b"x")

    after = boot()
    after.ns["_restore_agg_queue"]()
    after.ns["_clear_pending_deltas"]()

    assert not orphan.exists()
    assert all(os.path.exists(p) for p in waiting["deltas"].values())


def test_without_the_orchestrator_the_queue_still_works(boot):
    server = boot()
    server.ns["ORCH"] = None
    server.ns["_complete_pool_sync"](server.pool("p1"))
    assert server.applied == [["p1"]]
    assert server.ns["_restore_agg_queue"]() == 0


def test_boot_that_cannot_restore_the_round_still_applies_the_waiting_pools(boot):
    # Such a boot starts a new round and deletes every pending delta it does not know about.
    before = boot()
    before.finish_behind_a_running_batch(before.pool("p1"), before.pool("p2"))

    after = boot()
    startup = next(n for n in TREE.body if isinstance(n, ast.AsyncFunctionDef) and n.name == "startup")
    startup.decorator_list = []
    for name in {n.id for n in ast.walk(startup) if isinstance(n, ast.Name)}:
        if name not in after.ns and not hasattr(builtins, name):
            after.ns[name] = mock.MagicMock(name=name)
    after.ns["_restore_orchestrator_state"] = lambda: False
    exec(compile(ast.Module([startup], []), "server.py", "exec"), after.ns)
    asyncio.run(after.ns["startup"]())

    deadline = time.time() + 5
    while not after.applied and time.time() < deadline:
        time.sleep(0.01)
    assert after.applied == [["p1", "p2"]]
