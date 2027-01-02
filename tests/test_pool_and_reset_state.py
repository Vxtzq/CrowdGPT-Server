"""Pool matching and reset state: who may share a pool, and what a reset must clear."""

import ast
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

from server_source import SERVER_PY as SERVER
TREE = ast.parse(SERVER.read_text(encoding="utf-8"))


def _function(name):
    for node in TREE.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            node.decorator_list = []
            return node
    raise AssertionError(f"{name} not found in server.py")


def _load(names, ns):
    module = ast.Module(body=[_function(n) for n in names], type_ignores=[])
    exec(compile(module, str(SERVER), "exec"), ns)
    return ns


def _sig(engram):
    return ("CUDA", 16, "fp32", "adamw", "ada", "4090", "8.9", engram)


class EngramPoolTest(unittest.TestCase):
    def setUp(self):
        self.ns = _load(("_pools_compatible", "_hw_signature"), {
            "POOL_BF16": "off", "client_hardware": {},
            "_gpu_arch_class": lambda g: "ada", "_gpu_card_class": lambda g: "4090",
        })

    def test_engram_and_no_engram_clients_do_not_share_a_pool(self):
        ok = self.ns["_pools_compatible"]
        self.assertTrue(ok(_sig(True), _sig(True)))
        self.assertTrue(ok(_sig(False), _sig(False)))
        self.assertFalse(ok(_sig(False), _sig(True)))
        self.assertFalse(ok(_sig(True), _sig(False)))

    def test_pools_saved_without_the_flag_count_as_engram_pools(self):
        ok = self.ns["_pools_compatible"]
        old = _sig(True)[:7]
        self.assertTrue(ok(_sig(True), old))
        self.assertFalse(ok(_sig(False), old))

    def test_signature_carries_the_engram_header(self):
        self.ns["client_hardware"].update({
            "ip:a": {"backend": "cuda", "bs": 16, "gpu": "RTX 4090", "engram": False},
            "ip:b": {"backend": "cuda", "bs": 16, "gpu": "RTX 4090"},
        })
        self.assertFalse(self.ns["_hw_signature"]("ip:a")[7])
        self.assertTrue(self.ns["_hw_signature"]("ip:b")[7])


class StarvedWaiterTest(unittest.TestCase):
    def setUp(self):
        self.now = time.time()
        self.ns = _load(("_starved_peer_waiting",), {
            "time": time, "MATCHMAKING": {"STARVED_ADMIT_S": 10}, "FL_CONFIG": {"IP_TIMEOUT_S": 900},
            "_WAITERS": {"ip:w": {"since": self.now - 100, "hw": _sig(True)}},
            "active_clients": {},
            "_pools_compatible": lambda a, b: True, "_pool_contains_same_actor": lambda p, k: False,
        })
        self.pool = {"clients": ["ip:a"], "hardware_sig": _sig(True)}

    def test_waiter_that_stopped_polling_does_not_hold_the_pool(self):
        self.ns["active_clients"]["ip:w"] = self.now - 2000
        self.assertFalse(self.ns["_starved_peer_waiting"](self.pool))

    def test_live_waiter_still_holds_the_pool(self):
        self.ns["active_clients"]["ip:w"] = self.now
        self.assertTrue(self.ns["_starved_peer_waiting"](self.pool))


class ResetClearsMomentumTest(unittest.TestCase):
    def test_reset_drops_outer_momentum(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        buffer = Path(scratch.name) / "outer_momentum.f32"
        buffer.write_bytes(b"prior gradient")
        outer = {"grad": object(), "momentum": None, "rounds": 3}
        round_tokens_file = Path(scratch.name) / "round_tokens.json"
        round_tokens_file.write_text("{}")
        round_tokens, round_weight = {"est": 1.0, "seen": 7}, {"applied": 0.6}
        ns = _load(("_reset_weights_to_init",), {
            "build_init_weights": lambda: "init",
            "torch": SimpleNamespace(manual_seed=lambda seed: None, randn=lambda n: _Scalable()),
            "ENG_PARAMS": 4, "loss_ratchet_state": {}, "_save_loss_state": lambda: None,
            "_WN_CACHE": {}, "_OUTER": outer, "OUTER_MOMENTUM_FILE": buffer,
            "os": __import__("os"), "log": __import__("logging").getLogger(__name__),
            "TARGET_TOKENS_PER_ROUND": 4_000_000, "_ROUND_TOKENS": round_tokens,
            "_ROUND_WEIGHT": round_weight, "_ROUND_TOKENS_FILE": round_tokens_file,
        })
        ns["_reset_weights_to_init"]()
        self.assertIsNone(outer["grad"])
        self.assertEqual(outer["rounds"], 0)
        self.assertFalse(buffer.exists())
        # the round's token estimate and spent weight start over with the weights
        self.assertEqual(round_tokens, {"est": 4_000_000.0, "seen": 0})
        self.assertEqual(round_weight["applied"], 0.0)
        self.assertFalse(round_tokens_file.exists())

    def test_reload_drops_outer_momentum(self):
        source = ast.unparse(_function("reload_checkpoint"))
        self.assertIn("_OUTER.update(grad=None, rounds=0)", source)

    def test_reset_engram_init_matches_initialize_model_for_v16_and_v17(self):
        class _Vec:
            def __init__(self, vals):
                self.vals = list(vals)

            def __mul__(self, scale):
                return _Vec([v * scale for v in self.vals])

            def float(self):
                return self

        class _DetTorch:
            def __init__(self):
                self.seed = None

            def manual_seed(self, seed):
                self.seed = seed

            def randn(self, n):
                # Deterministic draw depending on seed so seed mismatches are caught too.
                return _Vec([float((self.seed or 0) + i + 1) for i in range(n)])

        for label, cfg, expected_std in (
            ("v1.6", {"architecture": "SotaGPT"}, 0.02),
            ("v1.7", {"architecture": "CrowdV17", "modelVersion": "v1.7"}, 0.01),
        ):
            with self.subTest(model=label):
                scratch = tempfile.TemporaryDirectory()
                self.addCleanup(scratch.cleanup)
                fake_torch = _DetTorch()
                ns = _load(("_is_v17_config", "initialize_model", "_reset_weights_to_init"), {
                    "Optional": __import__("typing").Optional,
                    "MODEL_CONFIG": cfg,
                    "MODEL_SIZE": 8,
                    "ENG_PARAMS": 4,
                    "INIT_MODE": "ln_identity",
                    "build_init_weights": lambda ft=fake_torch: (ft.manual_seed(42), "init")[1],
                    "flat_norm": lambda w: 1.0,
                    "expected_init_norm": lambda c: 1.0,
                    "torch": fake_torch,
                    "loss_ratchet_state": {},
                    "_save_loss_state": lambda: None,
                    "_WN_CACHE": {},
                    "_OUTER": {"grad": None, "rounds": 0},
                    "OUTER_MOMENTUM_FILE": Path(scratch.name) / "outer_momentum.f32",
                    "os": __import__("os"),
                    "log": __import__("logging").getLogger(__name__),
                    "TARGET_TOKENS_PER_ROUND": 4_000_000,
                    "_ROUND_TOKENS": {"est": 1.0, "seen": 0},
                    "_ROUND_WEIGHT": {"applied": 0.0},
                    "_ROUND_TOKENS_FILE": Path(scratch.name) / "round_tokens.json",
                })
                ns["initialize_model"]()
                startup_engram = ns["global_engram_weights"].vals
                ns["global_engram_weights"] = None
                fake_torch.seed = None
                ns["_reset_weights_to_init"]()
                reset_engram = ns["global_engram_weights"].vals
                expected = [(43 + i + 1) * expected_std for i in range(4)]
                self.assertEqual(startup_engram, expected)
                self.assertEqual(reset_engram, startup_engram)


class _Scalable:
    def __mul__(self, other):
        return self

    def float(self):
        return self


class BanFreesPoolSeatTest(unittest.TestCase):
    def test_banned_user_leaves_forming_pools(self):
        removed, joined = [], []
        pools = {
            "solo": {"status": "forming", "clients": ["user:u1"], "deltas": {}},
            "pair": {"status": "forming", "clients": ["user:u2", "user:u1"], "deltas": {}},
            "busy": {"status": "training", "clients": ["user:u3"], "deltas": {}},
        }
        ns = {
            "time": time, "datetime": __import__("datetime").datetime,
            "timezone": __import__("datetime").timezone,
            "HTTPException": Exception, "Request": object,
            "_admin_ok": lambda s: True, "_admin_secret": lambda r, s: s,
            "users_lock": threading.Lock(), "user_countries_lock": threading.Lock(),
            "shard_lock": threading.Lock(), "pool_lock": threading.Lock(),
            "users_db": {"users": {"u1": {"username": "mallory"}}, "tokens": {}},
            "user_countries": {}, "banned_users": {}, "banned_client_keys": {},
            "save_users_db": lambda: None, "ban_subnet": lambda *a: None,
            "round_state": {"pending_deltas": []}, "_delta_metadata": lambda p: None,
            "pools": pools, "client_pool_map": {"user:u1": "pair", "user:u2": "pair"},
            "_user_id_from_key": lambda k: k.split(":", 1)[1],
            "_persist_pool_removed": removed.append,
            "_persist_pool_join": lambda pool, c: joined.append(c),
            "PUB": SimpleNamespace(event=lambda *a, **k: None, who=lambda u: u),
            "log": SimpleNamespace(warning=lambda *a, **k: None),
        }
        _load(("admin_ban_user",), ns)
        ns["admin_ban_user"](secret="ok", user_id="u1")
        self.assertNotIn("solo", pools)
        self.assertEqual(removed, ["solo"])
        self.assertEqual(pools["pair"]["clients"], ["user:u2"])
        self.assertEqual(joined, ["user:u2"])
        self.assertEqual(ns["client_pool_map"], {"user:u2": "pair"})
        self.assertEqual(pools["busy"]["clients"], ["user:u3"])


class PoolRemovalPersistenceTest(unittest.TestCase):
    def _make_orch(self):
        from crowdgpt_server.orchestrator.scheduling import SchedulingService
        from crowdgpt_server.orchestrator.state import StateStore

        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        store = StateStore(Path(scratch.name) / "state.sqlite3")
        self.addCleanup(store.close)
        return SimpleNamespace(scheduling=SchedulingService(store))

    def test_duplicate_actor_dissolve_persists_pool_removal(self):
        now = time.time()
        cases = (
            ("same_user", "dup-user", ["user:u1:dev:a", "user:u1:dev:b"],
             lambda k: k.split(":")[1] if k.startswith("user:") else None,
             lambda k: "10.0.0.1" if k.endswith(":a") else "10.0.0.2"),
            ("same_ip", "dup-ip", ["ip:203.0.113.5", "user:u2"],
             lambda k: k.split(":")[1] if k.startswith("user:") else None,
             lambda k: "203.0.113.5"),
        )
        for label, pid, clients, uid_fn, ip_fn in cases:
            with self.subTest(case=label):
                orch = self._make_orch()
                orch.scheduling.save_round(1, state="open", started_at=now - 10)
                orch.scheduling.create_pool(pid, 1, clients[0], _sig(True), status="forming", created_at=now - 5)
                orch.scheduling.join_pool(pid, clients[1], 1)
                self.assertEqual([p.pool_id for p in orch.scheduling.load_pools(round_no=1)], [pid])

                pools = {
                    pid: {
                        "pool_id": pid,
                        "status": "forming",
                        "clients": list(clients),
                        "hardware_sig": _sig(True),
                        "created_at": now - 5,
                        "deltas": {},
                    }
                }
                client_pool_map = {c: pid for c in clients}
                ns = _load(("_persist_pool_removed", "_pool_cleanup_tick"), {
                    "time": time,
                    "pool_lock": threading.Lock(),
                    "pools": pools,
                    "client_pool_map": client_pool_map,
                    "active_clients": {c: now for c in clients},
                    "FL_CONFIG": {"IP_TIMEOUT_S": 900},
                    "MATCHMAKING": {"FORMING_TIMEOUT_S": 60, "BF16_SOLO_DISSOLVE_S": 60, "FP32_SOLO_DISSOLVE_S": 60},
                    "_user_id_from_key": uid_fn,
                    "_client_ip_for": ip_fn,
                    "_activate_pool": lambda p: self.fail("duplicate-actor pool must not activate"),
                    "_spawn_pool_completion": lambda p: self.fail("forming pool must not complete"),
                    "ORCH": orch,
                    "log": SimpleNamespace(info=lambda *a, **k: None, warning=lambda *a, **k: None),
                })

                ns["_pool_cleanup_tick"]()

                self.assertNotIn(pid, pools)
                self.assertEqual(client_pool_map, {})
                self.assertEqual(orch.scheduling.load_pools(round_no=1), [])

    def test_round_watchdog_drop_persists_pool_removal(self):
        class _StopWatchdog(BaseException):
            pass

        now = time.time()
        orch = self._make_orch()
        orch.scheduling.save_round(1, state="open", started_at=now - 7200)
        orch.scheduling.create_pool("p-form", 1, "user:u1", _sig(True), status="forming", created_at=now - 30)
        orch.scheduling.create_pool("p-empty-train", 1, "user:u2", _sig(True), status="training", created_at=now - 60)

        pools = {
            "p-form": {"pool_id": "p-form", "status": "forming", "clients": ["user:u1"], "deltas": {}},
            "p-empty-train": {"pool_id": "p-empty-train", "status": "training", "clients": ["user:u2"], "deltas": {}},
        }
        client_pool_map = {"user:u1": "p-form", "user:u2": "p-empty-train"}
        sleeps = []

        def fake_sleep(_s):
            sleeps.append(_s)
            if len(sleeps) > 1:
                raise _StopWatchdog()

        ns = _load(("_persist_pool_removed", "round_watchdog"), {
            "os": __import__("os"),
            "time": SimpleNamespace(time=lambda: now, sleep=fake_sleep),
            "shard_lock": threading.Lock(),
            "pool_lock": threading.Lock(),
            "round_state": {
                "current_round": 1,
                "round_start_time": now - 7200,
                "round_duration_hours": 1.0,
                "participating_clients": {},
                "is_aggregating": False,
                "force_end_at": None,
                "aggregations_this_round": 0,
                "last_aggregation_time": 0.0,
            },
            "ROUND_CONFIG": {"ULTIMATUM_THRESHOLD": 0.9, "ULTIMATUM_TIMEOUT_MIN": 10},
            "FL_CONFIG": {"IP_TIMEOUT_S": 900},
            "active_clients": {},
            "pools": pools,
            "client_pool_map": client_pool_map,
            "ready_pools": [],
            "CROWDGPT_AGG_MODE": "online",
            "_ROUND_TOKENS": {"seen": 0, "est": 1000.0},
            "_ROUND_WEIGHT": {"applied": 0.0},
            "ONLINE_STEP_TOKENS": 0,
            "ROUND_WEIGHT_BUDGET": 1.0,
            "TARGET_TOKENS_PER_ROUND": 1000.0,
            "global_step": 0,
            "HF_ENABLED": False,
            "ORCH": orch,
            "_note_pool_end": lambda *a, **k: None,
            "_complete_pool_sync": lambda p: None,
            "_persist_round_state": lambda: None,
            "_pub_round_end": lambda *a, **k: None,
            "update_and_save_status": lambda **k: None,
            "log": SimpleNamespace(info=lambda *a, **k: None, warning=lambda *a, **k: None, error=lambda *a, **k: None),
        })

        with self.assertRaises(_StopWatchdog):
            ns["round_watchdog"]()

        self.assertEqual(pools, {})
        self.assertEqual(client_pool_map, {})
        self.assertEqual(orch.scheduling.load_pools(round_no=1), [])

    def test_admin_reset_run_clears_waiters_and_open_active_uploads(self):
        import shutil
        with tempfile.TemporaryDirectory() as tmp:
            up_open = Path(tmp) / "up_open"; up_open.mkdir()
            up_fin = Path(tmp) / "up_fin"; up_fin.mkdir()

            ns = _load(("admin_reset_run",), {
                "Request": object, "HTTPException": Exception,
                "time": time, "shutil": shutil,
                "_admin_ok": lambda s: True, "_admin_secret": lambda r, s="": s,
                "_apply_lock": threading.Lock(), "pool_lock": threading.Lock(),
                "shard_lock": threading.RLock(), "weights_lock": threading.RLock(),
                "uploads_lock": threading.RLock(),
                "round_state": {"is_aggregating": False, "current_round": 5},
                "_reset_weights_to_init": lambda: None,
                "pools": {"p1": {}}, "client_pool_map": {"user:u1": "p1"}, "ready_pools": [{}],
                "_online_agg_queue": [{}], "_inflight_agg_deltas": {"x": 1},
                "task_tickets": {"t1": {}}, "tickets_by_task": {"t1": {}},
                "db": {"tasks": {"t1": {}}},
                "_WAITERS": {"user:u1": {"since": 1.0, "hw": _sig(True)}},
                "_STREAM_STEP": {"user:u1": 10},
                "_active_uploads": {
                    "a" * 32: {"dir": str(up_open), "status": "open"},
                    "b" * 32: {"dir": str(up_fin), "status": "finalizing"},
                },
                "save_latest_checkpoint": lambda: None,
                "update_and_save_status": lambda **k: None,
                "global_step": 0, "users_db": {"users": {}},
                "log": SimpleNamespace(info=lambda *a, **k: None, warning=lambda *a, **k: None),
            })

            res = ns["admin_reset_run"](secret="ok", dataset=0, pools_and_round=1, push=0)

            self.assertTrue(res["ok"])
            self.assertEqual(ns["_WAITERS"], {})
            self.assertEqual(ns["_STREAM_STEP"], {})
            self.assertEqual(list(ns["_active_uploads"].keys()), ["b" * 32])
            self.assertFalse(up_open.exists())
            self.assertTrue(up_fin.exists())


if __name__ == "__main__":
    unittest.main()
