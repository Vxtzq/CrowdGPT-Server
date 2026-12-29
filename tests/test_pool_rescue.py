"""A pool of two that loses a member reopens the empty seat instead of discarding the delta
that was delivered (rescue seat)."""

import ast
import json
import logging
import math
import time
import unittest
from pathlib import Path
from typing import Optional, Tuple

from server_source import SERVER_PY as SERVER
SOURCE = SERVER.read_text(encoding="utf-8")
TREE = ast.parse(SOURCE)

LOG = logging.getLogger("test_pool_rescue")
LOG.addHandler(logging.NullHandler())


def _load(names, ns):
    body = []
    for node in TREE.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in names:
            node.decorator_list = []
            body.append(node)
    exec(compile(ast.Module(body=body, type_ignores=[]), str(SERVER), "exec"), ns)
    missing = [n for n in names if n not in ns]
    if missing:
        raise KeyError(f"not defined in server.py: {missing}")
    return ns


class _Pub:
    def __init__(self):
        self.events = []

    def event(self, name, **kw):
        self.events.append((name, kw))


def _ns(**over):
    ns = {
        "time": time, "math": math, "log": LOG, "Optional": Optional, "Tuple": Tuple,
        "MATCHMAKING": {"POOL_SIZE": 2, "POOL_COMPLETE_S": 4500, "RESCUE_ENABLED": True,
                        "RESCUE_MIN_LEFT_S": 900, "RESCUE_DL_MARGIN_S": 300},
        "ROUND_END_MARGIN_S": 300,
        "CROWDGPT_MAX_STALE_STEPS": 64,
        "global_step": 100,
        "_round_time_left_s": lambda: 7200.0,
        "PUB": _Pub(), "_persist_rescue": lambda pool: True,
        "_persist_pool_weight_step": lambda pool: None,
    }
    ns.update(over)
    return ns


def _pool(**over):
    p = {"pool_id": "p1", "status": "training", "base_step": 100, "round": 7,
         "clients": ["a"], "deltas": {}}
    p.update(over)
    return p


OPEN = ("_rescue_deadline", "_open_rescue_seat")


class AsyncPeerTests(unittest.TestCase):
    def test_starts_with_immutable_base_and_leaves_old_clients_waiting(self):
        calls = []
        pin = {"revision": "immutable", "step": 98}
        ns = _load(("_maybe_start_async_peer",), _ns(
            ASYNC_PEER=True,
            MODEL_VERSION="v1.7",
            CROSS_CHECK={"ENABLED": True, "TARGET_BATCH_SIZE": 2},
            client_hardware={"a": {"supports_async_peer": True}},
            _build_hf_weights_metadata=lambda *args, **kwargs: pin,
            _activate_pool=lambda pool, **kwargs: calls.append((pool, kwargs)),
        ))
        first = _pool(status="forming")
        ns["_maybe_start_async_peer"](first, "a")
        self.assertEqual(len(calls), 1)
        self.assertIs(calls[0][1]["async_pin"], pin)
        self.assertGreater(calls[0][1]["async_deadline"], time.time())

        ns["client_hardware"].clear()
        ns["_maybe_start_async_peer"](first, "a")
        self.assertEqual(len(calls), 1)

    def test_first_submission_waits_for_second(self):
        ns = _load(("_maybe_complete_pool",), _ns())
        pool = _pool(rescue={"deadline": time.time() + 10}, deltas={"a": "first"})
        self.assertFalse(ns["_maybe_complete_pool"](pool))
        pool["deltas"]["b"] = "second"
        self.assertTrue(ns["_maybe_complete_pool"](pool))

    def test_flexible_submission_requires_matching_windows_and_total(self):
        ns = _load(("_matches_flexible_microbatch",), _ns())
        matches = ns["_matches_flexible_microbatch"]
        task = dict(targetBatchSize=2, targetAccumSteps=8, targetLocalSteps=18, targetSeed=17)
        body = dict(actualBatchSize=4, accum=4, actualSteps=9,
                    localSteps=9, optimizerSteps=3, actualSeed=17)
        self.assertTrue(matches(task, body))
        for key, value in (("accum", 8), ("actualSteps", 18), ("optimizerSteps", 2), ("actualSeed", 18)):
            self.assertFalse(matches(task, {**body, key: value}))


class OpenSeatTests(unittest.TestCase):
    def test_opens_seat_with_deadline_capped_by_pool_window(self):
        ns = _load(OPEN, _ns())
        pool = _pool()
        self.assertTrue(ns["_open_rescue_seat"](pool, "silent", 1000.0))
        r = pool["rescue"]
        self.assertEqual(r["deadline"], 1000.0 + 4500)
        self.assertIs(r["open"], True)
        self.assertIsNone(r["by"])
        self.assertEqual(r["reason"], "silent")
        self.assertEqual(r["opened_at"], 1000.0)
        self.assertEqual(ns["PUB"].events,
                         [("pool_rescue", {"pool": "p1", "state": "opened", "reason": "silent"})])
        json.dumps(pool)

    def test_deadline_capped_by_round_end(self):
        ns = _load(OPEN, _ns(_round_time_left_s=lambda: 2000.0))
        pool = _pool()
        self.assertTrue(ns["_open_rescue_seat"](pool, "deadline", 1000.0))
        self.assertEqual(pool["rescue"]["deadline"], 1000.0 + 2000 - 300)

    def test_unconfigured_round_uses_pool_window(self):
        ns = _load(OPEN, _ns(_round_time_left_s=lambda: float("inf")))
        pool = _pool()
        self.assertTrue(ns["_open_rescue_seat"](pool, "silent", 1000.0))
        self.assertEqual(pool["rescue"]["deadline"], 1000.0 + 4500)
        json.dumps(pool, allow_nan=False)

    def _assert_refused(self, ns, pool, had_rescue=False):
        before = dict(pool)
        self.assertFalse(ns["_open_rescue_seat"](pool, "silent", 1000.0))
        self.assertEqual(pool, before)
        if not had_rescue:
            self.assertNotIn("rescue", pool)
        self.assertEqual(ns["PUB"].events, [])

    def test_refuses_when_disabled(self):
        ns = _ns()
        ns["MATCHMAKING"]["RESCUE_ENABLED"] = False
        self._assert_refused(_load(OPEN, ns), _pool())

    def test_refuses_power_pool(self):
        self._assert_refused(_load(OPEN, _ns()), _pool(power=True))

    def test_refuses_second_rescue(self):
        old = {"reason": "silent", "opened_at": 1.0, "deadline": 2.0, "open": False,
               "by": "c", "taken_at": 1.5}
        self._assert_refused(_load(OPEN, _ns()), _pool(rescue=old), had_rescue=True)

    def test_refuses_little_round_left(self):
        self._assert_refused(_load(OPEN, _ns(_round_time_left_s=lambda: 300 + 899)), _pool())

    def test_refuses_stale_base(self):
        self._assert_refused(_load(OPEN, _ns(global_step=133)), _pool(base_step=100))

    def test_base_at_the_limit_is_fine(self):
        ns = _load(OPEN, _ns(global_step=132))
        self.assertTrue(ns["_open_rescue_seat"](_pool(base_step=100), "silent", 1000.0))


class CompletionRuleTests(unittest.TestCase):
    def _ns(self):
        return _load(("_maybe_complete_pool", *OPEN), _ns())

    def test_complete_rule_without_rescue_unchanged(self):
        ns, now = self._ns(), time.time()
        pool = _pool(clients=["a", "b"], deltas={"a": "pa"}, activated_at=now - 100)
        self.assertFalse(ns["_maybe_complete_pool"](pool))
        self.assertEqual(pool["status"], "training")
        pool = _pool(clients=["a", "b"], deltas={"a": "pa", "b": "pb"}, activated_at=now - 100)
        self.assertTrue(ns["_maybe_complete_pool"](pool))
        self.assertEqual(pool["status"], "completing")
        pool = _pool(clients=["a", "b"], deltas={"a": "pa"}, activated_at=now - 5000)
        self.assertFalse(ns["_maybe_complete_pool"](pool))
        self.assertEqual(pool["rescue"]["reason"], "deadline")
        self.assertEqual(pool["status"], "training")

    def test_deadline_reached_without_enough_round_time(self):
        ns = self._ns()
        ns["_round_time_left_s"] = lambda: 60
        pool = _pool(clients=["a", "b"], deltas={"a": "pa"}, activated_at=time.time() - 5000)
        self.assertTrue(ns["_maybe_complete_pool"](pool))
        self.assertNotIn("rescue", pool)
        self.assertEqual(pool["closed_by"], "deadline")

    def _rescued(self, deltas, deadline, clients=("a", "b", "c")):
        return _pool(clients=list(clients), deltas=deltas, activated_at=time.time() - 5000,
                     rescue={"reason": "deadline", "opened_at": 0.0, "deadline": deadline,
                             "open": False, "by": "c", "taken_at": 1.0})

    def test_complete_rule_with_rescue(self):
        ns, now = self._ns(), time.time()
        pool = self._rescued({"a": "pa"}, now + 600)
        self.assertFalse(ns["_maybe_complete_pool"](pool))
        self.assertEqual(pool["status"], "training")
        pool = self._rescued({"a": "pa", "c": "pc"}, now + 600)
        self.assertTrue(ns["_maybe_complete_pool"](pool))
        self.assertEqual(pool["status"], "completing")
        pool = self._rescued({"a": "pa"}, now - 1)
        self.assertTrue(ns["_maybe_complete_pool"](pool))
        pool = self._rescued({}, now - 1)
        self.assertFalse(ns["_maybe_complete_pool"](pool))

    def test_open_seat_does_not_close_on_the_one_delta_left(self):
        # Silent case: only the member that delivered is left in clients.  The old rule
        # (deltas >= clients) would close it at once and discard the delta.
        ns, now = self._ns(), time.time()
        pool = self._rescued({"a": "pa"}, now + 600, clients=("a",))
        pool["rescue"]["open"] = True
        self.assertFalse(ns["_maybe_complete_pool"](pool))



import sys
import threading

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_pool_stability_and_matchmaking as _mm_tests  # noqa: E402

A, B, C = "user:aaa:dev:x", "user:bbb:dev:y", "user:ccc:dev:y"
TAKE = ("_measured_tok_s", "_rescue_seat_fits", "_take_rescue_seat", "_pools_compatible", "_norm_opt",
        "_client_opt_caps", "_pool_contains_same_actor", "_user_id_from_key", "_client_ip_for",
        "_hw_signature", "_gpu_arch_class", "_gpu_card_class")


def _hw(ip, backend="CUDA", tok_s=800.0, can_8bit=True, optim="adamw8bit"):
    return {"backend": backend, "bs": 2, "autocast": "fp32", "optim": optim,
            "optim_can_fp32": True, "optim_can_8bit": can_8bit, "gpu": "GTX 1080 Ti",
            "compute_cap": "sm_61", "engram": True, "client_ip": ip, "tok_s": tok_s}


class TakeSeatTests(unittest.TestCase):
    def setUp(self):
        self.now = time.time()
        ns = _ns(pools={}, client_pool_map={}, client_hardware={},
                 round_state={"current_round": 7}, CROSS_CHECK={"TARGET_BATCH_SIZE": 2},
                 MODEL_CONFIG={"maxSeqLen": 2048}, POOL_BF16="arch", ORCH=None,
                 LEGACY_CLIENT_LR=1e-4,
                 _persist_pool_join=lambda p, c: None, _persist_pool_removed=lambda pid: None,
                 _clear_waiting=lambda c: None)
        self.ns = _load(TAKE, ns)
        ns["client_hardware"][A] = _hw("1.1.1.1")
        ns["client_hardware"][C] = _hw("3.3.3.3")
        self.p1 = self._seat_pool("p1", opened_at=self.now - 60)
        ns["pools"]["p1"] = self.p1
        ns["client_pool_map"][A] = "p1"

    def _seat_pool(self, pid, opened_at, deadline_in=3600):
        return {"pool_id": pid, "status": "training", "round": 7, "base_step": 100,
                "hardware_sig": self.ns["_hw_signature"](A), "target_autocast": "fp32",
                "target_optimizer": "adamw8bit", "target_steps": 232, "clients": [A],
                "deltas": {A: "pa"}, "left": [B],
                "rescue": {"reason": "silent", "opened_at": opened_at,
                           "deadline": self.now + deadline_in, "open": True, "by": None,
                           "taken_at": None}}

    def _take(self, key=C, existing_solo=None):
        sig = self.ns["_hw_signature"](key)
        return self.ns["_take_rescue_seat"](key, sig, existing_solo)

    def test_takes_open_seat(self):
        got = self._take()
        self.assertIs(got, self.p1)
        self.assertEqual(self.p1["clients"], [A, C])
        self.assertEqual(self.ns["client_pool_map"][C], "p1")
        r = self.p1["rescue"]
        self.assertIs(r["open"], False)
        self.assertEqual(r["by"], C)
        self.assertIsNotNone(r["taken_at"])
        self.assertIn(("pool_rescue", {"pool": "p1", "state": "taken", "reason": "silent"}),
                      self.ns["PUB"].events)
        json.dumps(self.p1)

    def _assert_not_taken(self, key=C):
        before = json.dumps(self.p1, sort_keys=True)
        self.assertIsNone(self._take(key))
        self.assertEqual(json.dumps(self.p1, sort_keys=True), before)
        self.assertNotIn(key, self.ns["client_pool_map"])

    def test_refuses_client_that_left(self):
        self.ns["client_hardware"][B] = _hw("2.2.2.2")
        self._assert_not_taken(B)

    def test_refuses_same_account(self):
        other = "user:aaa:dev:z"
        self.ns["client_hardware"][other] = _hw("9.9.9.9")
        self._assert_not_taken(other)

    def test_refuses_same_ip(self):
        self.ns["client_hardware"][C]["client_ip"] = "1.1.1.1"
        self._assert_not_taken()

    def test_refuses_unmeasured(self):
        self.ns["client_hardware"][C]["tok_s"] = None
        self._assert_not_taken()

    def test_async_peer_accepts_an_unmeasured_capable_client_if_it_fits(self):
        self.p1["async_peer_pin"] = {"revision": "immutable", "step": 100}
        self.p1["rescue"]["reason"] = "async_peer"
        _load(("_effective_tok_s",), self.ns)
        self.ns["client_hardware"][C]["tok_s"] = None
        self._assert_not_taken()
        self.ns["client_hardware"][C]["supports_async_peer"] = True
        self.assertIs(self._take(), self.p1)
        self.assertEqual(self.p1["deltas"], {A: "pa"})

    def test_refuses_too_slow(self):
        # 232 steps x 2 x 2048 tokens at 100 tok/s is 9,503 s, plus 300 s: over 3,600 s.
        self.ns["client_hardware"][C]["tok_s"] = 100.0
        self._assert_not_taken()

    def test_refuses_marginal_rescue_without_speed_headroom(self):
        # 232 steps x 4096 = 950,272 tokens; deadline_in=1500s -> 1200s usable after 300s margin.
        # At 850 tok/s raw training is 1118s (< 1200s), but with 0.75 margin it needs 1491s -> refused.
        self.p1["rescue"]["deadline"] = self.now + 1500
        self.ns["client_hardware"][C]["tok_s"] = 850.0
        self._assert_not_taken()
        # At 1100 tok/s: 950,272 / (1100 * 0.75) = 1152s <= 1200s -> accepted.
        self.ns["client_hardware"][C]["tok_s"] = 1100.0
        self.assertIs(self._take(), self.p1)

    def test_rescue_uses_per_precision_throughput(self):
        # 232 steps x 4096 = 950,272 tokens; deadline_in=900 s (600 s after 300 s margin)
        # needs > 1,584 tok/s.
        self.p1["rescue"]["deadline"] = self.now + 900
        # fp32 seat: bf16 is fast (5000), fp32 is slow (800) -> refused.
        self.ns["client_hardware"][C].update(tok_s=800.0, tok_s_bf16=5000.0, tok_s_fp32=800.0)
        self._assert_not_taken()
        # fp32 seat with bf16-only measurement (fp32 unmeasured) -> refused safely.
        self.ns["client_hardware"][C].update(tok_s=5000.0, tok_s_bf16=5000.0, tok_s_fp32=None)
        self._assert_not_taken()
        # bf16 seat: bf16=5000 fits even though legacy tok_s / fp32=800 would not.
        for k in (A, C):
            self.ns["client_hardware"][k].update(autocast="bf16", gpu="RTX 4080", compute_cap="sm_89")
        self.p1["hardware_sig"] = self.ns["_hw_signature"](A)
        self.p1["target_autocast"] = "bf16"
        self.ns["client_hardware"][C].update(tok_s=800.0, tok_s_bf16=5000.0, tok_s_fp32=800.0)
        self.assertIs(self._take(), self.p1)

    def test_refuses_other_backend(self):
        self.ns["client_hardware"][C]["backend"] = "ROCM"
        self._assert_not_taken()

    def test_refuses_missing_8bit(self):
        self.ns["client_hardware"][C].update(optim_can_8bit=False, optim="adamw")
        self._assert_not_taken()

    def test_refuses_old_round(self):
        self.p1["round"] = 6
        self._assert_not_taken()

    def test_refuses_past_deadline(self):
        self.p1["rescue"]["deadline"] = self.now - 1
        self._assert_not_taken()

    def test_refuses_taken_seat(self):
        self.p1["rescue"].update(open=False, by="user:ddd:dev:q", taken_at=self.now - 5)
        self._assert_not_taken()

    def test_refuses_when_base_went_stale_while_open(self):
        self.ns["global_step"] = 100 + 33
        self._assert_not_taken()

    def test_refuses_pool_without_members(self):
        self.p1["clients"] = []
        self.p1["deltas"] = {}
        self._assert_not_taken()

    def test_refuses_old_client_on_warmup_pool(self):
        self.p1["target_warmup_steps"] = 10
        self._assert_not_taken()
        self.ns["client_hardware"][C]["supports_target_warmup"] = True
        self.assertIs(self._take(), self.p1)

    def test_refuses_old_client_on_target_lr_pool(self):
        self.p1["target_lr"] = 3e-4
        self._assert_not_taken()
        self.ns["client_hardware"][C]["supports_target_lr"] = True
        self.assertIs(self._take(), self.p1)

    def test_oldest_open_seat_first(self):
        p0 = self._seat_pool("p0", opened_at=self.now - 600)
        p0["clients"] = ["user:eee:dev:e"]
        self.ns["client_hardware"]["user:eee:dev:e"] = _hw("5.5.5.5")
        self.ns["pools"]["p0"] = p0
        self.assertIs(self._take(), p0)

    def test_failed_claim_never_assigns_or_consumes_seat(self):
        self.ns["_persist_rescue"] = lambda p: False
        self._assert_not_taken()

    def test_round_shortened_after_seat_opened(self):
        self.ns["_round_time_left_s"] = lambda: 610
        self._assert_not_taken()

    def test_releases_existing_solo_pool(self):
        p2 = {"pool_id": "p2", "status": "forming", "round": 7, "clients": [C], "deltas": {}}
        self.ns["pools"]["p2"] = p2
        self.ns["client_pool_map"][C] = "p2"
        self.assertIs(self._take(existing_solo=p2), self.p1)
        self.assertNotIn("p2", self.ns["pools"])
        self.assertEqual(self.ns["client_pool_map"][C], "p1")


class MatchmakeHookTests(unittest.TestCase):
    def _ns(self, with_helper=True):
        ns = _mm_tests.SafeMatchmakingFallbackTests(
            "test_cross_gen_bf16_waits_then_falls_back_to_fp32")._make_mm_ns()
        ns["round_state"]["current_round"] = 7
        if with_helper:
            ns.update(PUB=_Pub(), _persist_rescue=lambda p: True, _round_time_left_s=lambda: 7200,
                      ROUND_END_MARGIN_S=300, CROSS_CHECK={"TARGET_BATCH_SIZE": 2},
                      MODEL_CONFIG={"maxSeqLen": 2048}, math=math, global_step=100,
                      CROWDGPT_MAX_STALE_STEPS=64, LEGACY_CLIENT_LR=1e-4)
            ns["MATCHMAKING"].update(RESCUE_ENABLED=True, RESCUE_DL_MARGIN_S=300)
            _load(("_measured_tok_s", "_rescue_seat_fits", "_take_rescue_seat"), ns)
        now = time.time()
        ns["client_hardware"][A] = _hw("1.1.1.1")
        ns["client_hardware"][C] = _hw("3.3.3.3")
        ns["pools"]["p1"] = {
            "pool_id": "p1", "status": "training", "round": 7, "base_step": 100,
            "hardware_sig": ns["_hw_signature"](A), "target_autocast": "fp32",
            "target_optimizer": "adamw8bit", "target_steps": 232, "clients": [A],
            "deltas": {A: "pa"}, "task_id": "t_p1",
            "rescue": {"reason": "silent", "opened_at": now - 60, "deadline": now + 3600,
                       "open": True, "by": None, "taken_at": None}}
        ns["client_pool_map"][A] = "p1"
        ns["db"]["tasks"]["t_p1"] = {"round": 7}
        return ns

    def test_matchmake_hands_out_the_seat(self):
        ns = self._ns()
        got = ns["_matchmake"](C)
        self.assertEqual(got["pool_id"], "p1")
        self.assertEqual(ns["pools"]["p1"]["clients"], [A, C])

    def test_matchmake_falls_through_when_no_seat_fits(self):
        ns = self._ns()
        ns["pools"]["p1"]["rescue"]["deadline"] = time.time() + 600   # C needs ~25 min
        got = ns["_matchmake"](C)
        self.assertNotEqual(got["pool_id"], "p1")
        self.assertEqual(got["status"], "forming")
        self.assertEqual(got["clients"], [C])
        self.assertEqual(ns["pools"]["p1"]["clients"], [A])

    def test_matchmake_without_helper_unchanged(self):
        ns = self._ns(with_helper=False)
        got = ns["_matchmake"](C)
        self.assertNotEqual(got["pool_id"], "p1")
        self.assertEqual(ns["pools"]["p1"]["clients"], [A])

    def test_power_client_never_takes_a_seat(self):
        ns = self._ns()
        ns["POWER"].update(JOIN_ANY_POOL=False)
        got = ns["_matchmake"](C, power=True)
        self.assertNotEqual(got["pool_id"], "p1")


class AdaptiveSoloRescueTests(unittest.TestCase):
    def _ns(self, with_helper=True):
        import secrets
        ns = MatchmakeHookTests("test_matchmake_hands_out_the_seat")._ns(with_helper=with_helper)
        ns["secrets"] = secrets
        ns["activated"] = []

        def _activate(pool):
            pool["status"] = "training"
            pool["task_id"] = f"t_{pool['pool_id']}"
            ns["db"]["tasks"][pool["task_id"]] = {"round": pool["round"]}
            ns["activated"].append(pool["pool_id"])
            return True

        ns["_activate_pool"] = _activate
        _load(("_adaptive_solo_start",), ns)
        return ns

    def test_adaptive_solo_takes_open_rescue_seat_and_preserves_solo_grant(self):
        ns = self._ns()
        got = ns["_adaptive_solo_start"](C)
        self.assertEqual(got["pool_id"], "p1")
        self.assertEqual(ns["pools"]["p1"]["clients"], [A, C])
        self.assertFalse(got.get("adaptive_solo"))
        self.assertIs(ns["pools"]["p1"]["rescue"]["open"], False)
        self.assertEqual(ns["pools"]["p1"]["rescue"]["by"], C)
        self.assertEqual(ns["activated"], [])

    def test_adaptive_solo_rescue_releases_existing_forming_pool(self):
        ns = self._ns()
        forming = {"pool_id": "p_form", "status": "forming", "round": 7, "clients": [C], "deltas": {}}
        ns["pools"]["p_form"] = forming
        ns["client_pool_map"][C] = "p_form"
        got = ns["_adaptive_solo_start"](C)
        self.assertEqual(got["pool_id"], "p1")
        self.assertNotIn("p_form", ns["pools"])
        self.assertEqual(ns["client_pool_map"][C], "p1")
        self.assertFalse(got.get("adaptive_solo"))

    def test_adaptive_solo_starts_solo_when_no_rescue_seat_fits(self):
        ns = self._ns()
        ns["pools"]["p1"]["rescue"]["deadline"] = time.time() + 600   # C needs ~25 min
        got = ns["_adaptive_solo_start"](C)
        self.assertNotEqual(got["pool_id"], "p1")
        self.assertTrue(got.get("adaptive_solo"))
        self.assertEqual(got["status"], "training")
        self.assertEqual(got["clients"], [C])
        self.assertEqual(ns["pools"]["p1"]["clients"], [A])
        self.assertIs(ns["pools"]["p1"]["rescue"]["open"], True)

    def test_adaptive_solo_without_rescue_helper_unchanged(self):
        ns = self._ns(with_helper=False)
        got = ns["_adaptive_solo_start"](C)
        self.assertNotEqual(got["pool_id"], "p1")
        self.assertTrue(got.get("adaptive_solo"))
        self.assertEqual(ns["pools"]["p1"]["clients"], [A])

    def test_adaptive_solo_refuses_fp32_rescue_downgrade_for_bf16_client(self):
        ns = self._ns()
        ns["client_hardware"][C].update(
            autocast="bf16", gpu="RTX 4090", compute_cap="sm_89",
            tok_s=15000.0, tok_s_bf16=15000.0, tok_s_fp32=3000.0, deltanet_kernel="fla",
        )
        got = ns["_adaptive_solo_start"](C)
        # Must NOT downgrade a BF16 solo veteran into an FP32 rescue seat.
        self.assertNotEqual(got["pool_id"], "p1")
        self.assertTrue(got.get("adaptive_solo"))
        self.assertEqual(ns["pools"]["p1"]["clients"], [A])
        self.assertIs(ns["pools"]["p1"]["rescue"]["open"], True)

    def test_adaptive_solo_refuses_torch_rescue_downgrade_for_bf16_fla_client(self):
        ns = self._ns()
        ns["MODEL_VERSION"] = "v1.7"
        ns["client_hardware"][A].update(
            autocast="bf16", gpu="RTX 4090", compute_cap="sm_89",
            tok_s=15000.0, tok_s_bf16=15000.0, deltanet_kernel="torch",
        )
        ns["client_hardware"][C].update(
            autocast="bf16", gpu="RTX 4090", compute_cap="sm_89",
            tok_s=15000.0, tok_s_bf16=15000.0, deltanet_kernel="fla",
        )
        ns["pools"]["p1"]["hardware_sig"] = ns["_hw_signature"](A)
        ns["pools"]["p1"]["target_autocast"] = "bf16"
        ns["pools"]["p1"]["target_deltanet_kernel"] = "torch"
        # FLA veteran skips a BF16-torch rescue seat and runs solo instead.
        got = ns["_adaptive_solo_start"](C)
        self.assertNotEqual(got["pool_id"], "p1")
        self.assertTrue(got.get("adaptive_solo"))
        self.assertIs(ns["pools"]["p1"]["rescue"]["open"], True)
        # When the open BF16 seat is also FLA, the FLA veteran rescues it cleanly.
        ns["client_hardware"][A]["deltanet_kernel"] = "fla"
        ns["pools"]["p1"]["hardware_sig"] = ns["_hw_signature"](A)
        ns["pools"]["p1"]["target_deltanet_kernel"] = "fla"
        ns["client_pool_map"].pop(C, None)
        got2 = ns["_adaptive_solo_start"](C)
        self.assertEqual(got2["pool_id"], "p1")
        self.assertFalse(got2.get("adaptive_solo"))
        self.assertIs(ns["pools"]["p1"]["rescue"]["open"], False)


class Fp32ReleaseCooldownTests(unittest.TestCase):
    def _ns(self):
        ns = MatchmakeHookTests("test_matchmake_hands_out_the_seat")._ns(with_helper=True)
        ns["Tuple"] = Tuple
        ns["MODEL_VERSION"] = "v1.7"
        ns["_FP32_RELEASE_COOLDOWN"] = {}
        ns["MATCHMAKING"].update(
            POOL_COMPLETE_S=4500, FALLBACK_WAIT_S=0, V17_FAST_WAIT_S=0, V17_PEER_GRACE_S=0,
            FP32_RELEASE_COOLDOWN_S=1800, FP32_RELEASE_FAST_S=300,
        )
        ns["ORCH"] = None
        ns["_note_pool_end"] = lambda pool, outcome, now=None: None
        _load((
            "_fp32_fallback_blocked", "_note_fp32_release", "_release_task",
            "_after_member_left", "_maybe_complete_pool", "_rescue_deadline",
            "_open_rescue_seat", "_pool_deadline",
        ), ns)
        return ns

    def test_fast_fp32_release_blocks_fp32_rescue_and_both_matchmake_directions(self):
        ns = self._ns()
        now = time.time()
        # A = native FP32 (e.g. Blackwell DC), C = BF16 client that fails/releases FP32 fast.
        ns["client_hardware"][A] = _hw("1.1.1.1", tok_s=2900.0)
        ns["client_hardware"][C] = _hw("3.3.3.3", tok_s=600.0)
        ns["client_hardware"][C].update(
            autocast="bf16", gpu="RTX 4060", compute_cap="sm_89",
            tok_s_bf16=2000.0, tok_s_fp32=600.0,
        )
        # Active FP32 pool p_rel where C releases 7s after activation.
        p_rel = {
            "pool_id": "p_rel", "status": "training", "round": 7, "base_step": 100,
            "hardware_sig": ns["_hw_signature"](A), "target_autocast": "fp32",
            "target_optimizer": "adamw8bit", "target_steps": 192, "clients": [A, C],
            "deltas": {}, "task_id": "t_rel", "activated_at": now - 7,
        }
        ns["pools"]["p_rel"] = p_rel
        ns["db"]["tasks"]["t_rel"] = {"round": 7, "poolId": "p_rel"}
        ns["client_pool_map"][C] = "p_rel"
        status, _ = ns["_release_task"]("t_rel", C, now)
        self.assertEqual(status, "released")
        self.assertTrue(ns["_fp32_fallback_blocked"](C, now + 1))

        # 1) C cannot take an FP32 rescue seat (even via normal _matchmake).
        sig_c = ns["_hw_signature"](C)
        self.assertIsNone(ns["_take_rescue_seat"](C, sig_c, None))

        # 2) C cannot join a forming FP32 pool via _matchmake.
        ns["pools"].clear()
        ns["client_pool_map"].clear()
        fp32_forming = {
            "pool_id": "p_fp32", "status": "forming", "round": 7,
            "hardware_sig": ns["_hw_signature"](A), "clients": [A],
            "created_at": now - 600, "last_activity": now - 10, "deltas": {},
        }
        ns["pools"]["p_fp32"] = fp32_forming
        ns["client_pool_map"][A] = "p_fp32"
        got_c = ns["_matchmake"](C)
        self.assertNotEqual(got_c["pool_id"], "p_fp32")
        self.assertEqual(got_c["status"], "forming")
        self.assertEqual(got_c["clients"], [C])

        # 3) Reverse direction: FP32 peer A cannot pull cooled-down BF16 client C into FP32.
        ns["pools"].pop("p_fp32", None)
        ns["client_pool_map"].pop(A, None)
        got_c["created_at"] = now - 600
        got_a = ns["_matchmake"](A)
        self.assertNotEqual(got_a["pool_id"], got_c["pool_id"])
        self.assertEqual(got_c["clients"], [C])

        # 4) Same-gen BF16 peer D CAN pair immediately with C in BF16.
        D = "user:ddd:dev:w"
        ns["client_hardware"][D] = dict(ns["client_hardware"][C], client_ip="4.4.4.4")
        got_d = ns["_matchmake"](D)
        self.assertEqual(got_d["pool_id"], got_c["pool_id"])
        self.assertEqual(got_d["clients"], [C, D])

        # 5) Cooldown expires cleanly after FP32_RELEASE_COOLDOWN_S.
        self.assertFalse(ns["_fp32_fallback_blocked"](C, now + 1801))
        self.assertNotIn(C, ns["_FP32_RELEASE_COOLDOWN"])

    def test_late_or_native_fp32_release_does_not_trigger_cooldown(self):
        ns = self._ns()
        now = time.time()
        ns["client_hardware"][C].update(
            autocast="bf16", gpu="RTX 4060", compute_cap="sm_89",
            tok_s_bf16=2000.0, tok_s_fp32=600.0,
        )
        # Release after 600s (> 300s fast window) does not trigger cooldown.
        p_late = {"pool_id": "p_late", "target_autocast": "fp32", "activated_at": now - 600}
        self.assertFalse(ns["_note_fp32_release"](p_late, C, now))
        self.assertFalse(ns["_fp32_fallback_blocked"](C, now))
        # Release by native FP32 client at 7s does not trigger cooldown.
        p_fast = {"pool_id": "p_fast", "target_autocast": "fp32", "activated_at": now - 7}
        self.assertFalse(ns["_note_fp32_release"](p_fast, A, now))
        self.assertFalse(ns["_fp32_fallback_blocked"](A, now))
        # When POOL_BF16 is globally off, cooldown never blocks clients.
        ns["POOL_BF16"] = "off"
        self.assertFalse(ns["_note_fp32_release"](p_fast, C, now))
        self.assertFalse(ns["_fp32_fallback_blocked"](C, now))



class CleanupTickTests(unittest.TestCase):
    def setUp(self):
        self.spawned = []
        ns = _ns(pool_lock=threading.Lock(), pools={}, client_pool_map={}, active_clients={},
                 FL_CONFIG={"IP_TIMEOUT_S": 900},
                 _spawn_pool_completion=self.spawned.append,
                 _persist_pool_removed=lambda pid: None,
                 _persist_pool_verdicts=lambda pool, survivors: None,
                 _note_pool_end=lambda pool, outcome, now=None: self.ended.append(outcome))
        self.ended = []
        self.ns = _load(("_pool_cleanup_tick", "_maybe_complete_pool", "_rescue_deadline",
                         "_open_rescue_seat", "_after_member_left", "_pub_pool_result"), ns)
        self.now = time.time()

    def _add(self, clients, deltas, age=600, **over):
        p = _pool(clients=list(clients), deltas={c: f"d_{c}" for c in deltas},
                  activated_at=self.now - age, **over)
        self.ns["pools"][p["pool_id"]] = p
        for c in clients:
            if c not in deltas:
                self.ns["client_pool_map"][c] = p["pool_id"]
        return p

    def _seen(self, key, ago):
        self.ns["active_clients"][key] = self.now - ago

    def _events(self, state=None):
        return [kw for name, kw in self.ns["PUB"].events
                if name == "pool_rescue" and (state is None or kw["state"] == state)]

    def test_silent_member_opens_seat_instead_of_closing(self):
        p = self._add(["a", "b"], ["a"])
        self._seen("a", 10); self._seen("b", 1000)
        self.ns["_pool_cleanup_tick"]()
        self.assertEqual(p["clients"], ["a"])
        self.assertEqual(p["left"], ["b"])
        self.assertNotIn("b", self.ns["client_pool_map"])
        self.assertEqual(p["rescue"]["reason"], "silent")
        self.assertEqual(p["status"], "training")
        self.assertEqual(self.spawned, [])

    def test_silent_member_is_marked_silent(self):
        p = self._add(["a", "b"], ["a"])
        self._seen("a", 10); self._seen("b", 1000)
        self.ns["_pool_cleanup_tick"]()
        self.assertEqual(p["left_why"], {"b": "silent"})

    def test_silent_member_old_rule_when_not_eligible(self):
        self.ns["MATCHMAKING"]["RESCUE_ENABLED"] = False
        p = self._add(["a", "b"], ["a"])
        self._seen("a", 10); self._seen("b", 1000)
        self.ns["_pool_cleanup_tick"]()
        self.assertEqual(p["status"], "completing")
        self.assertEqual(self.spawned, [p])
        self.assertNotIn("rescue", p)

    def test_deadline_with_one_delta_opens_seat_and_keeps_slow_member(self):
        p = self._add(["a", "b"], ["a"], age=4600)
        self._seen("a", 10); self._seen("b", 10)
        self.ns["_pool_cleanup_tick"]()
        self.assertEqual(p["rescue"]["reason"], "deadline")
        self.assertEqual(p["clients"], ["a", "b"])
        self.assertEqual(self.ns["client_pool_map"]["b"], "p1")
        self.assertEqual(p["status"], "training")
        self.assertEqual(self.spawned, [])
        # The next tick leaves it alone: the old 75 min timeout no longer applies.
        self.ns["_pool_cleanup_tick"]()
        self.assertEqual(self.spawned, [])
        self.assertIn("p1", self.ns["pools"])

    def test_deadline_without_any_delta_still_releases(self):
        p = self._add(["a", "b"], [], age=4600)
        self._seen("a", 10); self._seen("b", 10)
        self.ns["_pool_cleanup_tick"]()
        self.assertNotIn("rescue", p)
        self.assertNotIn("p1", self.ns["pools"])

    def _rescued(self, clients, deltas, deadline_in, by=None):
        p = self._add(clients, deltas, age=5000)
        p["rescue"] = {"reason": "deadline", "opened_at": self.now - 500,
                       "deadline": self.now + deadline_in, "open": by is None, "by": by,
                       "taken_at": None if by is None else self.now - 400}
        for c in clients:
            self._seen(c, 10)
        return p

    def test_rescue_expires_into_discard(self):
        p = self._rescued(["a", "b"], ["a"], deadline_in=-1)
        self.ns["_pool_cleanup_tick"]()
        self.assertEqual(len(self._events("expired")), 1)
        self.assertEqual(p["closed_by"], "rescue_deadline")
        self.assertEqual(p["status"], "completing")
        self.assertEqual(self.spawned, [p])

    def test_rescue_expires_with_no_delta_releases(self):
        p = self._rescued(["a", "b"], [], deadline_in=-1)
        self.ns["_pool_cleanup_tick"]()
        self.assertNotIn("p1", self.ns["pools"])
        self.assertNotIn("a", self.ns["client_pool_map"])
        self.assertNotIn("b", self.ns["client_pool_map"])
        self.assertEqual(self.spawned, [])
        self.assertEqual(self.ended, ["released"])

    def test_open_seat_survives_a_member_going_silent(self):
        # Deadline seat still open, then the slow member disappears: the seat stays up.
        p = self._rescued(["a", "b"], ["a"], deadline_in=1800)
        self._seen("b", 1000)
        self.ns["_pool_cleanup_tick"]()
        self.assertEqual(p["clients"], ["a"])
        self.assertIs(p["rescue"]["open"], True)
        self.assertEqual(p["status"], "training")
        self.assertEqual(self.spawned, [])

    def test_rescuer_goes_silent_no_second_rescue(self):
        p = self._rescued(["a", "c"], ["a"], deadline_in=1800, by="c")
        p["rescue"]["reason"] = "silent"
        self._seen("c", 1000)
        self.ns["_pool_cleanup_tick"]()
        self.assertEqual(p["clients"], ["a"])
        self.assertEqual(p["rescue"]["by"], "c")
        self.assertEqual(self._events("opened"), [])
        self.assertEqual(self.spawned, [p])

    def test_empty_rescued_pool_is_released(self):
        # Seat opened before any delta; then the last member goes quiet too.
        p = self._rescued(["a"], [], deadline_in=1800)
        self._seen("a", 1000)
        self.ns["_pool_cleanup_tick"]()
        self.assertNotIn("p1", self.ns["pools"])
        self.assertEqual(self.spawned, [])
        self.assertEqual(self.ended, ["abandoned"])
        self.assertEqual(p["left_why"], {"a": "silent"})

    def test_restored_pool_without_base_follows_old_rule(self):
        # Pools reloaded after a restart have no base_step and no rescue state.
        p = self._add(["a", "b"], ["a"], age=4600)
        del p["base_step"]
        self.ns["global_step"] = 10_000
        self._seen("a", 10); self._seen("b", 10)
        self.ns["_pool_cleanup_tick"]()
        self.assertNotIn("rescue", p)
        self.assertEqual(p["status"], "completing")
        self.assertEqual(self.spawned, [p])

    def test_result_events_carry_rescued(self):
        pub = self.ns["PUB"]
        self.ns["_pub_pool_result"](_pool(rescue={"reason": "silent"}, restored=True,
                                           discard_reason="missing_peer", closed_by="round_end"), None)
        self.ns["_pub_pool_result"](_pool(), None)
        discarded = [kw for name, kw in pub.events if name == "pool_discarded"]
        self.assertEqual([kw["rescued"] for kw in discarded], [True, False])
        self.assertTrue(discarded[0]["restored"])
        self.assertEqual(discarded[0]["reason"], "missing_peer")
        self.assertEqual(discarded[0]["closed_by"], "round_end")
        self.assertEqual(discarded[0]["rescue_reason"], "silent")



class ReleaseTaskTests(unittest.TestCase):
    def setUp(self):
        ns = _ns(pool_lock=threading.Lock(), pools={}, client_pool_map={},
                 round_state={"current_round": 7}, db={"tasks": {"t1": {"round": 7, "poolId": "p1"}}},
                 _persist_pool_removed=lambda pid: None, ORCH=None,
                 _note_pool_end=lambda pool, outcome, now=None: self.ended.append(outcome))
        self.ended = []
        self.ns = _load(("_release_task", "_after_member_left", "_maybe_complete_pool",
                         "_rescue_deadline", "_open_rescue_seat", "_pool_deadline"), ns)
        self.now = time.time()
        self.p1 = _pool(clients=["a", "b"], deltas={}, task_id="t1", activated_at=self.now - 600)
        ns["pools"]["p1"] = self.p1
        ns["client_pool_map"].update(a="p1", b="p1")

    def _release(self, key="b", task="t1"):
        return self.ns["_release_task"](task, key, self.now)

    def test_release_opens_seat(self):
        self.p1["deltas"] = {"a": "pa"}
        self.ns["client_pool_map"].pop("a")
        self.assertEqual(self._release(), ("released", None))
        self.assertEqual(self.p1["clients"], ["a"])
        self.assertNotIn("b", self.ns["client_pool_map"])
        self.assertEqual(self.p1["left"], ["b"])
        self.assertEqual(self.p1["rescue"]["reason"], "released")
        self.assertEqual(self.p1["status"], "training")
        self.assertEqual(self.p1["left_why"], {"b": "released"})

    def test_release_before_any_delta_opens_seat_too(self):
        self.assertEqual(self._release(), ("released", None))
        self.assertEqual(self.p1["rescue"]["reason"], "released")
        self.assertEqual(self.ns["client_pool_map"]["a"], "p1")

    def test_release_last_member_without_delta_drops_pool(self):
        self.p1["clients"] = ["b"]
        self.assertEqual(self._release(), ("released", None))
        self.assertNotIn("p1", self.ns["pools"])
        self.assertEqual(self.ended, ["abandoned"])

    def test_release_after_submit_refused(self):
        self.p1["deltas"] = {"b": "pb"}
        before = json.dumps(self.p1, sort_keys=True)
        self.assertEqual(self._release(), ("already_submitted", None))
        self.assertEqual(json.dumps(self.p1, sort_keys=True), before)

    def test_release_unknown_or_foreign_task(self):
        before = json.dumps(self.p1, sort_keys=True)
        self.assertEqual(self._release(task="nope"), ("not_member", None))
        self.assertEqual(self._release(key="zzz"), ("not_member", None))
        self.ns["db"]["tasks"]["t1"]["round"] = 6
        self.assertEqual(self._release(), ("not_member", None))
        self.assertEqual(json.dumps(self.p1, sort_keys=True), before)

    def test_release_persists_membership_and_open_seat_together(self):
        writes = []
        self.ns["ORCH"] = type("O", (), {"scheduling": type("S", (), {
            "save_recovery": staticmethod(lambda *args: writes.append(args))})})
        _load(("_persist_rescue",), self.ns)
        self._release()
        self.assertEqual(len(writes), 1)
        pid, members, state = writes[0]
        self.assertEqual((pid, members, state["left"]), ("p1", ["a"], ["b"]))
        self.assertTrue(state["rescue"]["open"])

    def test_legacy_release_tells_the_orchestrator(self):
        self.p1["restored"] = True
        left = []
        self.ns["ORCH"] = type("O", (), {"scheduling": type("S", (), {
            "leave_pool": staticmethod(lambda pid, ck: left.append((pid, ck)))})})
        self._release()
        self.assertEqual(left, [("p1", "b")])

    def test_release_twice_is_harmless(self):
        self._release()
        self.assertEqual(self._release(), ("not_member", None))
        self.assertEqual(self.p1["left"], ["b"])

    def test_release_when_rescue_not_eligible(self):
        self.ns["MATCHMAKING"]["RESCUE_ENABLED"] = False
        self.p1["deltas"] = {"a": "pa"}
        status, to_complete = self._release()
        self.assertEqual(status, "released")
        self.assertIs(to_complete, self.p1)
        self.assertEqual(self.p1["status"], "completing")


class PoolDeadlineTests(unittest.TestCase):
    def test_pool_deadline(self):
        now = 10_000.0
        ns = _load(("_pool_deadline",), _ns())
        pool = _pool(activated_at=now - 600)
        self.assertEqual(ns["_pool_deadline"](pool, now), now - 600 + 4500)
        ns["_round_time_left_s"] = lambda: 1000.0
        self.assertEqual(ns["_pool_deadline"](pool, now), now + 1000)
        pool["rescue"] = {"deadline": now + 123.0}
        self.assertEqual(ns["_pool_deadline"](pool, now), now + 123.0)

    def test_payload_carries_deadline(self):
        ns = _ns(db={"tasks": {}}, _WEIGHT_SNAPSHOTS={},
                 round_state={"current_round": 7, "round_duration_hours": 3},
                 _build_hf_weights_metadata=lambda fmt, target_step=None: None,
                 MODEL_SIZE=1, ENG_PARAMS=1, MODEL_CONFIG={"maxSeqLen": 2048},
                 DATASET_CONFIG={"repoId": "r", "subChunkMB": 1, "tokensPerSample": 2049,
                                 "tokenBytes": 4},
                 dataset_info={"totalChunks": 1}, data_position={"epoch": 0},
                 CROSS_CHECK={"TARGET_LOCAL_STEPS": 10, "TARGET_BATCH_SIZE": 2,
                              "TARGET_ACCUM_STEPS": 1, "TARGET_AUTOCAST": "fp32",
                              "TARGET_OPTIMIZER": "adamw8bit"},
                 LEGACY_CLIENT_LR=1e-4, CLIENT_CODEC="sparse", CLIENT_SPARSE_FRAC=0.01,
                 CLIENT_ENGRAM_CODEC="q4", USE_SPK3=False,
                 _ticket_info=lambda c, t: None)
        _load(("_build_task_payload", "_pool_deadline"), ns)
        pool = _pool(clients=["a", "b"], task_id="t1", chunk_idx=0, target_seed=1,
                     activated_at=time.time() - 600)
        md = ns["_build_task_payload"](pool, "a")
        self.assertNotIn("controlCodec", md["crossCheck"])
        self.assertAlmostEqual(md["crossCheck"]["deadlineInS"], 4500 - 600, delta=2)
        pool["rescue"] = {"deadline": time.time() - 50}
        md = ns["_build_task_payload"](pool, "a")
        self.assertEqual(md["crossCheck"]["deadlineInS"], 0)


if __name__ == "__main__":
    unittest.main()
