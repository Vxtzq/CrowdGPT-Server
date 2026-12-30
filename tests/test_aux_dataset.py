"""Tests for optional auxiliary binary dataset pool mixing (CROWDGPT_AUX_DATASET_REPO_ID / CROWDGPT_AUX_POOL_PROB)."""

import ast
import json
import logging
import math
import random
import tempfile
import threading
import time
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple

from server_source import SERVER_PY as SERVER

SOURCE = SERVER.read_text(encoding="utf-8")
TREE = ast.parse(SOURCE, filename=str(SERVER))


def _load(names, ns):
    body = []
    for node in TREE.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in names:
            cloned = ast.copy_location(node, node)
            cloned.decorator_list = []
            body.append(cloned)
    exec(compile(ast.Module(body=body, type_ignores=[]), str(SERVER), "exec"), ns)
    return ns


def _make_ns(*, aux_repo="", aux_prob=0.0, primary_chunks=None, aux_chunks=None,
             aux_initialized=True, shuffle=False, cache_file=None, power_solo=False,
             power_solo_max_tokens=20_000_000_000):
    log = logging.getLogger("test_aux_dataset")
    log.addHandler(logging.NullHandler())
    if primary_chunks is None:
        primary_chunks = [0, 1, 2, 3, 4]
    if aux_chunks is None:
        aux_chunks = [10, 11, 12]

    persisted_activations = []
    persisted_rescues = []

    class _FakeScheduling:
        def activate_pool(self, pool_id, **kwargs):
            persisted_activations.append((pool_id, kwargs))

        def save_recovery(self, pool_id, clients, state):
            persisted_rescues.append((pool_id, list(clients), dict(state)))

        def set_pool_status(self, *args, **kwargs):
            pass

    ns = {
        "Optional": Optional, "Dict": Dict, "List": List, "Tuple": Tuple,
        "math": math, "random": random, "time": time, "json": json,
        "datetime": datetime, "timezone": timezone, "log": log,
        "MODEL_VERSION": "v1.7",
        "MODEL_CONFIG": {"maxSeqLen": 4096},
        "MODEL_SIZE": 661_049_233,
        "ENG_PARAMS": 683_593 * 512,
        "DATASET_REPO_ID": "CrowdGPT/CrowdGPT-v2-600B",
        "DATASET_CONFIG": {
            "repoId": "CrowdGPT/CrowdGPT-v2-600B",
            "totalChunks": 0,
            "subChunkMB": 10,
            "tokensPerSample": 4097,
            "tokenBytes": 2,
        },
        "AUX_DATASET_CONFIG": {
            "repoId": aux_repo,
            "poolProb": aux_prob,
            "powerSolo": power_solo,
            "powerSoloMaxTokens": power_solo_max_tokens,
        },
        "FL_CONFIG": {"SHUFFLE_CHUNKS": shuffle},
        "CROSS_CHECK": {
            "TARGET_LOCAL_STEPS": 100,
            "TARGET_BATCH_SIZE": 2,
            "TARGET_ACCUM_STEPS": 8,
            "TARGET_AUTOCAST": "bf16",
            "TARGET_OPTIMIZER": "adamw8bit",
        },
        "MATCHMAKING": {"POOL_COMPLETE_S": 3600, "POOL_TIMEOUT_S": 14400},
        "DATASET_CACHE_FILE": cache_file or Path(tempfile.gettempdir()) / "unused_dataset_info.json",
        "_write_json_atomic": lambda path, data: Path(path).write_text(json.dumps(data), encoding="utf-8"),
        "shard_lock": threading.Lock(),
        "dataset_info": {
            "repoId": "CrowdGPT/CrowdGPT-v2-600B",
            "totalChunks": len(primary_chunks),
            "validChunkIndices": list(primary_chunks),
            "initialized": bool(primary_chunks),
            "lastChecked": None,
        },
        "data_position": {
            "currentChunkIdx": primary_chunks[0] if primary_chunks else 0,
            "epoch": 0,
            "totalSamplesSeen": 0,
            "permutation": list(primary_chunks),
            "permutationPos": 0,
            "consumed_through_pos": -1,
        },
        "dataset_stats": {
            "totalShardsProcessed": 0,
            "epochsCompleted": 0,
            "samplesProcessed": 0,
            "lastUpdate": None,
        },
        "aux_dataset_info": {
            "repoId": aux_repo,
            "totalChunks": len(aux_chunks) if aux_initialized else 0,
            "validChunkIndices": list(aux_chunks) if aux_initialized else [],
            "initialized": bool(aux_repo and aux_initialized and aux_chunks),
            "lastChecked": None,
        },
        "aux_data_position": {
            "currentChunkIdx": aux_chunks[0] if (aux_initialized and aux_chunks) else 0,
            "epoch": 0,
            "permutation": list(aux_chunks) if aux_initialized else [],
            "permutationPos": 0,
            "consumed_through_pos": -1,
        },
        "aux_dataset_stats": {
            "totalShardsProcessed": 0,
            "epochsCompleted": 0,
            "totalTokensTrained": 0,
            "lastUpdate": None,
        },
        "current_data_shard": {},
        "round_state": {"current_round": 7, "round_duration_hours": 3.0},
        "db": {"tasks": {}},
        "client_hardware": {
            "c1": {"vram_gb": 24.0, "bs": 2, "backend": "ROCM", "autocast": "bf16", "deltanet_kernel": "fla"},
            "c2": {"vram_gb": 24.0, "bs": 2, "backend": "CUDA", "autocast": "bf16", "deltanet_kernel": "fla"},
        },
        "PUB": SimpleNamespace(event=lambda *a, **kw: None),
        "ORCH": SimpleNamespace(scheduling=_FakeScheduling()),
        "_persisted_activations": persisted_activations,
        "_persisted_rescues": persisted_rescues,
        "_client_ip_for": lambda c: f"10.0.0.{1 if c == 'c1' else 2}",
        "_pool_network_tag": lambda pid, ip: f"tag:{pid}:{ip}",
        "_cohort_seed": lambda pid: 123456,
        "_pool_target_autocast": lambda pool: "bf16",
        "_pool_target_optimizer": lambda pool: "adamw8bit",
        "_pool_target_warmup_steps": lambda pool: 10,
        "_pool_target_lr": lambda pool: 4e-4,
        "_pool_target_deltanet_kernel": lambda pool, ac=None: "fla",
        "_throughput_step_cap": lambda pid, clients, steps, precision=None: (steps, 4000.0, False, ""),
        "_round_step_cap": lambda pid, clients, steps, precision=None: (steps, ""),
        "_round_time_left_s": lambda: 3600.0,
        "_clear_waiting": lambda m: None,
        "_engine_counts": lambda pools=None: {},
        "_WAITERS": {},
        "global_step": 5600,
        "HF_ENABLED": False,
        "HF_REPO_ID": "CrowdGPT/Crowd-v1.7",
        "_WEIGHT_SNAPSHOTS": {},
        "_build_hf_weights_metadata": lambda *_a, **_kw: None,
        "_persist_pool_weight_step": lambda _p: None,
        "_pool_deadline": lambda _p, now: now + 3600.0,
        "_ticket_info": lambda *_a: None,
        "CLIENT_CODEC": "spk2",
        "CLIENT_SPARSE_FRAC": 0.0625,
        "CLIENT_ENGRAM_CODEC": "bf16",
        "USE_SPK3": False,
        "LEGACY_CLIENT_LR": 1e-4,
    }
    _load((
        "_parse_aux_pool_prob",
        "_parse_aux_max_tokens",
        "_resolve_aux_dataset_repo",
        "save_dataset_state",
        "load_dataset_state",
        "_reconcile_chunk_indices",
        "_reconcile_aux_chunk_indices",
        "_ensure_dataset_initialized",
        "_generate_epoch_permutation",
        "_ensure_permutation",
        "_advance_chunk_pointer",
        "_ensure_aux_permutation",
        "_advance_aux_chunk_pointer",
        "_power_solo_mathmix_max_tokens",
        "_power_solo_mathmix_exhausted",
        "_record_aux_applied_tokens",
        "_select_pool_dataset_assignment",
        "_aux_dataset_status",
        "_persist_pool_activated",
        "_persist_rescue",
        "_activate_pool",
        "_build_task_payload",
    ), ns)
    return ns


class TestAuxDatasetPoolMixing(unittest.TestCase):
    def test_parse_aux_pool_prob_clamping_and_defaults(self):
        ns = _make_ns()
        parse = ns["_parse_aux_pool_prob"]
        self.assertEqual(parse(""), 0.0)
        self.assertEqual(parse("0"), 0.0)
        self.assertEqual(parse("-0.25"), 0.0)
        self.assertEqual(parse("not-a-float"), 0.0)
        self.assertEqual(parse("nan"), 0.0)
        self.assertEqual(parse("inf"), 0.0)
        self.assertAlmostEqual(parse("0.10"), 0.10)
        self.assertEqual(parse("1.0"), 1.0)
        self.assertEqual(parse("2.5"), 1.0)

    def test_power_solo_mathmix_flag_defaults_repo_and_validates(self):
        ns = _make_ns()
        resolve = ns["_resolve_aux_dataset_repo"]
        self.assertEqual(resolve("", True), "CrowdGPT/CrowdGPT-v2-MathMix-10B")
        self.assertEqual(resolve("", False), "")
        self.assertEqual(resolve("CrowdGPT/Custom-Mix", True), "CrowdGPT/Custom-Mix")
        self.assertEqual(resolve("CrowdGPT/Custom-Mix", False), "CrowdGPT/Custom-Mix")

    def test_power_solo_flag_forces_aux_without_touching_primary(self):
        aux_repo = "CrowdGPT/CrowdGPT-v2-MathMix-10B"
        ns = _make_ns(aux_repo=aux_repo, aux_prob=0.0, power_solo=True)
        status = ns["_aux_dataset_status"]()["auxDataset"]
        self.assertTrue(status["enabled"])
        self.assertTrue(status["powerSolo"])

        # A power solo pool is forced onto the auxiliary dataset.
        solo = {"pool_id": "p_solo", "clients": ["c1"], "status": "forming",
                "power": True, "deltas": {}}
        ns["_activate_pool"](solo)
        self.assertEqual(solo["dataset_repo_id"], aux_repo)
        self.assertEqual(solo["dataset_total_chunks"], 3)
        self.assertEqual(solo["chunk_idx"], 10)
        self.assertEqual(ns["data_position"]["permutationPos"], 0)
        self.assertEqual(ns["aux_data_position"]["permutationPos"], 1)

        # A normal duo pool still uses the primary dataset and does not touch aux progress.
        duo = {"pool_id": "p_main", "clients": ["c1", "c2"], "status": "forming", "deltas": {}}
        ns["_activate_pool"](duo)
        self.assertEqual(duo["dataset_repo_id"], "CrowdGPT/CrowdGPT-v2-600B")
        self.assertEqual(duo["chunk_idx"], 0)
        self.assertEqual(ns["data_position"]["permutationPos"], 1)
        self.assertEqual(ns["aux_data_position"]["permutationPos"], 1)

    def test_power_solo_flag_falls_back_to_primary_when_aux_unavailable(self):
        ns = _make_ns(aux_repo="CrowdGPT/CrowdGPT-v2-MathMix-10B", aux_prob=0.0,
                      aux_initialized=False, power_solo=True)
        solo = {"pool_id": "p_solo", "clients": ["c1"], "status": "forming",
                "power": True, "deltas": {}}
        ns["_activate_pool"](solo)
        self.assertEqual(solo["dataset_repo_id"], "CrowdGPT/CrowdGPT-v2-600B")
        self.assertEqual(ns["data_position"]["permutationPos"], 1)

    def test_power_solo_mathmix_stops_after_token_budget_and_returns_to_primary(self):
        aux_repo = "CrowdGPT/CrowdGPT-v2-MathMix-10B"
        ns = _make_ns(aux_repo=aux_repo, aux_prob=0.0, aux_chunks=[10, 11],
                      power_solo=True, power_solo_max_tokens=16_000_000)
        self.assertEqual(ns["_parse_aux_max_tokens"](""), 20_000_000_000)
        self.assertEqual(ns["_parse_aux_max_tokens"]("0"), 0)
        self.assertEqual(ns["_parse_aux_max_tokens"]("bad"), 20_000_000_000)
        self.assertEqual(ns["_parse_aux_max_tokens"]("5000000000"), 5_000_000_000)
        self.assertFalse(ns["_power_solo_mathmix_exhausted"]())

        # Wrapping all chunk indices (epochsCompleted == 1) does NOT exhaust power-solo
        # while totalTokensTrained is still below the token budget.
        for idx, expected_chunk in enumerate((10, 11, 10)):
            p = {"pool_id": f"p_{idx}", "clients": ["c1"], "status": "forming",
                 "power": True, "deltas": {}}
            ns["_activate_pool"](p)
            self.assertEqual(p["dataset_repo_id"], aux_repo)
            self.assertEqual(p["chunk_idx"], expected_chunk)
        self.assertEqual(ns["aux_dataset_stats"]["epochsCompleted"], 1)
        self.assertFalse(ns["_power_solo_mathmix_exhausted"]())

        # Crediting applied aux tokens progresses toward the budget; non-aux and
        # rejected pools are ignored.
        ns["_pool_verified_tokens"] = lambda pr: int(pr.get("tokens", 0))
        ready = [
            {"pool_id": "power_solo", "dataset_repo_id": aux_repo,
             "deltas": [("d_ok1.bin", 1.0)], "tokens": 8_000_000},
            {"pool_id": "power_solo", "dataset_repo_id": aux_repo,
             "deltas": [("d_rej.bin", 1.0)], "tokens": 99_000_000},
            {"pool_id": "p_primary", "dataset_repo_id": "CrowdGPT/CrowdGPT-v2-600B",
             "deltas": [("d_prim.bin", 1.0)], "tokens": 50_000_000},
        ]
        credited = ns["_record_aux_applied_tokens"](
            ready, [("power_solo", "d_ok1.bin", 1.0, None, 1.0, 1.0),
                    ("p_primary", "d_prim.bin", 1.0, None, 1.0, 1.0)],
        )
        self.assertEqual(credited, 8_000_000)
        self.assertEqual(ns["aux_dataset_stats"]["totalTokensTrained"], 8_000_000)
        self.assertFalse(ns["_power_solo_mathmix_exhausted"]())
        st_mid = ns["_aux_dataset_status"]()["auxDataset"]
        self.assertEqual(st_mid["powerSoloMaxTokens"], 16_000_000)
        self.assertEqual(st_mid["totalTokensTrained"], 8_000_000)
        self.assertAlmostEqual(st_mid["powerSoloProgressPct"], 50.0)
        self.assertTrue(st_mid["powerSoloActive"])

        # Reaching the 16M token budget exhausts power-solo MathMix and returns the
        # power user to the primary 600B dataset without advancing the aux pointer.
        ns["_record_aux_applied_tokens"](
            [{"pool_id": "power_solo", "dataset_repo_id": aux_repo,
              "deltas": [("d_ok2.bin", 1.0)], "tokens": 8_000_000}],
            [("power_solo", "d_ok2.bin", 1.0, None, 1.0, 1.0)],
        )
        self.assertTrue(ns["_power_solo_mathmix_exhausted"]())

        after = {"pool_id": "p_after", "clients": ["c1"], "status": "forming",
                 "power": True, "deltas": {}}
        ns["_activate_pool"](after)
        self.assertEqual(after["dataset_repo_id"], "CrowdGPT/CrowdGPT-v2-600B")
        self.assertEqual(after["chunk_idx"], 0)
        self.assertEqual(ns["data_position"]["permutationPos"], 1)
        self.assertEqual(ns["aux_dataset_stats"]["totalShardsProcessed"], 3)

        status = ns["_aux_dataset_status"]()["auxDataset"]
        self.assertTrue(status["powerSolo"])
        self.assertFalse(status["powerSoloActive"])
        self.assertTrue(status["powerSoloExhausted"])
        self.assertEqual(status["powerSoloMaxTokens"], 16_000_000)
        self.assertEqual(status["totalTokensTrained"], 16_000_000)
        self.assertAlmostEqual(status["powerSoloProgressPct"], 100.0)
        self.assertFalse(status["enabled"])

        # Zero budget disables the cap (unlimited)
        ns_unlim = _make_ns(aux_repo=aux_repo, aux_prob=0.0, aux_chunks=[10, 11],
                            power_solo=True, power_solo_max_tokens=0)
        ns_unlim["aux_dataset_stats"]["totalTokensTrained"] = 100_000_000_000
        self.assertFalse(ns_unlim["_power_solo_mathmix_exhausted"]())
        self.assertIsNone(ns_unlim["_aux_dataset_status"]()["auxDataset"]["powerSoloProgressPct"])

    def test_disabled_by_default_zero_behavior_change(self):
        ns = _make_ns(aux_repo="", aux_prob=0.0)
        self.assertEqual(ns["_aux_dataset_status"](), {})
        pool = {"pool_id": "p_prim", "clients": ["c1", "c2"], "status": "forming", "deltas": {}}
        ns["_activate_pool"](pool)
        self.assertEqual(pool["dataset_repo_id"], "CrowdGPT/CrowdGPT-v2-600B")
        self.assertEqual(pool["chunk_idx"], 0)
        self.assertEqual(ns["data_position"]["permutationPos"], 1)
        self.assertEqual(ns["aux_data_position"]["permutationPos"], 0)
        self.assertEqual(ns["aux_dataset_stats"]["totalShardsProcessed"], 0)

    def test_aux_prob_one_assigns_aux_and_preserves_primary_pointer(self):
        aux_repo = "CrowdGPT/CrowdGPT-v2-MathMix-10B"
        ns = _make_ns(aux_repo=aux_repo, aux_prob=1.0, primary_chunks=[0, 1, 2], aux_chunks=[10, 11, 12])
        pool = {"pool_id": "p_math", "clients": ["c1", "c2"], "status": "forming", "deltas": {}}
        ns["_activate_pool"](pool)

        # Primary dataset pointer and stats must be completely untouched
        self.assertEqual(ns["data_position"]["currentChunkIdx"], 0)
        self.assertEqual(ns["data_position"]["permutationPos"], 0)
        self.assertEqual(ns["dataset_stats"]["totalShardsProcessed"], 0)

        # Auxiliary dataset pointer advanced independently
        self.assertEqual(pool["dataset_repo_id"], aux_repo)
        self.assertEqual(pool["chunk_idx"], 10)
        self.assertEqual(pool["dataset_total_chunks"], 3)
        self.assertEqual(pool["dataset_epoch"], 0)
        self.assertEqual(ns["aux_data_position"]["currentChunkIdx"], 11)
        self.assertEqual(ns["aux_data_position"]["permutationPos"], 1)
        self.assertEqual(ns["aux_dataset_stats"]["totalShardsProcessed"], 1)

        # Every cohort member receives the exact same datasetConfig
        p1 = ns["_build_task_payload"](pool, "c1")
        p2 = ns["_build_task_payload"](pool, "c2")
        self.assertEqual(p1["datasetConfig"], p2["datasetConfig"])
        self.assertEqual(p1["datasetConfig"]["repoId"], aux_repo)
        self.assertEqual(p1["datasetConfig"]["chunkIdx"], 10)
        self.assertEqual(p1["datasetConfig"]["totalChunks"], 3)
        self.assertEqual(p1["datasetConfig"]["epoch"], 0)

        # Telemetry reports aux dataset status cleanly
        st = ns["_aux_dataset_status"]()
        self.assertIn("auxDataset", st)
        self.assertTrue(st["auxDataset"]["enabled"])
        self.assertEqual(st["auxDataset"]["repoId"], aux_repo)
        self.assertEqual(st["auxDataset"]["totalChunks"], 3)
        self.assertEqual(st["auxDataset"]["totalShardsProcessed"], 1)

    def test_prob_zero_never_selects_aux_even_when_initialized(self):
        aux_repo = "CrowdGPT/CrowdGPT-v2-MathMix-10B"
        ns = _make_ns(aux_repo=aux_repo, aux_prob=0.0, aux_chunks=[10, 11])
        pool = {"pool_id": "p_zero", "clients": ["c1", "c2"], "status": "forming", "deltas": {}}
        ns["_activate_pool"](pool)
        self.assertEqual(pool["dataset_repo_id"], "CrowdGPT/CrowdGPT-v2-600B")
        self.assertEqual(pool["chunk_idx"], 0)
        self.assertEqual(ns["aux_dataset_stats"]["totalShardsProcessed"], 0)
        st = ns["_aux_dataset_status"]()
        self.assertFalse(st["auxDataset"]["enabled"])
        self.assertTrue(st["auxDataset"]["initialized"])

    def test_graceful_fallback_when_aux_unavailable_or_empty(self):
        aux_repo = "CrowdGPT/CrowdGPT-v2-MathMix-10B"
        ns = _make_ns(aux_repo=aux_repo, aux_prob=1.0, aux_chunks=[], aux_initialized=False)
        pool = {"pool_id": "p_fb", "clients": ["c1", "c2"], "status": "forming", "deltas": {}}
        ns["_activate_pool"](pool)
        # Falls back cleanly to primary instead of stalling pool activation
        self.assertEqual(pool["status"], "training")
        self.assertEqual(pool["dataset_repo_id"], "CrowdGPT/CrowdGPT-v2-600B")
        self.assertEqual(pool["chunk_idx"], 0)
        self.assertEqual(ns["data_position"]["permutationPos"], 1)

    def test_aux_epoch_rollover_and_growing_splice(self):
        aux_repo = "CrowdGPT/CrowdGPT-v2-MathMix-10B"
        ns = _make_ns(aux_repo=aux_repo, aux_prob=1.0, aux_chunks=[0, 1])
        # Consume 3 pools across 2 chunks -> rolls over into epoch 1
        seen = []
        for i in range(3):
            p = {"pool_id": f"p_{i}", "clients": ["c1", "c2"], "status": "forming", "deltas": {}}
            ns["_activate_pool"](p)
            seen.append((p["chunk_idx"], p["dataset_epoch"]))
        self.assertEqual(seen, [(0, 0), (1, 0), (0, 1)])
        self.assertEqual(ns["aux_data_position"]["epoch"], 1)
        self.assertEqual(ns["aux_dataset_stats"]["epochsCompleted"], 1)
        self.assertEqual(ns["data_position"]["epoch"], 0)

        # Growing-dataset splice: adding chunks 2, 3 preserves consumed pos=1
        ns["_reconcile_aux_chunk_indices"](hf_indices=[0, 1, 2, 3], pre_fetched=True)
        self.assertEqual(ns["aux_dataset_info"]["totalChunks"], 4)
        self.assertEqual(ns["aux_data_position"]["permutationPos"], 1)
        self.assertEqual(set(ns["aux_data_position"]["permutation"]), {0, 1, 2, 3})

    def test_dataset_state_roundtrip_and_repo_switch_isolation(self):
        with tempfile.TemporaryDirectory() as td:
            cache_file = Path(td) / "dataset_info.json"
            repo_a = "CrowdGPT/CrowdGPT-v2-MathMix-10B"
            ns1 = _make_ns(aux_repo=repo_a, aux_prob=1.0, aux_chunks=[5, 6, 7], cache_file=cache_file)
            p = {"pool_id": "p_rt", "clients": ["c1", "c2"], "status": "forming", "deltas": {}}
            ns1["_activate_pool"](p)
            ns1["save_dataset_state"]()

            # Same aux repo restores aux position cleanly
            ns2 = _make_ns(aux_repo=repo_a, aux_prob=1.0, aux_chunks=[], aux_initialized=False, cache_file=cache_file)
            ns2["load_dataset_state"]()
            self.assertEqual(ns2["aux_dataset_info"]["repoId"], repo_a)
            self.assertEqual(ns2["aux_dataset_info"]["validChunkIndices"], [5, 6, 7])
            self.assertEqual(ns2["aux_data_position"]["permutationPos"], 1)
            self.assertEqual(ns2["aux_data_position"]["currentChunkIdx"], 6)

            # Different aux repo ignores stale aux state from repo_a
            repo_b = "CrowdGPT/CrowdGPT-v2-OtherMix-5B"
            ns3 = _make_ns(aux_repo=repo_b, aux_prob=1.0, aux_chunks=[], aux_initialized=False, cache_file=cache_file)
            ns3["load_dataset_state"]()
            self.assertEqual(ns3["aux_dataset_info"]["repoId"], repo_b)
            self.assertEqual(ns3["aux_dataset_info"]["validChunkIndices"], [])
            self.assertEqual(ns3["aux_data_position"]["permutationPos"], 0)

    def test_pool_recovery_persistence_and_legacy_pool_fallback(self):
        aux_repo = "CrowdGPT/CrowdGPT-v2-MathMix-10B"
        ns = _make_ns(aux_repo=aux_repo, aux_prob=1.0, aux_chunks=[20, 21])
        pool = {"pool_id": "p_rec", "clients": ["c1", "c2"], "status": "forming", "deltas": {}}
        ns["_activate_pool"](pool)

        # Persisted activation recovery carries aux dataset metadata across restart
        self.assertEqual(len(ns["_persisted_activations"]), 1)
        _pid, kw = ns["_persisted_activations"][0]
        rec = kw["recovery"]
        self.assertEqual(rec["dataset_repo_id"], aux_repo)
        self.assertEqual(rec["dataset_total_chunks"], 2)
        self.assertEqual(rec["dataset_epoch"], 0)

        # Rescue save preserves aux dataset metadata too
        self.assertTrue(ns["_persist_rescue"](pool))
        self.assertEqual(len(ns["_persisted_rescues"]), 1)
        _rpid, _rcli, rstate = ns["_persisted_rescues"][0]
        self.assertEqual(rstate["dataset_repo_id"], aux_repo)
        self.assertEqual(rstate["dataset_total_chunks"], 2)
        self.assertEqual(rstate["dataset_epoch"], 0)

        # Legacy pool (no dataset_repo_id / dataset_total_chunks / dataset_epoch) falls back to primary
        legacy_pool = {
            "pool_id": "p_legacy",
            "task_id": "round_7_p_legacy",
            "clients": ["c1", "c2"],
            "chunk_idx": 4,
            "target_seed": 999,
            "activated_at": time.time(),
        }
        payload = ns["_build_task_payload"](legacy_pool, "c1")
        self.assertEqual(payload["datasetConfig"]["repoId"], "CrowdGPT/CrowdGPT-v2-600B")
        self.assertEqual(payload["datasetConfig"]["chunkIdx"], 4)
        self.assertEqual(payload["datasetConfig"]["totalChunks"], 5)
        self.assertEqual(payload["datasetConfig"]["epoch"], 0)

    def test_ensure_dataset_initialized_discovers_aux_only_when_configured(self):
        calls = []
        ns = _make_ns(aux_repo="", aux_prob=0.0, primary_chunks=[], aux_chunks=[], aux_initialized=False)
        ns["dataset_info"]["initialized"] = False
        ns["_discover_hf_chunk_indices"] = lambda repo_id=None: (calls.append(repo_id), [0, 1])[1]
        ns["_discover_local_chunk_indices"] = lambda: None
        self.assertTrue(ns["_ensure_dataset_initialized"]())
        # Aux unset -> only ONE HF discovery call (primary)
        self.assertEqual(calls, [None])

        # Aux configured -> discovers both primary and aux repo
        calls2 = []
        aux_repo = "CrowdGPT/CrowdGPT-v2-MathMix-10B"
        ns2 = _make_ns(aux_repo=aux_repo, aux_prob=0.1, primary_chunks=[], aux_chunks=[], aux_initialized=False)
        ns2["dataset_info"]["initialized"] = False
        ns2["_discover_hf_chunk_indices"] = lambda repo_id=None: (
            calls2.append(repo_id),
            [10, 11] if repo_id == aux_repo else [0, 1, 2],
        )[1]
        ns2["_discover_local_chunk_indices"] = lambda: None
        self.assertTrue(ns2["_ensure_dataset_initialized"]())
        self.assertEqual(calls2, [None, aux_repo])
        self.assertTrue(ns2["aux_dataset_info"]["initialized"])
        self.assertEqual(ns2["aux_dataset_info"]["validChunkIndices"], [10, 11])


if __name__ == "__main__":
    unittest.main()
