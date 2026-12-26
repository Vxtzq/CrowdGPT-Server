"""A client that changes backend capabilities is released from an incompatible task."""
import ast
import logging
import threading
import time
import unittest

from server_source import SERVER_PY as SERVER
SOURCE = SERVER.read_text(encoding="utf-8")
TREE = ast.parse(SOURCE)


def _load(names, ns):
    body = []
    for node in TREE.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in names:
            node.decorator_list = []
            body.append(node)
    exec(compile(ast.Module(body=body, type_ignores=[]), str(SERVER), "exec"), ns)
    return ns


def _hw(optim="adamw8bit", can_8bit=True, autocast="bf16", engine=""):
    return {
        "backend": "CUDA", "bs": 2, "bs_declared": 2, "autocast": autocast,
        "optim": optim, "optim_can_fp32": True, "optim_can_8bit": can_8bit,
        "gpu": "NVIDIA GeForce RTX 4070", "compute_cap": "sm_89", "engram": True,
        "deltanet_kernel": "torch", "engine": engine, "compiled": False,
    }


class ReconcileTrainingAssignmentTests(unittest.TestCase):
    def _make_ns(self):
        log = logging.getLogger("test_reconcile")
        log.addHandler(logging.NullHandler())
        released = []
        ns = {
            "time": time, "log": log, "pool_lock": threading.RLock(),
            "pools": {}, "client_pool_map": {}, "client_hardware": {},
            "round_state": {"current_round": 1}, "db": {"tasks": {}},
            "MODEL_VERSION": "v1.7", "POOL_BF16": "arch",
            "CROSS_CHECK": {"TARGET_AUTOCAST": "fp32", "TARGET_OPTIMIZER": "adamw_fp32"},
            "_spawn_pool_completion": lambda pool: None,
            "released": released,
        }
        _load((
            "_gpu_arch_class", "_gpu_card_class", "_hw_signature", "_pools_compatible",
            "_norm_opt", "_client_opt_caps", "_reconcile_training_assignment",
        ), ns)

        def fake_release(task_id, client_key, now):
            released.append((task_id, client_key))
            pool = ns["pools"][ns["client_pool_map"].pop(client_key)]
            if client_key in pool["clients"]:
                pool["clients"].remove(client_key)
            return "released", None

        ns["_release_task"] = fake_release
        return ns

    def _assign(self, ns, client, target_opt="adamw8bit", target_ac="fp32", target_kernel="torch"):
        sig = ns["_hw_signature"](client)
        pool = {
            "pool_id": "p1", "status": "training", "round": 1, "task_id": "t1",
            "clients": [client], "hardware_sig": sig, "deltas": {},
            "target_optimizer": target_opt, "target_autocast": target_ac,
            "target_deltanet_kernel": target_kernel,
        }
        ns["pools"]["p1"] = pool
        ns["client_pool_map"][client] = "p1"
        ns["db"]["tasks"]["t1"] = {
            "round": 1, "poolId": "p1", "targetOptimizer": target_opt,
            "targetAutocast": target_ac, "targetDeltaNetKernel": target_kernel,
        }
        return pool

    def test_switching_to_rs_cuda_releases_an_adamw8bit_task(self):
        ns = self._make_ns()
        ns["client_hardware"]["user:a"] = _hw()
        self._assign(ns, "user:a", target_opt="adamw8bit")
        # RS-CUDA only supports AdamW32; the old binary may not even send X-Client-Engine.
        ns["client_hardware"]["user:a"] = _hw(optim="adamw32", can_8bit=False, engine="")
        self.assertFalse(ns["_reconcile_training_assignment"]("user:a", "torch"))
        self.assertEqual(ns["released"], [("t1", "user:a")])
        self.assertNotIn("user:a", ns["client_pool_map"])

    def test_engine_change_releases_even_an_adamw32_task(self):
        ns = self._make_ns()
        ns["client_hardware"]["user:a"] = _hw(optim="adamw32", can_8bit=False)
        self._assign(ns, "user:a", target_opt="adamw_fp32")
        ns["client_hardware"]["user:a"] = _hw(
            optim="adamw32", can_8bit=False, engine="crowdgpt-rs/0.1.0")
        self.assertFalse(ns["_reconcile_training_assignment"]("user:a", "torch"))
        self.assertEqual(ns["released"], [("t1", "user:a")])

    def test_compatible_rs_cuda_assignment_is_kept(self):
        ns = self._make_ns()
        ns["client_hardware"]["user:a"] = _hw(
            optim="adamw32", can_8bit=False, engine="crowdgpt-rs/0.1.0")
        self._assign(ns, "user:a", target_opt="adamw_fp32")
        self.assertTrue(ns["_reconcile_training_assignment"]("user:a", "torch"))
        self.assertEqual(ns["released"], [])

    def test_unchanged_pytorch_cuda_assignment_is_kept(self):
        ns = self._make_ns()
        ns["client_hardware"]["user:a"] = _hw()
        self._assign(ns, "user:a", target_opt="adamw8bit")
        self.assertTrue(ns["_reconcile_training_assignment"]("user:a", "torch"))
        self.assertEqual(ns["released"], [])

    def test_losing_bf16_releases_a_bf16_task(self):
        ns = self._make_ns()
        ns["client_hardware"]["user:a"] = _hw()
        self._assign(ns, "user:a", target_opt="adamw8bit", target_ac="bf16")
        ns["client_hardware"]["user:a"] = _hw(autocast="fp32")
        self.assertFalse(ns["_reconcile_training_assignment"]("user:a", "torch"))
        self.assertEqual(ns["released"], [("t1", "user:a")])


if __name__ == "__main__":
    unittest.main()
