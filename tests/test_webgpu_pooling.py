"""WebGPU browser clients pool apart and always train in fp32."""
import ast
import re
import unittest
from pathlib import Path

SERVER = Path(__file__).resolve().parents[1] / "server.py"
TREE = ast.parse(SERVER.read_text(encoding="utf-8"))
NAMES = ("_infer_compute_cap", "_gpu_arch_class", "_gpu_card_class",
         "_hw_signature", "_pools_compatible", "_backend_forces_fp32")


def _load(pool_bf16="arch"):
    body = [n for n in TREE.body if isinstance(n, ast.FunctionDef) and n.name in NAMES]
    ns = {"re": re, "POOL_BF16": pool_bf16, "client_hardware": {}}
    exec(compile(ast.Module(body=body, type_ignores=[]), str(SERVER), "exec"), ns)
    return ns


class WebGpuPoolingTest(unittest.TestCase):
    def test_webgpu_forces_fp32(self):
        ns = _load()
        self.assertTrue(ns["_backend_forces_fp32"]("WEBGPU"))
        self.assertTrue(ns["_backend_forces_fp32"]("directml"))
        self.assertFalse(ns["_backend_forces_fp32"]("CUDA"))

    def test_webgpu_pools_only_with_webgpu(self):
        ns = _load()
        ns["client_hardware"]["web:a"] = {
            "backend": "WEBGPU", "bs": 2, "autocast": "fp32", "optim": "adamw_fp32",
            "gpu": "NVIDIA GeForce RTX 4070", "compute_cap": "",
        }
        ns["client_hardware"]["web:b"] = {
            "backend": "WEBGPU", "bs": 2, "autocast": "fp32", "optim": "adamw_fp32",
            "gpu": "NVIDIA GeForce RTX 4070", "compute_cap": "",
        }
        ns["client_hardware"]["cuda:a"] = {
            "backend": "CUDA", "bs": 2, "autocast": "fp32", "optim": "adamw_fp32",
            "gpu": "NVIDIA GeForce RTX 4070", "compute_cap": "sm_89",
        }
        a = ns["_hw_signature"]("web:a")
        b = ns["_hw_signature"]("web:b")
        c = ns["_hw_signature"]("cuda:a")
        self.assertEqual(a[0], "WEBGPU")
        self.assertEqual(a[2], "fp32")
        self.assertTrue(ns["_pools_compatible"](b, a))
        self.assertFalse(ns["_pools_compatible"](c, a))

    def test_pool_size_two_and_cross_check_default_on(self):
        source = SERVER.read_text(encoding="utf-8")
        self.assertIn('_env_int("CROWDGPT_POOL_SIZE", 2)', source)
        self.assertIn('_env_int("CROWDGPT_COHORT_SIZE", 3)', source)
        self.assertIn('CROWDGPT_CROSS_CHECK_ENABLED", "1"', source)


if __name__ == "__main__":
    unittest.main()
