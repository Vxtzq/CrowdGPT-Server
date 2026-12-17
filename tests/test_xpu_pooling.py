"""XPU clients send no compute cap; the server must infer one so bf16 XPU pools can form."""

import ast
import re
import unittest
from pathlib import Path

SERVER = Path(__file__).resolve().parents[1] / "server.py"
TREE = ast.parse(SERVER.read_text(encoding="utf-8"))
NAMES = ("_infer_compute_cap", "_infer_xpu_family", "_gpu_arch_class",
         "_gpu_card_class", "_hw_signature", "_pools_compatible")


def _load(pool_bf16):
    body = [n for n in TREE.body if isinstance(n, ast.FunctionDef) and n.name in NAMES]
    ns = {"re": re, "POOL_BF16": pool_bf16, "client_hardware": {}}
    exec(compile(ast.Module(body=body, type_ignores=[]), str(SERVER), "exec"), ns)
    return ns


def _xpu(ns, key, gpu):
    ns["client_hardware"][key] = {
        "backend": "XPU", "bs": 8, "autocast": "bf16", "optim": "adamw", "gpu": gpu,
        "compute_cap": ns["_infer_compute_cap"](gpu, "XPU"),
    }
    return ns["_hw_signature"](key)


class XpuPoolingTest(unittest.TestCase):
    def test_family_inference(self):
        f = _load("arch")["_infer_xpu_family"]
        self.assertEqual(f("Intel(R) Arc(TM) A770 Graphics"), "xe_hpg")
        self.assertEqual(f("Intel(R) Arc(TM) A370M Graphics"), "xe_hpg")
        self.assertEqual(f("Intel(R) Arc(TM) Pro A60 Graphics"), "xe_hpg")
        self.assertEqual(f("Intel(R) Arc(TM) B580 Graphics"), "xe2_hpg")
        self.assertEqual(f("Intel(R) Arc(TM) Pro B60 Graphics"), "xe2_hpg")
        self.assertEqual(f("Intel(R) Arc(TM) 140V GPU (16GB)"), "xe2_lpg")
        self.assertEqual(f("Intel(R) Arc(TM) Graphics"), "xe_lpg")
        self.assertEqual(f("Intel(R) Data Center GPU Max 1550"), "xe_hpc")
        self.assertEqual(f(""), "xpu_unknown")

    def test_same_generation_xpus_share_bf16_pool(self):
        for mode in ("arch", "strict"):
            ns = _load(mode)
            a = _xpu(ns, "ip:a", "Intel(R) Arc(TM) A770 Graphics")
            b = _xpu(ns, "ip:b", "Intel(R) Arc(TM) A770 Graphics")
            self.assertTrue(ns["_pools_compatible"](b, a), mode)

    def test_directml_name_does_not_enter_matchmaking(self):
        ns = _load("arch")
        for gpu in ("AMD Radeon RX 7900 XTX", "NVIDIA GeForce RTX 4070"):
            self.assertEqual(ns["_infer_compute_cap"](gpu, "DIRECTML"), "")
        ns["client_hardware"]["ip:dml"] = {
            "backend": "DIRECTML", "bs": 8, "autocast": "fp32", "optim": "adamw",
            "gpu": "AMD Radeon RX 7900 XTX", "compute_cap": "",
        }
        sig = ns["_hw_signature"]("ip:dml")
        self.assertEqual(sig[4:7], ("unknown", "unknown", ""))

    def test_different_generations_stay_apart_in_arch_mode(self):
        ns = _load("arch")
        a = _xpu(ns, "ip:a", "Intel(R) Arc(TM) A770 Graphics")
        b = _xpu(ns, "ip:b", "Intel(R) Arc(TM) B580 Graphics")
        self.assertFalse(ns["_pools_compatible"](b, a))


if __name__ == "__main__":
    unittest.main()
