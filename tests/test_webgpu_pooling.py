"""WebGPU browser clients train in fp32 and pool apart by default.
Legacy pre-fix "desktop" tabs never cross-pair into desktop fp32 pools or mix with
post-fix "desktop-v2" tabs; "desktop-v2" tabs only fall back into non-WebGPU fp32 pools
when CROWDGPT_WEBGPU_DESKTOP_FALLBACK=1 is explicitly enabled."""
import ast
import re
import unittest
from pathlib import Path

from server_source import SERVER_PY as SERVER
TREE = ast.parse(SERVER.read_text(encoding="utf-8"))
NAMES = ("_infer_compute_cap", "_gpu_arch_class", "_gpu_card_class",
         "_hw_signature", "_pools_compatible", "_backend_forces_fp32")


def _load(pool_bf16="arch", webgpu_desktop_fallback=False):
    body = [n for n in TREE.body if isinstance(n, ast.FunctionDef) and n.name in NAMES]
    ns = {
        "re": re,
        "POOL_BF16": pool_bf16,
        "WEBGPU_DESKTOP_FALLBACK": webgpu_desktop_fallback,
        "client_hardware": {},
    }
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

    def _sigs(self, ns, recipe="desktop-v2", other_ac="fp32", other_backend="CPU"):
        ns["MODEL_VERSION"] = "v1.7"
        ns["client_hardware"]["web:a"] = {
            "backend": "WEBGPU", "bs": 1, "autocast": "fp32", "optim": "adamw_fp32",
            "gpu": "NVIDIA GeForce RTX 4070", "compute_cap": "", "deltanet_kernel": "torch",
            "compiled": False, "train_recipe": recipe,
        }
        ns["client_hardware"]["web:legacy_desktop"] = {
            "backend": "WEBGPU", "bs": 1, "autocast": "fp32", "optim": "adamw_fp32",
            "gpu": "NVIDIA GeForce RTX 4070", "compute_cap": "", "deltanet_kernel": "torch",
            "compiled": False, "train_recipe": "desktop",
        }
        ns["client_hardware"]["web:old"] = {
            "backend": "WEBGPU", "bs": 1, "autocast": "fp32", "optim": "adamw_fp32",
            "gpu": "NVIDIA GeForce RTX 4070", "compute_cap": "", "deltanet_kernel": "torch",
            "compiled": False,
        }
        ns["client_hardware"]["desk:a"] = {
            "backend": other_backend, "bs": 2, "autocast": other_ac, "optim": "adamw_fp32",
            "gpu": "", "compute_cap": "", "deltanet_kernel": "torch", "compiled": False,
        }
        return (ns["_hw_signature"]("web:a"), ns["_hw_signature"]("web:legacy_desktop"),
                ns["_hw_signature"]("web:old"), ns["_hw_signature"]("desk:a"))

    def test_desktop_v2_stays_browser_only_by_default(self):
        ns = _load(webgpu_desktop_fallback=False)
        web, legacy, _old, cpu = self._sigs(ns, recipe="desktop-v2")
        self.assertEqual(web[11], "desktop-v2")
        self.assertTrue(ns["_pools_compatible"](web, web))
        self.assertFalse(ns["_pools_compatible"](web, cpu))
        self.assertFalse(ns["_pools_compatible"](web, cpu, allow_fallback=True))
        self.assertFalse(ns["_pools_compatible"](cpu, web, allow_fallback=True))
        self.assertFalse(ns["_pools_compatible"](web, legacy, allow_fallback=True))
        self.assertFalse(ns["_pools_compatible"](legacy, web, allow_fallback=True))

    def test_desktop_v2_pairs_with_fp32_desktop_only_when_fallback_opted_in(self):
        ns = _load(webgpu_desktop_fallback=True)
        web, _legacy, _old, cpu = self._sigs(ns, recipe="desktop-v2")
        self.assertEqual(web[11], "desktop-v2")
        self.assertFalse(ns["_pools_compatible"](web, cpu))
        self.assertFalse(ns["_pools_compatible"](cpu, web))
        self.assertTrue(ns["_pools_compatible"](web, cpu, allow_fallback=True))
        self.assertTrue(ns["_pools_compatible"](cpu, web, allow_fallback=True))
        ns_mps = _load(webgpu_desktop_fallback=True)
        web_mps, _l, _o, mps = self._sigs(ns_mps, recipe="desktop-v2", other_backend="MPS")
        self.assertTrue(ns_mps["_pools_compatible"](web_mps, mps, allow_fallback=True))

    def test_legacy_desktop_recipe_never_pairs_with_desktop_fp32_even_with_opt_in(self):
        ns = _load(webgpu_desktop_fallback=True)
        web_v2, legacy, old, cpu = self._sigs(ns, recipe="desktop-v2")
        self.assertEqual(legacy[11], "desktop")
        self.assertTrue(ns["_pools_compatible"](legacy, legacy))
        self.assertFalse(ns["_pools_compatible"](legacy, cpu, allow_fallback=True))
        self.assertFalse(ns["_pools_compatible"](cpu, legacy, allow_fallback=True))
        self.assertFalse(ns["_pools_compatible"](legacy, web_v2, allow_fallback=True))
        self.assertFalse(ns["_pools_compatible"](legacy, old, allow_fallback=True))

    def test_desktop_v2_browser_never_pulls_a_bf16_pool_down(self):
        ns = _load(webgpu_desktop_fallback=True)
        web, _legacy, _old, cuda = self._sigs(ns, recipe="desktop-v2", other_ac="bf16", other_backend="CUDA")
        self.assertFalse(ns["_pools_compatible"](web, cuda, allow_fallback=True))
        self.assertFalse(ns["_pools_compatible"](cuda, web, allow_fallback=True))

    def test_old_browser_build_stays_with_browsers_of_its_kind(self):
        ns = _load(webgpu_desktop_fallback=True)
        web, legacy, old, cpu = self._sigs(ns, recipe="desktop-v2")
        self.assertEqual(len(old), 10)
        self.assertFalse(ns["_pools_compatible"](old, cpu, allow_fallback=True))
        self.assertFalse(ns["_pools_compatible"](old, web, allow_fallback=True))
        self.assertFalse(ns["_pools_compatible"](web, old, allow_fallback=True))
        self.assertFalse(ns["_pools_compatible"](old, legacy, allow_fallback=True))
        self.assertTrue(ns["_pools_compatible"](old, ns["_hw_signature"]("web:old")))

    def test_recipe_header_only_counts_on_v17(self):
        ns = _load(webgpu_desktop_fallback=True)
        self._sigs(ns, recipe="desktop-v2")
        ns["MODEL_VERSION"] = "v1.6"
        self.assertEqual(len(ns["_hw_signature"]("web:a")), 9)

    def test_pool_size_two_and_cross_check_default_on(self):
        source = SERVER.read_text(encoding="utf-8")
        self.assertIn('_env_int("CROWDGPT_POOL_SIZE", 2)', source)
        self.assertIn('_env_int("CROWDGPT_COHORT_SIZE", 3)', source)
        self.assertIn('CROWDGPT_CROSS_CHECK_ENABLED", "1"', source)
        self.assertIn('CROWDGPT_WEBGPU_DESKTOP_FALLBACK", "0"', source)


if __name__ == "__main__":
    unittest.main()
