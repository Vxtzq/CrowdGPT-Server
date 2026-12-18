import ast
from pathlib import Path
import unittest


SERVER_PY = Path(__file__).resolve().parents[1] / "server.py"
FUNCTION_NAMES = ("_gpu_arch_class", "_gpu_display_class", "_pool_hardware_breakdown")


def _load_functions():
    tree = ast.parse(SERVER_PY.read_text(encoding="utf-8"), filename=str(SERVER_PY))
    functions = {
        node.name: node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in FUNCTION_NAMES
    }
    missing = set(FUNCTION_NAMES) - set(functions)
    if missing:
        raise AssertionError(f"functions not found in server.py: {sorted(missing)}")
    module = ast.Module(body=[functions[name] for name in FUNCTION_NAMES], type_ignores=[])
    namespace = {"client_hardware": {}}
    exec(compile(module, str(SERVER_PY), "exec"), namespace)
    return namespace


class PoolHardwareBreakdownTest(unittest.TestCase):
    def setUp(self):
        self.ns = _load_functions()

    def test_counts_supported_statuses_and_ignores_unknown_statuses(self):
        sig = ("CUDA", 8, "fp32", "adamw", "ada")
        pools = [
            {"hardware_sig": sig, "status": "forming", "clients": ["a"]},
            {"hardware_sig": sig, "status": "training", "clients": ["b", "c"]},
            {"hardware_sig": sig, "status": "idle", "clients": ["d"]},
            {"hardware_sig": sig, "status": "completing", "clients": ["e"]},
            {"hardware_sig": sig, "status": "unexpected", "clients": ["f"]},
            {"hardware_sig": ("CUDA",), "status": "training", "clients": ["ignored"]},
        ]
        self.assertEqual(self.ns["_pool_hardware_breakdown"](pools), {
            "CUDA-fp32-ada": {
                "forming": 1, "training": 1, "idle": 1, "completing": 1, "clients": 6,
            },
        })

    def test_amd_display_class_families(self):
        cases = {
            "AMD Radeon RX 9070 XT": "rdna4",
            "AMD Radeon RX 9060 XT": "rdna4",
            "AMD Radeon RX 7900 XTX": "rdna3",
            "AMD Radeon RX 7800 XT": "rdna3",
            "AMD Radeon RX 6950 XT": "rdna2",
            "AMD Radeon RX 6700 XT": "rdna2",
            "AMD Radeon RX 5700 XT": "rdna1",
            "AMD Radeon RX 5300 XT": "rdna1",
            "AMD Radeon RX 580": "polaris",
            "AMD Radeon RX Vega 64": "vega",
            "AMD Radeon VII": "vega",
            "AMD Instinct MI300X": "cdna3",
            "AMD Instinct MI250X": "cdna2",
            "AMD Instinct MI210": "cdna2",
            "AMD Instinct MI100": "cdna1",
            "AMD Radeon 780M Graphics": "amd_igpu",
            "AMD Radeon(TM) Vega 8 Graphics": "amd_igpu",
            "AMD Radeon(TM) Graphics": "amd_igpu",
            "gfx1100": "rdna3",
            "gfx1201": "rdna4",
            "gfx1030": "rdna2",
            "gfx902": "amd_igpu",
            "gfx1150": "amd_igpu",
            "gfx942": "cdna3",
            "gfx908": "cdna1",
            "gfx90a": "cdna2",
            "NVIDIA GeForce RTX 4070": "",
            "": "",
        }
        for name, expected in cases.items():
            self.assertEqual(self.ns["_gpu_display_class"](name), expected, name)

    def test_breakdown_buckets_amd_clients_by_own_family(self):
        self.ns["client_hardware"].update({
            "a": {"gpu": "AMD Radeon RX 7900 XTX"},
            "b": {"gpu": "AMD Radeon RX 9070 XT"},
            "c": {"gpu": "AMD Radeon RX 7800 XT"},
            "d": {"gpu": ""},
        })
        sig = ("ROCM", 8, "bf16", "adamw", "rocm", "rocm", "gfx_unknown", True, True)
        pools = [
            {"hardware_sig": sig, "status": "training", "clients": ["a", "b", "c"]},
            {"hardware_sig": sig, "status": "forming", "clients": ["d"]},
        ]
        self.assertEqual(self.ns["_pool_hardware_breakdown"](pools), {
            "ROCM-bf16-rdna3": {"forming": 0, "training": 1, "idle": 0, "completing": 0, "clients": 2},
            "ROCM-bf16-rdna4": {"forming": 0, "training": 0, "idle": 0, "completing": 0, "clients": 1},
            "ROCM-bf16-rocm": {"forming": 1, "training": 0, "idle": 0, "completing": 0, "clients": 1},
        })

    def test_empty_pool_still_counts_its_status(self):
        pools = [{"hardware_sig": ("CUDA", 8, "fp32", "adamw", "ada"), "status": "forming", "clients": []}]
        self.assertEqual(self.ns["_pool_hardware_breakdown"](pools), {
            "CUDA-fp32-ada": {"forming": 1, "training": 0, "idle": 0, "completing": 0, "clients": 0},
        })

    def test_classifies_intel_arc_for_hardware_grouping(self):
        self.assertEqual(
            self.ns["_gpu_arch_class"]("Intel(R) Arc(TM) A750 Graphics"),
            "intel_arc",
        )


if __name__ == "__main__":
    unittest.main()
