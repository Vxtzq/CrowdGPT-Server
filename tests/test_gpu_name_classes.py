import ast
from pathlib import Path
import unittest


SERVER_PY = Path(__file__).resolve().parents[1] / "server.py"
FUNCTION_NAMES = ("_gpu_arch_class", "_gpu_card_class", "_force_fp32_arch")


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
    namespace = {}   # no extra names: the repo's other tests load these functions the same bare way
    exec(compile(module, str(SERVER_PY), "exec"), namespace)
    return namespace


class GpuNameClassTest(unittest.TestCase):
    def setUp(self):
        self.ns = _load_functions()

    def assertClass(self, name, arch, forced):
        self.assertEqual(self.ns["_gpu_arch_class"](name), arch, name)
        self.assertEqual(self.ns["_force_fp32_arch"](name), forced, name)

    def test_rtx_pro_blackwell_is_blackwell_rtx(self):
        for name in (
            "NVIDIA RTX PRO 6000 Blackwell Server Edition",
            "NVIDIA RTX PRO 6000 Blackwell Workstation Edition",
            "NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition",
            "NVIDIA RTX PRO 5000 Blackwell",
            "NVIDIA RTX PRO 4000 Blackwell",
        ):
            self.assertClass(name, "blackwell_rtx", False)

    def test_rtx_pro_card_class_keeps_the_model(self):
        card = self.ns["_gpu_card_class"]
        self.assertEqual(card("NVIDIA RTX PRO 6000 Blackwell Server Edition"), "rtx pro 6000")
        self.assertEqual(card("NVIDIA RTX PRO 4000 Blackwell"), "rtx pro 4000")

    def test_plain_l4_name_is_ada(self):
        self.assertClass("NVIDIA L4", "ada", False)
        self.assertEqual(self.ns["_gpu_card_class"]("NVIDIA L4"), "l4")

    def test_other_6000_class_cards_unchanged(self):
        self.assertClass("NVIDIA RTX 6000 Ada Generation", "ada", False)
        self.assertClass("NVIDIA RTX A6000", "ampere", False)
        self.assertClass("Quadro RTX 6000", "turing", True)
        self.assertClass("NVIDIA GeForce RTX 5090", "blackwell_rtx", False)
        self.assertClass("NVIDIA GB10", "blackwell_dc", True)


if __name__ == "__main__":
    unittest.main()
