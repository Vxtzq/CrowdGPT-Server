"""Admin-authorized training may bypass the public implausible-loss floor."""
import ast
import typing
import unittest
from unittest import mock

from server_source import SERVER_PY as SERVER

TREE = ast.parse(SERVER.read_text(encoding="utf-8"))


def _load_funcs(names, extra=None):
    ns = {"Optional": typing.Optional, "Request": object}
    ns.update(extra or {})
    mod = ast.Module(body=[n for n in TREE.body if isinstance(n, ast.FunctionDef) and n.name in names], type_ignores=[])
    for n in mod.body:
        n.decorator_list = []
    exec(compile(mod, str(SERVER), "exec"), ns)
    return ns


class ImplausibleLossBypass(unittest.TestCase):
    def test_admin_header_bypasses(self):
        ns = _load_funcs({"_implausible_loss_bypass"}, {
            "_admin_ok": lambda s: s == "topsecret",
            "_admin_secret": lambda r: "topsecret",
            "_custom_dataset_for_key": lambda ck: None,
            "_is_super_power_client": lambda ck: False,
        })
        self.assertTrue(ns["_implausible_loss_bypass"]("ck", object()))

    def test_custom_dataset_bypasses(self):
        ns = _load_funcs({"_implausible_loss_bypass"}, {
            "_admin_ok": lambda s: False,
            "_admin_secret": lambda r: "",
            "_custom_dataset_for_key": lambda ck: {"repo_id": "CrowdGPT/friendly-greetings"},
            "_is_super_power_client": lambda ck: False,
        })
        self.assertTrue(ns["_implausible_loss_bypass"]("ck", None))

    def test_super_power_bypasses(self):
        ns = _load_funcs({"_implausible_loss_bypass"}, {
            "_admin_ok": lambda s: False,
            "_admin_secret": lambda r: "",
            "_custom_dataset_for_key": lambda ck: None,
            "_is_super_power_client": lambda ck: ck == "super-client",
        })
        self.assertTrue(ns["_implausible_loss_bypass"]("super-client", None))

    def test_normal_client_is_refused(self):
        ns = _load_funcs({"_implausible_loss_bypass"}, {
            "_admin_ok": lambda s: False,
            "_admin_secret": lambda r: "",
            "_custom_dataset_for_key": lambda ck: None,
            "_is_super_power_client": lambda ck: False,
        })
        self.assertFalse(ns["_implausible_loss_bypass"]("normal", object()))

    def test_loss_check_calls_bypass_before_raising(self):
        text = SERVER.read_text(encoding="utf-8")
        start = text.index("def process_decompressed_payload")
        end = text.index("def _read_submit_header", start) if "def _read_submit_header" in text[start:] else len(text)
        block = text[start:end]
        self.assertIn("not _implausible_loss_bypass(client_key, request)", block)


if __name__ == "__main__":
    unittest.main()
