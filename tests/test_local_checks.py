import importlib.util
import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load():
    spec = importlib.util.spec_from_file_location("check", ROOT / "scripts" / "check.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestLocalChecks(unittest.TestCase):
    def test_list_exits_zero_and_names_checks(self):
        mod = _load()
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = mod.main(["--list"])
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        self.assertIn("py_compile", out)
        self.assertIn("pip_audit", out)

    def test_missing_tool_is_skip(self):
        mod = _load()
        check = {"name": "t", "tier": "full", "tool": "__crowdgpt_missing_tool__",
                 "required": False, "argv": ["__crowdgpt_missing_tool__"], "hint": "h"}
        status, _ = mod.run_check(check, ROOT, False)
        self.assertEqual(status, "SKIP")

    def test_hooks_exist_and_call_check_py(self):
        for hook in ("pre-commit", "pre-push"):
            text = (ROOT / ".githooks" / hook).read_text(encoding="utf-8")
            self.assertIn("scripts/check.py", text)


if __name__ == "__main__":
    unittest.main()
