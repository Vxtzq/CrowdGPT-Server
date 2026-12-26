import importlib.util
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from server_source import server_ast, server_function, server_source_text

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
        self.assertIn("pytest", out)

    def test_missing_tool_is_skip(self):
        mod = _load()
        check = {"name": "t", "tier": "full", "tool": "__crowdgpt_missing_tool__",
                 "required": False, "argv": ["__crowdgpt_missing_tool__"], "hint": "h"}
        status, _ = mod.run_check(check, ROOT, False)
        self.assertEqual(status, "SKIP")

    def test_py_compile_checks_all_python_files_under_root(self):
        mod = _load()
        py_check = next(c for c in mod.CHECKS if c["name"] == "py_compile")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "good.py").write_text("x = 1\n", encoding="utf-8")
            (root / "sub").mkdir()
            (root / "sub" / "bad.py").write_text("def broken(:\n", encoding="utf-8")
            status, out = mod.run_check(py_check, root, False)
            self.assertEqual(status, "FAIL")
            self.assertIn("bad.py", out)

            (root / "sub" / "bad.py").write_text("def ok():\n    return 1\n", encoding="utf-8")
            status_ok, _ = mod.run_check(py_check, root, False)
            self.assertEqual(status_ok, "PASS")

    def test_hooks_exist_and_call_check_py(self):
        for hook in ("pre-commit", "pre-push"):
            text = (ROOT / ".githooks" / hook).read_text(encoding="utf-8")
            self.assertIn("scripts/check.py", text)

    def test_server_source_caches_ast_and_isolates_function_copies(self):
        self.assertIs(server_ast(), server_ast())
        self.assertIs(server_source_text(), server_source_text())
        fn1 = server_function("submit_chunk", strip_decorators=True)
        fn2 = server_function("submit_chunk", strip_decorators=False)
        self.assertEqual(fn1.decorator_list, [])
        self.assertTrue(len(fn2.decorator_list) >= 1)


if __name__ == "__main__":
    unittest.main()
