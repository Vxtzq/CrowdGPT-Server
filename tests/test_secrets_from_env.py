"""HF_TOKEN and ADMIN_SECRET: the value written in server.py wins, the environment fills it when empty.

The module-level assignments are lifted out of server.py with ``ast`` and run in
an isolated namespace, because importing server.py pulls in torch, FastAPI
start-up and background state.

Run:  python3 -m unittest discover -s tests -v
"""
import ast
import os
import unittest
from pathlib import Path
from unittest import mock

SERVER_PY = Path(__file__).resolve().parent.parent / "server.py"


def _run(names, env, literal=None):
    """Execute the top-level assignments to `names`, in file order.

    `literal` replaces the value of the first assignment to names[0], the way an
    operator would write a secret into server.py.
    """
    tree = ast.parse(SERVER_PY.read_text(encoding="utf-8"))
    body = [n for n in tree.body if isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id in names for t in n.targets)]
    if not body:
        raise AssertionError(f"server.py no longer assigns {names[0]}")
    if literal is not None:
        first = next(n for n in body if any(isinstance(t, ast.Name) and t.id == names[0] for t in n.targets))
        assert isinstance(first.value, ast.Constant), f"first {names[0]} assignment is no longer a literal"
        first.value = ast.Constant(literal)
    code = compile(ast.fix_missing_locations(ast.Module(body=body, type_ignores=[])), str(SERVER_PY), "exec")
    namespace = {"os": os, "HF_AVAILABLE": True}
    with mock.patch.dict(os.environ, env, clear=True):
        exec(code, namespace)
    return namespace


class HfTokenFromEnvironment(unittest.TestCase):
    NAMES = ("HF_TOKEN", "HF_ENABLED")

    def test_environment_fills_an_empty_literal(self):
        ns = _run(self.NAMES, {"HF_TOKEN": "hf_from_env"})
        self.assertEqual(ns["HF_TOKEN"], "hf_from_env")
        self.assertTrue(ns["HF_ENABLED"])

    def test_surrounding_whitespace_is_ignored(self):
        ns = _run(self.NAMES, {"HF_TOKEN": "  hf_from_env\n"})
        self.assertEqual(ns["HF_TOKEN"], "hf_from_env")

    def test_no_token_anywhere_keeps_publishing_off(self):
        ns = _run(self.NAMES, {})
        self.assertEqual(ns["HF_TOKEN"], "")
        self.assertFalse(ns["HF_ENABLED"])

    def test_literal_in_server_py_wins_over_environment(self):
        ns = _run(self.NAMES, {"HF_TOKEN": "hf_from_env"}, literal="hf_in_file")
        self.assertEqual(ns["HF_TOKEN"], "hf_in_file")

    def test_literal_still_works_without_environment(self):
        ns = _run(self.NAMES, {}, literal="hf_in_file")
        self.assertEqual(ns["HF_TOKEN"], "hf_in_file")
        self.assertTrue(ns["HF_ENABLED"])


class AdminSecretFromEnvironment(unittest.TestCase):
    NAMES = ("ADMIN_SECRET",)

    def test_environment_fills_an_empty_literal(self):
        ns = _run(self.NAMES, {"CROWDGPT_ADMIN_SECRET": "from-env"})
        self.assertEqual(ns["ADMIN_SECRET"], "from-env")

    def test_surrounding_whitespace_is_ignored(self):
        ns = _run(self.NAMES, {"CROWDGPT_ADMIN_SECRET": " from-env\n"})
        self.assertEqual(ns["ADMIN_SECRET"], "from-env")

    def test_no_secret_anywhere_keeps_admin_closed(self):
        ns = _run(self.NAMES, {})
        self.assertEqual(ns["ADMIN_SECRET"], "")

    def test_literal_in_server_py_wins_over_environment(self):
        ns = _run(self.NAMES, {"CROWDGPT_ADMIN_SECRET": "from-env"}, literal="in-file")
        self.assertEqual(ns["ADMIN_SECRET"], "in-file")

    def test_unset_variable_never_blanks_the_literal(self):
        ns = _run(self.NAMES, {}, literal="in-file")
        self.assertEqual(ns["ADMIN_SECRET"], "in-file")

    def test_empty_variable_never_blanks_the_literal(self):
        ns = _run(self.NAMES, {"CROWDGPT_ADMIN_SECRET": ""}, literal="in-file")
        self.assertEqual(ns["ADMIN_SECRET"], "in-file")


if __name__ == "__main__":
    unittest.main()
