"""HF_TOKEN: the value written in server.py wins, the environment fills it when empty.

The module-level assignments to HF_TOKEN and HF_ENABLED are lifted out of
server.py with ``ast`` and run in an isolated namespace, because importing
server.py pulls in torch, FastAPI start-up and background state.

Run:  python3 -m unittest discover -s tests -v
"""
import ast
import os
import unittest
from pathlib import Path
from unittest import mock

SERVER_PY = Path(__file__).resolve().parent.parent / "server.py"
NAMES = {"HF_TOKEN", "HF_ENABLED"}


def _assignments(literal=None):
    tree = ast.parse(SERVER_PY.read_text(encoding="utf-8"))
    body = [n for n in tree.body if isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id in NAMES for t in n.targets)]
    if not body:
        raise AssertionError("server.py no longer assigns HF_TOKEN")
    if literal is not None:
        first = body[0]
        assert isinstance(first.value, ast.Constant), "first HF_TOKEN assignment is no longer a literal"
        first.value = ast.Constant(literal)
    module = ast.Module(body=body, type_ignores=[])
    return compile(ast.fix_missing_locations(module), str(SERVER_PY), "exec")


def _run(env, literal=None):
    namespace = {"os": os, "HF_AVAILABLE": True}
    with mock.patch.dict(os.environ, env, clear=True):
        exec(_assignments(literal), namespace)
    return namespace


class HfTokenFromEnvironment(unittest.TestCase):
    def test_environment_fills_an_empty_literal(self):
        ns = _run({"HF_TOKEN": "hf_from_env"})
        self.assertEqual(ns["HF_TOKEN"], "hf_from_env")
        self.assertTrue(ns["HF_ENABLED"])

    def test_surrounding_whitespace_is_ignored(self):
        ns = _run({"HF_TOKEN": "  hf_from_env\n"})
        self.assertEqual(ns["HF_TOKEN"], "hf_from_env")

    def test_no_token_anywhere_keeps_publishing_off(self):
        ns = _run({})
        self.assertEqual(ns["HF_TOKEN"], "")
        self.assertFalse(ns["HF_ENABLED"])

    def test_literal_in_server_py_wins_over_environment(self):
        ns = _run({"HF_TOKEN": "hf_from_env"}, literal="hf_in_file")
        self.assertEqual(ns["HF_TOKEN"], "hf_in_file")

    def test_literal_still_works_without_environment(self):
        ns = _run({}, literal="hf_in_file")
        self.assertEqual(ns["HF_TOKEN"], "hf_in_file")
        self.assertTrue(ns["HF_ENABLED"])


if __name__ == "__main__":
    unittest.main()
