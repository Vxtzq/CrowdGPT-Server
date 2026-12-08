"""HF_TOKEN and ADMIN_SECRET: the literal in server.py first, then the environment.

docker-compose.yml requires CROWDGPT_ADMIN_SECRET and the README exports HF_TOKEN, so
both have to reach the server when the literals are left empty. A literal that is
filled in must still win, even over a variable that is set.

The top-level assignments are lifted out of server.py with ``ast``, as in
test_admin_secret_header.py, so torch and the server start-up are not needed.
"""
import ast
import os
import unittest
from pathlib import Path
from unittest import mock

SERVER_PY = Path(__file__).resolve().parent.parent / "server.py"
NAMES = ("HF_TOKEN", "ADMIN_SECRET")


def _resolve(literals=None, env=None):
    """Run server.py's assignments to HF_TOKEN and ADMIN_SECRET, in file order.

    ``literals`` replaces the string in the first assignment of a name, as an operator
    who writes the secret into the file would. ``env`` is the whole environment.
    """
    literals = literals or {}
    tree = ast.parse(SERVER_PY.read_text(encoding="utf-8"))
    body, seen = [], set()
    for node in tree.body:
        if not (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name) and node.targets[0].id in NAMES):
            continue
        name = node.targets[0].id
        if name not in seen:
            seen.add(name)
            if not (isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)):
                raise AssertionError(f"the first assignment to {name} is no longer a string literal")
            if name in literals:
                node.value = ast.Constant(literals[name])
        body.append(node)
    missing = set(NAMES) - seen
    if missing:
        raise AssertionError(f"server.py no longer assigns: {sorted(missing)}")
    code = compile(ast.fix_missing_locations(ast.Module(body=body, type_ignores=[])), str(SERVER_PY), "exec")
    namespace = {"os": os}
    with mock.patch.dict(os.environ, env or {}, clear=True):
        exec(code, namespace)
    return {name: namespace[name] for name in NAMES}


class SecretsFromEnvTest(unittest.TestCase):
    def test_empty_literals_and_no_environment_stay_empty(self):
        self.assertEqual(_resolve(), {"HF_TOKEN": "", "ADMIN_SECRET": ""})

    def test_empty_literals_take_the_environment(self):
        got = _resolve(env={"HF_TOKEN": "hf_from_env", "CROWDGPT_ADMIN_SECRET": "admin-from-env"})
        self.assertEqual(got, {"HF_TOKEN": "hf_from_env", "ADMIN_SECRET": "admin-from-env"})

    def test_a_filled_literal_wins_over_the_environment(self):
        got = _resolve(literals={"HF_TOKEN": "hf_in_file", "ADMIN_SECRET": "admin-in-file"},
                       env={"HF_TOKEN": "hf_from_env", "CROWDGPT_ADMIN_SECRET": "admin-from-env"})
        self.assertEqual(got, {"HF_TOKEN": "hf_in_file", "ADMIN_SECRET": "admin-in-file"})

    def test_an_empty_variable_does_not_clear_a_filled_literal(self):
        got = _resolve(literals={"ADMIN_SECRET": "admin-in-file"}, env={"CROWDGPT_ADMIN_SECRET": ""})
        self.assertEqual(got["ADMIN_SECRET"], "admin-in-file")

    def test_compose_passes_both_variables(self):
        compose = (SERVER_PY.parent / "docker-compose.yml").read_text(encoding="utf-8")
        self.assertIn("CROWDGPT_ADMIN_SECRET:", compose)
        self.assertIn("HF_TOKEN:", compose)


if __name__ == "__main__":
    unittest.main()
