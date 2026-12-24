"""HF_TOKEN, ADMIN_SECRET and CROWDGPT_SMTP_PASSWORD must be committed empty.

A value written into those literals near the top of server.py still wins over the environment,
which is handy on a deployment box, but it must never be committed. This reads server.py the
way git would commit it (the index), so a deployment that fills the literal locally can still
run the suite, while a commit or a pull request that carries a value fails. It also runs in the
pre-commit tier of scripts/check.py. Standard library only.
"""
import ast
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SERVER_REL = "src/crowdgpt_server/server.py"
NAMES = ("HF_TOKEN", "ADMIN_SECRET", "CROWDGPT_SMTP_PASSWORD")


def committed_source():
    """server.py as git would commit it, or the file on disk outside a git checkout."""
    try:
        out = subprocess.run(["git", "show", f":{SERVER_REL}"], cwd=ROOT, capture_output=True, timeout=30)
        if out.returncode == 0:
            return out.stdout.decode("utf-8")
    except (OSError, subprocess.SubprocessError):
        pass
    return (ROOT / SERVER_REL).read_text(encoding="utf-8")


def literal_values(source):
    """Every string constant assigned to one of NAMES at module level, by name."""
    found = {n: [] for n in NAMES}
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in NAMES:
                    found[target.id].append(node.value.value)
    return found


class SecretLiterals(unittest.TestCase):
    def test_the_secret_literals_are_committed_empty(self):
        found = literal_values(committed_source())
        for name in NAMES:
            # a rename would otherwise make this test pass without checking anything
            self.assertTrue(found[name], f"no `{name} = \"...\"` literal in server.py; update this test")
            self.assertEqual([v for v in found[name] if v], [],
                             f"{name} has a value written in server.py; set it in the environment instead")

    def test_a_filled_literal_is_caught(self):
        sample = ('HF_TOKEN = ""\nHF_TOKEN = "not-empty"\nADMIN_SECRET = ""\n'
                  'CROWDGPT_SMTP_PASSWORD = "mail-pass"\n'
                  'CROWDGPT_SMTP_PASSWORD = CROWDGPT_SMTP_PASSWORD or ""\n')
        self.assertEqual(literal_values(sample), {"HF_TOKEN": ["", "not-empty"], "ADMIN_SECRET": [""],
                                                  "CROWDGPT_SMTP_PASSWORD": ["mail-pass"]})


if __name__ == "__main__":
    unittest.main()
