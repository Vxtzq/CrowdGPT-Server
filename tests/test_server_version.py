"""The server has its own version, bumped on every merge with an entry in CHANGELOG.md."""

import ast
import re
import unittest
from datetime import date
from pathlib import Path
from server_source import SERVER_PY

ROOT = Path(__file__).resolve().parents[1]
HEADING = re.compile(r"^## (\d+)\.(\d+) - (\d{4}-\d{2}-\d{2})$")


def _server_version():
    tree = ast.parse(SERVER_PY.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 \
                and getattr(node.targets[0], "id", None) == "SERVER_VERSION":
            return ast.literal_eval(node.value)
    raise AssertionError("SERVER_VERSION not found in server.py")


def _entries():
    lines = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8").splitlines()
    out = []
    for no, line in enumerate(lines, 1):
        if line.startswith("## "):
            m = HEADING.match(line)
            if not m:
                raise AssertionError(f"CHANGELOG.md:{no}: expected '## <major>.<minor> - <YYYY-MM-DD>', got {line!r}")
            out.append(((int(m[1]), int(m[2])), date.fromisoformat(m[3])))
    return out


class ServerVersion(unittest.TestCase):
    def test_version_is_major_dot_minor(self):
        self.assertRegex(_server_version(), r"^\d+\.\d+$")

    def test_newest_changelog_entry_is_the_running_version(self):
        entries = _entries()
        self.assertTrue(entries, "CHANGELOG.md has no version")
        (major, minor), _day = entries[0]
        self.assertEqual(f"{major}.{minor}", _server_version(),
                         "bump SERVER_VERSION in server.py and add its entry at the top of CHANGELOG.md")

    def test_versions_and_dates_go_down(self):
        entries = _entries()
        for (newer, newer_day), (older, older_day) in zip(entries, entries[1:]):
            self.assertGreater(newer, older)
            self.assertGreaterEqual(newer_day, older_day)


if __name__ == "__main__":
    unittest.main()
