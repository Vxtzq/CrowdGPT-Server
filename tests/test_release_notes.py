"""scripts/release_notes.py turns the notes in changes/next/ into the next version."""

import importlib.util
import tempfile
import unittest
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("release_notes", ROOT / "scripts" / "release_notes.py")
release_notes = importlib.util.module_from_spec(spec)
spec.loader.exec_module(release_notes)

LOG = "# Changelog\n\nIntro.\n\n## 3.9 - 2026-12-31\n\n### Fixed\n- Old (#1).\n"


class ReleaseNotes(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "changes" / "next").mkdir(parents=True)
        (self.root / "src" / "crowdgpt_server").mkdir(parents=True)
        self.server = self.root / "src" / "crowdgpt_server" / "server.py"
        self.server.write_text('a = 1\nSERVER_VERSION = "3.9"\n', encoding="utf-8")
        self.log = self.root / "CHANGELOG.md"
        self.log.write_text(LOG, encoding="utf-8")

    def note(self, name, text):
        (self.root / "changes" / "next" / name).write_text(text, encoding="utf-8")

    def release(self):
        return release_notes.release(self.root, date(2027, 1, 2))

    def test_notes_become_the_next_version(self):
        self.note("12.fixed.md", "A pool no longer\nhangs.\n")
        self.note("10-11.new.md", "Solo tasks.")
        self.note("solo-check.security.md", "Checks are stricter.")
        self.assertEqual(self.release(), "3.10")
        self.assertEqual(self.server.read_text(encoding="utf-8"), 'a = 1\nSERVER_VERSION = "3.10"\n')
        self.assertEqual(self.log.read_text(encoding="utf-8"), LOG.replace("## 3.9", (
            "## 3.10 - 2027-01-02\n\n### New\n- Solo tasks (#10, #11).\n\n### Fixed\n- A pool no longer hangs (#12).\n\n"
            "### Security\n- Checks are stricter.\n\n## 3.9")))
        self.assertEqual(list((self.root / "changes" / "next").iterdir()), [])
        self.assertIsNone(self.release())

    def test_bad_notes_change_nothing(self):
        for name, text in (("12.md", "Fine."), ("12.other.md", "Fine."), ("12.fixed.md", "No full stop"),
                           ("12.fixed.md", ""), ("12.fixed.md", "# Title."), ("12.fixed.md", "Twice (#12).")):
            with self.subTest(name=name, text=text):
                self.note(name, text)
                with self.assertRaises(ValueError):
                    self.release()
                self.assertEqual(self.log.read_text(encoding="utf-8"), LOG)
                (self.root / "changes" / "next" / name).unlink()

    def test_refuses_when_version_and_changelog_differ(self):
        self.note("12.fixed.md", "Fine.")
        self.server.write_text('SERVER_VERSION = "3.8"\n', encoding="utf-8")
        with self.assertRaises(ValueError):
            self.release()

    def test_notes_in_the_repository_are_well_formed(self):
        release_notes.read_notes(ROOT)


if __name__ == "__main__":
    unittest.main()
