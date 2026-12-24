import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class TestComposeLogging(unittest.TestCase):
    """Docker keeps a container's stdout forever unless the compose file caps it."""

    def test_orchestrator_logs_are_capped(self):
        text = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
        service = text.split("\n  orchestrator:\n", 1)[1].split("\nvolumes:", 1)[0]
        block = re.search(r"\n    logging:\n((?:      .*\n|\s*\n)+)", service + "\n")
        self.assertIsNotNone(block, "the orchestrator service has no logging section")
        body = block.group(1)
        self.assertRegex(body, r"\n?\s+driver: (\"?)json-file\1\n")
        size = re.search(r"max-size: \"?(\d+)m\"?", body)
        files = re.search(r"max-file: \"?(\d+)\"?", body)
        self.assertIsNotNone(size, "max-size is missing")
        self.assertIsNotNone(files, "max-file is missing")
        self.assertLessEqual(int(size.group(1)) * int(files.group(1)), 500)


if __name__ == "__main__":
    unittest.main()
