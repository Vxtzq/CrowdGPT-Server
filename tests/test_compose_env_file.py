import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class TestComposeEnvFile(unittest.TestCase):
    """Compose only reads .env to fill in ${VAR}; settings that are not listed need env_file."""

    def test_orchestrator_loads_optional_env_file(self):
        text = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
        service = text.split("\n  orchestrator:\n", 1)[1].split("\nvolumes:", 1)[0]
        block = re.search(r"\n    env_file:\n((?:      .*\n)+)", service + "\n")
        self.assertIsNotNone(block, "the orchestrator service has no env_file section")
        self.assertRegex(block.group(1), r"path: \.env\n")
        self.assertRegex(block.group(1), r"required: false\n")

    def test_readme_does_not_claim_public_url_is_required(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertNotIn("requires CROWDGPT_ADMIN_SECRET and CROWDGPT_PUBLIC_URL", readme)
        compose = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
        self.assertIn("${CROWDGPT_PUBLIC_URL:-http://localhost:5006}", compose)


if __name__ == "__main__":
    unittest.main()
