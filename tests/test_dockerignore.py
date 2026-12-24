import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class TestDockerignore(unittest.TestCase):
    def test_excludes_runtime_state_and_secrets(self):
        lines = {
            line.strip()
            for line in (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        }
        required = {
            ".env",
            ".env.*",
            "*.sqlite3",
            "runs",
            "checkpoints",
            "data",
            "chunks",
            "pending_uploads",
            "work_tmp",
            "orchestrator_node_key.pem",
            "orchestrator_object_secret",
            "users.json",
            "users.json.*",
            "public_log_salt.txt",
            "public_events.jsonl",
            "public_events.jsonl.*",
            "public_log.json",
            "loss_history.json",
            "badge_tokens.json",
            "status.json",
            "leaderboard.json",
        }
        missing = sorted(required - lines)
        self.assertEqual(missing, [], f".dockerignore is missing runtime/secret entries: {missing}")


if __name__ == "__main__":
    unittest.main()
