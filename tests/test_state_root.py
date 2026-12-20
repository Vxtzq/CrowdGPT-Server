"""The server keeps its state in the directory it is started from, never beside its own source file.

Docker (`WORKDIR /app`) and systemd (`WorkingDirectory=/opt/crowdgpt`) start the server from the
directory that holds its checkpoints, users.json and logs. Tying those paths to the location of the
source file instead would move them whenever the code moves, e.g. into an installed package, and a
restart would come up without its model or accounts.
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

PROBE = r"""
import json, sys
sys.path.insert(0, sys.argv[1])
import server
print(json.dumps({
    "base": str(server.BASE_DIR.resolve()),
    "state": str(server.STATE_DIR.resolve()),
    "users": str(server.USERS_DB_FILE.resolve()),
    "checkpoints": str(server.CHECKPOINT_DIR.resolve()),
    "public_log": str(server.PUB.base.resolve()),
    "diag": str(server._DG_BASE.resolve()),
    "source": str(Path(server.__file__).resolve().parent),
}))
""".replace("import json, sys", "import json, sys\nfrom pathlib import Path")


class StateRootTest(unittest.TestCase):
    def test_state_lands_in_the_working_directory(self):
        try:
            import torch  # noqa: F401
        except ImportError:  # pragma: no cover
            self.skipTest("needs torch")
        repo = Path(__file__).resolve().parents[1]
        env = {k: v for k, v in os.environ.items()
               if k not in ("CROWDGPT_STATE_DIR", "CROWDGPT_DATA_ROOT", "CROWDGPT_ORCHESTRATOR_DB",
                            "CROWDGPT_MODEL_VERSION")}
        env["HF_HUB_OFFLINE"] = "1"
        with tempfile.TemporaryDirectory() as tmp:
            tmp = str(Path(tmp).resolve())
            out = subprocess.run([sys.executable, "-c", PROBE, str(repo)], cwd=tmp, env=env,
                                 capture_output=True, text=True, timeout=300)
            self.assertEqual(out.returncode, 0, out.stderr[-2000:])
            paths = json.loads(out.stdout.strip().splitlines()[-1])
            self.assertNotEqual(paths["source"], tmp)
            for key in ("base", "state", "public_log", "diag"):
                self.assertEqual(paths[key], tmp, key)
            self.assertEqual(paths["users"], str(Path(tmp) / "users.json"))
            self.assertEqual(paths["checkpoints"], str(Path(tmp) / "checkpoints"))
            self.assertTrue((Path(tmp) / "checkpoints").is_dir())


if __name__ == "__main__":
    unittest.main()
