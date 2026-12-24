"""The server keeps its state in CROWDGPT_HOME, else the directory it is started from, never beside its source.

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
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import server
print(json.dumps({
    "base": str(server.BASE_DIR.resolve()),
    "state": str(server.STATE_DIR.resolve()),
    "users": str(server.USERS_DB_FILE.resolve()),
    "checkpoints": str(server.CHECKPOINT_DIR.resolve()),
    "public_log": str(server.PUB.base.resolve()),
    "source": str(Path(server.__file__).resolve().parent),
}))
"""


class StateRootTest(unittest.TestCase):
    def _paths(self, cwd, extra_env=None):
        try:
            import torch  # noqa: F401
        except ImportError:  # pragma: no cover
            self.skipTest("needs torch")
        repo = Path(__file__).resolve().parents[1]
        env = {k: v for k, v in os.environ.items()
               if k not in ("CROWDGPT_STATE_DIR", "CROWDGPT_DATA_ROOT", "CROWDGPT_ORCHESTRATOR_DB",
                            "CROWDGPT_MODEL_VERSION", "CROWDGPT_HOME")}
        env["HF_HUB_OFFLINE"] = "1"
        env.update(extra_env or {})
        out = subprocess.run([sys.executable, "-c", PROBE, str(repo)], cwd=cwd, env=env,
                             capture_output=True, text=True, timeout=300)
        self.assertEqual(out.returncode, 0, out.stderr[-2000:])
        return json.loads(out.stdout.strip().splitlines()[-1])

    def assertStateIn(self, paths, home, model_version="v1.7"):
        home_p = Path(home)
        expected_state = home_p if model_version == "v1.6" else home_p / "runs" / model_version
        self.assertNotEqual(paths["source"], home)
        self.assertEqual(paths["base"], home)
        self.assertEqual(paths["state"], str(expected_state))
        self.assertEqual(paths["public_log"], str(expected_state))
        self.assertEqual(paths["users"], str(home_p / "users.json"))
        self.assertEqual(paths["checkpoints"], str(expected_state / "checkpoints"))
        self.assertTrue((expected_state / "checkpoints").is_dir())

    def test_state_lands_in_the_working_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = str(Path(tmp).resolve())
            self.assertStateIn(self._paths(tmp), tmp)

    def test_crowdgpt_home_overrides_the_working_directory(self):
        with tempfile.TemporaryDirectory() as cwd, tempfile.TemporaryDirectory() as home:
            cwd, home = str(Path(cwd).resolve()), str(Path(home).resolve())
            self.assertStateIn(self._paths(cwd, {"CROWDGPT_HOME": home}), home)
            self.assertFalse((Path(cwd) / "runs").exists())
            self.assertFalse((Path(cwd) / "checkpoints").exists())

    def test_v16_state_lands_directly_in_home(self):
        with tempfile.TemporaryDirectory() as cwd, tempfile.TemporaryDirectory() as home:
            cwd, home = str(Path(cwd).resolve()), str(Path(home).resolve())
            self.assertStateIn(self._paths(cwd, {"CROWDGPT_HOME": home, "CROWDGPT_MODEL_VERSION": "v1.6"}), home, "v1.6")
            self.assertFalse((Path(cwd) / "checkpoints").exists())


if __name__ == "__main__":
    unittest.main()
