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
from crowdgpt_server import server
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
    def _paths(self, cwd, extra_env=None):
        try:
            import torch  # noqa: F401
        except ImportError:  # pragma: no cover
            self.skipTest("needs torch")
        env = {k: v for k, v in os.environ.items()
               if k not in ("CROWDGPT_STATE_DIR", "CROWDGPT_DATA_ROOT", "CROWDGPT_ORCHESTRATOR_DB",
                            "CROWDGPT_MODEL_VERSION", "CROWDGPT_HOME")}
        env["HF_HUB_OFFLINE"] = "1"
        env.update(extra_env or {})
        out = subprocess.run([sys.executable, "-c", PROBE], cwd=cwd, env=env,
                             capture_output=True, text=True, timeout=300)
        self.assertEqual(out.returncode, 0, out.stderr[-2000:])
        return json.loads(out.stdout.strip().splitlines()[-1])

    def assertStateIn(self, paths, home):
        self.assertNotEqual(paths["source"], home)
        for key in ("base", "state", "public_log", "diag"):
            self.assertEqual(paths[key], home, key)
        self.assertEqual(paths["users"], str(Path(home) / "users.json"))
        self.assertEqual(paths["checkpoints"], str(Path(home) / "checkpoints"))
        self.assertTrue((Path(home) / "checkpoints").is_dir())

    def test_state_lands_in_the_working_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = str(Path(tmp).resolve())
            self.assertStateIn(self._paths(tmp), tmp)

    def test_crowdgpt_home_overrides_the_working_directory(self):
        with tempfile.TemporaryDirectory() as cwd, tempfile.TemporaryDirectory() as home:
            cwd, home = str(Path(cwd).resolve()), str(Path(home).resolve())
            self.assertStateIn(self._paths(cwd, {"CROWDGPT_HOME": home}), home)
            self.assertFalse((Path(cwd) / "checkpoints").exists())


if __name__ == "__main__":
    unittest.main()
