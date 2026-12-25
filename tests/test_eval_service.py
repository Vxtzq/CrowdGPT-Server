import asyncio
import importlib.util
import json
import os
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]

try:
    import fastapi  # noqa: F401
    HAVE_FASTAPI = True
except ImportError:
    HAVE_FASTAPI = False


def _load_eval_service():
    spec = importlib.util.spec_from_file_location("crowdgpt_eval_service_test", ROOT / "tools" / "eval_service.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


@unittest.skipUnless(HAVE_FASTAPI, "fastapi not installed")
class TestEvalService(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = _load_eval_service()

    def test_checkpoint_path_confinement_and_roots(self):
        with tempfile.TemporaryDirectory() as td:
            allowed = Path(td) / "allowed"
            outside = Path(td) / "outside"
            allowed.mkdir()
            outside.mkdir()
            good = allowed / "model_latest.bin"
            evil = outside / "secret.bin"
            good.write_bytes(b"ok")
            evil.write_bytes(b"no")

            with mock.patch.dict(os.environ, {"CROWDGPT_EVAL_CHECKPOINT_ROOT": str(allowed)}, clear=False):
                self.assertEqual(
                    os.path.normcase(self.mod._resolve_checkpoint_path(str(good))),
                    os.path.normcase(os.path.realpath(str(good))),
                )
                self.assertEqual(
                    os.path.normcase(self.mod._resolve_checkpoint_path(None)),
                    os.path.normcase(os.path.realpath(str(allowed / "model_latest.bin"))),
                )
                for bad in (str(evil), str(allowed / ".." / "outside" / "secret.bin"), str(allowed)):
                    with self.subTest(bad=bad):
                        with self.assertRaises(self.mod.HTTPException) as ctx:
                            self.mod._resolve_checkpoint_path(bad)
                        self.assertEqual(ctx.exception.status_code, 400)
                for malformed in (123, "   ", "bad\x00path", "x" * (self.mod.MAX_CHECKPOINT_CHARS + 1)):
                    with self.subTest(malformed=malformed):
                        with self.assertRaises(self.mod.HTTPException) as ctx:
                            self.mod._resolve_checkpoint_path(malformed)
                        self.assertEqual(ctx.exception.status_code, 400)

                if os.name != "nt":
                    link = allowed / "escape.bin"
                    link.symlink_to(evil)
                    with self.assertRaises(self.mod.HTTPException) as ctx:
                        self.mod._resolve_checkpoint_path(str(link))
                    self.assertEqual(ctx.exception.status_code, 400)

            with mock.patch.dict(os.environ, {"CROWDGPT_EVAL_CHECKPOINT_ROOT": os.pathsep}, clear=False):
                with self.assertRaises(self.mod.HTTPException) as ctx:
                    self.mod._resolve_checkpoint_path(None)
                self.assertEqual(ctx.exception.status_code, 503)

    def test_default_roots_include_data_root_and_state_dir(self):
        with tempfile.TemporaryDirectory() as td:
            data_root = Path(td) / "data"
            state_dir = Path(td) / "state"
            v17_ckpt = data_root / "runs" / "v1.7" / "checkpoints" / "model_latest.bin"
            v17_ckpt.parent.mkdir(parents=True)
            v17_ckpt.write_bytes(b"v17")
            state_ckpt = state_dir / "checkpoints" / "model_latest.bin"
            state_ckpt.parent.mkdir(parents=True)
            state_ckpt.write_bytes(b"state")
            env = {
                "CROWDGPT_EVAL_CHECKPOINT_ROOT": "",
                "CROWDGPT_HOME": "",
                "CROWDGPT_DATA_ROOT": str(data_root),
                "CROWDGPT_STATE_DIR": str(state_dir),
            }
            with mock.patch.dict(os.environ, env, clear=False):
                resolved = self.mod._resolve_checkpoint_path(str(v17_ckpt))
                self.assertEqual(os.path.normcase(resolved), os.path.normcase(os.path.realpath(str(v17_ckpt))))
                resolved_state = self.mod._resolve_checkpoint_path(str(state_ckpt))
                self.assertEqual(os.path.normcase(resolved_state), os.path.normcase(os.path.realpath(str(state_ckpt))))
                # Non-checkpoint files at data_root, state_dir, or run subdirs (e.g. work_tmp, salt) are rejected.
                disallowed = [
                    data_root / "orchestrator_node_key.pem",
                    data_root / "runs" / "v1.7" / "public_log_salt.txt",
                    data_root / "runs" / "v1.7" / "work_tmp" / "tmp_payload.bin",
                    state_dir / "public_log_salt.txt",
                ]
                for secret in disallowed:
                    secret.parent.mkdir(parents=True, exist_ok=True)
                    secret.write_bytes(b"secret")
                    with self.subTest(secret=str(secret)):
                        with self.assertRaises(self.mod.HTTPException) as ctx:
                            self.mod._resolve_checkpoint_path(str(secret))
                        self.assertEqual(ctx.exception.status_code, 400)

    def test_default_checkpoint_uses_crowdgpt_home_or_cwd(self):
        with tempfile.TemporaryDirectory() as td:
            home = Path(td) / "home"
            v17_ckpt = home / "runs" / "v1.7" / "checkpoints" / "model_latest.bin"
            v17_ckpt.parent.mkdir(parents=True)
            v17_ckpt.write_bytes(b"v17")
            secret = home / "users.json"
            secret.write_bytes(b"{}")

            env = {
                "CROWDGPT_EVAL_CHECKPOINT_ROOT": "",
                "CROWDGPT_HOME": str(home),
                "CROWDGPT_DATA_ROOT": "",
                "CROWDGPT_STATE_DIR": "",
            }
            with mock.patch.dict(os.environ, env, clear=False):
                self.assertEqual(
                    os.path.normcase(self.mod._resolve_checkpoint_path(None)),
                    os.path.normcase(os.path.realpath(str(home / "checkpoints" / "model_latest.bin"))),
                )
                self.assertEqual(
                    os.path.normcase(self.mod._resolve_checkpoint_path(str(v17_ckpt))),
                    os.path.normcase(os.path.realpath(str(v17_ckpt))),
                )
                with self.assertRaises(self.mod.HTTPException) as ctx:
                    self.mod._resolve_checkpoint_path(str(secret))
                self.assertEqual(ctx.exception.status_code, 400)

            cwd_dir = Path(td) / "work"
            cwd_dir.mkdir()
            env_cwd = {
                "CROWDGPT_EVAL_CHECKPOINT_ROOT": "",
                "CROWDGPT_HOME": "",
                "CROWDGPT_DATA_ROOT": "",
                "CROWDGPT_STATE_DIR": "",
            }
            with mock.patch.dict(os.environ, env_cwd, clear=False), \
                 mock.patch.object(self.mod.Path, "cwd", return_value=cwd_dir):
                self.assertEqual(
                    os.path.normcase(self.mod._resolve_checkpoint_path(None)),
                    os.path.normcase(os.path.realpath(str(cwd_dir / "checkpoints" / "model_latest.bin"))),
                )

    def test_work_tmp_inside_repo_runs_dir_is_not_an_allowed_root(self):
        with tempfile.TemporaryDirectory() as td:
            fake_root = Path(td) / "repo"
            work_tmp = fake_root / "runs" / "v1.7" / "work_tmp"
            work_tmp.mkdir(parents=True)
            v17_ckpt = fake_root / "runs" / "v1.7" / "checkpoints" / "model_latest.bin"
            v17_ckpt.parent.mkdir(parents=True)
            v17_ckpt.write_bytes(b"v17")
            secret = work_tmp / "tmp_run" / "orchestrator_node_key.pem"
            secret.parent.mkdir(parents=True)
            secret.write_bytes(b"pem")
            env = {
                "CROWDGPT_EVAL_CHECKPOINT_ROOT": "",
                "CROWDGPT_DATA_ROOT": "",
                "CROWDGPT_STATE_DIR": "",
            }
            with mock.patch.object(self.mod, "ROOT", fake_root), \
                 mock.patch.dict(os.environ, env, clear=False):
                resolved = self.mod._resolve_checkpoint_path(str(v17_ckpt))
                self.assertEqual(os.path.normcase(resolved), os.path.normcase(os.path.realpath(str(v17_ckpt))))
                with self.assertRaises(self.mod.HTTPException) as ctx:
                    self.mod._resolve_checkpoint_path(str(secret))
                self.assertEqual(ctx.exception.status_code, 400)

    def test_windows_validation(self):
        self.assertEqual(self.mod._parse_windows(None), 16)
        self.assertEqual(self.mod._parse_windows(32), 32)
        self.assertEqual(self.mod._parse_windows("8"), 8)
        for bad in (True, False, 0, -1, 1.5, "abc", self.mod.MAX_EVAL_WINDOWS + 1):
            with self.subTest(bad=bad):
                with self.assertRaises(self.mod.HTTPException) as ctx:
                    self.mod._parse_windows(bad)
                self.assertEqual(ctx.exception.status_code, 400)

    def test_evaluate_round_runs_off_event_loop_and_handles_timeout(self):
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "model_latest.bin"
            ckpt.write_bytes(b"ok")
            manifest = Path(td) / "manifest.json"
            manifest.write_text("{}", encoding="utf-8")
            env = {
                "CROWDGPT_EVAL_MANIFEST": str(manifest),
                "CROWDGPT_EVAL_CHECKPOINT_ROOT": str(td),
            }

            started = threading.Event()
            release = threading.Event()

            def slow_run(cmd, **kwargs):
                started.set()
                release.wait(5.0)
                return subprocess.CompletedProcess(
                    cmd, 0, stdout=json.dumps({"loss": 2.25, "windows": 4}) + "\n", stderr="",
                )

            async def _exercise():
                with mock.patch.dict(os.environ, env, clear=False), \
                     mock.patch.object(self.mod.subprocess, "run", side_effect=slow_run):
                    eval_task = asyncio.create_task(
                        self.mod.evaluate_round({"checkpoint": str(ckpt), "windows": 4})
                    )
                    # Wait until subprocess.run is running in the worker thread.
                    for _ in range(200):
                        if started.is_set():
                            break
                        await asyncio.sleep(0.01)
                    self.assertTrue(started.is_set(), "subprocess.run did not start in worker thread")
                    # Event loop stays responsive while eval is blocked in the thread.
                    health = await asyncio.wait_for(self.mod.health(), timeout=1.0)
                    self.assertTrue(health["ok"])
                    release.set()
                    return await eval_task

            result = asyncio.run(_exercise())
            self.assertEqual(result, {"loss": 2.25, "windows": 4})

            with mock.patch.dict(os.environ, env, clear=False), \
                 mock.patch.object(self.mod.subprocess, "run", side_effect=subprocess.TimeoutExpired("cmd", 1)):
                with self.assertRaises(self.mod.HTTPException) as ctx:
                    asyncio.run(self.mod.evaluate_round({"checkpoint": str(ckpt)}))
                self.assertEqual(ctx.exception.status_code, 504)


if __name__ == "__main__":
    unittest.main()
