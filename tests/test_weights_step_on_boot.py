"""global_state.json moves with every online update, the weights only every few: a kill in between
must not leave the server counting updates the weights on disk do not hold."""
import ast
import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path

from server_source import SERVER_PY

TREE = ast.parse(SERVER_PY.read_text(encoding="utf-8"))
FUNCS = ("_write_json_atomic", "_latest_weights_identity", "_record_weights_step", "_sync_step_to_weights")


def _server(root: Path, step: int) -> dict:
    saved = []
    ns = {"os": os, "json": json, "Path": Path, "datetime": datetime, "timezone": timezone,
          "log": logging.getLogger("test_weights_step_on_boot"),
          "LATEST_CHECKPOINT_FILE": root / "model_latest.bin",
          "ENGRAM_CHECKPOINT_FILE": root / "engram_latest.bin",
          "WEIGHTS_STEP_FILE": root / "weights_step.json",
          "OUTER_MOMENTUM_FILE": root / "outer_momentum.f32",
          "_OUTER": {"grad": None, "momentum": None, "rounds": 0},
          "global_step": step, "_LAST_SAVED_STEP": None,
          "save_global_state": lambda: saved.append(ns["global_step"]), "saved": saved}
    body = [n for n in TREE.body if isinstance(n, ast.FunctionDef) and n.name in FUNCS]
    assert {n.name for n in body} == set(FUNCS)
    exec(compile(ast.Module(body, []), str(SERVER_PY), "exec"), ns)
    return ns


def _write_weights(root: Path, tag: bytes) -> None:
    (root / "model_latest.bin").write_bytes(tag * 8)
    (root / "engram_latest.bin").write_bytes(tag * 4)


def test_kill_after_unsaved_updates_goes_back_to_the_weights_step(tmp_path):
    _write_weights(tmp_path, b"a")
    _server(tmp_path, 40)["_record_weights_step"]()
    (tmp_path / "outer_momentum.f32").write_bytes(b"\0" * 16)
    (tmp_path / "outer_momentum.meta.json").write_text("{}")

    boot = _server(tmp_path, 47)            # global_state.json was written after updates 41..47
    assert boot["_sync_step_to_weights"]() is True

    assert boot["global_step"] == 40 and boot["_LAST_SAVED_STEP"] == 40
    assert boot["saved"] == [40]
    assert not (tmp_path / "outer_momentum.f32").exists()
    assert not (tmp_path / "outer_momentum.meta.json").exists()


def test_clean_stop_keeps_the_step_and_the_momentum(tmp_path):
    _write_weights(tmp_path, b"a")
    _server(tmp_path, 47)["_record_weights_step"]()
    (tmp_path / "outer_momentum.f32").write_bytes(b"\0" * 16)

    boot = _server(tmp_path, 47)
    assert boot["_sync_step_to_weights"]() is False
    assert boot["global_step"] == 47 and boot["_LAST_SAVED_STEP"] == 47
    assert (tmp_path / "outer_momentum.f32").exists()


def test_record_of_other_weight_files_is_not_trusted(tmp_path):
    _write_weights(tmp_path, b"a")
    _server(tmp_path, 40)["_record_weights_step"]()
    _write_weights(tmp_path, b"bb")         # replaced without a new record (killed before it)

    boot = _server(tmp_path, 47)
    assert boot["_sync_step_to_weights"]() is False
    assert boot["global_step"] == 47 and boot["_LAST_SAVED_STEP"] is None


def test_no_record_from_an_older_version_changes_nothing(tmp_path):
    _write_weights(tmp_path, b"a")
    boot = _server(tmp_path, 47)
    assert boot["_sync_step_to_weights"]() is False
    assert boot["global_step"] == 47
