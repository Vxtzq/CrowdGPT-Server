"""A restart keeps the open round, so it must also keep what that round already applied."""
import ast
import json
import logging
import os
from datetime import datetime, timezone

from server_source import SERVER_PY

TREE = ast.parse(SERVER_PY.read_text(encoding="utf-8"))
FUNCS = ("_save_round_tokens", "_load_round_tokens", "_restore_round_progress")


def _server(path, round_no):
    ns = {"os": os, "json": json, "datetime": datetime, "timezone": timezone,
          "log": logging.getLogger("test_restart_round_progress"),
          "TARGET_TOKENS_PER_ROUND": 200_000_000, "_ROUND_TOKENS_FILE": str(path),
          "_ROUND_TOKENS": {"est": 200_000_000.0, "seen": 0}, "_ROUND_WEIGHT": {"applied": 0.0},
          "round_state": {"current_round": round_no}}
    body = [n for n in TREE.body if isinstance(n, ast.FunctionDef) and n.name in FUNCS]
    assert {n.name for n in body} == set(FUNCS)
    exec(compile(ast.Module(body, []), str(SERVER_PY), "exec"), ns)
    return ns


def test_restored_round_gets_its_tokens_and_weight_back(tmp_path):
    path = tmp_path / "round_tokens.json"
    old = _server(path, 12)
    old["_ROUND_TOKENS"].update(est=90_000_000.0, seen=30_000_000)
    old["_ROUND_WEIGHT"]["applied"] = 0.4
    old["_save_round_tokens"]()

    new = _server(path, 0)
    new["_load_round_tokens"]()
    new["_restore_round_progress"](12)

    assert new["_ROUND_TOKENS"] == {"est": 90_000_000.0, "seen": 30_000_000}
    assert new["_ROUND_WEIGHT"] == {"applied": 0.4}


def test_progress_of_another_round_is_not_restored(tmp_path):
    path = tmp_path / "round_tokens.json"
    old = _server(path, 12)
    old["_ROUND_TOKENS"]["seen"] = 30_000_000
    old["_ROUND_WEIGHT"]["applied"] = 0.4
    old["_save_round_tokens"]()

    new = _server(path, 0)
    new["_restore_round_progress"](13)

    assert new["_ROUND_TOKENS"]["seen"] == 0
    assert new["_ROUND_WEIGHT"]["applied"] == 0.0


def test_file_from_the_previous_version_restores_only_est(tmp_path):
    path = tmp_path / "round_tokens.json"
    path.write_text(json.dumps({"est": 80_000_000.0}))

    new = _server(path, 0)
    new["_load_round_tokens"]()
    new["_restore_round_progress"](12)

    assert new["_ROUND_TOKENS"] == {"est": 80_000_000.0, "seen": 0}
    assert new["_ROUND_WEIGHT"] == {"applied": 0.0}
