"""Tests for the admin-only custom dataset override."""

import ast
import json
import re
import threading
import unittest
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional

from server_source import SERVER_PY

TREE = ast.parse(SERVER_PY.read_text(encoding="utf-8"), filename=str(SERVER_PY))


def _load(names, ns):
    body = []
    for node in TREE.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in names:
            cloned = ast.copy_location(node, node)
            cloned.decorator_list = []
            body.append(cloned)
    found = {n.name for n in body}
    missing = set(names) - found
    if missing:
        raise AssertionError(f"functions not found in server.py: {sorted(missing)}")
    exec(compile(ast.Module(body=body, type_ignores=[]), str(SERVER_PY), "exec"), ns)
    return ns


class CustomDatasetRecordTests(unittest.TestCase):
    def setUp(self):
        self.ns = {
            "re": re,
            "json": json,
            "datetime": datetime,
            "timezone": timezone,
            "_HF_DATASET_URL_RE": re.compile(
                r"^https?://huggingface\.co/datasets/([^/?#]+/[^/?#]+)(?:/viewer/([^/?#]+))?", re.I),
            "_HF_DATASET_REPO_RE": re.compile(
                r"^[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*$"),
        }
        _load(["_custom_dataset_record_from_payload"], self.ns)
        self.parse = self.ns["_custom_dataset_record_from_payload"]

    def test_accepts_hf_dataset_url_and_viewer_split(self):
        rec = self.parse({
            "repo_id": "https://huggingface.co/datasets/cais/mmlu/viewer/auxiliary_train",
            "config": "all",
            "format": "mcq_chat",
        })
        self.assertEqual(rec["repo_id"], "cais/mmlu")
        self.assertEqual(rec["config"], "all")
        self.assertEqual(rec["split"], "auxiliary_train")
        self.assertEqual(rec["format"], "mcq_chat")

    def test_accepts_plain_hf_dataset_id(self):
        rec = self.parse({
            "repo_id": "cais/mmlu",
            "config": "all",
            "split": "auxiliary_train",
            "options": {"mask_prompt": False},
        })
        self.assertEqual(rec["repo_id"], "cais/mmlu")
        self.assertEqual(rec["options"], {"mask_prompt": False})
        self.assertEqual(rec["total_chunks"], 1)

    def test_rejects_missing_or_non_hf_repo(self):
        with self.assertRaises(ValueError):
            self.parse({})
        with self.assertRaises(ValueError):
            self.parse({"repo_id": "/etc/passwd"})
        with self.assertRaises(ValueError):
            self.parse({"repo_id": "cais/mmlu", "chunk_idx": "nope"})


class CustomDatasetSelectionTests(unittest.TestCase):
    def test_custom_assignment_wins_dataset_selection(self):
        uid = "user-uuid"
        rec = {
            "repo_id": "cais/mmlu",
            "config": "all",
            "split": "auxiliary_train",
            "format": "mcq_chat",
            "chunk_idx": 3,
            "total_chunks": 7,
            "epoch": 2,
            "options": {},
        }
        ns = {
            "Optional": Optional,
            "Dict": Dict,
            "Tuple": tuple,
            "threading": threading,
            "CUSTOM_DATASET_ASSIGNMENTS": {uid: rec},
            "CUSTOM_DATASET_LOCK": threading.Lock(),
            "_user_id_from_key": lambda key: uid if key == "u:test" else None,
            "log": __import__("logging").getLogger("test_custom_dataset"),
        }
        _load([
            "_custom_dataset_for_key",
            "_custom_dataset_for_pool",
            "_select_pool_dataset_assignment",
        ], ns)
        pool = {"clients": ["u:test"], "power": True}
        self.assertEqual(
            ns["_select_pool_dataset_assignment"](pool),
            ("cais/mmlu", 3, 7, 2, True),
        )
        self.assertEqual(pool["custom_dataset"]["repo_id"], "cais/mmlu")

    def test_no_assignment_returns_none(self):
        ns = {
            "Optional": Optional,
            "Dict": Dict,
            "Tuple": tuple,
            "threading": threading,
            "CUSTOM_DATASET_ASSIGNMENTS": {},
            "CUSTOM_DATASET_LOCK": threading.Lock(),
            "_user_id_from_key": lambda key: "nobody",
            "log": __import__("logging").getLogger("test_custom_dataset"),
        }
        _load([
            "_custom_dataset_for_key",
            "_custom_dataset_for_pool",
        ], ns)
        self.assertIsNone(ns["_custom_dataset_for_key"]("u:test"))
        self.assertIsNone(ns["_custom_dataset_for_pool"]({"clients": ["u:test"]}))


if __name__ == "__main__":
    unittest.main()
