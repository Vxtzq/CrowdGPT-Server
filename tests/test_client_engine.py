"""X-Client-Engine: the program behind a client, kept per client and counted in /api/stats.

The functions run from server.py itself, extracted with ast like the other matchmaking tests.
"""

import ast
import re
import unittest
from pathlib import Path

SERVER = Path(__file__).resolve().parents[1] / "server.py"
SOURCE = SERVER.read_text(encoding="utf-8")
TREE = ast.parse(SOURCE)


def _load(names, ns):
    body = [node for node in TREE.body
            if isinstance(node, ast.FunctionDef) and node.name in names]
    body += [node for node in TREE.body
             if isinstance(node, ast.Assign)
             and any(isinstance(t, ast.Name) and t.id == "_ENGINE_RE" for t in node.targets)]
    exec(compile(ast.Module(body=body, type_ignores=[]), str(SERVER), "exec"), ns)
    return ns


class ClientEngineTest(unittest.TestCase):
    def setUp(self):
        self.ns = _load(("_parse_client_engine", "_engine_counts"), {"re": re})

    def test_engine_header_is_kept_when_it_is_a_short_name(self):
        parse = self.ns["_parse_client_engine"]
        self.assertEqual(parse("crowdgpt-rs/0.1.0"), "crowdgpt-rs/0.1.0")
        self.assertEqual(parse("  CrowdGPT-RS/0.2.0 "), "crowdgpt-rs/0.2.0")

    def test_anything_else_is_dropped(self):
        parse = self.ns["_parse_client_engine"]
        for value in (None, "", "   ", "rs 0.1", "<script>", "a" * 41, "crowdgpt-rs/0.1.0\nX: y"):
            with self.subTest(value=value):
                self.assertEqual(parse(value), "")

    def test_counts_members_of_live_pools_by_engine_name(self):
        self.ns["client_hardware"] = {
            "a": {"engine": "crowdgpt-rs/0.1.0"}, "b": {"engine": ""}, "c": {"engine": "crowdgpt-rs/0.2.0"},
            "d": {"engine": "crowdgpt-rs/0.1.0"},
        }
        pools = [dict(status="training", clients=["a", "b"]),
                 dict(status="forming", clients=["c", "missing"]),
                 dict(status="completing", clients=["d"])]
        self.assertEqual(self.ns["_engine_counts"](pools), {"crowdgpt-rs": 2})

    def test_requests_record_the_engine_and_stats_show_the_counts(self):
        self.assertIn('"engine": _parse_client_engine(request.headers.get("X-Client-Engine"))', SOURCE)
        self.assertEqual(SOURCE.count('["engines"] = _engine_counts(pools.values())'), 2)
        self.assertIn("pace[\"engines\"] = engines", SOURCE)


if __name__ == "__main__":
    unittest.main()
