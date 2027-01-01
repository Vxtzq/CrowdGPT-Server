"""Public loss history must ignore implausible losses."""
import ast
import typing
import unittest

from server_source import SERVER_PY as SERVER

TREE = ast.parse(SERVER.read_text(encoding="utf-8"))


def _load_public_loss():
    ns = {"Optional": typing.Optional, "plausible_loss": lambda x: 1.0 <= x <= 50.0}
    mod = ast.Module(body=[n for n in TREE.body if isinstance(n, ast.FunctionDef) and n.name == "_public_loss"], type_ignores=[])
    exec(compile(mod, str(SERVER), "exec"), ns)
    return ns["_public_loss"]


class LossStatsFilter(unittest.TestCase):
    def test_low_loss_is_removed(self):
        f = _load_public_loss()
        self.assertIsNone(f(0.10203))
        self.assertIsNone(f(0.0))
        self.assertIsNone(f(-1.0))

    def test_normal_and_high_loss_are_kept(self):
        f = _load_public_loss()
        self.assertEqual(f(2.58), 2.58)
        self.assertEqual(f("1.5"), 1.5)
        self.assertIsNone(f(100.0))

    def test_submit_and_load_use_public_filter(self):
        text = SERVER.read_text(encoding="utf-8")
        self.assertIn("stats_loss = _public_loss(loss_float)", text)
        self.assertIn("history = [v for v in (_public_loss(x) for x in global_stats.get(\"lossHistory\", [])) if v is not None]", text)


if __name__ == "__main__":
    unittest.main()
