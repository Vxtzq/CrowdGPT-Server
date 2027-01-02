"""The cross-check ticket match, including the per_client_bs mode (targetBatchSize 0)."""
import ast
import unittest

from server_source import SERVER_PY


def _load():
    tree = ast.parse(SERVER_PY.read_text(encoding="utf-8"))
    body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_cc_matches_ticket"]
    ns = {}
    exec(compile(ast.Module(body=body, type_ignores=[]), str(SERVER_PY), "exec"), ns)
    return ns["_cc_matches_ticket"]


class CcMatchesTicketTest(unittest.TestCase):
    def setUp(self):
        self.match = _load()

    def task(self, bs):
        return {"targetLocalSteps": 500, "targetBatchSize": bs, "targetSeed": 7}

    def test_strict_batch_size_must_be_equal(self):
        self.assertTrue(self.match(self.task(2), 500, 2, 7))
        self.assertFalse(self.match(self.task(2), 500, 4, 7))

    def test_zero_target_accepts_any_positive_batch_size(self):
        self.assertTrue(self.match(self.task(0), 500, 2, 7))
        self.assertTrue(self.match(self.task(0), 500, 16, 7))
        self.assertFalse(self.match(self.task(0), 500, 0, 7))
        self.assertFalse(self.match(self.task(0), 500, None, 7))

    def test_steps_and_seed_still_checked_in_per_client_mode(self):
        self.assertFalse(self.match(self.task(0), 499, 2, 7))
        self.assertFalse(self.match(self.task(0), 500, 2, 8))

    def test_missing_or_bad_values_do_not_match(self):
        self.assertFalse(self.match({}, 500, 2, 7))
        self.assertFalse(self.match(self.task(2), "x", 2, 7))
        self.assertFalse(self.match(self.task(2), 500, 2, None))


if __name__ == "__main__":
    unittest.main()
