"""On/off env vars all parse the same way, round_status honours a forced round end, and the
public cohort numbers are the ones matchmaking uses. Standard library only."""

import ast
import math
import os
import unittest
from unittest import mock

from server_source import SERVER_PY as SERVER
from crowdgpt_server import pool_policy as P

SOURCE = SERVER.read_text(encoding="utf-8")
TREE = ast.parse(SOURCE)


def _load(names, ns):
    body = []
    for node in TREE.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            node.decorator_list = []
            body.append(node)
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 \
                and getattr(node.targets[0], "id", None) in names:
            body.append(node)
    exec(compile(ast.Module(body=body, type_ignores=[]), str(SERVER), "exec"), ns)
    return ns


class _Log:
    def __init__(self):
        self.warnings = []

    def warning(self, msg, *a, **k):
        self.warnings.append(msg)


def _env_bool(log=None):
    ns = {"os": os, "log": log or _Log()}
    return _load(("_ENV_TRUE", "_ENV_FALSE", "_env_bool"), ns)["_env_bool"]


class EnvBool(unittest.TestCase):
    def test_words_and_digits_agree(self):
        env_bool = _env_bool()
        for raw in ("1", "true", "TRUE", " yes ", "on"):
            with mock.patch.dict(os.environ, {"X_FLAG": raw}):
                self.assertTrue(env_bool("X_FLAG", "0"), raw)
        for raw in ("0", "false", "No", "off"):
            with mock.patch.dict(os.environ, {"X_FLAG": raw}):
                self.assertFalse(env_bool("X_FLAG", "1"), raw)

    def test_unset_empty_and_junk_give_the_default(self):
        env_bool = _env_bool()
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertTrue(env_bool("X_FLAG", "1"))
            self.assertFalse(env_bool("X_FLAG", "0"))
            self.assertTrue(env_bool("X_FLAG", True))
        for raw in ("", "maybe", "2"):
            with mock.patch.dict(os.environ, {"X_FLAG": raw}):
                self.assertTrue(env_bool("X_FLAG", "1"), raw)
                self.assertFalse(env_bool("X_FLAG", "0"), raw)

    def test_unknown_word_logs_a_warning(self):
        log = _Log()
        env_bool = _env_bool(log)
        with mock.patch.dict(os.environ, {"X_FLAG": "maybe"}):
            self.assertTrue(env_bool("X_FLAG", "1"))
        self.assertEqual(len(log.warnings), 1)
        self.assertIn("X_FLAG", log.warnings[0])
        for raw in ("", "on", "0"):
            with mock.patch.dict(os.environ, {"X_FLAG": raw}):
                env_bool("X_FLAG", "1")
        with mock.patch.dict(os.environ, {}, clear=True):
            env_bool("X_FLAG", "1")
        self.assertEqual(len(log.warnings), 1)

    def test_rescue_and_cross_check_use_it(self):
        self.assertIn('"RESCUE_ENABLED":     _env_bool("CROWDGPT_POOL_RESCUE", "1")', SOURCE)
        self.assertIn('"ENABLED": _env_bool("CROWDGPT_CROSS_CHECK_ENABLED", "1")', SOURCE)
        self.assertNotIn('getenv("CROWDGPT_POOL_RESCUE", "1") != "0"', SOURCE)


class RoundBudget(unittest.TestCase):
    def _fn(self, round_state):
        ns = {"round_state": round_state, "ROUND_CONFIG": {"TARGET_SUBMISSION_HOURS": 1.0}, "math": math}
        return _load(("_client_max_round_hours",), ns)["_client_max_round_hours"]

    def test_without_force_end_nothing_changes(self):
        fn = self._fn({"round_duration_hours": 3.0, "force_end_at": None})
        self.assertAlmostEqual(fn(1.0, 1000.0), 2.0)
        self.assertAlmostEqual(fn(2.9, 1000.0), 3.0)

    def test_force_end_pulls_the_budget_in(self):
        now = 50_000.0
        fn = self._fn({"round_duration_hours": 3.0, "force_end_at": now + 600})
        self.assertAlmostEqual(fn(1.0, now), 1.0 + 600 / 3600)

    def test_past_force_end_never_goes_below_elapsed(self):
        now = 50_000.0
        fn = self._fn({"round_duration_hours": 3.0, "force_end_at": now - 1800})
        self.assertAlmostEqual(fn(1.0, now), 1.0)
        fn = self._fn({"round_duration_hours": 3.0, "force_end_at": now - 1800})
        self.assertAlmostEqual(fn(2.9, now), 2.9)

    def test_far_force_end_does_not_extend_the_budget(self):
        now = 50_000.0
        fn = self._fn({"round_duration_hours": 3.0, "force_end_at": now + 10 * 3600})
        self.assertAlmostEqual(fn(1.0, now), 2.0)


class CohortNumbers(unittest.TestCase):
    def test_duos_only_suffix_follows_overflow(self):
        self.assertIn("""{' (duos only)' if MATCHMAKING['POOL_OVERFLOW_MAX'] == 0 else ''}""", SOURCE)
        self.assertNotIn("""overflow={MATCHMAKING['POOL_OVERFLOW_MAX']} (duos only)""", SOURCE)

    def test_overflow_default_is_the_callers_choice(self):
        self.assertEqual(P.resolve_overflow_max(None, default=0), 0)
        self.assertEqual(P.resolve_overflow_max("junk", default=0), 0)
        self.assertEqual(P.resolve_overflow_max("1.0", default=0), 1)
        self.assertEqual(P.resolve_overflow_max(None), 1)

    def test_server_passes_the_raw_overflow_value(self):
        self.assertIn('"POOL_OVERFLOW_MAX": os.getenv("CROWDGPT_POOL_OVERFLOW_MAX", "0")', SOURCE)
        self.assertIn('resolve_overflow_max(MATCHMAKING["POOL_OVERFLOW_MAX"], default=0)', SOURCE)

    def test_public_cohort_numbers_follow_matchmaking(self):
        self.assertIn('CROSS_CHECK["COHORT_SIZE"] = MATCHMAKING["POOL_SIZE"]', SOURCE)
        self.assertIn('CROSS_CHECK["MAX_OVERFLOW"] = MATCHMAKING["POOL_OVERFLOW_MAX"]', SOURCE)
        self.assertIn('"maxCohortSize": POOL_POLICY.hard_cap(MATCHMAKING["POOL_SIZE"], '
                      'MATCHMAKING["POOL_OVERFLOW_MAX"])', SOURCE)
        # The aliases must come after the overflow value is resolved.
        self.assertLess(SOURCE.index('resolve_overflow_max(MATCHMAKING["POOL_OVERFLOW_MAX"]'),
                        SOURCE.index('CROSS_CHECK["MAX_OVERFLOW"] = MATCHMAKING'))


if __name__ == "__main__":
    unittest.main()
