"""Pool step budget must honour X-Client-Tokens-Per-Sec against POOL_COMPLETE_S."""

import math
import unittest
from pathlib import Path

import pool_policy as P

SERVER_SRC = (Path(__file__).resolve().parents[1] / "server.py").read_text(encoding="utf-8")


class ParseTokensPerSecTest(unittest.TestCase):
    def test_valid_values(self):
        self.assertEqual(P.parse_tokens_per_sec("360"), 360.0)
        self.assertEqual(P.parse_tokens_per_sec(" 412.5 "), 412.5)

    def test_missing_or_invalid_returns_zero(self):
        for bad in (None, "", "   ", "abc", "0", "-50", "nan", "inf", "-inf"):
            self.assertEqual(P.parse_tokens_per_sec(bad), 0.0, repr(bad))

    def test_clamps_to_max_tps(self):
        self.assertEqual(P.parse_tokens_per_sec("5000000", max_tps=1_000_000.0), 1_000_000.0)


class CapStepsForThroughputTest(unittest.TestCase):
    # Default model: bs=2, maxSeqLen=2048 -> 4096 tokens/step; POOL_COMPLETE_S=4500s (75 min)
    KW = dict(pool_complete_s=75 * 60, tokens_per_step=2 * 2048, accum_steps=8, budget_frac=0.75)

    def test_no_reported_throughput_leaves_vram_steps_unchanged(self):
        steps, slowest = P.cap_steps_for_throughput(1437, [0.0, None], **self.KW)
        self.assertEqual(steps, 1437)
        self.assertIsNone(slowest)

    def test_slow_unified_memory_mac_is_capped_to_fit_pool_deadline(self):
        # 32 GB M1 Max: 23 GB budget -> VRAM formula gives 1437 steps, but 350 tok/s fits 288 steps in 56.25 min
        steps, slowest = P.cap_steps_for_throughput(1437, [350.0, 1200.0], **self.KW)
        self.assertEqual(slowest, 350.0)
        self.assertEqual(steps, 288)
        self.assertEqual(steps % 8, 0)
        # Verify the resulting task actually finishes well inside the 75-minute deadline
        train_s = (steps * 4096) / 350.0
        self.assertLess(train_s, 75 * 60 * 0.76)

    def test_fast_gpu_is_never_raised_above_vram_steps(self):
        steps, slowest = P.cap_steps_for_throughput(1500, [8000.0, 9500.0], **self.KW)
        self.assertEqual(slowest, 8000.0)
        self.assertEqual(steps, 1500)

    def test_tiny_or_spoofed_throughput_hits_minimum_floor(self):
        steps, slowest = P.cap_steps_for_throughput(500, [0.5], **self.KW)
        self.assertEqual(slowest, 0.5)
        self.assertEqual(steps, 16)  # accum_steps * 2

    def test_floor_never_exceeds_vram_steps(self):
        steps, _ = P.cap_steps_for_throughput(4, [0.5], **self.KW)
        self.assertEqual(steps, 4)

    def test_server_wires_header_and_cap(self):
        self.assertIn('X-Client-Tokens-Per-Sec', SERVER_SRC)
        self.assertIn('POOL_POLICY.parse_tokens_per_sec', SERVER_SRC)
        self.assertIn('POOL_POLICY.cap_steps_for_throughput', SERVER_SRC)


if __name__ == "__main__":
    unittest.main()
