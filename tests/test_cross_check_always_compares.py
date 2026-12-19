"""The geometric cross-check compares every cohort, whatever the size of its deltas.

How many entries a delta has is up to the client that sent it, so the size of a pair must never
decide whether the pair is compared at all.
"""
import json
import os
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import krum_stream as K  # noqa: E402
import server  # noqa: E402

N = 4096


class CrossCheckAlwaysComparesTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name
        self.update = np.random.default_rng(0).normal(size=N).astype(np.float32)

    def _delta(self, name, vec, frac):
        idx = np.sort(np.argsort(-np.abs(vec))[:int(frac * N)])
        vals = torch.tensor(vec[idx], dtype=torch.float32).to(torch.bfloat16)
        block = (K.SPARSE_MAGIC + struct.pack("<II", len(idx), N) + idx.astype("<u4").tobytes()
                 + vals.view(torch.int16).numpy().tobytes())
        head = json.dumps({"baseCodec": "sparse", "baseBytes": len(block), "deltaSchema": "embproj1",
                           "optimizerSteps": 62, "tokensProcessed": 1000}).encode()
        path = os.path.join(self.dir, name)
        with open(path, "wb") as f:
            f.write(struct.pack("<I", len(head)) + head + block + struct.pack("<I", 0))
        return path

    def _check(self, *paths, entries_that_fit):
        with patch.dict(server.HARDEN, {"KRUM_RAM_BYTES": entries_that_fit * 12}):
            return server._legacy_cross_check_cohort(list(paths), N)

    def test_a_pair_too_big_for_the_budget_is_not_merged_unchecked(self):
        honest = self._delta("a", self.update, 0.0625)
        opposite = self._delta("b", -self.update, 0.2)
        kept, weights, _, discarded = self._check(honest, opposite, entries_that_fit=600)
        self.assertEqual((kept, weights), ([], []))
        self.assertEqual(sorted(discarded), sorted([honest, opposite]))

    def test_an_honest_pair_too_big_for_the_budget_still_counts(self):
        a = self._delta("a", self.update, 0.2)
        b = self._delta("b", self.update * 1.02, 0.2)
        kept, weights, flagged, discarded = self._check(a, b, entries_that_fit=600)
        self.assertEqual(kept, [a, b])
        self.assertEqual(weights, [0.5, 0.5])
        self.assertEqual((flagged, discarded), ([], []))

    def test_the_outlier_of_a_big_trio_is_flagged(self):
        a = self._delta("a", self.update, 0.0625)
        b = self._delta("b", self.update * 1.02, 0.0625)
        opposite = self._delta("c", -self.update, 0.2)
        kept, _, flagged, _ = self._check(a, b, opposite, entries_that_fit=600)
        self.assertEqual(kept, [a, b])
        self.assertEqual(flagged, [opposite])

    def test_nothing_is_merged_when_the_comparison_fails(self):
        for size in (2, 3):
            paths = [self._delta(f"d{i}", self.update, 0.0625) for i in range(size)]
            with self.subTest(size=size), \
                    patch.object(server, "streaming_pairwise_sq_l2", side_effect=OSError("disk")):
                kept, weights, flagged, discarded = server._legacy_cross_check_cohort(paths, N)
            self.assertEqual((kept, weights, flagged), ([], [], []))
            self.assertEqual(discarded, paths)


if __name__ == "__main__":
    unittest.main()
