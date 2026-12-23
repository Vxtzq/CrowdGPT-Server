"""Precision and short-read regression tests for krum_stream."""
from __future__ import annotations

import struct
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    import torch
    import krum_stream
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


@unittest.skipUnless(HAS_TORCH, "needs torch")
class KrumStreamPrecisionAndTailTests(unittest.TestCase):
    def test_sparse_dot_accumulates_in_float64(self):
        # Construct a large positive + negative pair plus many small 1.0 terms that would
        # suffer catastrophic cancellation in float32 (1e8 + 1.0 == 1e8 in float32).
        n_small = 1000
        idx = torch.arange(n_small + 2, dtype=torch.int64)
        vi = torch.ones(n_small + 2, dtype=torch.float32)
        vj = torch.ones(n_small + 2, dtype=torch.float32)
        vi[0] = 1e4
        vj[0] = 1e4     # +1e8
        vi[1] = -1e4
        vj[1] = 1e4     # -1e8
        # Order puts +1e8 first, then 1000 * 1.0, then -1e8 last so float32 loses precision.
        order = torch.cat([torch.tensor([0]), torch.arange(2, n_small + 2), torch.tensor([1])])
        vi = vi[order]
        vj = vj[order]
        got = krum_stream.sparse_dot(idx, vi, idx, vj)
        self.assertAlmostEqual(got, float(n_small), places=3)

    def test_read_engram_tail_returns_none_on_truncated_indices_or_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "delta.bin"
            # Truncated index section: claims 4 rows, only 2 uint32 indices present.
            p.write_bytes(struct.pack("<I", 4) + struct.pack("<2I", 1, 2))
            df = SimpleNamespace(path=str(p), base_offset=0, base_bytes=0)
            self.assertEqual(krum_stream.read_engram_tail(df, dim=8), (None, None))

            # Complete indices (2 rows), truncated bf16 values (only 3 bytes instead of 2*8*2=32).
            p.write_bytes(struct.pack("<I", 2) + struct.pack("<2I", 10, 20) + b"\x00\x00\x00")
            self.assertEqual(krum_stream.read_engram_tail(df, dim=8), (None, None))

            # Non-positive dim guard.
            self.assertEqual(krum_stream.read_engram_tail(df, dim=0), (None, None))

            # Valid tail parses cleanly with exact shape (2, 4).
            p.write_bytes(struct.pack("<I", 2) + struct.pack("<2I", 10, 20) + (b"\x00\x3f" * (2 * 4)))
            idx, vals = krum_stream.read_engram_tail(df, dim=4)
            self.assertEqual(idx.tolist(), [10, 20])
            self.assertEqual(tuple(vals.shape), (2, 4))


if __name__ == "__main__":
    unittest.main()
