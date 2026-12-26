"""Precision and short-read regression tests for krum_stream."""
from __future__ import annotations

import struct
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

if HAS_TORCH:
    from crowdgpt_server import krum_stream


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

    def test_spk1_band_reader_rejects_out_of_range_indices(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "oob.bin"
            total = 16
            # Index 99 is out of range for total=16.
            block = (krum_stream.SPARSE_MAGIC
                     + struct.pack("<II", 2, total)
                     + struct.pack("<2I", 1, 99)
                     + (b"\x00\x3f" * 2))
            p.write_bytes(block)
            df = SimpleNamespace(path=str(p), base_offset=0, base_bytes=len(block),
                                 base_codec="sparse", model_size=total)
            with self.assertRaises(ValueError):
                krum_stream.open_base_delta_band_reader(df)

    def test_bad_peer_distance_contract_matches_across_sparse_banded_and_dense(self):
        import json
        import numpy as np

        total = 16
        good_vec = torch.zeros(total, dtype=torch.float32)
        good_vec[1] = 2.0
        good_vec[5] = -1.0
        nan_vec = torch.zeros(total, dtype=torch.float32)
        nan_vec[1] = float("nan")

        def _write_spk1(path: Path, entries):
            idx = np.array([e[0] for e in entries], dtype="<u4")
            vals = torch.tensor([e[1] for e in entries], dtype=torch.float32).to(torch.bfloat16)
            block = (krum_stream.SPARSE_MAGIC + struct.pack("<II", len(entries), total)
                     + idx.tobytes() + vals.view(torch.uint16).numpy().tobytes())
            head = json.dumps({"baseCodec": "sparse", "baseBytes": len(block), "baseCount": len(entries)}).encode()
            path.write_bytes(struct.pack("<I", len(head)) + head + block)
            return krum_stream.open_delta(str(path), total)

        def _write_dense(path: Path, vec: torch.Tensor):
            raw = vec.to(torch.bfloat16).contiguous().view(torch.uint16).numpy().tobytes()
            head = json.dumps({"baseCodec": "dense"}).encode()
            path.write_bytes(struct.pack("<I", len(head)) + head + raw)
            return krum_stream.open_delta(str(path), total)

        with tempfile.TemporaryDirectory() as tmp:
            sp_good = _write_spk1(Path(tmp) / "sp_good.bin", [(1, 2.0), (5, -1.0)])
            sp_bad = _write_spk1(Path(tmp) / "sp_bad.bin", [(1, float("nan"))])
            dn_good = _write_dense(Path(tmp) / "dn_good.bin", good_vec)
            dn_bad = _write_dense(Path(tmp) / "dn_bad.bin", nan_vec)

            d_dense, b_dense, s_dense = krum_stream.streaming_pairwise_sq_l2([dn_good, dn_bad])
            d_sparse, b_sparse, s_sparse = krum_stream.streaming_pairwise_sq_l2([sp_good, sp_bad], max_ram_bytes=1 << 20)
            d_banded, b_banded, s_banded = krum_stream.streaming_pairwise_sq_l2([sp_good, sp_bad], max_ram_bytes=1)

        self.assertEqual(b_dense, [False, True])
        self.assertEqual(b_sparse, [False, True])
        self.assertEqual(b_banded, [False, True])
        torch.testing.assert_close(s_sparse, s_dense)
        torch.testing.assert_close(s_banded, s_dense)
        torch.testing.assert_close(d_sparse, d_dense)
        torch.testing.assert_close(d_banded, d_dense)
        # Good peer vs bad peer equals good peer's squared norm (5.0), not 0.0.
        self.assertAlmostEqual(float(d_sparse[0, 1]), 5.0, places=3)
        self.assertAlmostEqual(float(d_banded[0, 1]), 5.0, places=3)


if __name__ == "__main__":
    unittest.main()
