"""Verify the control/matrix mapping, clipping, norms and cross-checks on two chunks."""
import hashlib
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

try:
    import numpy as np
    import torch
except ImportError as missing:
    raise unittest.SkipTest(str(missing))
from crowdgpt_server import krum_stream as K
from crowdgpt_server import spk3


class TestProtectedControls(unittest.TestCase):
    def test_readers_and_validation(self):
        spans = [(100, 1), (101, 4)]
        layout = struct.pack("<IIII", 100, 1, 101, 4)
        values = np.array([1.23e-8, 1, 2, 3, 4], dtype="<f4")
        chunk = np.arange(256, dtype="<u2").tobytes() + bytes(64) + struct.pack("<4e", .125, 0, 0, 0)
        compact = struct.pack("<4sIIIII", b"SPK2", 4096, 2, 8192, 256, 256) + chunk * 2
        with tempfile.TemporaryDirectory() as tmp, patch.multiple(
                spk3, MODEL=8197, COMPACT=8192, CONTROLS=5, SPAN_BYTES=16,
                PREFIX=44, LAYOUT=hashlib.sha256(layout).hexdigest()):
            raw = spk3.pack(spans, [values[:1], values[1:]], compact)
            self.assertEqual(len(raw), spk3.block_bytes())
            block = spk3.clip(raw, .5)
            path = Path(tmp) / "upload"
            h = json.dumps(dict(baseCodec="sparse", baseBytes=len(block))).encode()
            path.write_bytes(struct.pack("<I", len(h)) + h + block + b"tail")
            df = K.open_delta(path, 8197)
            self.assertEqual(K._sparse_entry_count(df), 517)
            idx, val = K.load_sparse_vec(df)
            self.assertTrue(bool((idx[1:] > idx[:-1]).all()))
            self.assertEqual(idx[256 + 5].item(), 4101)
            np.testing.assert_array_equal(val[100:105].numpy(), values * .5)
            self.assertAlmostEqual(K.sparse_norm_and_validate(path, df, 8197), val.double().norm().item())
            expected = torch.zeros(8197).index_add_(0, idx, val)
            for budget in (1, 1024**2):
                distances, bad, norms = K.streaming_pairwise_sq_l2([df, df], max_ram_bytes=budget)
                self.assertFalse(any(bad))
                self.assertAlmostEqual(distances[0, 1].item(), 0., places=5)
                self.assertAlmostEqual(norms[0].item(), expected.double().square().sum().item(), places=5)
            reader = K.open_base_delta_band_reader(df)
            try:
                for a, b in ((0, 101), (101, 103), (103, 8197), (0, 8197)):
                    acc = torch.zeros(b - a)
                    reader.accumulate_band(a, b, acc, .5)
                    self.assertTrue(torch.equal(acc, expected[a:b] * .5))
            finally:
                reader.close()
            for bad in (raw[:-1], raw + b"!", raw[:8] + bytes(16) + raw[24:],
                        raw[:24] + struct.pack("<f", float("nan")) + raw[28:]):
                with self.assertRaises(ValueError):
                    K._parse_sparse(bad, 8197)
