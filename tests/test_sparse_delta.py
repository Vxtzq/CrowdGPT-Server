"""Sparse (`SPK1`) delta blocks: the server half of the transfer cut.

The wire contract lives in two places by necessity — the client encodes, the server
decodes — so these tests build a file byte-for-byte the way the client's
`_write_delta_file_sparse` does and assert the server reads it correctly. The
failure mode being guarded against is subtle: a sparse delta has a *variable-length*
base block, so every reader that assumes `model_size * 2` silently reads the engram
tail from the wrong offset and aggregates garbage.
"""
import json
import struct
import unittest
from unittest.mock import patch

try:  # pragma: no cover - depends on the environment, not on the code
    import pytest  # noqa: F401
    import torch  # noqa: F401
except ImportError as _missing:  # pragma: no cover
    raise unittest.SkipTest(f"needs pytest and torch: {_missing}")

import numpy as np

from crowdgpt_server import krum_stream as K

MODEL_SIZE = 8
DIM = 2


def _sparse_block(entries, total=MODEL_SIZE):
    idx = np.array([e[0] for e in entries], dtype=np.uint32)
    vals = torch.tensor([e[1] for e in entries], dtype=torch.float32).to(torch.bfloat16)
    return (K.SPARSE_MAGIC + struct.pack("<II", len(entries), total)
            + idx.tobytes() + vals.view(torch.int16).numpy().astype(np.uint16).tobytes())


def _delta_file(tmpdir, entries, *, engram=(), codec="sparse", total=MODEL_SIZE):
    """Write a delta exactly like the client does: header, base block, engram tail."""
    if codec == "sparse":
        block = _sparse_block(entries, total=total)
    else:                                        # dense: plain bf16 values, no indices
        t = torch.tensor([float(v) for v in entries], dtype=torch.float32).to(torch.bfloat16)
        block = t.view(torch.int16).numpy().astype(np.uint16).tobytes()
    meta = {"taskId": "t", "isDelta": True, "hasEngram": bool(len(engram)),
            "engramSparseCount": len(engram)}
    if codec == "sparse":
        meta.update({"baseCodec": "sparse", "baseBytes": len(block), "baseCount": len(entries)})
    head = json.dumps(meta).encode()
    path = f"{tmpdir}/delta.bin"
    with open(path, "wb") as f:
        f.write(struct.pack("<I", len(head))); f.write(head); f.write(block)
        f.write(struct.pack("<I", len(engram)))
        for row, values in engram:
            f.write(struct.pack("<I", row))
            f.write(torch.tensor(values, dtype=torch.float32).to(torch.bfloat16)
                    .view(torch.int16).numpy().astype(np.uint16).tobytes())
    return path, block


class SparseReadTest(unittest.TestCase):
    def setUp(self):
        import tempfile
        self.tmp = tempfile.mkdtemp()

    def test_header_declares_a_variable_length_block(self):
        path, block = _delta_file(self.tmp, [(1, 2.0), (5, -1.0)])
        df = K.open_delta(path, MODEL_SIZE)
        self.assertEqual(df.base_codec, "sparse")
        self.assertEqual(df.base_bytes, len(block))
        self.assertNotEqual(df.base_bytes, MODEL_SIZE * 2)   # the whole point

    def test_dense_deltas_keep_the_old_arithmetic(self):
        path, _ = _delta_file(self.tmp, [0.5] * MODEL_SIZE, codec="dense")
        df = K.open_delta(path, MODEL_SIZE)
        self.assertEqual(df.base_codec, "dense")
        self.assertEqual(df.base_bytes, MODEL_SIZE * 2)
        self.assertEqual([round(float(v), 2) for v in K._read_base(df)], [0.5] * MODEL_SIZE)

    def test_a_sparse_block_reconstructs_as_a_dense_delta(self):
        path, _ = _delta_file(self.tmp, [(1, 2.0), (5, -1.0)])
        df = K.open_delta(path, MODEL_SIZE)
        v = K._read_base(df)
        self.assertEqual(v.numel(), MODEL_SIZE)
        self.assertEqual(round(float(v[1]), 3), 2.0)
        self.assertEqual(round(float(v[5]), 3), -1.0)
        self.assertEqual(float(v.abs().sum()), 3.0)          # nothing invented elsewhere

    def test_the_merge_path_scatters_with_the_scale(self):
        path, _ = _delta_file(self.tmp, [(1, 2.0), (5, -1.0)])
        df = K.open_delta(path, MODEL_SIZE)
        w = torch.zeros(MODEL_SIZE)
        K.stream_add_base_delta(w, df, 0.5)
        self.assertEqual([round(float(x), 3) for x in w.tolist()], [0, 1, 0, 0, 0, -0.5, 0, 0])

    def test_the_outer_momentum_pair_scatter_uses_both_scales(self):
        path, _ = _delta_file(self.tmp, [(1, 2.0), (5, -1.0)])
        df = K.open_delta(path, MODEL_SIZE)
        w = torch.zeros(MODEL_SIZE); g = torch.zeros(MODEL_SIZE)
        K.stream_add_base_delta_pair(w, 0.8, g, -0.2, df)
        self.assertEqual(round(float(w[1]), 3), 1.6)
        self.assertEqual(round(float(g[1]), 3), -0.4)
        self.assertEqual(round(float(g[5]), 3), 0.2)

    def test_the_engram_tail_is_found_after_the_entries_not_after_a_dense_block(self):
        """A reader using `base_bytes` sees the tail; one using `model_size*2` would not."""
        path, _ = _delta_file(self.tmp, [(1, 2.0)], engram=[(3, [0.5, -0.5])])
        df = K.open_delta(path, MODEL_SIZE)
        with open(path, "rb") as f:
            f.seek(df.base_offset + df.base_bytes)
            count = struct.unpack("<I", f.read(4))[0]
            row = struct.unpack("<I", f.read(4))[0]
        self.assertEqual(count, 1)
        self.assertEqual(row, 3)
        # And the wrong offset really does disagree, so this test can fail.
        self.assertNotEqual(df.base_offset + MODEL_SIZE * 2, df.base_offset + df.base_bytes)

    def test_a_block_for_the_wrong_model_is_rejected(self):
        path, _ = _delta_file(self.tmp, [(1, 2.0)])
        df = K.open_delta(path, MODEL_SIZE)
        with self.assertRaises(ValueError):
            K._parse_sparse(K._read_block(df), MODEL_SIZE + 1)

    def test_a_truncated_block_is_rejected(self):
        with self.assertRaises(ValueError):
            K._parse_sparse(K.SPARSE_MAGIC + struct.pack("<II", 4, MODEL_SIZE) + b"\x00" * 6,
                            MODEL_SIZE)

    def test_a_dense_block_is_not_parsed_as_sparse(self):
        with self.assertRaises(ValueError):
            K._parse_sparse(b"\x00" * 20, MODEL_SIZE)


class SparseCrossCheckTest(unittest.TestCase):
    """The geometric gate must keep its *exact* meaning on sparse deltas.

    The dense path computes ‖a−b‖² directly. The sparse path uses
    ‖a−b‖² = ‖a‖² + ‖b‖² − 2⟨a,b⟩ over the union of two index arrays, which is the same
    number in exact arithmetic — so thresholds tuned on dense deltas need no retuning, and
    an honest peer is not flagged for a coordinate the encoding never carried.
    """

    def setUp(self):
        import tempfile
        self.dirs = [tempfile.mkdtemp() for _ in range(4)]

    def test_the_dot_product_matches_a_dense_dot(self):
        torch.manual_seed(0)
        a, b = torch.randn(64), torch.randn(64)
        ia = torch.nonzero(a.abs() > 0.5).reshape(-1)
        ib = torch.nonzero(b.abs() > 0.5).reshape(-1)
        # the sparse vectors ARE the truncations, so the dense comparison is on those, not on
        # the untouched `a` and `b` — otherwise the test would be measuring the truncation
        a_sp, b_sp = torch.zeros(64), torch.zeros(64)
        a_sp[ia] = a[ia]; b_sp[ib] = b[ib]
        self.assertAlmostEqual(K.sparse_dot(ia, a[ia], ib, b[ib]),
                               float((a_sp * b_sp).sum()), places=5)

    def test_pairwise_l2_matches_the_dense_computation(self):
        torch.manual_seed(1)
        # compare on the values that actually go on the wire (bf16), so the only difference
        # between the two paths is the encoding, not the rounding
        a = torch.randn(64).to(torch.bfloat16).float()
        b = torch.randn(64).to(torch.bfloat16).float()
        ia = torch.nonzero(a.abs() > 0.3).reshape(-1)
        ib = torch.nonzero(b.abs() > 0.3).reshape(-1)
        a_sp, b_sp = torch.zeros(64), torch.zeros(64)
        a_sp[ia] = a[ia]; b_sp[ib] = b[ib]
        pa, _ = _delta_file(self.dirs[0], [(int(i), float(a[i])) for i in ia], total=64)
        pb, _ = _delta_file(self.dirs[1], [(int(i), float(b[i])) for i in ib], total=64)
        dfs = [K.open_delta(pa, 64), K.open_delta(pb, 64)]
        dist, bad, sq = K.streaming_pairwise_sq_l2(dfs, max_ram_bytes=1 << 30)
        self.assertEqual(bad, [False, False])
        self.assertAlmostEqual(float(dist[0, 1]), float(((a_sp - b_sp) ** 2).sum()), places=3)
        self.assertAlmostEqual(float(sq[0]), float((a_sp * a_sp).sum()), places=3)

    def test_a_repeated_index_is_summed_before_comparison(self):
        """`index_add_` adds repeats when the delta is applied, so the gate must too."""
        path, _ = _delta_file(self.dirs[0], [(3, 1.0), (3, 2.0)])
        idx, vals = K.load_sparse_vec(K.open_delta(path, MODEL_SIZE))
        self.assertEqual(idx.tolist(), [3])
        self.assertAlmostEqual(float(vals[0]), 3.0, places=3)

    def test_a_mixed_cohort_falls_back_to_the_dense_path(self):
        sp, _ = _delta_file(self.dirs[0], [(1, 2.0)])
        dn, _ = _delta_file(self.dirs[1], [0.5] * MODEL_SIZE, codec="dense")
        dist, bad, sq = K.streaming_pairwise_sq_l2(
            [K.open_delta(sp, MODEL_SIZE), K.open_delta(dn, MODEL_SIZE)])
        self.assertEqual(bad, [False, False])
        self.assertGreater(float(dist[0, 1]), 0.0)

    def _same_result_in_both_ways(self, dfs):
        """The answer may not depend on whether the vectors fit in the RAM budget."""
        whole = K.streaming_pairwise_sq_l2(dfs, max_ram_bytes=1 << 30)
        with patch.object(K, "load_sparse_vec", side_effect=AssertionError("over budget")):
            banded = K.streaming_pairwise_sq_l2(dfs, max_ram_bytes=1)
        self.assertEqual(banded[1], whole[1])
        torch.testing.assert_close(banded[0], whole[0], rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(banded[2], whole[2], rtol=1e-5, atol=1e-6)
        return banded

    def test_a_cohort_over_budget_is_still_measured(self):
        a, _ = _delta_file(self.dirs[0], [(1, 2.0), (5, -1.0)])
        b, _ = _delta_file(self.dirs[1], [(1, -2.0), (6, 3.0)])
        dist, bad, sq = self._same_result_in_both_ways(
            [K.open_delta(a, MODEL_SIZE), K.open_delta(b, MODEL_SIZE)])
        self.assertEqual(bad, [False, False])
        self.assertAlmostEqual(float(dist[0, 1]), 16.0 + 1.0 + 9.0, places=3)
        self.assertEqual([round(float(v), 3) for v in sq], [5.0, 13.0])

    def test_repeated_and_unordered_entries_over_budget(self):
        a, _ = _delta_file(self.dirs[0], [(6, 1.0), (3, 1.0), (3, 2.0)])
        b, _ = _delta_file(self.dirs[1], [(3, 3.0), (6, 1.0)])
        dist, _, _ = self._same_result_in_both_ways(
            [K.open_delta(a, MODEL_SIZE), K.open_delta(b, MODEL_SIZE)])
        self.assertAlmostEqual(float(dist[0, 1]), 0.0, places=5)

    def test_both_containers_over_budget_across_several_bands(self):
        rng = np.random.default_rng(7)
        total = 5 * 4096 + 123
        a = rng.normal(size=total).astype(np.float32)
        b = (a + 0.3 * rng.normal(size=total)).astype(np.float32)
        block = SPK2Test._block(a, 0.2)
        pa = f"{self.dirs[0]}/spk2.bin"
        head = json.dumps({"baseCodec": "sparse", "baseBytes": len(block)}).encode()
        with open(pa, "wb") as f:
            f.write(struct.pack("<I", len(head)) + head + block + struct.pack("<I", 0))
        top = np.sort(np.argsort(-np.abs(b))[:total // 5])
        pb, _ = _delta_file(self.dirs[1], [(int(i), float(b[i])) for i in top], total=total)
        with patch.object(K, "_PAIRWISE_BAND", 8192):
            _, bad, _ = self._same_result_in_both_ways(
                [K.open_delta(pa, total), K.open_delta(pb, total)])
        self.assertEqual(bad, [False, False])

    def test_unusable_deltas_are_still_caught_over_budget(self):
        good, _ = _delta_file(self.dirs[0], [(1, 2.0), (5, -1.0)])
        nan, _ = _delta_file(self.dirs[1], [(1, float("nan"))])
        empty, _ = _delta_file(self.dirs[2], [])
        cut, _ = _delta_file(self.dirs[3], [(1, 2.0), (5, -1.0)])
        with open(cut, "r+b") as f:
            f.truncate(K.open_delta(cut, MODEL_SIZE).base_offset + 20)
        dfs = [K.open_delta(p, MODEL_SIZE) for p in (good, nan, empty, cut)]
        _, bad, sq = self._same_result_in_both_ways(dfs)
        self.assertEqual(bad, [False, True, True, True])
        self.assertEqual([float(v) for v in sq[1:]], [0.0, 0.0, 0.0])


class SPK2Test(unittest.TestCase):
    """The 2-bit container (`SPK2`): chunk-wise top-k + a per-chunk centroid codebook.

    Built here byte-for-byte the way `crowd_sparse.SPK2Writer` builds it, because the two
    repositories cannot import each other. If the encoder ever changes, these tests fail
    here instead of in production.
    """

    CHUNK = 4096

    def setUp(self):
        import tempfile
        self.tmp = tempfile.mkdtemp()

    @staticmethod
    def _block(vec, frac, chunk=4096, m_full_override=None):
        total = len(vec)
        n_chunks = (total + chunk - 1) // chunk
        parts, m_last = [], max(1, int(round(frac * chunk)))
        m_full = m_last if m_full_override is None else m_full_override
        for c in range(n_chunks):
            seg = np.asarray(vec[c * chunk:(c + 1) * chunk], dtype=np.float32)
            n = seg.size
            m = max(1, int(round(frac * n)))
            if c == n_chunks - 1:
                m_last = m
            idx = np.arange(n) if m >= n else np.sort(np.argpartition(-np.abs(seg), m - 1)[:m])
            vals = seg[idx]
            mu, sd = float(vals.mean()), (float(vals.std()) or 1.0)
            edges = np.linspace(mu - 6 * sd, mu + 6 * sd, 5)
            codes = np.clip(np.digitize(vals, edges[1:-1]), 0, 3).astype(np.uint8)
            cents = ((edges[:-1] + edges[1:]) * 0.5).astype(np.float32)
            for j in range(4):
                sel = codes == j
                if sel.any():
                    cents[j] = float(vals[sel].mean())
            parts.append(np.asarray(idx, dtype="<u2").tobytes())
            q = np.zeros(((m + 3) // 4) * 4, dtype=np.uint8)
            q[:m] = codes
            q = q.reshape(-1, 4)
            parts.append((q[:, 0] | (q[:, 1] << 2) | (q[:, 2] << 4) | (q[:, 3] << 6)).tobytes())
            parts.append(np.asarray(cents, dtype="<f2").tobytes())
        return (b"SPK2" + struct.pack("<IIIII", chunk, n_chunks, total, m_full, m_last)
                + b"".join(parts))

    @staticmethod
    def _expected(vec, frac, chunk=4096):
        idx_all, val_all = [], []
        for c in range(0, len(vec), chunk):
            seg = np.asarray(vec[c:c + chunk], dtype=np.float32)
            n = seg.size
            m = max(1, int(round(frac * n)))
            idx = np.arange(n) if m >= n else np.sort(np.argpartition(-np.abs(seg), m - 1)[:m])
            vals = seg[idx]
            mu, sd = float(vals.mean()), (float(vals.std()) or 1.0)
            edges = np.linspace(mu - 6 * sd, mu + 6 * sd, 5)
            codes = np.clip(np.digitize(vals, edges[1:-1]), 0, 3).astype(np.uint8)
            cents = np.asarray(((edges[:-1] + edges[1:]) * 0.5), dtype=np.float32)
            for j in range(4):
                sel = codes == j
                if sel.any():
                    cents[j] = float(vals[sel].mean())
            wire = np.asarray(cents, dtype="<f2").astype(np.float32)
            idx_all.append(c + idx)
            val_all.append(wire[codes.astype(np.int64)])
        return np.concatenate(idx_all), np.concatenate(val_all)

    def _file(self, block, total, engram=()):
        head = json.dumps({"baseCodec": "sparse", "baseBytes": len(block),
                           "tokensProcessed": 500}).encode()
        path = f"{self.tmp}/sk2.bin"
        with open(path, "wb") as f:
            f.write(struct.pack("<I", len(head))); f.write(head); f.write(block)
            f.write(struct.pack("<I", len(engram)))
        return path

    def test_it_decodes_to_exactly_what_the_writer_selected(self):
        vec = np.random.default_rng(5).normal(0, 1, 10_001).astype(np.float32)
        block = self._block(vec, 0.05)
        idx, val = K._parse_sparse(block, len(vec))
        exp_idx, exp_val = self._expected(vec, 0.05)
        self.assertEqual(idx.tolist(), exp_idx.tolist())
        self.assertTrue(np.allclose(val.numpy(), exp_val, atol=1e-6))

    def test_the_header_declares_the_2_bit_geometry(self):
        vec = np.random.default_rng(6).normal(0, 1, 9_000).astype(np.float32)
        block = self._block(vec, 0.02)
        chunk, n_chunks, total, m_full, m_last = struct.unpack("<IIIII", block[4:24])
        self.assertEqual((chunk, total), (self.CHUNK, 9_000))
        self.assertEqual(n_chunks, 3)                       # 4096 + 4096 + 808
        self.assertEqual(m_last, max(1, int(round(0.02 * 808))))
        self.assertEqual(block[:4], b"SPK2")

    def test_two_bits_per_value_and_two_bytes_per_offset(self):
        """The size claim: ~2.25 B/entry against 6 for SPK1 and 2 bytes per dense param."""
        vec = np.random.default_rng(7).normal(0, 1, 40 * self.CHUNK).astype(np.float32)
        block = self._block(vec, 0.02)
        idx, _ = K._parse_sparse(block, len(vec))
        per_entry = len(block) / idx.numel()
        self.assertLess(per_entry, 2.5)
        self.assertLess(len(block), len(vec) * 2 / 15)      # vs a dense bf16 delta

    def test_it_scatters_like_any_other_sparse_delta(self):
        vec = np.random.default_rng(8).normal(0, 1, 5_000).astype(np.float32)
        block = self._block(vec, 0.1)
        path = self._file(block, len(vec))
        w = torch.zeros(len(vec))
        K.stream_add_base_delta(w, K.open_delta(path, len(vec)), 1.0)
        idx, val = K._parse_sparse(block, len(vec))
        dense = torch.zeros(len(vec)); dense.index_add_(0, idx, val)
        self.assertTrue(torch.allclose(w, dense, atol=0, rtol=0))

    def test_the_engram_tail_is_found_after_the_2_bit_block(self):
        vec = np.random.default_rng(9).normal(0, 1, 5_000).astype(np.float32)
        block = self._block(vec, 0.1)
        path = self._file(block, len(vec))
        df = K.open_delta(path, len(vec))
        self.assertEqual(df.base_codec, "sparse")
        self.assertEqual(df.base_bytes, len(block))
        with open(path, "rb") as f:
            f.seek(df.base_offset + df.base_bytes)
            self.assertEqual(struct.unpack("<I", f.read(4))[0], 0)

    def test_a_wrong_flat_length_is_rejected(self):
        vec = np.random.default_rng(10).normal(0, 1, 5_000).astype(np.float32)
        block = self._block(vec, 0.1)
        with self.assertRaises(ValueError):
            K._parse_sparse(block, 5_001)

    def test_a_truncated_block_is_rejected(self):
        vec = np.random.default_rng(11).normal(0, 1, 5_000).astype(np.float32)
        block = self._block(vec, 0.1)
        with self.assertRaises(ValueError):
            K._parse_sparse(block[:60], 5_000)

    def test_a_chunk_count_that_cannot_describe_the_model_is_rejected(self):
        vec = np.random.default_rng(12).normal(0, 1, 5_000).astype(np.float32)
        bad = bytearray(self._block(vec, 0.1))
        bad[8:12] = (99).to_bytes(4, "little")              # n_chunks
        with self.assertRaises(ValueError):
            K._parse_sparse(bytes(bad), 5_000)

    def test_an_offset_outside_its_chunk_is_rejected(self):
        vec = np.random.default_rng(13).normal(0, 1, 5_000).astype(np.float32)
        bad = bytearray(self._block(vec, 0.1))
        m_full = int.from_bytes(bytes(bad[16:20]), "little")
        pos = 24 + (m_full - 1) * 2
        bad[pos:pos + 2] = (self.CHUNK + 3).to_bytes(2, "little")
        with self.assertRaises(ValueError):
            K._parse_sparse(bytes(bad), 5_000)

    def test_spk1_blocks_still_decode(self):
        """The magic selects the decoder; the older container must keep working."""
        path, _ = _delta_file(self.tmp, [(1, 2.0), (5, -1.0)])
        df = K.open_delta(path, MODEL_SIZE)
        idx, val = K._parse_sparse(K._read_block(df), MODEL_SIZE)
        self.assertEqual(idx.tolist(), [1, 5])
        self.assertEqual([round(float(v), 3) for v in val], [2.0, -1.0])


if __name__ == "__main__":
    unittest.main()
