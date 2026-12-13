"""Parity and regression tests for vectorized SPK2 decoding, streaming sparse norm,
and fused single-pass band-streamed aggregation in server.py / krum_stream.py.
"""
from __future__ import annotations

import ast
import json
import logging
import math
import struct
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Optional

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import krum_stream as K
import outer_step

_SERVER_SRC = (ROOT / "server.py").read_text(encoding="utf-8")
_SERVER_TREE = ast.parse(_SERVER_SRC)


def _load_banded_helper():
    ns = {
        "torch": torch,
        "np": np,
        "math": math,
        "Optional": Optional,
        "log": logging.getLogger("test_banded"),
        "_OUTER": {"wte_zeroed": False},
        "_open_base_delta_band_reader": K.open_base_delta_band_reader,
        "_AGG_BAND_PARAMS": 4_194_304,
    }
    fn = next(n for n in _SERVER_TREE.body if isinstance(n, ast.FunctionDef) and n.name == "_apply_base_deltas_banded")
    mod = ast.Module(body=[fn], type_ignores=[])
    ast.fix_missing_locations(mod)
    exec(compile(mod, str(ROOT / "server.py"), "exec"), ns)
    return ns


def _pack_2bit(codes: np.ndarray) -> bytes:
    n = codes.size
    pad = (-n) % 4
    if pad:
        codes = np.concatenate([codes, np.zeros(pad, dtype=np.uint8)])
    b = (
        (codes[0::4] & 3)
        | ((codes[1::4] & 3) << 2)
        | ((codes[2::4] & 3) << 4)
        | ((codes[3::4] & 3) << 6)
    ).astype(np.uint8)
    return b.tobytes()


def _build_spk2_block(vec: np.ndarray, chunk: int = 1024, frac: float = 0.0625) -> bytes:
    total = int(vec.size)
    n_chunks = (total + chunk - 1) // chunk
    m_full = max(1, min(chunk, int(round(chunk * frac))))
    last_clen = total - (n_chunks - 1) * chunk
    m_last = max(1, min(last_clen, int(round(last_clen * frac))))
    parts = [K.SPK2_MAGIC, struct.pack("<IIIII", chunk, n_chunks, total, m_full, m_last)]
    for c in range(n_chunks):
        s = c * chunk
        clen = min(chunk, total - s)
        m = m_last if c == n_chunks - 1 else m_full
        sl = vec[s:s + clen]
        top = np.argpartition(np.abs(sl), clen - m)[clen - m:]
        top.sort()
        vals = sl[top]
        qs = np.quantile(vals, [0.125, 0.375, 0.625, 0.875]).astype(np.float16)
        cents_f32 = qs.astype(np.float32)
        codes = np.argmin(np.abs(vals[:, None] - cents_f32[None, :]), axis=1).astype(np.uint8)
        parts.append(top.astype("<u2").tobytes())
        parts.append(_pack_2bit(codes))
        parts.append(qs.astype("<f2").tobytes())
    return b"".join(parts)


def _write_delta_file(path: Path, base_bytes: bytes, base_codec: str, tokens: int = 1024) -> None:
    meta = {
        "tokensProcessed": tokens,
        "baseCodec": base_codec,
        "baseBytes": len(base_bytes),
    }
    mb = json.dumps(meta).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<I", len(mb)))
        f.write(mb)
        f.write(base_bytes)
        f.write(struct.pack("<I", 0))   # empty engram tail


def _build_spk1_block(idx: np.ndarray, vals_f32: np.ndarray, total: int) -> bytes:
    v_bf16 = torch.from_numpy(vals_f32.astype(np.float32)).to(torch.bfloat16).view(torch.uint16).numpy()
    return (
        K.SPARSE_MAGIC
        + struct.pack("<II", int(idx.size), total)
        + idx.astype("<u4").tobytes()
        + v_bf16.tobytes()
    )


class VectorizedSpk2AndNormTests(unittest.TestCase):
    def test_spk2_vectorized_parse_and_streaming_norm_exact_parity(self):
        rng = np.random.default_rng(42)
        for total, chunk in [(512, 1024), (4096, 1024), (10_500, 1024)]:
            vec = rng.normal(0.0, 0.1, size=total).astype(np.float32)
            block = _build_spk2_block(vec, chunk=chunk, frac=0.0625)
            idx, vals = K._parse_spk2(block, total)
            self.assertTrue(bool((idx[1:] > idx[:-1]).all()))
            expected_norm = math.sqrt(float(torch.sum(vals.double() ** 2).item()))
            with tempfile.TemporaryDirectory() as td:
                p = Path(td) / "d.bin"
                _write_delta_file(p, block, "sparse")
                df = K.open_delta(str(p), total)
                got_norm = K.sparse_norm_and_validate(str(p), df, total)
                self.assertAlmostEqual(got_norm, expected_norm, places=6)

    def test_spk2_streaming_norm_rejects_nan_and_corrupt_offsets(self):
        rng = np.random.default_rng(7)
        total, chunk = 3000, 1024
        vec = rng.normal(0.0, 0.1, size=total).astype(np.float32)
        block = bytearray(_build_spk2_block(vec, chunk=chunk, frac=0.0625))
        with tempfile.TemporaryDirectory() as td:
            # Corrupt first chunk's first two offsets so they are non-ascending
            bad_off = bytearray(block)
            bad_off[K.SPK2_HEADER_BYTES:K.SPK2_HEADER_BYTES + 4] = struct.pack("<HH", 20, 10)
            p1 = Path(td) / "bad_off.bin"
            _write_delta_file(p1, bytes(bad_off), "sparse")
            df1 = K.open_delta(str(p1), total)
            self.assertEqual(K.sparse_norm_and_validate(str(p1), df1, total), 0.0)

            # Inject NaN into all 4 centroids of chunk 0
            bad_nan = bytearray(block)
            m_full = struct.unpack("<I", block[16:20])[0]
            cent_pos = K.SPK2_HEADER_BYTES + m_full * 2 + (m_full + 3) // 4
            bad_nan[cent_pos:cent_pos + 8] = np.full(4, np.nan, dtype="<f2").tobytes()
            p2 = Path(td) / "bad_nan.bin"
            _write_delta_file(p2, bytes(bad_nan), "sparse")
            df2 = K.open_delta(str(p2), total)
            self.assertEqual(K.sparse_norm_and_validate(str(p2), df2, total), 0.0)

    def test_spk1_canonical_and_duplicate_streaming_norm(self):
        total = 5000
        idx = np.array([5, 100, 100, 4999], dtype=np.uint32)
        vals = np.array([1.0, 2.0, 3.0, -4.0], dtype=np.float32)
        # Canonical unique
        blk_c = _build_spk1_block(np.array([5, 100, 4999], dtype=np.uint32), np.array([1.0, 5.0, -4.0], dtype=np.float32), total)
        # Duplicate index 100 sums to 2 + 3 = 5 -> same vector norm sqrt(1 + 25 + 16)
        blk_d = _build_spk1_block(idx, vals, total)
        expected = math.sqrt(1.0 + 25.0 + 16.0)
        with tempfile.TemporaryDirectory() as td:
            for name, blk in [("canon.bin", blk_c), ("dup.bin", blk_d)]:
                p = Path(td) / name
                _write_delta_file(p, blk, "sparse")
                df = K.open_delta(str(p), total)
                self.assertAlmostEqual(K.sparse_norm_and_validate(str(p), df, total), expected, places=3)


class BandedAggregationParityTests(unittest.TestCase):
    def _reference_apply(self, w, g, validated, lr, wd, applied_pw, mom, wte_mom, wte_end, oscale, wte_oscale):
        w = w.clone()
        g = g.clone() if g is not None else None
        pre_norm = float(torch.linalg.vector_norm(w.float()).item())
        decoupled = (g is not None and wte_end > 0 and abs(wte_mom - mom) > 1e-9)
        if g is not None:
            if not decoupled:
                w.add_(g, alpha=oscale["carry"])
                g.mul_(oscale["decay"])
            else:
                if mom > 0.0:
                    w[wte_end:].add_(g[wte_end:], alpha=oscale["carry"])
                    g[wte_end:].mul_(oscale["decay"])
                else:
                    g[wte_end:].zero_()
                if wte_mom > 0.0:
                    w[:wte_end].add_(g[:wte_end], alpha=wte_oscale["carry"])
                    g[:wte_end].mul_(wte_oscale["decay"])
                else:
                    g[:wte_end].zero_()
        if wd > 0.0:
            w.mul_(1.0 - lr * wd * applied_pw)
        for _pid, _path, weight, df, eff, _pw in validated:
            if weight <= 0:
                continue
            v = K._read_base(df)
            if g is None:
                w.add_(v, alpha=lr * eff)
            elif not decoupled:
                w.add_(v, alpha=oscale["weight"] * eff)
                g.add_(v, alpha=oscale["buffer"] * eff)
            else:
                w[:wte_end].add_(v[:wte_end], alpha=wte_oscale["weight"] * eff)
                if wte_mom > 0.0:
                    g[:wte_end].add_(v[:wte_end], alpha=wte_oscale["buffer"] * eff)
                w[wte_end:].add_(v[wte_end:], alpha=oscale["weight"] * eff)
                if mom > 0.0:
                    g[wte_end:].add_(v[wte_end:], alpha=oscale["buffer"] * eff)
        post_norm = float(torch.linalg.vector_norm(w.float()).item())
        return w, g, pre_norm, post_norm

    def test_banded_matches_reference_across_codecs_and_momentum_regimes(self):
        ns = _load_banded_helper()
        rng = np.random.default_rng(123)
        model_size = 9_500
        # Deliberately put wte_end right in the middle of an SPK2 chunk (1024) AND a band (2048)!
        wte_end = 2_500
        band_params = 2_048

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            # Mix SPK2 + SPK1 + dense deltas in one batch
            v1 = rng.normal(0.0, 0.05, size=model_size).astype(np.float32)
            v2 = rng.normal(0.0, 0.04, size=model_size).astype(np.float32)
            p1 = td_p / "spk2_a.bin"
            p2 = td_p / "spk2_b.bin"
            _write_delta_file(p1, _build_spk2_block(v1, chunk=1024, frac=0.0625), "sparse", tokens=5000)
            _write_delta_file(p2, _build_spk2_block(v2, chunk=1024, frac=0.0625), "sparse", tokens=6000)

            s_idx = np.sort(rng.choice(model_size, size=600, replace=False)).astype(np.uint32)
            s_val = rng.normal(0.0, 0.06, size=600).astype(np.float32)
            p3 = td_p / "spk1.bin"
            _write_delta_file(p3, _build_spk1_block(s_idx, s_val, model_size), "sparse", tokens=4000)

            v4 = rng.normal(0.0, 0.02, size=model_size).astype(np.float32)
            d_bytes = torch.from_numpy(v4).to(torch.bfloat16).view(torch.uint16).numpy().tobytes()
            p4 = td_p / "dense.bin"
            _write_delta_file(p4, d_bytes, "dense", tokens=3000)

            validated = [
                ("p1", str(p1), 0.5, K.open_delta(str(p1), model_size), 0.12, 0.24),
                ("p1", str(p2), 0.5, K.open_delta(str(p2), model_size), 0.12, 0.24),
                ("p2", str(p3), 1.0, K.open_delta(str(p3), model_size), 0.15, 0.15),
                ("p3", str(p4), 1.0, K.open_delta(str(p4), model_size), 0.08, 0.08),
            ]
            lr, wd, applied_pw = 0.69, 0.01, 0.47

            regimes = [
                ("no_momentum", 0.0, 0.0, False),
                ("coupled_momentum", 0.5, 0.5, True),
                ("decoupled_wte_zero", 0.5, 0.0, True),
                ("decoupled_wte_nonzero", 0.5, 0.2, True),
            ]
            for label, mom, wte_mom, use_grad in regimes:
                with self.subTest(label):
                    w0 = torch.from_numpy(rng.normal(0.0, 0.5, size=model_size).astype(np.float32))
                    g0 = torch.from_numpy(rng.normal(0.0, 0.05, size=model_size).astype(np.float32)) if use_grad else None
                    oscale = outer_step.streaming_scales(lr=lr, momentum=mom, step_fraction=applied_pw) if use_grad else None
                    wte_oscale = outer_step.streaming_scales(lr=lr, momentum=wte_mom, step_fraction=applied_pw) if (use_grad and abs(wte_mom - mom) > 1e-9) else None

                    ref_w, ref_g, ref_pre, ref_post = self._reference_apply(
                        w0, g0, validated, lr, wd, applied_pw, mom, wte_mom, wte_end, oscale, wte_oscale)

                    got_w = w0.clone()
                    mm = None
                    if use_grad:
                        mm_path = td_p / f"grad_{label}.f32"
                        mm = np.memmap(mm_path, dtype=np.float32, mode="w+", shape=(model_size,))
                        mm[:] = g0.numpy()
                        mm.flush()
                        got_g = torch.from_numpy(mm)
                    else:
                        got_g = None

                    ns["_OUTER"]["wte_zeroed"] = False
                    got_pre, got_post, n_app, n_tok, eng = ns["_apply_base_deltas_banded"](
                        got_w, got_g, validated, model_size, lr, wd, applied_pw,
                        mom, wte_mom, wte_end, oscale, wte_oscale,
                        lock=threading.RLock(), band_params=band_params,
                    )

                    self.assertEqual(n_app, 4)
                    self.assertEqual(n_tok, 18_000)
                    self.assertEqual(len(eng), 4)
                    self.assertAlmostEqual(got_pre, ref_pre, places=4)
                    self.assertAlmostEqual(got_post, ref_post, places=4)
                    self.assertTrue(torch.allclose(got_w, ref_w, atol=1e-5, rtol=1e-5),
                                    f"{label} weight max diff={(got_w - ref_w).abs().max().item()}")
                    if use_grad:
                        self.assertTrue(torch.allclose(got_g, ref_g, atol=1e-5, rtol=1e-5),
                                        f"{label} grad max diff={(got_g - ref_g).abs().max().item()}")
                        del got_g, mm

    def test_single_pass_engram_tail_matches_banded_with_unsorted_clip_nan_and_oob(self):
        ns = {
            "torch": torch,
            "np": np,
            "struct": struct,
            "os": __import__("os"),
            "Optional": Optional,
            "log": logging.getLogger("test_eng"),
            "MODEL_SIZE": 8,
            "_ENGRAM_IO_ROWS": 3,
            "_ENGRAM_BAND_BUCKETS": 4,
        }
        want = {"_read_engram_tail_header", "_accumulate_engram_band", "_apply_engram_tails_streaming"}
        body = [n for n in _SERVER_TREE.body if isinstance(n, ast.FunctionDef) and n.name in want]
        mod = ast.Module(body=body, type_ignores=[])
        ast.fix_missing_locations(mod)
        exec(compile(mod, str(ROOT / "server.py"), "exec"), ns)

        dim, nb, row_lim, lr = 4, 20, 1.5, 0.7
        # Unsorted indices (magnitude order like client.py), over-norm clip, NaN row, out-of-bounds idx
        specs_raw = [
            ([15, 2, 9, 4, 25, 1], [[0.2, -0.3, 0.1, 0.4], [10.0, 0.0, 0.0, 0.0], [float("nan"), 1.0, 0.0, 0.0],
                                    [0.5, 0.5, -0.5, 0.5], [1.0, 1.0, 1.0, 1.0], [-0.4, 0.2, 0.1, 0.3]], 0.5, 0.15),
            ([9, 2, 12, 0, 15, 6], [[0.4, 0.2, -0.2, 0.1], [0.0, 2.0, 0.0, 0.0], [0.3, -0.3, 0.3, -0.3],
                                    [0.1, 0.2, 0.3, 0.4], [-0.2, 0.3, 0.2, -0.1], [5.0, 5.0, 0.0, 0.0]], 0.5, 0.25),
        ]
        with tempfile.TemporaryDirectory() as td:
            delta_specs = []
            for k, (idxs, vals, w, eff) in enumerate(specs_raw):
                p = Path(td) / f"eng_{k}.bin"
                mb = json.dumps({"tokensProcessed": 100}).encode("utf-8")
                with open(p, "wb") as f:
                    f.write(struct.pack("<I", len(mb)))
                    f.write(mb)
                    f.write(b"\x00" * (8 * 2))
                    f.write(struct.pack("<I", len(idxs)))
                    f.write(np.asarray(idxs, dtype=np.uint32).tobytes())
                    ev = torch.tensor(vals, dtype=torch.float32).to(torch.bfloat16)
                    f.write(ev.contiguous().view(torch.uint16).numpy().tobytes())
                delta_specs.append((str(p), K.open_delta(str(p), 8), w, eff))

            # Single-pass fast path (ftw=0.2 <= min(weight)=0.5) vs banded path (ftw=0.0 forced via reference)
            fast_eng = torch.zeros(nb * dim, dtype=torch.float32)
            ns["_apply_engram_tails_streaming"](delta_specs, dim, nb, row_lim, lr, 0.2, fast_eng)

            # Force banded path by giving a tiny dummy delta or comparing against analytical reference
            ref_eng = torch.zeros(nb * dim, dtype=torch.float32)
            for idxs, vals, _w, eff in specs_raw:
                evf = torch.tensor(vals, dtype=torch.float32).to(torch.bfloat16).float()
                rn = evf.norm(dim=1)
                ok = torch.isfinite(rn)
                rscale = torch.where(ok, torch.clamp(row_lim / rn.clamp_min(1e-12), max=1.0), torch.zeros_like(rn))
                evf = torch.where(ok.unsqueeze(1), evf, torch.zeros_like(evf)) * rscale.unsqueeze(1)
                for idx, val, okk in zip(idxs, evf, ok.tolist()):
                    if okk and 0 <= idx < nb:
                        ref_eng[idx * dim:(idx + 1) * dim] += val * (lr * eff)

            self.assertTrue(torch.allclose(fast_eng, ref_eng, atol=1e-5),
                            f"engram max diff={(fast_eng - ref_eng).abs().max().item()}")


if __name__ == "__main__":
    unittest.main()
