"""Reference krum_stream implementation for the public server repository.

This is a correctness-first reference, not a tuned production build: it keeps
one delta row vector in memory at a time and computes pairwise squared L2 in
full. The private deployment's version may use a different streaming strategy,
but the delta format and the returned shapes are the contract the coordinator
depends on. Operators can replace this file with a faster implementation that
returns the same values.
"""
import json
import math
import os
import struct
import torch
import numpy as np
from crowdgpt_server import spk3

class DeltaFile:
    def __init__(self, path, model_size):
        self.path = path
        self.model_size = model_size
        with open(path, "rb") as f:
            raw = f.read(4)
            if len(raw) != 4:
                raise ValueError("short delta header")
            n = struct.unpack("<I", raw)[0]
            self.meta = json.loads(f.read(n).decode("utf-8"))
            self.base_offset = 4 + n
        self.tokens = int(self.meta.get("tokensProcessed") or self.meta.get("tokens") or 1)
        # The base block is variable length once a client uses a sparse or framed
        # codec. The header declares it, so the engram tail is found after the
        # block rather than after the dense `model_size * 2` bytes. A dense delta
        # leaves the field unset and keeps the old arithmetic exactly.
        self.base_codec = str(self.meta.get("baseCodec") or "dense")
        self.base_bytes = int(self.meta.get("baseBytes") or self.model_size * 2)

def open_delta(path, model_size):
    return DeltaFile(path, model_size)

SPARSE_MAGIC = b"SPK1"
SPARSE_HEADER_BYTES = 12   # magic(4) + uint32 entry count + uint32 flat length

# SPK2 is the SparseLoCo container the client writes (crowd_sparse.SPK2Writer): chunk-wise
# top-k plus 2-bit values with a per-chunk centroid codebook. The two repositories cannot
# import each other, so this is the decoder half of the wire contract; tests/test_sparse_delta.py
# builds blocks byte-for-byte the way the client does, so the pair cannot drift unnoticed.
SPK2_MAGIC = b"SPK2"
SPK2_LEVELS = 4                  # 2 bits
SPK2_HEADER_BYTES = 4 + 5 * 4    # magic + chunk, n_chunks, total, m_full, m_last


def _unpack_2bit(raw, count):
    """Four codes per byte, two bits each, low bits first. Inverse of crowd_sparse.pack_2bit."""
    b = np.frombuffer(raw, dtype=np.uint8)
    codes = np.empty(b.size * 4, dtype=np.uint8)
    codes[0::4] = b & 0b11
    codes[1::4] = (b >> 2) & 0b11
    codes[2::4] = (b >> 4) & 0b11
    codes[3::4] = (b >> 6) & 0b11
    return codes[:count]


def _unpack_2bit_2d(b_2d, count):
    """Vectorized 2-bit unpack for a ``(B, code_bytes)`` uint8 matrix -> ``(B, count)`` uint8."""
    n_rows, cb = b_2d.shape
    codes = np.empty((n_rows, cb * 4), dtype=np.uint8)
    codes[:, 0::4] = b_2d & 0b11
    codes[:, 1::4] = (b_2d >> 2) & 0b11
    codes[:, 2::4] = (b_2d >> 4) & 0b11
    codes[:, 3::4] = (b_2d >> 6) & 0b11
    return codes[:, :count]


_SPK2_DECODE_BATCH = 512   # 512 chunks (~4.5 MB raw) keeps scratch RAM tiny while eliminating Python loops


def _parse_spk2_header(hdr_bytes, model_size):
    """Validate an SPK2 24-byte header and return its chunk layout geometry."""
    if len(hdr_bytes) < SPK2_HEADER_BYTES:
        raise ValueError("short SPK2 header")
    if hdr_bytes[:4] != SPK2_MAGIC:
        raise ValueError(f"not an SPK2 block: {hdr_bytes[:4]!r}")
    chunk, n_chunks, total, m_full, m_last = struct.unpack(
        "<IIIII", hdr_bytes[4:SPK2_HEADER_BYTES])
    if total != model_size:
        raise ValueError(f"SPK2 block covers {total} params, expected {model_size}")
    if chunk <= 0 or n_chunks == 0:
        raise ValueError(f"bad SPK2 geometry: chunk={chunk} n_chunks={n_chunks}")
    want = (total + chunk - 1) // chunk
    if n_chunks != want:
        raise ValueError(f"SPK2 declares {n_chunks} chunks, {total} params needs {want}")
    n_full = n_chunks - 1
    if n_full > 0 and not (1 <= m_full <= chunk):
        raise ValueError(f"chunk 0: m={m_full} does not fit {chunk} coordinates")
    last_clen = total - n_full * chunk
    if not (1 <= m_last <= last_clen):
        raise ValueError(f"chunk {n_full}: m={m_last} does not fit {last_clen} coordinates")
    full_off_b = m_full * 2
    full_code_b = (m_full + 3) // 4
    full_stride = full_off_b + full_code_b + SPK2_LEVELS * 2
    last_off_b = m_last * 2
    last_code_b = (m_last + 3) // 4
    last_stride = last_off_b + last_code_b + SPK2_LEVELS * 2
    need_total = SPK2_HEADER_BYTES + n_full * full_stride + last_stride
    return (chunk, n_chunks, total, m_full, m_last, n_full, last_clen,
            full_off_b, full_code_b, full_stride, last_off_b, last_code_b, last_stride, need_total)


def _decode_spk2_batch(mat_u8, m, clen, off_b, code_b, start_chunk=0):
    """Vectorized decode & validation of ``B`` same-stride SPK2 chunks."""
    n_rows = mat_u8.shape[0]
    offs = np.ascontiguousarray(mat_u8[:, :off_b]).view("<u2").reshape(n_rows, m)
    if m > 1 and not bool(np.all(offs[:, 1:] > offs[:, :-1])):
        bad_row = int(np.flatnonzero(~np.all(offs[:, 1:] > offs[:, :-1], axis=1))[0])
        raise ValueError(f"chunk {start_chunk + bad_row}: offsets are not ascending")
    if m > 0:
        max_off = int(offs[:, -1].max())
        if max_off >= clen:
            bad_row = int(np.flatnonzero(offs[:, -1] >= clen)[0])
            raise ValueError(f"chunk {start_chunk + bad_row}: offset {int(offs[bad_row, -1])} outside {clen}")
    codes = _unpack_2bit_2d(mat_u8[:, off_b:off_b + code_b], m)
    cents = np.ascontiguousarray(mat_u8[:, off_b + code_b:]).view("<f2").reshape(n_rows, SPK2_LEVELS)
    return offs, codes, cents


def _parse_spk2(raw, model_size):
    """Decode a chunk-wise-top-k / 2-bit block to (int64 indices, float32 values).

    Refuses anything that does not add up: a geometry that cannot describe `model_size`
    parameters, offsets that leave their chunk, a truncated tail. A decoder that guesses
    would hand the aggregation a delta nobody computed.
    """
    (chunk, n_chunks, total, m_full, m_last, n_full, last_clen,
     full_off_b, full_code_b, full_stride, last_off_b, last_code_b, last_stride,
     need_total) = _parse_spk2_header(raw, model_size)
    if len(raw) < need_total:
        raise ValueError(f"short SPK2 block: {len(raw)} bytes, need {need_total}")
    total_k = n_full * m_full + m_last
    idx_out = np.empty(total_k, dtype=np.int64)
    val_out = np.empty(total_k, dtype=np.float32)
    out_pos = 0
    if n_full > 0:
        full_mat = np.frombuffer(
            raw, dtype=np.uint8, count=n_full * full_stride, offset=SPK2_HEADER_BYTES
        ).reshape(n_full, full_stride)
        for c0 in range(0, n_full, _SPK2_DECODE_BATCH):
            c1 = min(n_full, c0 + _SPK2_DECODE_BATCH)
            n_rows = c1 - c0
            offs, codes, cents_f16 = _decode_spk2_batch(
                full_mat[c0:c1], m_full, chunk, full_off_b, full_code_b, start_chunk=c0)
            starts = (np.arange(c0, c1, dtype=np.int64) * chunk)[:, None]
            cnt = n_rows * m_full
            idx_out[out_pos:out_pos + cnt] = (starts + offs.astype(np.int64)).ravel()
            cents_f32 = cents_f16.astype(np.float32)
            val_out[out_pos:out_pos + cnt] = np.take_along_axis(cents_f32, codes.astype(np.intp), axis=1).ravel()
            out_pos += cnt
    last_off = SPK2_HEADER_BYTES + n_full * full_stride
    last_mat = np.frombuffer(
        raw, dtype=np.uint8, count=last_stride, offset=last_off
    ).reshape(1, last_stride)
    offs, codes, cents_f16 = _decode_spk2_batch(
        last_mat, m_last, last_clen, last_off_b, last_code_b, start_chunk=n_full)
    idx_out[out_pos:out_pos + m_last] = n_full * chunk + offs[0].astype(np.int64)
    val_out[out_pos:out_pos + m_last] = cents_f16[0].astype(np.float32)[codes[0].astype(np.intp)]
    return torch.from_numpy(idx_out), torch.from_numpy(val_out)


def _spk3_geometry(hdr, nbytes):
    g = _parse_spk2_header(hdr, spk3.COMPACT)
    if g[0] != 4096 or g[3:5] != (256, 256) or nbytes != spk3.PREFIX + g[-1]:
        raise ValueError("invalid SPK3 geometry or length")
    return g


def _spk3_stream(f, df):
    f.seek(df.base_offset)
    spans, controls, scale = spk3.unpack(f.read(spk3.PREFIX), df.model_size)
    hdr = f.read(SPK2_HEADER_BYTES)
    geometry = _spk3_geometry(hdr, df.base_bytes)
    return spans, controls, scale, hdr, geometry


def _parse_spk3(raw, model_size):
    spans, controls, scale = spk3.unpack(raw, model_size)
    compact = memoryview(raw)[spk3.PREFIX:]
    _spk3_geometry(compact, len(raw))
    indices, values = _parse_spk2(compact, spk3.COMPACT)
    ix = indices.numpy()
    val = values.numpy()
    out_i = np.empty(ix.size + controls.size, dtype=np.int64)
    out_v = np.empty(out_i.size, dtype=np.float32)
    pos = 0
    for start, end, src, dense in spk3.segments(spans):
        n = end - start
        if dense:
            out_i[pos:pos+n] = np.arange(start, end)
            out_v[pos:pos+n] = controls[src:src+n]
        else:
            lo, hi = ix.searchsorted([src, src + n])
            n = hi - lo
            np.add(ix[lo:hi], start - src, out=out_i[pos:pos+n])
            out_v[pos:pos+n] = val[lo:hi]
        pos += n
    if pos != out_i.size or not np.isfinite(out_v).all():
        raise ValueError("invalid SPK3 entries")
    if scale != 1.:
        out_v *= scale
    return torch.from_numpy(out_i), torch.from_numpy(out_v)


class _Spk3BandReader:
    def __init__(self, f, df):
        from types import SimpleNamespace
        spans, controls, self.scale, hdr, _ = _spk3_stream(f, df)
        self.segments = tuple(spk3.segments(spans))
        self.controls = torch.from_numpy(controls)
        sub = SimpleNamespace(base_offset=df.base_offset + spk3.PREFIX,
                              base_bytes=df.base_bytes - spk3.PREFIX, model_size=spk3.COMPACT)
        self.compact = _Spk2BandReader(f, sub, hdr)

    def accumulate_band(self, b0, b1, acc, scale):
        scale *= self.scale
        for start, end, src, dense in self.segments:
            if start >= b1:
                break
            if end <= b0:
                continue
            lo, hi = max(b0, start), min(b1, end)
            dest = acc[lo-b0:hi-b0]
            a, b = src + lo - start, src + hi - start
            if dense:
                dest.add_(self.controls[a:b], alpha=scale)
            else:
                self.compact.accumulate_band(a, b, dest, scale)

    def close(self):
        self.compact.close()


def sparse_norm_and_validate(path, df, model_size):
    """Streaming L2 norm + structural/finiteness validation of a sparse delta block.

    For SPK2 blocks this streams 512 chunks (~4.5 MB) at a time directly from disk without
    loading the full block or materialising the 500+ MB ``(idx, vals)`` arrays, cutting peak
    RAM by ~100x while enforcing the exact same validation invariants as ``_parse_spk2``.
    Returns ``0.0`` on any structural, bounds, or non-finite value failure.
    """
    try:
        with open(path, "rb") as f:
            f.seek(df.base_offset)
            hdr = f.read(SPK2_HEADER_BYTES)
            if len(hdr) < SPARSE_HEADER_BYTES:
                return 0.0
            magic = hdr[:4]
            initial_sq, clip_scale = 0.0, 1.0
            if magic == spk3.MAGIC:
                if df.model_size != model_size:
                    return 0.0
                _, controls, clip_scale, hdr, _ = _spk3_stream(f, df)
                initial_sq = float(np.sum(np.square(controls, dtype=np.float64)))
                magic, model_size = SPK2_MAGIC, spk3.COMPACT
            if magic == SPK2_MAGIC:
                (chunk, n_chunks, total, m_full, m_last, n_full, last_clen,
                 full_off_b, full_code_b, full_stride, last_off_b, last_code_b, last_stride,
                 need_total) = _parse_spk2_header(hdr, model_size)
                if df.base_bytes < need_total:
                    return 0.0
                total_sq = initial_sq
                if n_full > 0:
                    for c0 in range(0, n_full, _SPK2_DECODE_BATCH):
                        n_rows = min(_SPK2_DECODE_BATCH, n_full - c0)
                        raw = f.read(n_rows * full_stride)
                        if len(raw) < n_rows * full_stride:
                            return 0.0
                        mat = np.frombuffer(raw, dtype=np.uint8).reshape(n_rows, full_stride)
                        _offs, codes, cents_f16 = _decode_spk2_batch(
                            mat, m_full, chunk, full_off_b, full_code_b, start_chunk=c0)
                        cents_f64 = cents_f16.astype(np.float32).astype(np.float64)
                        c_sq = cents_f64 * cents_f64
                        for k in range(SPK2_LEVELS):
                            cnt_k = (codes == k).sum(axis=1)
                            used = cnt_k > 0
                            if bool(used.any()):
                                if not bool(np.isfinite(cents_f64[used, k]).all()):
                                    return 0.0
                                total_sq += float(np.dot(cnt_k[used].astype(np.float64), c_sq[used, k]))
                raw_last = f.read(last_stride)
                if len(raw_last) < last_stride:
                    return 0.0
                mat_last = np.frombuffer(raw_last, dtype=np.uint8).reshape(1, last_stride)
                _offs, codes, cents_f16 = _decode_spk2_batch(
                    mat_last, m_last, last_clen, last_off_b, last_code_b, start_chunk=n_full)
                cents_f64 = cents_f16[0].astype(np.float32).astype(np.float64)
                for k in range(SPK2_LEVELS):
                    cnt_k = int((codes[0] == k).sum())
                    if cnt_k > 0:
                        if not math.isfinite(float(cents_f64[k])):
                            return 0.0
                        total_sq += cnt_k * float(cents_f64[k] * cents_f64[k])
                return clip_scale * math.sqrt(max(0.0, total_sq))

            if magic == SPARSE_MAGIC:
                count, total = struct.unpack("<II", hdr[4:SPARSE_HEADER_BYTES])
                need = SPARSE_HEADER_BYTES + count * 6
                if total != model_size or count == 0 or df.base_bytes < need:
                    return 0.0
                f.seek(df.base_offset + SPARSE_HEADER_BYTES)
                idx_raw = f.read(count * 4)
                if len(idx_raw) < count * 4:
                    return 0.0
                idx_u32 = np.frombuffer(idx_raw, dtype="<u4")
                if int(idx_u32.max()) >= model_size:
                    return 0.0
                is_canonical = (count <= 1) or bool(np.all(idx_u32[1:] > idx_u32[:-1]))
                if is_canonical:
                    total_sq = 0.0
                    rem = count
                    chunk_n = 4_194_304
                    while rem > 0:
                        take = min(chunk_n, rem)
                        vraw = f.read(take * 2)
                        if len(vraw) < take * 2:
                            return 0.0
                        v = torch.frombuffer(bytearray(vraw), dtype=torch.uint16).view(torch.bfloat16).float()
                        if not bool(torch.isfinite(v).all()):
                            return 0.0
                        total_sq += float(torch.sum(v.double() ** 2).item())
                        rem -= take
                    return math.sqrt(max(0.0, total_sq))
                # Rare non-canonical SPK1: sum duplicate indices before norm
                vraw = f.read(count * 2)
                if len(vraw) < count * 2:
                    return 0.0
                idx_t = torch.from_numpy(idx_u32.astype(np.int64))
                vals_t = torch.frombuffer(bytearray(vraw), dtype=torch.uint16).view(torch.bfloat16).float()
                if not bool(torch.isfinite(vals_t).all()):
                    return 0.0
                order = torch.argsort(idx_t)
                i_s = idx_t[order]; v_s = vals_t[order]
                first = torch.ones(count, dtype=torch.bool); first[1:] = i_s[1:] != i_s[:-1]
                seg = torch.cumsum(first.to(torch.int64), 0) - 1
                v_u = torch.zeros(int(first.sum().item()), dtype=torch.float32).index_add_(0, seg, v_s)
                return math.sqrt(max(0.0, float(torch.sum(v_u.double() ** 2).item())))
            return 0.0
    except Exception:
        return 0.0


class _Spk2BandReader:
    """Sequential band reader for an SPK2 delta: reads only the chunks overlapping ``[b0, b1)``."""

    def __init__(self, f, df, hdr):
        (self.chunk, self.n_chunks, self.total, self.m_full, self.m_last,
         self.n_full, self.last_clen, self.full_off_b, self.full_code_b, self.full_stride,
         self.last_off_b, self.last_code_b, self.last_stride, need_total) = _parse_spk2_header(hdr, df.model_size)
        if df.base_bytes < need_total:
            raise ValueError(f"short SPK2 block: {df.base_bytes} < {need_total}")
        self._f = f
        self.data_off = df.base_offset + SPK2_HEADER_BYTES

    def accumulate_band(self, b0, b1, acc, scale):
        if scale == 0.0:
            return
        end = min(b1, self.total)
        if b0 >= end:
            return
        c0 = b0 // self.chunk
        c1 = (end - 1) // self.chunk
        f_scale = np.float32(scale)
        f_end = min(c1, self.n_full - 1)
        if c0 <= f_end:
            n_take = f_end - c0 + 1
            self._f.seek(self.data_off + c0 * self.full_stride)
            raw = self._f.read(n_take * self.full_stride)
            if len(raw) < n_take * self.full_stride:
                raise ValueError("short SPK2 band read")
            mat = np.frombuffer(raw, dtype=np.uint8).reshape(n_take, self.full_stride)
            offs, codes, cents_f16 = _decode_spk2_batch(
                mat, self.m_full, self.chunk, self.full_off_b, self.full_code_b, start_chunk=c0)
            cents_s = cents_f16.astype(np.float32) * f_scale
            vals = np.take_along_axis(cents_s, codes.astype(np.intp), axis=1).ravel()
            starts = (np.arange(c0, f_end + 1, dtype=np.int64) * self.chunk)[:, None]
            idx = (starts + offs.astype(np.int64)).ravel()
            if c0 * self.chunk >= b0 and (f_end + 1) * self.chunk <= end:
                acc.index_add_(0, torch.from_numpy(idx - b0), torch.from_numpy(vals))
            else:
                mask = (idx >= b0) & (idx < end)
                if bool(mask.any()):
                    acc.index_add_(0, torch.from_numpy(idx[mask] - b0), torch.from_numpy(vals[mask]))
        if c1 == self.n_chunks - 1:
            self._f.seek(self.data_off + self.n_full * self.full_stride)
            raw_last = self._f.read(self.last_stride)
            if len(raw_last) < self.last_stride:
                raise ValueError("short SPK2 last chunk read")
            mat_last = np.frombuffer(raw_last, dtype=np.uint8).reshape(1, self.last_stride)
            offs, codes, cents_f16 = _decode_spk2_batch(
                mat_last, self.m_last, self.last_clen, self.last_off_b, self.last_code_b, start_chunk=self.n_full)
            cents_s = cents_f16[0].astype(np.float32) * f_scale
            vals = cents_s[codes[0].astype(np.intp)]
            idx = self.n_full * self.chunk + offs[0].astype(np.int64)
            if self.n_full * self.chunk >= b0 and self.total <= end:
                acc.index_add_(0, torch.from_numpy(idx - b0), torch.from_numpy(vals))
            else:
                mask = (idx >= b0) & (idx < end)
                if bool(mask.any()):
                    acc.index_add_(0, torch.from_numpy(idx[mask] - b0), torch.from_numpy(vals[mask]))

    def close(self):
        if self._f is not None:
            try: self._f.close()
            finally: self._f = None


class _Spk1BandReader:
    """Sequential band reader for an SPK1 delta."""

    def __init__(self, f, df, hdr):
        count, total = struct.unpack("<II", hdr[4:SPARSE_HEADER_BYTES])
        need = SPARSE_HEADER_BYTES + count * 6
        if total != df.model_size:
            raise ValueError(f"sparse block covers {total} params, expected {df.model_size}")
        if df.base_bytes < need:
            raise ValueError(f"short sparse block: {df.base_bytes} < {need}")
        self._f = f
        self.count = count
        self.total = total
        self.val_off = df.base_offset + SPARSE_HEADER_BYTES + count * 4
        f.seek(df.base_offset + SPARSE_HEADER_BYTES)
        idx_raw = f.read(count * 4)
        if len(idx_raw) < count * 4:
            raise ValueError("short SPK1 index block")
        self.idx_u32 = np.frombuffer(idx_raw, dtype="<u4").copy()
        if count > 0 and int(self.idx_u32.max()) >= self.total:
            raise ValueError(f"SPK1 index {int(self.idx_u32.max())} out of range [0, {self.total})")
        self.is_sorted = (count <= 1) or bool(np.all(self.idx_u32[1:] >= self.idx_u32[:-1]))
        self._unsorted_vals = None
        if not self.is_sorted and count > 0:
            vraw = f.read(count * 2)
            if len(vraw) < count * 2:
                raise ValueError("short SPK1 value block")
            self._unsorted_vals = torch.frombuffer(bytearray(vraw), dtype=torch.uint16).view(torch.bfloat16).float()

    def accumulate_band(self, b0, b1, acc, scale):
        if scale == 0.0 or self.count == 0:
            return
        end = min(b1, self.total)
        if b0 >= end:
            return
        if self.is_sorted:
            lo = int(np.searchsorted(self.idx_u32, b0, side="left"))
            hi = int(np.searchsorted(self.idx_u32, end, side="left"))
            if hi <= lo:
                return
            self._f.seek(self.val_off + lo * 2)
            vraw = self._f.read((hi - lo) * 2)
            if len(vraw) < (hi - lo) * 2:
                raise ValueError("short SPK1 band read")
            vals = torch.frombuffer(bytearray(vraw), dtype=torch.uint16).view(torch.bfloat16).float()
            vals.mul_(float(scale))
            local = torch.from_numpy((self.idx_u32[lo:hi].astype(np.int64) - b0))
            acc.index_add_(0, local, vals)
        else:
            mask = (self.idx_u32 >= b0) & (self.idx_u32 < end)
            if bool(mask.any()):
                local = torch.from_numpy(self.idx_u32[mask].astype(np.int64) - b0)
                vals = self._unsorted_vals[torch.from_numpy(mask)] * float(scale)
                acc.index_add_(0, local, vals)

    def close(self):
        self._unsorted_vals = None
        if self._f is not None:
            try: self._f.close()
            finally: self._f = None


class _DenseBandReader:
    """Sequential band reader for a dense bf16 base delta."""

    def __init__(self, f, df):
        self._f = f
        self.base_offset = df.base_offset
        self.total = df.model_size

    def accumulate_band(self, b0, b1, acc, scale):
        if scale == 0.0:
            return
        end = min(b1, self.total)
        cnt = end - b0
        if cnt <= 0:
            return
        self._f.seek(self.base_offset + b0 * 2)
        raw = self._f.read(cnt * 2)
        if len(raw) < cnt * 2:
            raise ValueError("short dense base delta")
        arr = torch.frombuffer(bytearray(raw), dtype=torch.uint16).view(torch.bfloat16).float()
        acc[:cnt].add_(arr, alpha=float(scale))

    def close(self):
        if self._f is not None:
            try: self._f.close()
            finally: self._f = None


def open_base_delta_band_reader(df):
    """Open a streaming sequential band reader for a validated dense or sparse delta."""
    f = open(df.path, "rb")
    try:
        if getattr(df, "base_codec", "dense") == "sparse":
            f.seek(df.base_offset)
            hdr = f.read(SPK2_HEADER_BYTES)
            if hdr[:4] == spk3.MAGIC:
                return _Spk3BandReader(f, df)
            if len(hdr) >= 4 and hdr[:4] == SPK2_MAGIC:
                return _Spk2BandReader(f, df, hdr)
            if len(hdr) >= SPARSE_HEADER_BYTES and hdr[:4] == SPARSE_MAGIC:
                return _Spk1BandReader(f, df, hdr)
            raise ValueError(f"not a sparse block: {hdr[:4]!r}")
        return _DenseBandReader(f, df)
    except Exception:
        try: f.close()
        except Exception: pass
        raise


def _read_block(df):
    """The raw base block, whose length the header declares."""
    with open(df.path, "rb") as f:
        f.seek(df.base_offset)
        raw = f.read(df.base_bytes)
    if len(raw) != df.base_bytes:
        raise ValueError("short base delta")
    return raw


def _parse_sparse(raw, model_size):
    """Decode a sparse base block to (int64 indices, float32 values).

    Magic selects SPK1, SPK2, or the negotiated v1.7 SPK3 container. All
    readers use full model coordinates for validation and aggregation.
    """
    if raw[:4] == spk3.MAGIC:
        return _parse_spk3(raw, model_size)
    if raw[:4] == SPK2_MAGIC:
        return _parse_spk2(raw, model_size)
    if raw[:4] != SPARSE_MAGIC:
        raise ValueError(f"not a sparse block: {raw[:4]!r}")
    count, total = struct.unpack("<II", raw[4:SPARSE_HEADER_BYTES])
    need = SPARSE_HEADER_BYTES + count * 6
    if len(raw) < need:
        raise ValueError(f"short sparse block: {len(raw)} < {need}")
    if total != model_size:
        raise ValueError(f"sparse block covers {total} params, expected {model_size}")
    idx = np.frombuffer(raw[SPARSE_HEADER_BYTES:SPARSE_HEADER_BYTES + count * 4], dtype=np.uint32)
    vals = torch.from_numpy(
        np.frombuffer(raw[SPARSE_HEADER_BYTES + count * 4:need], dtype=np.int16).copy()
    ).view(torch.bfloat16).to(torch.float32)
    return torch.from_numpy(idx.astype(np.int64)), vals


def _read_base(df):
    raw = _read_block(df)
    if getattr(df, "base_codec", "dense") == "sparse":
        idx, vals = _parse_sparse(raw, df.model_size)
        v = torch.zeros(df.model_size, dtype=torch.float32)
        v.index_add_(0, idx, vals)
        return v
    return torch.from_numpy(np.frombuffer(raw, dtype=np.int16).copy()).view(torch.bfloat16).to(torch.float32)


_PAIRWISE_BAND = 4_194_304   # 16 MB of fp32 per delta, and a whole number of SPK2's 4096-wide chunks


def _sparse_entry_count(df):
    """Entries a sparse block declares, read from its header alone."""
    with open(df.path, "rb") as f:
        f.seek(df.base_offset)
        hdr = f.read(SPK2_HEADER_BYTES)
        if hdr[:4] == spk3.MAGIC:
            g = _spk3_stream(f, df)[-1]
            return spk3.CONTROLS + g[5] * g[3] + g[4]
    if hdr[:4] == SPK2_MAGIC:
        geometry = _parse_spk2_header(hdr, df.model_size)
        m_full, m_last, n_full = geometry[3], geometry[4], geometry[5]
        return n_full * m_full + m_last
    if len(hdr) < SPARSE_HEADER_BYTES or hdr[:4] != SPARSE_MAGIC:
        raise ValueError(f"not a sparse block: {hdr[:4]!r}")
    return struct.unpack("<I", hdr[4:8])[0]


def load_sparse_vec(df):
    """``(indices, values)`` of a SPK1 delta, ascending and duplicate-free.

    Canonicalised on read as well as on write: a file may predate the server's
    canonicalisation, and a repeated index changes every dot product unless the repeats are
    summed first (which is what `index_add_` does when the delta is applied).
    """
    idx, vals = _parse_sparse(_read_block(df), df.model_size)
    if idx.numel() > 1 and not bool((idx[1:] > idx[:-1]).all()):
        order = torch.argsort(idx)
        i = idx[order]; v = vals[order]
        first = torch.ones(i.numel(), dtype=torch.bool); first[1:] = i[1:] != i[:-1]
        seg = torch.cumsum(first.to(torch.int64), 0) - 1
        idx = i[first]
        vals = torch.zeros(int(idx.numel()), dtype=torch.float32).index_add_(0, seg, v)
    return idx, vals


def sparse_dot(i, vi, j, vj):
    """⟨a,b⟩ from two ascending, duplicate-free index vectors — a merged walk, not a scatter."""
    if i.numel() == 0 or j.numel() == 0:
        return 0.0
    pos = torch.searchsorted(j, i)
    ok = pos < j.numel()
    if not bool(ok.any()):
        return 0.0
    ip = i[ok]; pp = pos[ok]
    hit = j[pp] == ip
    if not bool(hit.any()):
        return 0.0
    return float((vi[ok][hit].double() * vj[pp[hit]].double()).sum().item())


def _fill_bad_peer_distances(dist, bad, sq):
    """Apply the canonical zero-vector contract for bad/corrupt peers across all paths."""
    n = len(bad)
    for i in range(n):
        if bad[i]:
            sq[i] = 0.0
    for i in range(n):
        if bad[i]:
            for j in range(n):
                if i == j:
                    dist[i, j] = 0.0
                else:
                    val = 0.0 if bad[j] else float(sq[j].item())
                    dist[i, j] = dist[j, i] = val


def _sparse_pairwise_sq_l2(dfs, max_ram_bytes=None):
    """Exact pairwise squared L2 for SPK1 deltas, without ever building a dense vector.

    ``‖a−b‖² = ‖a‖² + ‖b‖² − 2⟨a,b⟩``, and the inner product over two supports is one merged
    walk of ascending index arrays. At 2% of coordinates a delta is 1/16 of its bf16 dense
    form and 1/32 of the fp32 form the dense path materialises — which is what lets a 2–4
    peer cross-check run in the memory a single dense read used to need.

    Mathematically identical to the dense computation, so the geometric gate keeps its exact
    meaning: thresholds tuned on dense deltas do not need retuning.

    The client picks how many entries it sends, so a cohort over `max_ram_bytes` is compared
    band by band instead. It costs more reads and gives the same answer.
    """
    n = len(dfs)
    dist = torch.zeros((n, n), dtype=torch.float64)
    sq = torch.zeros(n, dtype=torch.float64)
    bad = [False] * n
    counts = []
    for df in dfs:
        try: counts.append(_sparse_entry_count(df))
        except Exception: counts.append(0)     # unreadable, so it is marked bad below
    if max_ram_bytes and sum(counts) * 12 > int(max_ram_bytes):   # int64 index + float32 value
        return _banded_pairwise_sq_l2(dfs, counts)
    vecs = []
    try:
        for i, df in enumerate(dfs):
            try:
                idx, vals = load_sparse_vec(df)
            except Exception:
                bad[i] = True; vecs.append(None); continue
            if idx.numel() == 0 or not bool(torch.isfinite(vals).all()):
                bad[i] = True; vecs.append(None); continue
            vecs.append((idx, vals))
            sq[i] = torch.sum(vals.double() ** 2).item()
        for i in range(n):
            if bad[i]: continue
            for j in range(i + 1, n):
                if bad[j]: continue
                d = float(sq[i] + sq[j] - 2.0 * sparse_dot(vecs[i][0], vecs[i][1],
                                                           vecs[j][0], vecs[j][1]))
                d = max(0.0, d)      # rounding, not physics
                dist[i, j] = dist[j, i] = d
        _fill_bad_peer_distances(dist, bad, sq)
        return dist, bad, sq
    finally:
        vecs.clear()


def _banded_pairwise_sq_l2(dfs, counts):
    """The same distances for sparse deltas too big to hold, one band of parameters at a time."""
    n = len(dfs)
    dist = torch.zeros((n, n), dtype=torch.float64)
    sq = torch.zeros(n, dtype=torch.float64)
    bad = [count == 0 for count in counts]
    readers = [None] * n
    model_size = int(dfs[0].model_size)
    bands = torch.zeros((n, min(_PAIRWISE_BAND, model_size)), dtype=torch.float32)
    try:
        for i, df in enumerate(dfs):
            if bad[i]: continue
            try: readers[i] = open_base_delta_band_reader(df)
            except Exception: bad[i] = True
        for b0 in range(0, model_size, _PAIRWISE_BAND):
            b1 = min(model_size, b0 + _PAIRWISE_BAND)
            for i in range(n):
                if bad[i]: continue
                band = bands[i, :b1 - b0].zero_()
                try:
                    readers[i].accumulate_band(b0, b1, band, 1.0)
                    bad[i] = not bool(torch.isfinite(band).all())
                except Exception:
                    bad[i] = True
            good = [i for i in range(n) if not bad[i]]
            for k, i in enumerate(good):
                sq[i] += torch.sum(bands[i, :b1 - b0].double() ** 2)
                for j in good[k + 1:]:
                    diff = (bands[i, :b1 - b0] - bands[j, :b1 - b0]).double()
                    dist[i, j] += torch.sum(diff * diff)
    finally:
        for reader in readers:
            if reader is not None: reader.close()
    dist += dist.T.clone()
    _fill_bad_peer_distances(dist, bad, sq)
    return dist, bad, sq


def streaming_pairwise_sq_l2(dfs, max_ram_bytes=None):
    """Pairwise squared L2 over a cohort. Sparse cohorts take the exact sparse path."""
    if dfs and all(getattr(df, "base_codec", "dense") == "sparse" for df in dfs):
        return _sparse_pairwise_sq_l2(dfs, max_ram_bytes=max_ram_bytes)
    n = len(dfs)
    dist = torch.zeros((n, n), dtype=torch.float64)
    sq = torch.zeros(n, dtype=torch.float64)
    bad = [False] * n
    if n == 0:
        return dist, bad, sq
    model_size = int(dfs[0].model_size)
    # Stream dense/mixed comparisons in 4M-param chunks (~16 MB fp32 per peer) instead
    # of materialising all n full 2.63 GB float32 vectors in RAM simultaneously.
    chunk_params = 4_000_000
    fds = [None] * n
    sparse_vecs = [None] * n
    try:
        for i, df in enumerate(dfs):
            try:
                if getattr(df, "base_codec", "dense") == "sparse":
                    idx, vals = load_sparse_vec(df)
                    if not bool(torch.isfinite(vals).all()):
                        bad[i] = True
                    else:
                        sparse_vecs[i] = (idx, vals)
                else:
                    f = open(df.path, "rb")
                    f.seek(df.base_offset)
                    fds[i] = f
            except Exception:
                bad[i] = True
        for off in range(0, model_size, chunk_params):
            cnt = min(chunk_params, model_size - off)
            end = off + cnt
            nbytes = cnt * 2
            chunks = [None] * n
            for i in range(n):
                if bad[i]:
                    continue
                if sparse_vecs[i] is not None:
                    idx, vals = sparse_vecs[i]
                    c = torch.zeros(cnt, dtype=torch.float32)
                    lo = int(torch.searchsorted(idx, off, right=False).item())
                    hi = int(torch.searchsorted(idx, end, right=False).item())
                    if hi > lo:
                        c.index_add_(0, idx[lo:hi] - off, vals[lo:hi])
                    chunks[i] = c
                    sq[i] += float(torch.sum(c.double() ** 2).item())
                    continue
                f = fds[i]
                if f is None:
                    continue
                try:
                    raw = f.read(nbytes)
                    if len(raw) < nbytes:
                        bad[i] = True
                        continue
                    c = torch.frombuffer(bytearray(raw), dtype=torch.uint16).view(torch.bfloat16).to(torch.float32)
                    if not bool(torch.isfinite(c).all()):
                        bad[i] = True
                        continue
                    chunks[i] = c
                    sq[i] += float(torch.sum(c.double() ** 2).item())
                except Exception:
                    bad[i] = True
            for i in range(n):
                ci = chunks[i]
                if ci is None:
                    continue
                for j in range(i + 1, n):
                    cj = chunks[j]
                    if cj is None:
                        continue
                    diff = (ci - cj).double()
                    d = float(torch.sum(diff * diff).item())
                    dist[i, j] += d
                    dist[j, i] += d
            del chunks
    finally:
        sparse_vecs.clear()
        for f in fds:
            if f is not None:
                try:
                    f.close()
                except Exception:
                    pass
    # Match legacy semantics: any bad/corrupt peer is treated as a zero vector
    # (sq[i] == 0 and dist[i, j] == sq[j] for every healthy peer j).
    _fill_bad_peer_distances(dist, bad, sq)
    return dist, bad, sq

def stream_add_base_delta(weights, df, scale):
    if getattr(df, "base_codec", "dense") == "sparse":
        # Scatter straight into the weights: materialising a dense float32 copy of
        # a 657.8 M-param delta would cost 2.6 GB per peer per round, which is the
        # transfer win given back on the receiving side.
        idx, vals = _parse_sparse(_read_block(df), df.model_size)
        weights[: df.model_size].index_add_(0, idx, vals * scale)
        return
    v = _read_base(df)
    weights[: df.model_size] += v * scale

def stream_add_base_delta_pair(weights, w_scale, extra, e_scale, df):
    """One read of the delta, two scaled accumulations.

    The aggregator needs the delta twice once outer momentum is on: folded into
    the weights at the merged scale, and folded into the carried gradient buffer
    at the (unscaled) effective weight. Reading the file twice would double the
    round's I/O for a 1.3 GB delta, so both adds share one decode.
    """
    if getattr(df, "base_codec", "dense") == "sparse":
        idx, vals = _parse_sparse(_read_block(df), df.model_size)
        weights[: df.model_size].index_add_(0, idx, vals * w_scale)
        extra[: df.model_size].index_add_(0, idx, vals * e_scale)
        return
    v = _read_base(df)
    weights[: df.model_size] += v * w_scale
    extra[: df.model_size] += v * e_scale

def read_engram_tail(df, dim):
    if dim <= 0:
        return None, None
    with open(df.path, "rb") as f:
        f.seek(df.base_offset + df.base_bytes)
        raw = f.read(4)
        if len(raw) != 4:
            return None, None
        count = struct.unpack("<I", raw)[0]
        if count == 0:
            return None, None
        remaining = os.fstat(f.fileno()).st_size - f.tell()
        if remaining < count * (4 + dim * 2):
            return None, None
        idx_bytes = f.read(count * 4)
        if len(idx_bytes) != count * 4:
            return None, None
        val_bytes = f.read(count * dim * 2)
        if len(val_bytes) != count * dim * 2:
            return None, None
        idx = np.frombuffer(idx_bytes, dtype=np.uint32).copy()
        vals = torch.frombuffer(bytearray(val_bytes), dtype=torch.uint16).view(torch.bfloat16).reshape(count, dim)
    return idx, vals

def delta_fingerprint(df, *, n_bands=16, ref_vec=None, ref_start=0, ref_sign=-1.0,
                      chunk_params=4_000_000):
    """Single-pass streaming CPU fingerprint of a base delta (dense, SPK1, SPK2, or SPK3).

    Computes total L2 norm, a coarse ``n_bands`` energy profile across the flat
    parameter vector, and (when ``ref_vec`` is supplied and non-zero) directional
    cosine similarity against ``ref_sign * ref_vec[ref_start:]`` in ~16 MB RAM.
    """
    n_bands = max(1, int(n_bands))
    model_size = int(df.model_size)
    empty = {"finite": False, "norm": 0.0, "band_norms": [0.0] * n_bands, "fleet_cos": None}
    if model_size <= 0:
        return empty
    ref_start = max(0, min(model_size, int(ref_start or 0)))
    band_sq = [0.0] * n_bands
    total_sq = 0.0
    ref_dot = 0.0
    ref_d_sq = 0.0
    ref_r_sq = 0.0
    reader = None
    try:
        reader = open_base_delta_band_reader(df)
        buf_len = min(max(1, int(chunk_params)), model_size)
        scratch = torch.zeros(buf_len, dtype=torch.float32)
        for b in range(n_bands):
            b0 = (b * model_size) // n_bands
            b1 = ((b + 1) * model_size) // n_bands
            for off in range(b0, b1, buf_len):
                end = min(b1, off + buf_len)
                buf = scratch[: end - off].zero_()
                reader.accumulate_band(off, end, buf, 1.0)
                if not bool(torch.isfinite(buf).all()):
                    return empty
                d_f64 = buf.double()
                sub_sq = float(torch.sum(d_f64 * d_f64).item())
                band_sq[b] += sub_sq
                total_sq += sub_sq
                if ref_vec is not None and end > ref_start:
                    lo = max(off, ref_start)
                    d_sub = d_f64[lo - off : end - off]
                    r_raw = ref_vec[lo:end]
                    if isinstance(r_raw, torch.Tensor):
                        r_sub = r_raw.detach().to(device="cpu", dtype=torch.float64)
                    else:
                        r_sub = torch.from_numpy(np.asarray(r_raw, dtype=np.float64))
                    if bool(torch.isfinite(r_sub).all()):
                        ref_dot += float(torch.sum(d_sub * (r_sub * float(ref_sign))).item())
                        ref_d_sq += float(torch.sum(d_sub * d_sub).item())
                        ref_r_sq += float(torch.sum(r_sub * r_sub).item())
    except Exception:
        return empty
    finally:
        if reader is not None:
            try:
                reader.close()
            except Exception:
                pass
    fleet_cos = None
    if ref_vec is not None and ref_d_sq > 0.0 and ref_r_sq > 0.0:
        fleet_cos = max(-1.0, min(1.0, ref_dot / math.sqrt(ref_d_sq * ref_r_sq)))
    return {
        "finite": True,
        "norm": math.sqrt(max(0.0, total_sq)),
        "band_norms": [math.sqrt(max(0.0, s)) for s in band_sq],
        "fleet_cos": fleet_cos,
    }

def plan_round(*args, **kwargs):
    return None
