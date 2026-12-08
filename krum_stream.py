"""Reference krum_stream implementation for the public server repository.

This is a correctness-first reference, not a tuned production build: it keeps
one delta row vector in memory at a time and computes pairwise squared L2 in
full. The private deployment's version may use a different streaming strategy,
but the delta format and the returned shapes are the contract the coordinator
depends on. Operators can replace this file with a faster implementation that
returns the same values.
"""
import json
import struct
import torch
import numpy as np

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


def _parse_spk2(raw, model_size):
    """Decode a chunk-wise-top-k / 2-bit block to (int64 indices, float32 values).

    Refuses anything that does not add up: a geometry that cannot describe `model_size`
    parameters, offsets that leave their chunk, a truncated tail. A decoder that guesses
    would hand the aggregation a delta nobody computed.
    """
    if raw[:4] != SPK2_MAGIC:
        raise ValueError(f"not an SPK2 block: {raw[:4]!r}")
    if len(raw) < SPK2_HEADER_BYTES:
        raise ValueError("short SPK2 header")
    chunk, n_chunks, total, m_full, m_last = struct.unpack(
        "<IIIII", raw[4:SPK2_HEADER_BYTES])
    if total != model_size:
        raise ValueError(f"SPK2 block covers {total} params, expected {model_size}")
    if chunk <= 0 or n_chunks == 0:
        raise ValueError(f"bad SPK2 geometry: chunk={chunk} n_chunks={n_chunks}")
    want = (total + chunk - 1) // chunk
    if n_chunks != want:
        raise ValueError(f"SPK2 declares {n_chunks} chunks, {total} params needs {want}")
    pos = SPK2_HEADER_BYTES
    cap = n_chunks * max(1, m_full)
    idx_out = np.empty(cap, dtype=np.int64)
    val_out = np.empty(cap, dtype=np.float32)
    k = 0
    for c in range(n_chunks):
        start = c * chunk
        clen = min(chunk, total - start)
        m = m_last if c == n_chunks - 1 else m_full
        if not (1 <= m <= clen):
            raise ValueError(f"chunk {c}: m={m} does not fit {clen} coordinates")
        off_bytes = m * 2
        code_bytes = (m + 3) // 4
        need = off_bytes + code_bytes + SPK2_LEVELS * 2
        if len(raw) < pos + need:
            raise ValueError(f"chunk {c}: short block, {len(raw) - pos} bytes left, need {need}")
        offs = np.frombuffer(raw[pos:pos + off_bytes], dtype="<u2")
        codes = _unpack_2bit(raw[pos + off_bytes:pos + off_bytes + code_bytes], m)
        cents = np.frombuffer(raw[pos + off_bytes + code_bytes:pos + need], dtype="<f2")
        pos += need
        if offs.size > 1 and not bool(np.all(offs[1:] > offs[:-1])):
            raise ValueError(f"chunk {c}: offsets are not ascending")
        if offs.size and int(offs[-1]) >= clen:
            raise ValueError(f"chunk {c}: offset {int(offs[-1])} outside {clen}")
        idx_out[k:k + m] = start + offs.astype(np.int64)
        val_out[k:k + m] = np.asarray(cents, dtype=np.float32)[codes.astype(np.int64)]
        k += m
    return torch.from_numpy(idx_out[:k].copy()), torch.from_numpy(val_out[:k].copy())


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

    Two containers answer to `baseCodec: "sparse"`: SPK1 (global top-k, bf16 values) and
    SPK2 (chunk-wise top-k, 2-bit values). The magic selects the decoder, so the wire
    needs no version negotiation — a client upgrade and a coordinator upgrade can land in
    either order. Shared by every reader so the format has one implementation: a sparse delta
    must be usable by the merge path *and* by the norm/distance helpers, otherwise a round
    would aggregate correctly and still be sanity-checked wrong.
    """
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


class Unmeasurable(RuntimeError):
    """The cohort cannot be compared inside the caller's RAM budget.

    Raised instead of returning a distance that was computed from something other than the
    deltas. The caller is expected to *accept* on what it can still check (tokens, norms):
    a coordinator that cannot measure a cohort must not invent a distance and discard on it.
    """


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
    return float((vi[ok][hit] * vj[pp[hit]]).sum().item())


def _sparse_pairwise_sq_l2(dfs, max_ram_bytes=None):
    """Exact pairwise squared L2 for SPK1 deltas, without ever building a dense vector.

    ``‖a−b‖² = ‖a‖² + ‖b‖² − 2⟨a,b⟩``, and the inner product over two supports is one merged
    walk of ascending index arrays. At 2% of coordinates a delta is 1/16 of its bf16 dense
    form and 1/32 of the fp32 form the dense path materialises — which is what lets a 2–4
    peer cross-check run in the memory a single dense read used to need.

    Mathematically identical to the dense computation, so the geometric gate keeps its exact
    meaning: thresholds tuned on dense deltas do not need retuning.
    """
    n = len(dfs)
    dist = torch.zeros((n, n), dtype=torch.float64)
    sq = torch.zeros(n, dtype=torch.float64)
    bad = [False] * n
    budget = int(max_ram_bytes or 0)
    vecs = []
    used = 0
    try:
        for i, df in enumerate(dfs):
            try:
                idx, vals = load_sparse_vec(df)
            except Exception:
                bad[i] = True; vecs.append(None); continue
            if idx.numel() == 0 or not bool(torch.isfinite(vals).all()):
                bad[i] = True; vecs.append(None); continue
            need = int(idx.numel()) * 12          # int64 index + float32 value
            if budget and used + need > budget:
                raise Unmeasurable(
                    f"{n} sparse deltas need {(used + need) / 2**20:.0f} MB, "
                    f"budget {budget / 2**20:.0f} MB (CROWDGPT_KRUM_RAM_BYTES)")
            used += need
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
        return dist, bad, sq
    finally:
        vecs.clear()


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
    with open(df.path, "rb") as f:
        f.seek(df.base_offset + df.base_bytes)
        raw = f.read(4)
        if len(raw) != 4:
            return None, None
        count = struct.unpack("<I", raw)[0]
        if count == 0:
            return None, None
        idx = np.frombuffer(f.read(count * 4), dtype=np.uint32)
        vals = torch.frombuffer(bytearray(f.read(count * dim * 2)), dtype=torch.uint16).view(torch.bfloat16).reshape(-1, dim)
    return idx, vals

def plan_round(*args, **kwargs):
    return None
