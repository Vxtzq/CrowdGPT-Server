#!/usr/bin/env python3
"""Offline frequency-ranked Nyström Bigram-PPMI SVD embedding initializer for Crowd-v1.8.

Computes a deterministic ``[vocab_size, dim]`` initial embedding matrix from a prefix of
pre-tokenized uint16 training shards (e.g. ``CrowdGPT/CrowdGPT-v2-600B``):
  1. Counts unigrams and bigrams across the first ``--max-tokens`` tokens (default 50M)
     using low-RAM streaming chunks (~2 GiB peak RAM at full 65,536 vocab / 4,096 anchors).
  2. Selects the ``--anchors`` most frequent token IDs (default 4096) as Nyström anchors.
  3. Builds the context-smoothed (``alpha=0.75``) symmetrized Bigram-PPMI anchor block
     ``S_AA`` and cross-block ``S_BA`` in place in row blocks.
  4. Computes exact float64 eigendecomposition of ``S_AA`` (PSD top-``dim`` components) and
     applies the Nyström extension ``E_B = S_BA @ U @ diag(1 / sqrt(lam))`` in row blocks.
  5. Matches overall element RMS to ``--std`` (default ``0.02``) and atomically writes the
     result to either a standalone ``.pt`` tensor or the leading ``vocab_size * dim``
     float32 slice of ``model_latest.bin``.

Zero training/inference compute overhead and zero extra parameters; in Wave 19/20 controlled
40m runs this produced a persistent ``-0.0274`` nat held-out improvement (``t = -34.31``).
"""
from __future__ import annotations

import argparse
import glob
import os
import secrets
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import torch

DEFAULT_EXPECTED_PARAMS = 657_959_004
_CHUNK_TOKENS = 2_000_000
_ROW_BLOCK = 4096
_COPY_BYTES = 16 * 1024 * 1024


def _iter_token_chunks(
    paths: list[str],
    max_tokens: int,
    vocab_size: int,
    chunk_tokens: int = _CHUNK_TOKENS,
) -> Iterable[np.ndarray]:
    """Yield contiguous uint16/int64 1-D chunks (<= ``chunk_tokens``) up to ``max_tokens`` total."""
    remaining = int(max_tokens)
    for p in paths:
        if remaining <= 0:
            break
        arr = np.memmap(p, dtype="<u2", mode="r")
        n = min(remaining, len(arr))
        pos = 0
        while pos < n and remaining > 0:
            end = min(n, pos + int(chunk_tokens))
            raw = np.asarray(arr[pos:end], dtype=np.int64)
            valid = raw[raw < vocab_size]
            if len(valid) > remaining:
                valid = valid[:remaining]
            if len(valid) > 0:
                yield valid
                remaining -= len(valid)
            pos = end
        del arr


def load_token_prefix(paths: list[str], max_tokens: int, vocab_size: int) -> np.ndarray:
    """Read up to ``max_tokens`` uint16 token IDs from one or more binary shard files."""
    chunks = [c.astype(np.uint16, copy=False) for c in _iter_token_chunks(paths, max_tokens, vocab_size)]
    if not chunks:
        raise ValueError("No valid tokens loaded from provided shard paths")
    return np.concatenate(chunks, axis=0)


def _accumulate_anchor_bigrams(
    chunk_iter: Iterable[np.ndarray],
    inv_anchor: np.ndarray,
    c_ba: np.ndarray,
    m: int,
) -> None:
    """Accumulate symmetrized anchor bigrams into ``c_ba`` (shape ``[V, M]``, float32) in chunks."""
    prev_last: Optional[int] = None
    flat = c_ba.ravel()
    m64 = np.int64(m)
    for chunk in chunk_iter:
        toks = np.asarray(chunk, dtype=np.int64)
        if len(toks) == 0:
            continue
        if prev_last is not None:
            a = np.empty(len(toks), dtype=np.int64)
            a[0] = prev_last
            a[1:] = toks[:-1]
            b = toks
        else:
            if len(toks) < 2:
                prev_last = int(toks[-1])
                continue
            a = toks[:-1]
            b = toks[1:]
        prev_last = int(toks[-1])

        ia = inv_anchor[a]
        ib = inv_anchor[b]

        mask_r = ib >= 0
        if np.any(mask_r):
            keys_r = a[mask_r] * m64 + ib[mask_r]
            uniq_r, cnts_r = np.unique(keys_r, return_counts=True)
            flat[uniq_r] += cnts_r.astype(np.float32)

        mask_l = ia >= 0
        if np.any(mask_l):
            keys_l = b[mask_l] * m64 + ia[mask_l]
            uniq_l, cnts_l = np.unique(keys_l, return_counts=True)
            flat[uniq_l] += cnts_l.astype(np.float32)


def _finalize_nystrom_from_counts(
    uni: np.ndarray,
    anchor_ids: np.ndarray,
    c_ba: np.ndarray,
    *,
    vocab_size: int,
    dim: int,
    std: float = 0.02,
    alpha: float = 0.75,
    seed: int = 42,
) -> torch.Tensor:
    """In-place blocked PPMI + float64 anchor eigendecomposition + blocked Nyström projection."""
    v = int(vocab_size)
    d = int(dim)
    m = len(anchor_ids)

    c_ba *= np.float32(0.5)
    row_sum = np.maximum(uni, 1.0)
    col_smooth = np.power(np.maximum(uni[anchor_ids], 1.0), float(alpha))[None, :]
    z_col = max(float(np.power(np.maximum(uni, 0.0), float(alpha)).sum()), 1.0)

    # Convert c_ba -> symmetrized PPMI in place in row blocks to keep peak RAM <= ~2 GiB.
    for r0 in range(0, v, _ROW_BLOCK):
        r1 = min(v, r0 + _ROW_BLOCK)
        blk = c_ba[r0:r1].astype(np.float64, copy=False)
        pos_mask = blk > 0.0
        denom = np.maximum(row_sum[r0:r1, None] * col_smooth, 1e-12)
        with np.errstate(divide="ignore", invalid="ignore"):
            pmi = np.log((blk * z_col) / denom + 1e-12)
        np.maximum(pmi, 0.0, out=pmi)
        pmi[~pos_mask] = 0.0
        c_ba[r0:r1] = pmi.astype(np.float32)

    s_aa = c_ba[anchor_ids, :].astype(np.float64)
    s_aa = 0.5 * (s_aa + s_aa.T)

    lam, u = torch.linalg.eigh(torch.from_numpy(s_aa))
    k = min(d, m)
    lam_k = lam[-k:].clamp(min=0.0)
    u_k = u[:, -k:]

    pos = lam_k > 1e-9
    inv_sqrt = torch.zeros_like(lam_k)
    inv_sqrt[pos] = lam_k[pos].rsqrt()

    proj = (u_k * inv_sqrt.unsqueeze(0)).float()
    e_f32 = torch.zeros((v, d), dtype=torch.float32)
    for r0 in range(0, v, _ROW_BLOCK):
        r1 = min(v, r0 + _ROW_BLOCK)
        e_f32[r0:r1, :k] = torch.from_numpy(c_ba[r0:r1]) @ proj
    e_f32[anchor_ids, :k] = (u_k * lam_k.sqrt().unsqueeze(0)).float()

    # Replace completely unseen zero rows with matched Gaussian noise so dead tokens keep clean init.
    gen = torch.Generator().manual_seed(int(seed))
    noise = torch.randn((v, d), generator=gen, dtype=torch.float32) * float(std)
    row_rms = e_f32.pow(2).mean(dim=1).sqrt()
    seen_mask = row_rms > 1e-8
    if bool(seen_mask.any()):
        scale = float(std) / float(e_f32[seen_mask].pow(2).mean().sqrt().clamp_min(1e-12).item())
        e_f32[seen_mask] *= scale
    e_f32[~seen_mask] = noise[~seen_mask]
    return e_f32


def compute_nystrom_bigram_ppmi_embed(
    tokens: np.ndarray,
    vocab_size: int = 65536,
    dim: int = 1536,
    anchors: int = 4096,
    *,
    std: float = 0.02,
    alpha: float = 0.75,
    seed: int = 42,
) -> torch.Tensor:
    """Return ``[vocab_size, dim]`` float32 Nyström Bigram-PPMI embedding matrix."""
    v = int(vocab_size)
    d = int(dim)
    m_req = min(int(anchors), v)
    toks = np.asarray(tokens)
    if toks.ndim != 1 or len(toks) < 2:
        raise ValueError("tokens must be a 1-D array with at least 2 tokens")

    uni = np.zeros(v, dtype=np.float64)
    for p0 in range(0, len(toks), _CHUNK_TOKENS):
        sub = np.asarray(toks[p0:p0 + _CHUNK_TOKENS], dtype=np.int64)
        sub = sub[(sub >= 0) & (sub < v)]
        if len(sub):
            uni += np.bincount(sub, minlength=v)[:v]

    order = np.argsort(-uni, kind="stable")
    anchor_ids = order[:m_req]
    m = len(anchor_ids)
    inv_anchor = np.full(v, -1, dtype=np.int64)
    inv_anchor[anchor_ids] = np.arange(m, dtype=np.int64)

    c_ba = np.zeros((v, m), dtype=np.float32)

    def _chunks():
        for p0 in range(0, len(toks), _CHUNK_TOKENS):
            sub = np.asarray(toks[p0:p0 + _CHUNK_TOKENS], dtype=np.int64)
            yield sub[(sub >= 0) & (sub < v)]

    _accumulate_anchor_bigrams(_chunks(), inv_anchor, c_ba, m)
    return _finalize_nystrom_from_counts(
        uni, anchor_ids, c_ba, vocab_size=v, dim=d, std=std, alpha=alpha, seed=seed,
    )


def compute_nystrom_bigram_ppmi_embed_from_shards(
    paths: list[str],
    max_tokens: int = 50_000_000,
    vocab_size: int = 65536,
    dim: int = 1536,
    anchors: int = 4096,
    *,
    std: float = 0.02,
    alpha: float = 0.75,
    seed: int = 42,
) -> torch.Tensor:
    """Two-pass streaming builder directly from uint16 shards (never holds all tokens in RAM)."""
    v = int(vocab_size)
    d = int(dim)
    m_req = min(int(anchors), v)

    uni = np.zeros(v, dtype=np.float64)
    total_seen = 0
    for chunk in _iter_token_chunks(paths, max_tokens, v):
        uni += np.bincount(chunk, minlength=v)[:v]
        total_seen += len(chunk)
    if total_seen < 2:
        raise ValueError("No valid tokens loaded from provided shard paths")

    order = np.argsort(-uni, kind="stable")
    anchor_ids = order[:m_req]
    m = len(anchor_ids)
    inv_anchor = np.full(v, -1, dtype=np.int64)
    inv_anchor[anchor_ids] = np.arange(m, dtype=np.int64)

    c_ba = np.zeros((v, m), dtype=np.float32)
    _accumulate_anchor_bigrams(_iter_token_chunks(paths, max_tokens, v), inv_anchor, c_ba, m)
    return _finalize_nystrom_from_counts(
        uni, anchor_ids, c_ba, vocab_size=v, dim=d, std=std, alpha=alpha, seed=seed,
    )


def patch_checkpoint_embeddings(
    ckpt_path: Path,
    emb: torch.Tensor,
    *,
    expected_params: Optional[int] = None,
) -> None:
    """Atomically replace the leading ``vocab_size * dim`` float32 slice of ``model_latest.bin``.

    Validates embedding shape/finiteness and checkpoint size, streams the untouched tail into
    a sibling ``.tmp`` file, calls ``os.fsync``, and commits via ``os.replace``.
    """
    if emb.ndim != 2:
        raise ValueError(f"Expected 2-D embedding matrix [vocab, dim], got shape {tuple(emb.shape)}")
    emb_f32 = emb.detach().cpu().to(torch.float32).contiguous()
    if not bool(torch.isfinite(emb_f32).all()):
        raise ValueError("Embedding tensor contains NaN or Inf; refusing to patch checkpoint")

    flat = emb_f32.view(-1).numpy().astype("<f4", copy=False)
    n_bytes = int(flat.nbytes)
    size = ckpt_path.stat().st_size
    if size % 4 != 0:
        raise ValueError(f"Checkpoint {ckpt_path} ({size} bytes) is not float32-aligned")
    if size < n_bytes:
        raise ValueError(f"Checkpoint {ckpt_path} ({size} bytes) is smaller than embedding slice ({n_bytes} bytes)")
    if expected_params is not None and size != int(expected_params) * 4:
        raise ValueError(
            f"Checkpoint {ckpt_path} has {size // 4:,} float32 params, expected {int(expected_params):,} "
            "(pass --force or --expected-params 0 to override)"
        )

    tmp_path = ckpt_path.with_name(f".{ckpt_path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    try:
        with open(ckpt_path, "rb") as src, open(tmp_path, "wb") as dst:
            dst.write(flat.tobytes())
            src.seek(n_bytes)
            while True:
                buf = src.read(_COPY_BYTES)
                if not buf:
                    break
                dst.write(buf)
            dst.flush()
            os.fsync(dst.fileno())
        os.replace(tmp_path, ckpt_path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Build Crowd-v1.8 Nyström Bigram-PPMI SVD initial embeddings.")
    parser.add_argument("--shards", nargs="+", required=True, help="Input uint16 shard path(s) or glob(s)")
    parser.add_argument("--vocab-size", type=int, default=65536)
    parser.add_argument("--dim", type=int, default=1536)
    parser.add_argument("--anchors", type=int, default=4096)
    parser.add_argument("--max-tokens", type=int, default=50_000_000)
    parser.add_argument("--std", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-pt", type=Path, default=None, help="Optional output .pt path")
    parser.add_argument("--patch-bin", type=Path, default=None, help="Optional model_latest.bin to patch atomically")
    parser.add_argument(
        "--expected-params", type=int, default=DEFAULT_EXPECTED_PARAMS,
        help="Expected float32 param count of --patch-bin (0 disables size check)",
    )
    parser.add_argument("--force", action="store_true", help="Skip --expected-params check when patching")
    args = parser.parse_args(argv)

    paths: list[str] = []
    for pat in args.shards:
        matched = sorted(glob.glob(pat))
        paths.extend(matched if matched else [pat])
    emb = compute_nystrom_bigram_ppmi_embed_from_shards(
        paths, max_tokens=args.max_tokens, vocab_size=args.vocab_size, dim=args.dim,
        anchors=args.anchors, std=args.std, seed=args.seed,
    )
    if args.out_pt is not None:
        args.out_pt.parent.mkdir(parents=True, exist_ok=True)
        tmp_pt = args.out_pt.with_name(f".{args.out_pt.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
        try:
            torch.save(emb, tmp_pt)
            os.replace(tmp_pt, args.out_pt)
        finally:
            if tmp_pt.exists():
                try: tmp_pt.unlink()
                except OSError: pass
        print(f"Saved Nyström Bigram-PPMI embeddings {tuple(emb.shape)} -> {args.out_pt}")
    if args.patch_bin is not None:
        exp = None if (args.force or args.expected_params <= 0) else int(args.expected_params)
        patch_checkpoint_embeddings(args.patch_bin, emb, expected_params=exp)
        print(f"Atomically patched leading {emb.numel():,} float32 params of {args.patch_bin}")
    if args.out_pt is None and args.patch_bin is None:
        print(f"Computed embeddings {tuple(emb.shape)}, std={emb.std().item():.5f} (pass --out-pt or --patch-bin to write)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
