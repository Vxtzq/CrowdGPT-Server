"""Disk-backed single-process Canary Server Mode runtime.

Implements low-RAM execution for experimental candidate tracks (e.g. Crowd-v1.8
candidates) running inside the same ``crowdgpt-server`` container as the live
canonical run:

  * **0 MB idle weight RAM:** Each canary track keeps ``model_latest.bin``,
    ``engram_latest.bin``, and ``outer_momentum.f32`` on disk under
    ``<canary_root>/tracks/<track_id>/checkpoints/``.
  * **< 80 MB peak aggregation RAM:** ``apply_deltas_disk_banded`` and
    ``apply_engram_tails_disk`` stream weights, outer velocity, engram rows,
    and incoming sparse/dense deltas in bounded 16 MiB bands into atomic
    ``.tmp`` files with periodic ``fdatasync`` + ``POSIX_FADV_DONTNEED``
    page-cache eviction, check pre/post global norm sanity (0.70–1.50), and
    swap atomically via ``os.replace``.
  * **Non-blocking ingestion & maintenance:** Delta aggregation and Hugging Face
    uploads run on dedicated background worker executors so ``upload_slots`` and
    ``round_watchdog`` never block on multi-GB disk or network I/O.
  * **100% isolated telemetry & storage:** Each track has its own ``PublicLog``,
    ``SoloRefStats`` (calibrated across distinct trusted accounts), chunk cursor,
    persistent pending-delta queue, and Hugging Face repository.
  * **Exclusive atomic promotion:** ``promote_track`` fences the track in
    ``"promoting"`` status, drains background aggregations, verifies checkpoint
    integrity, and delegates the rollback-safe locked swap to the host.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timezone
import gc
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import random
import secrets
import shutil
import struct
import tempfile
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import requests
import torch
from fastapi import HTTPException, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse

from crowdgpt_server import adaptive_replication as ADAPTIVE_POLICY
from crowdgpt_server import canary as CANARY_POLICY
from crowdgpt_server import krum_stream, outer_step, spk3
from crowdgpt_server.public_log import PublicLog

log = logging.getLogger(__name__)

_BAND_ELEMS = 4_194_304             # 16 MiB FP32 per band (exact multiple of SPK2 4096-chunk)
_ENGRAM_BAND_BUCKETS = 8_192        # 8192 * 512 * 4 = 16 MiB FP32 per engram band
_ENGRAM_IO_ROWS = 4_096
_FADV_FLUSH_BYTES = 128 * 1024 * 1024  # flush + drop page cache every 128 MiB
_TASK_TIMEOUT_S = 2 * 3600          # auto-expire abandoned canary solo tasks after 2 h
_HF_MIN_UPLOAD_INTERVAL_S = 600     # at most once per 10 min per canary track unless forced
_CHUNK_CACHE_TTL_S = 1800.0         # 30 min HF dataset chunk list cache
_ELIG_CACHE_TTL_S = 30.0            # 30 s per-track eligible-fraction cache
_STALE_TMP_AGE_S = 3600.0           # sweep orphaned temp files older than 1 h


def _read_exact(file_obj, num_bytes: int) -> bytes:
    data = bytearray()
    while len(data) < num_bytes:
        chunk = file_obj.read(num_bytes - len(data))
        if not chunk:
            break
        data.extend(chunk)
    return bytes(data)


def _safe_key(client_key: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in str(client_key or "anon"))[:64]


def _fadvise_dontneed_fd(fd: int, offset: int = 0, length: int = 0, *, sync: bool = False) -> None:
    if sync:
        fdatasync = getattr(os, "fdatasync", None) or getattr(os, "fsync", None)
        if fdatasync is not None:
            try:
                fdatasync(fd)
            except OSError:
                pass
    fadvise = getattr(os, "posix_fadvise", None)
    dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
    if fadvise is not None and dontneed is not None:
        try:
            fadvise(fd, int(offset), int(length), dontneed)
        except OSError:
            pass


def _f32_file_norm(path: Path, n_params: int) -> float:
    if not path.exists() or path.stat().st_size != int(n_params) * 4:
        return 0.0
    sq = 0.0
    rem = int(n_params)
    evict_bytes = 0
    with open(path, "rb") as f:
        fd = f.fileno()
        while rem > 0:
            take = min(_BAND_ELEMS, rem)
            arr = np.fromfile(f, dtype="<f4", count=take)
            if arr.size < take:
                return 0.0
            sq += float(np.dot(arr.astype(np.float64), arr.astype(np.float64)))
            rem -= take
            evict_bytes += take * 4
            if evict_bytes >= _FADV_FLUSH_BYTES:
                _fadvise_dontneed_fd(fd, 0, f.tell(), sync=False)
                evict_bytes = 0
        _fadvise_dontneed_fd(fd, 0, 0, sync=False)
    return math.sqrt(max(0.0, sq))


def _stream_copy_file(src: Path, dst: Path, drop_cache_fn: Optional[Callable] = None) -> None:
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    dirty = 0
    try:
        with open(src, "rb") as fin, open(tmp, "wb") as fout:
            in_fd = fin.fileno()
            out_fd = fout.fileno()
            while True:
                buf = fin.read(16 * 1024 * 1024)
                if not buf:
                    break
                fout.write(buf)
                dirty += len(buf)
                if dirty >= _FADV_FLUSH_BYTES:
                    fout.flush()
                    _fadvise_dontneed_fd(out_fd, 0, fout.tell(), sync=True)
                    _fadvise_dontneed_fd(in_fd, 0, fin.tell(), sync=False)
                    dirty = 0
            fout.flush()
            _fadvise_dontneed_fd(out_fd, 0, 0, sync=True)
            _fadvise_dontneed_fd(in_fd, 0, 0, sync=False)
        os.replace(tmp, dst)
        if callable(drop_cache_fn):
            drop_cache_fn(dst)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def stream_init_weights_to_file(
    path: Path,
    model_size: int,
    *,
    mode: str = "ln_identity",
    const_slices: Sequence[Tuple[int, int, float]] = (),
    res_slices: Sequence[Tuple[int, int]] = (),
    res_gain: float = 1.0,
    extra_scaled_slices: Sequence[Tuple[int, int, float]] = (),
    seed: int = 42,
    drop_cache_fn: Optional[Callable] = None,
) -> float:
    """Initialize flat FP32 model weights directly to disk in 16 MiB bands (~32 MiB peak RAM).

    Matches ``server.build_init_weights`` distribution without allocating a full
    2.6 GB tensor in RAM, and flushes/evicts dirty page cache every 128 MiB.
    """
    n_total = int(model_size)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    gen = torch.Generator()
    gen.manual_seed(int(seed))
    norm_sq = 0.0
    dirty = 0
    try:
        with open(tmp, "wb") as f:
            fd = f.fileno()
            for b0 in range(0, n_total, _BAND_ELEMS):
                cnt = min(_BAND_ELEMS, n_total - b0)
                b1 = b0 + cnt
                band = torch.randn(cnt, generator=gen, dtype=torch.float32) * 0.02
                if mode == "ln_identity":
                    if res_gain != 1.0:
                        for off, n in res_slices:
                            lo = max(b0, off)
                            hi = min(b1, off + n)
                            if hi > lo:
                                band[lo - b0:hi - b0].mul_(res_gain)
                    for off, n, gain in extra_scaled_slices:
                        lo = max(b0, off)
                        hi = min(b1, off + n)
                        if hi > lo:
                            band[lo - b0:hi - b0].mul_(gain)
                    for off, n, fill in const_slices:
                        lo = max(b0, off)
                        hi = min(b1, off + n)
                        if hi > lo:
                            band[lo - b0:hi - b0].fill_(float(fill))
                norm_sq += float(torch.sum(band.double() * band.double()).item())
                raw = band.numpy().astype("<f4", copy=False).tobytes()
                f.write(raw)
                dirty += len(raw)
                del band, raw
                if dirty >= _FADV_FLUSH_BYTES:
                    f.flush()
                    _fadvise_dontneed_fd(fd, 0, f.tell(), sync=True)
                    dirty = 0
            f.flush()
            _fadvise_dontneed_fd(fd, 0, 0, sync=True)
        os.replace(tmp, path)
        if callable(drop_cache_fn):
            drop_cache_fn(path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
    return math.sqrt(max(0.0, norm_sq))


def stream_init_engram_to_file(
    path: Path,
    engram_params: int,
    *,
    std: float = 0.01,
    seed: int = 43,
    drop_cache_fn: Optional[Callable] = None,
) -> None:
    """Initialize flat FP32 engram table directly to disk in 16 MiB bands."""
    n_total = int(engram_params)
    if n_total <= 0:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    gen = torch.Generator()
    gen.manual_seed(int(seed))
    dirty = 0
    try:
        with open(tmp, "wb") as f:
            fd = f.fileno()
            for b0 in range(0, n_total, _BAND_ELEMS):
                cnt = min(_BAND_ELEMS, n_total - b0)
                band = torch.randn(cnt, generator=gen, dtype=torch.float32) * float(std)
                raw = band.numpy().astype("<f4", copy=False).tobytes()
                f.write(raw)
                dirty += len(raw)
                del band, raw
                if dirty >= _FADV_FLUSH_BYTES:
                    f.flush()
                    _fadvise_dontneed_fd(fd, 0, f.tell(), sync=True)
                    dirty = 0
            f.flush()
            _fadvise_dontneed_fd(fd, 0, 0, sync=True)
        os.replace(tmp, path)
        if callable(drop_cache_fn):
            drop_cache_fn(path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _track_wte_slice_end(track: CANARY_POLICY.CanaryTrack) -> int:
    """Leading ``wte`` slice end matching canonical ``server._wte_param_slice_end``."""
    n_wte = int(track.model_config.get("vocabSize", 0) or 0) * int(track.model_config.get("dim", 0) or 0)
    return n_wte if (0 < n_wte < int(track.model_size)) else 0


def _outer_momentum_sig_for_track(track: CANARY_POLICY.CanaryTrack) -> dict:
    """Matches canonical ``server._outer_momentum_config_sig`` schema for seamless promotion."""
    mom = round(float(track.outer_momentum), 6)
    sig: Dict[str, Any] = {
        "momentum": mom,
        "target_lr": float(track.target_lr),
        "online_step_tokens": int(track.online_step_tokens),
    }
    wte_end = _track_wte_slice_end(track)
    if wte_end > 0:
        wm = round(float(track.wte_outer_momentum), 6)
        if abs(wm - mom) > 1e-9:
            sig["wte_momentum"] = wm
    return sig


def _outer_mla_sig_for_track(track: CANARY_POLICY.CanaryTrack) -> dict:
    """Matches canonical ``server._outer_mla_prev_buffer`` signature schema for seamless promotion."""
    return {
        **_outer_momentum_sig_for_track(track),
        "mla_alpha": round(float(track.outer_mla_alpha), 6),
    }


def apply_deltas_disk_banded(
    model_path: Path,
    momentum_path: Path,
    validated: Sequence[Tuple[str, Any, float]],
    *,
    model_size: int,
    lr: float,
    wd: float,
    applied_pw: float,
    mom: float,
    wte_mom: float,
    wte_end: int,
    step_fraction: float,
    max_weight_norm: float,
    mom_sig: Optional[dict] = None,
    mla_path: Optional[Path] = None,
    mla_alpha: float = 0.0,
    mla_sig: Optional[dict] = None,
    drop_cache_fn: Optional[Callable] = None,
    band_elems: int = _BAND_ELEMS,
) -> Tuple[bool, float, float, str]:
    """Disk-backed banded DiLoCo outer step (~64 MiB peak RAM for 1B models).

    ``validated`` is a sequence of ``(delta_path, DeltaFile, eff)`` where
    ``eff = pw * weight * step_scale * clip_scale`` matches
    ``server.apply_round_aggregation``.

    Optionally applies trunk-only Momentum Lookahead (``d_eff = d + alpha * (d - d_prev)``
    on ``[wte_end:]`` when ``wte_mom <= 0``) backed by ``mla_path``.

    Writes updated weights, outer velocity, and MLA previous normalized deltas to atomic
    ``.tmp`` files with periodic 128 MiB ``fdatasync`` + ``POSIX_FADV_DONTNEED`` eviction,
    and only commits via ``os.replace`` after the post-step global norm sanity check
    passes (``0.70 <= post_norm / pre_norm <= 1.50``, including rejecting a
    collapsed ``post_norm == 0``).
    Returns ``(applied, pre_norm, post_norm, reason)``.
    """
    n_total = int(model_size)
    if not validated or n_total <= 0:
        return False, 0.0, 0.0, "empty"
    if not model_path.exists() or model_path.stat().st_size != n_total * 4:
        return False, 0.0, 0.0, "missing_model_file"

    use_mom = (mom > 0.0) or (wte_end > 0 and wte_mom > 0.0)
    decoupled_wte = use_mom and wte_end > 0 and abs(wte_mom - mom) > 1e-9
    use_mla = (mla_path is not None and float(mla_alpha) > 0.0 and float(applied_pw) > 0.0)
    mla_skip_wte = (use_mla and wte_end > 0 and wte_mom <= 0.0)
    oscale = outer_step.streaming_scales(lr=lr, momentum=mom, step_fraction=step_fraction) if use_mom else None
    wte_oscale = (
        outer_step.streaming_scales(lr=lr, momentum=wte_mom, step_fraction=step_fraction)
        if decoupled_wte else None
    )

    mom_meta_path = momentum_path.with_suffix(".meta.json")
    has_prev_mom = use_mom and momentum_path.exists() and momentum_path.stat().st_size == n_total * 4
    if has_prev_mom and mom_sig is not None:
        try:
            prev_sig = json.loads(mom_meta_path.read_text(encoding="utf-8")) if mom_meta_path.exists() else None
        except (OSError, ValueError):
            prev_sig = None
        if prev_sig != mom_sig:
            log.info(f"🔄 Canary outer momentum schedule changed ({prev_sig} → {mom_sig}); zeroing stale velocity")
            has_prev_mom = False

    mla_meta_path = mla_path.with_suffix(".meta.json") if mla_path is not None else None
    has_prev_mla = False
    if use_mla and mla_path is not None and mla_path.exists() and mla_path.stat().st_size == n_total * 4:
        try:
            prev_mla_meta = json.loads(mla_meta_path.read_text(encoding="utf-8")) if (mla_meta_path and mla_meta_path.exists()) else None
        except (OSError, ValueError):
            prev_mla_meta = None
        if isinstance(prev_mla_meta, dict) and prev_mla_meta.get("populated") is True:
            sig_no_pop = {k: v for k, v in prev_mla_meta.items() if k != "populated"}
            if mla_sig is None or sig_no_pop == mla_sig:
                has_prev_mla = True
            else:
                log.info(f"🔄 Canary outer MLA schedule changed ({sig_no_pop} → {mla_sig}); resetting prev delta")

    model_tmp = model_path.with_name(f".{model_path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    mom_tmp = momentum_path.with_name(f".{momentum_path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp") if use_mom else None
    mla_tmp = mla_path.with_name(f".{mla_path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp") if (use_mla and mla_path is not None) else None

    readers = []
    try:
        for _path, df, eff in validated:
            readers.append((krum_stream.open_base_delta_band_reader(df), float(eff)))
        if not readers:
            return False, 0.0, 0.0, "empty"

        pre_norm_sq = 0.0
        post_norm_sq = 0.0
        wd_mul = (1.0 - float(lr) * float(wd) * float(applied_pw)) if wd > 0.0 else 1.0
        inv_pw = (1.0 / float(applied_pw)) if use_mla else 0.0
        a_mla = float(mla_alpha) if use_mla else 0.0

        with open(model_path, "rb") as w_in, open(model_tmp, "wb") as w_out:
            v_in = v_out = m_in = m_out = None
            w_in_fd = w_in.fileno()
            w_out_fd = w_out.fileno()
            v_in_fd = v_out_fd = m_in_fd = m_out_fd = -1
            dirty = 0
            completed = False
            try:
                if has_prev_mom:
                    v_in = open(momentum_path, "rb")
                    v_in_fd = v_in.fileno()
                if mom_tmp is not None:
                    v_out = open(mom_tmp, "wb")
                    v_out_fd = v_out.fileno()
                if has_prev_mla and mla_path is not None:
                    m_in = open(mla_path, "rb")
                    m_in_fd = m_in.fileno()
                if mla_tmp is not None:
                    m_out = open(mla_tmp, "wb")
                    m_out_fd = m_out.fileno()
                for b0 in range(0, n_total, band_elems):
                    cnt = min(band_elems, n_total - b0)
                    b1 = b0 + cnt
                    w_raw = w_in.read(cnt * 4)
                    if len(w_raw) < cnt * 4:
                        raise RuntimeError("short read from canary model_latest.bin")
                    w = torch.from_numpy(np.frombuffer(w_raw, dtype="<f4").copy())
                    pre_norm_sq += float(torch.sum(w.double() * w.double()).item())

                    if use_mom:
                        if v_in is not None:
                            v_raw = v_in.read(cnt * 4)
                            if len(v_raw) < cnt * 4:
                                raise RuntimeError("short read from canary outer_momentum.f32")
                            v = torch.from_numpy(np.frombuffer(v_raw, dtype="<f4").copy())
                        else:
                            v = torch.zeros(cnt, dtype=torch.float32)

                        if not decoupled_wte:
                            w.add_(v, alpha=float(oscale["carry"]))
                            v.mul_(float(oscale["decay"]))
                        else:
                            split = max(0, min(cnt, int(wte_end) - b0))
                            if split > 0:
                                if wte_mom > 0.0:
                                    w[:split].add_(v[:split], alpha=float(wte_oscale["carry"]))
                                    v[:split].mul_(float(wte_oscale["decay"]))
                                else:
                                    v[:split].zero_()
                            if split < cnt:
                                if mom > 0.0:
                                    w[split:].add_(v[split:], alpha=float(oscale["carry"]))
                                    v[split:].mul_(float(oscale["decay"]))
                                else:
                                    v[split:].zero_()
                    else:
                        v = None

                    if wd_mul != 1.0:
                        w.mul_(wd_mul)

                    acc = torch.zeros(cnt, dtype=torch.float32)
                    for rdr, eff in readers:
                        rdr.accumulate_band(b0, b1, acc, eff)

                    d_bar = None
                    if use_mla:
                        mla_split = max(0, min(cnt, int(wte_end) - b0)) if mla_skip_wte else 0
                        m_raw = m_in.read(cnt * 4) if m_in is not None else None
                        if m_raw is not None and len(m_raw) < cnt * 4:
                            raise RuntimeError("short read from canary outer_mla_prev.f32")
                        d_bar = torch.zeros(cnt, dtype=torch.float32)
                        if mla_split < cnt:
                            torch.mul(acc[mla_split:], inv_pw, out=d_bar[mla_split:])
                            if m_raw is not None:
                                prev_m = torch.from_numpy(np.frombuffer(m_raw, dtype="<f4").copy())
                                acc[mla_split:].mul_(1.0 + a_mla).add_(prev_m[mla_split:], alpha=-(a_mla * float(applied_pw)))
                                del prev_m

                    if not use_mom:
                        w.add_(acc, alpha=float(lr))
                    elif not decoupled_wte:
                        w.add_(acc, alpha=float(oscale["weight"]))
                        v.add_(acc, alpha=float(oscale["buffer"]))
                    else:
                        split = max(0, min(cnt, int(wte_end) - b0))
                        if split > 0:
                            if wte_mom > 0.0:
                                w[:split].add_(acc[:split], alpha=float(wte_oscale["weight"]))
                                v[:split].add_(acc[:split], alpha=float(wte_oscale["buffer"]))
                            else:
                                w[:split].add_(acc[:split], alpha=float(lr))
                        if split < cnt:
                            if mom > 0.0:
                                w[split:].add_(acc[split:], alpha=float(oscale["weight"]))
                                v[split:].add_(acc[split:], alpha=float(oscale["buffer"]))
                            else:
                                w[split:].add_(acc[split:], alpha=float(lr))

                    if not bool(torch.isfinite(w).all()):
                        return False, math.sqrt(max(0.0, pre_norm_sq)), float("inf"), "non_finite_post_weights"
                    post_norm_sq += float(torch.sum(w.double() * w.double()).item())
                    wb = w.numpy().astype("<f4", copy=False).tobytes()
                    w_out.write(wb)
                    dirty += len(wb)
                    if v_out is not None and v is not None:
                        vb = v.numpy().astype("<f4", copy=False).tobytes()
                        v_out.write(vb)
                        dirty += len(vb)
                        del vb
                    if m_out is not None and d_bar is not None:
                        mb_bytes = d_bar.numpy().astype("<f4", copy=False).tobytes()
                        m_out.write(mb_bytes)
                        dirty += len(mb_bytes)
                        del mb_bytes
                    del w, v, acc, d_bar, wb

                    if dirty >= _FADV_FLUSH_BYTES:
                        w_out.flush()
                        _fadvise_dontneed_fd(w_out_fd, 0, w_out.tell(), sync=True)
                        _fadvise_dontneed_fd(w_in_fd, 0, w_in.tell(), sync=False)
                        if v_out is not None:
                            v_out.flush()
                            _fadvise_dontneed_fd(v_out_fd, 0, v_out.tell(), sync=True)
                        if v_in is not None:
                            _fadvise_dontneed_fd(v_in_fd, 0, v_in.tell(), sync=False)
                        if m_out is not None:
                            m_out.flush()
                            _fadvise_dontneed_fd(m_out_fd, 0, m_out.tell(), sync=True)
                        if m_in is not None:
                            _fadvise_dontneed_fd(m_in_fd, 0, m_in.tell(), sync=False)
                        dirty = 0
                completed = True
            finally:
                for fh, fd, is_out in (
                    (v_in, v_in_fd, False),
                    (v_out, v_out_fd, True),
                    (m_in, m_in_fd, False),
                    (m_out, m_out_fd, True),
                ):
                    if fh is None:
                        continue
                    try:
                        if is_out and completed:
                            fh.flush()
                            _fadvise_dontneed_fd(fd, 0, 0, sync=True)
                        elif not is_out:
                            _fadvise_dontneed_fd(fd, 0, 0, sync=False)
                    except OSError:
                        pass
                    finally:
                        try:
                            fh.close()
                        except OSError:
                            pass
            if completed:
                w_out.flush()
                _fadvise_dontneed_fd(w_out_fd, 0, 0, sync=True)
            _fadvise_dontneed_fd(w_in_fd, 0, 0, sync=False)

        pre_norm = math.sqrt(max(0.0, pre_norm_sq))
        post_norm = math.sqrt(max(0.0, post_norm_sq))
        if pre_norm > 0.0:
            ratio = post_norm / pre_norm
            if not math.isfinite(ratio) or ratio < 0.70 or ratio > 1.50:
                return False, pre_norm, post_norm, f"norm_sanity_ratio_{ratio:.3f}"

        if max_weight_norm > 0.0 and post_norm > max_weight_norm:
            clip_scale = float(max_weight_norm) / post_norm
            clipped_tmp = model_path.with_name(f".{model_path.name}.clip.{os.getpid()}.{secrets.token_hex(4)}.tmp")
            c_dirty = 0
            try:
                with open(model_tmp, "rb") as cin, open(clipped_tmp, "wb") as cout:
                    cin_fd = cin.fileno()
                    cout_fd = cout.fileno()
                    for b0 in range(0, n_total, band_elems):
                        cnt = min(band_elems, n_total - b0)
                        raw = cin.read(cnt * 4)
                        arr = np.frombuffer(raw, dtype="<f4").copy()
                        arr *= np.float32(clip_scale)
                        ob = arr.tobytes()
                        cout.write(ob)
                        c_dirty += len(ob)
                        if c_dirty >= _FADV_FLUSH_BYTES:
                            cout.flush()
                            _fadvise_dontneed_fd(cout_fd, 0, cout.tell(), sync=True)
                            _fadvise_dontneed_fd(cin_fd, 0, cin.tell(), sync=False)
                            c_dirty = 0
                    cout.flush()
                    _fadvise_dontneed_fd(cout_fd, 0, 0, sync=True)
                    _fadvise_dontneed_fd(cin_fd, 0, 0, sync=False)
                os.replace(clipped_tmp, model_tmp)
                post_norm = float(max_weight_norm)
            finally:
                if clipped_tmp.exists():
                    try:
                        clipped_tmp.unlink()
                    except OSError:
                        pass

        os.replace(model_tmp, model_path)
        if callable(drop_cache_fn):
            drop_cache_fn(model_path)
        if mom_tmp is not None:
            os.replace(mom_tmp, momentum_path)
            if callable(drop_cache_fn):
                drop_cache_fn(momentum_path)
            if mom_sig is not None:
                try:
                    CANARY_POLICY._write_json_atomic(mom_meta_path, mom_sig)
                except Exception:
                    pass
        if mla_tmp is not None and mla_path is not None:
            os.replace(mla_tmp, mla_path)
            if callable(drop_cache_fn):
                drop_cache_fn(mla_path)
            if mla_meta_path is not None:
                try:
                    CANARY_POLICY._write_json_atomic(mla_meta_path, {**(mla_sig or {}), "populated": True})
                except Exception:
                    pass
        return True, pre_norm, post_norm, "ok"
    finally:
        for rdr, _ in readers:
            try:
                rdr.close()
            except Exception:
                pass
        for tmp in (model_tmp, mom_tmp, mla_tmp):
            if tmp is not None and tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass


def _read_engram_tail_header_file(f, tail_offset: int, dim: int, num_buckets: int):
    """Read only the small uint32 index header of a delta's engram tail."""
    f.seek(tail_offset)
    hdr = f.read(4)
    if len(hdr) < 4:
        return None, 0
    eng_count = struct.unpack("<I", hdr)[0]
    if eng_count <= 0 or eng_count > num_buckets:
        return None, 0
    idx_bytes = f.read(eng_count * 4)
    if len(idx_bytes) < eng_count * 4:
        return None, 0
    val_off = tail_offset + 4 + eng_count * 4
    f.seek(0, os.SEEK_END)
    if f.tell() < val_off + eng_count * dim * 2:
        return None, 0
    eng_idx = np.frombuffer(idx_bytes, dtype="<u4").copy()
    return eng_idx, val_off


def _accumulate_engram_band_file(
    f,
    val_off: int,
    src_idx: np.ndarray,
    band: np.ndarray,
    dim: int,
    acc: torch.Tensor,
    w_acc: np.ndarray,
    eff_acc: np.ndarray,
    weight: float,
    eff: float,
    row_lim: Optional[float] = None,
) -> None:
    """Stream matching engram delta rows for ``band`` with exact canonical clipping."""
    pos = np.searchsorted(band, src_idx)
    matched = np.flatnonzero(pos < len(band))
    if matched.size == 0:
        return
    pos_m = pos[matched]
    exact = (band[pos_m] == src_idx[matched])
    matched = matched[exact]
    if matched.size == 0:
        return
    dst_pos = pos_m[exact]
    row_bytes = dim * 2
    k = 0
    m_len = int(matched.size)
    while k < m_len:
        r0 = int(matched[k])
        k2 = k + 1
        while k2 < m_len and int(matched[k2]) - r0 < _ENGRAM_IO_ROWS:
            k2 += 1
        r_end = int(matched[k2 - 1]) + 1
        span = r_end - r0
        f.seek(val_off + r0 * row_bytes)
        raw = f.read(span * row_bytes)
        if len(raw) < span * row_bytes:
            break
        block = torch.frombuffer(bytearray(raw), dtype=torch.uint16).view(torch.bfloat16).reshape(span, dim)
        del raw
        n_sel = k2 - k
        if span == n_sel:
            vals = block.float()
        else:
            rel = torch.from_numpy((matched[k:k2] - r0).astype(np.int64))
            vals = block.index_select(0, rel).float()
        del block
        sub_dst = dst_pos[k:k2]
        if row_lim is not None and row_lim > 0.0:
            rn = vals.norm(dim=1)
            ok = torch.isfinite(rn)
            if not bool(ok.all()):
                ok_np = ok.numpy()
                vals = vals[ok]
                rn = rn[ok]
                sub_dst = sub_dst[ok_np]
            if vals.numel() == 0:
                k = k2
                continue
            rscale = torch.clamp(float(row_lim) / rn.clamp_min(1e-12), max=1.0)
            vals.mul_(rscale.unsqueeze(1))
            del rn, rscale
        else:
            ok = torch.isfinite(vals).all(dim=1)
            if not bool(ok.all()):
                vals = vals[ok]
                sub_dst = sub_dst[ok.numpy()]
            if vals.numel() == 0:
                k = k2
                continue
        if eff != 1.0:
            vals.mul_(float(eff))
        acc.index_add_(0, torch.from_numpy(sub_dst.astype(np.int64)), vals)
        np.add.at(w_acc, sub_dst, float(weight))
        np.add.at(eff_acc, sub_dst, float(eff))
        del vals
        k = k2


def apply_engram_tails_disk(
    engram_path: Path,
    engram_specs: Sequence[Tuple[str, Any, float, float]],
    *,
    engram_dim: int,
    engram_buckets: int,
    row_lim: float,
    lr: float,
    ftw: float = 0.2,
    trust_weight: Optional[float] = None,
    drop_cache_fn: Optional[Callable] = None,
    band_buckets: int = _ENGRAM_BAND_BUCKETS,
) -> int:
    """Apply sparse engram delta tails sequentially onto disk-backed ``engram_latest.bin``.

    Matches canonical ``server._apply_engram_tails_streaming`` math identically:
      * Clips incoming **delta** rows by ``row_lim`` (never the existing weight rows).
      * Computes per-bucket trust ``min(1.0, ws / ftw)`` when ``ftw > 0`` else ``1.0``.
      * Streams ``engram_latest.bin`` -> ``.tmp`` sequentially in bounded bands
        (<= 16 MiB) with periodic 128 MiB ``fdatasync`` + ``POSIX_FADV_DONTNEED``.
    """
    if trust_weight is not None:
        ftw = float(trust_weight)
    if not engram_specs or engram_dim <= 0 or engram_buckets <= 0:
        return 0
    if not engram_path.exists() or engram_path.stat().st_size != engram_buckets * engram_dim * 4:
        return 0

    fds = []
    sources = []
    idx_parts = []
    tmp = engram_path.with_name(f".{engram_path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    try:
        for path, df, weight, eff in engram_specs:
            if float(weight) <= 0.0 or float(eff) <= 0.0:
                continue
            try:
                f = open(path, "rb")
                fds.append(f)
                tail_off = df.base_offset + int(getattr(df, "base_bytes", int(df.model_size) * 2))
                eng_idx, val_off = _read_engram_tail_header_file(f, tail_off, engram_dim, engram_buckets)
                if eng_idx is None or eng_idx.size == 0:
                    continue
                valid_mask = eng_idx < engram_buckets
                eng_idx_valid = eng_idx if bool(valid_mask.all()) else eng_idx[valid_mask]
                if eng_idx_valid.size == 0:
                    continue
                sources.append((f, val_off, eng_idx, float(weight), float(eff)))
                idx_parts.append(eng_idx_valid)
            except Exception as exc:
                log.warning(f"⚠️ Canary engram tail open failed ({path}): {exc}")
        if not idx_parts:
            return 0
        union_idx = np.unique(np.concatenate(idx_parts))
        del idx_parts

        row_bytes_f32 = engram_dim * 4
        dirty = 0
        with open(engram_path, "rb") as e_in, open(tmp, "wb") as e_out:
            in_fd = e_in.fileno()
            out_fd = e_out.fileno()
            for b0 in range(0, engram_buckets, band_buckets):
                b1 = min(engram_buckets, b0 + band_buckets)
                cnt = b1 - b0
                raw = e_in.read(cnt * row_bytes_f32)
                if len(raw) < cnt * row_bytes_f32:
                    raise RuntimeError("short read from canary engram_latest.bin")
                lo = int(np.searchsorted(union_idx, b0, side="left"))
                hi = int(np.searchsorted(union_idx, b1, side="left"))
                if hi > lo:
                    sub_band = union_idx[lo:hi]
                    vs = torch.zeros((len(sub_band), engram_dim), dtype=torch.float32)
                    ws = np.zeros(len(sub_band), dtype=np.float64)
                    weff = np.zeros(len(sub_band), dtype=np.float64)
                    for f, val_off, eng_idx, weight, eff in sources:
                        _accumulate_engram_band_file(
                            f, val_off, eng_idx, sub_band, engram_dim,
                            vs, ws, weff, weight, eff, row_lim=row_lim,
                        )
                    active = weff > 0.0
                    if bool(active.any()):
                        trust = np.minimum(1.0, ws / ftw) if ftw > 0.0 else np.ones_like(ws)
                        scale = np.where(active, float(lr) * trust, 0.0).astype(np.float32)
                        vs.mul_(torch.from_numpy(scale).unsqueeze(1))
                        cur = torch.from_numpy(np.frombuffer(raw, dtype="<f4").copy()).reshape(cnt, engram_dim)
                        local_idx = torch.from_numpy((sub_band - b0).astype(np.int64))
                        cur.index_add_(0, local_idx, vs)
                        out_bytes = cur.numpy().astype("<f4", copy=False).tobytes()
                        del cur
                    else:
                        out_bytes = raw
                    del vs, ws, weff
                else:
                    out_bytes = raw
                e_out.write(out_bytes)
                dirty += len(out_bytes)
                del raw, out_bytes
                if dirty >= _FADV_FLUSH_BYTES:
                    e_out.flush()
                    _fadvise_dontneed_fd(out_fd, 0, e_out.tell(), sync=True)
                    _fadvise_dontneed_fd(in_fd, 0, e_in.tell(), sync=False)
                    dirty = 0
            e_out.flush()
            _fadvise_dontneed_fd(out_fd, 0, 0, sync=True)
            _fadvise_dontneed_fd(in_fd, 0, 0, sync=False)
        os.replace(tmp, engram_path)
        if callable(drop_cache_fn):
            drop_cache_fn(engram_path)
        return int(len(union_idx))
    finally:
        for f in fds:
            try:
                _fadvise_dontneed_fd(f.fileno(), 0, 0, sync=False)
                f.close()
            except Exception:
                pass
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _validate_sparse_file_streaming(
    path: Path,
    base_bytes: int,
    model_size: int,
    *,
    use_spk3: bool,
) -> Tuple[float, int, bool, bool, bytes]:
    """Stream-validate a sparse delta block on disk in ~4.5 MB working set.

    Returns ``(delta_norm, entry_count, is_nan_inf, is_canonical, magic)``.
    Raises ``ValueError`` on any structural, layout, or index-range violation.
    """
    with open(path, "rb") as f:
        hdr = f.read(krum_stream.SPK2_HEADER_BYTES)
        if len(hdr) < krum_stream.SPARSE_HEADER_BYTES:
            raise ValueError("short sparse header")
        magic = hdr[:4]
        if (magic == spk3.MAGIC) != bool(use_spk3):
            raise ValueError("wrong sparse container for this track")

        initial_sq = 0.0
        extra_count = 0
        eff_model_size = int(model_size)
        eff_base_bytes = int(base_bytes)

        if magic == spk3.MAGIC:
            if base_bytes != spk3.block_bytes():
                raise ValueError("wrong SPK3 block size")
            f.seek(0)
            prefix = f.read(spk3.PREFIX)
            if len(prefix) < spk3.PREFIX:
                raise ValueError("truncated SPK3 prefix")
            _m, scale = spk3.META.unpack_from(prefix)
            if scale != 1.0:
                raise ValueError("client-side SPK3 scale must be one")
            try:
                _spans, controls, _scale = spk3.unpack(prefix, model_size)
            except ValueError as exc:
                if "nonfinite" in str(exc).lower():
                    return 0.0, 0, True, True, magic
                raise
            initial_sq = float(np.sum(np.square(controls, dtype=np.float64)))
            extra_count = int(controls.size)
            hdr = f.read(krum_stream.SPK2_HEADER_BYTES)
            krum_stream._spk3_geometry(hdr, base_bytes)
            eff_model_size = spk3.COMPACT
            eff_base_bytes = base_bytes - spk3.PREFIX
            sub_magic = krum_stream.SPK2_MAGIC
        else:
            sub_magic = magic

        if sub_magic == krum_stream.SPK2_MAGIC:
            (chunk, _n_chunks, _total, m_full, m_last, n_full, last_clen,
             full_off_b, full_code_b, full_stride, last_off_b, last_code_b, last_stride,
             need_total) = krum_stream._parse_spk2_header(hdr, eff_model_size)
            if eff_base_bytes != need_total:
                raise ValueError(f"SPK2 block length mismatch: got {eff_base_bytes}, expected {need_total}")
            total_sq = initial_sq
            if n_full > 0:
                for c0 in range(0, n_full, krum_stream._SPK2_DECODE_BATCH):
                    n_rows = min(krum_stream._SPK2_DECODE_BATCH, n_full - c0)
                    raw = f.read(n_rows * full_stride)
                    if len(raw) < n_rows * full_stride:
                        raise ValueError("truncated SPK2 body")
                    mat = np.frombuffer(raw, dtype=np.uint8).reshape(n_rows, full_stride)
                    _offs, codes, cents_f16 = krum_stream._decode_spk2_batch(
                        mat, m_full, chunk, full_off_b, full_code_b, start_chunk=c0
                    )
                    cents_f64 = cents_f16.astype(np.float32).astype(np.float64)
                    c_sq = cents_f64 * cents_f64
                    for k in range(krum_stream.SPK2_LEVELS):
                        cnt_k = (codes == k).sum(axis=1)
                        used = cnt_k > 0
                        if bool(used.any()):
                            if not bool(np.isfinite(cents_f64[used, k]).all()):
                                return 0.0, 0, True, True, magic
                            total_sq += float(np.dot(cnt_k[used].astype(np.float64), c_sq[used, k]))
            raw_last = f.read(last_stride)
            if len(raw_last) < last_stride:
                raise ValueError("truncated SPK2 last chunk")
            mat_last = np.frombuffer(raw_last, dtype=np.uint8).reshape(1, last_stride)
            _offs, codes, cents_f16 = krum_stream._decode_spk2_batch(
                mat_last, m_last, last_clen, last_off_b, last_code_b, start_chunk=n_full
            )
            cents_f64 = cents_f16[0].astype(np.float32).astype(np.float64)
            for k in range(krum_stream.SPK2_LEVELS):
                cnt_k = int((codes[0] == k).sum())
                if cnt_k > 0:
                    if not math.isfinite(float(cents_f64[k])):
                        return 0.0, 0, True, True, magic
                    total_sq += cnt_k * float(cents_f64[k] * cents_f64[k])
            count = extra_count + n_full * m_full + m_last
            return math.sqrt(max(0.0, total_sq)), count, False, True, magic

        if sub_magic == krum_stream.SPARSE_MAGIC:
            count, total = struct.unpack("<II", hdr[4:krum_stream.SPARSE_HEADER_BYTES])
            need = krum_stream.SPARSE_HEADER_BYTES + count * 6
            if total != model_size:
                raise ValueError(f"sparse block covers {total} params, expected {model_size}")
            if count == 0:
                raise ValueError("Empty sparse delta")
            if base_bytes != need:
                raise ValueError(f"SPK1 block length mismatch: got {base_bytes}, expected {need}")
            f.seek(krum_stream.SPARSE_HEADER_BYTES)
            idx_raw = f.read(count * 4)
            if len(idx_raw) < count * 4:
                raise ValueError("truncated SPK1 indices")
            idx_u32 = np.frombuffer(idx_raw, dtype="<u4")
            if int(idx_u32.max()) >= model_size:
                raise ValueError("Sparse index out of range")
            is_canon = (count <= 1) or bool(np.all(idx_u32[1:] > idx_u32[:-1]))
            if is_canon:
                total_sq = 0.0
                rem = count
                while rem > 0:
                    take = min(_BAND_ELEMS, rem)
                    vraw = f.read(take * 2)
                    if len(vraw) < take * 2:
                        raise ValueError("truncated SPK1 values")
                    v = torch.frombuffer(bytearray(vraw), dtype=torch.uint16).view(torch.bfloat16).float()
                    if not bool(torch.isfinite(v).all()):
                        return 0.0, 0, True, True, magic
                    total_sq += float(torch.sum(v.double() * v.double()).item())
                    rem -= take
                return math.sqrt(max(0.0, total_sq)), int(count), False, True, magic
            # Non-canonical SPK1 (unsorted/duplicate): return marker so caller canonicalizes under mem_guard.
            return 0.0, int(count), False, False, magic

        raise ValueError(f"not a sparse block: {magic!r}")


def _write_sparse_file_to_out(
    src_path: Path,
    out_f,
    *,
    magic: bytes,
    model_size: int,
    scale: float = 1.0,
) -> int:
    """Stream-copy a validated sparse block to ``out_f``, applying ``scale`` if < 1.0."""
    src_size = src_path.stat().st_size
    if scale >= 1.0 - 1e-12:
        with open(src_path, "rb") as fin:
            while True:
                buf = fin.read(4 * 1024 * 1024)
                if not buf:
                    break
                out_f.write(buf)
        return src_size

    if magic == spk3.MAGIC:
        with open(src_path, "rb") as fin:
            first = fin.read(spk3.META.size)
            if len(first) < spk3.META.size:
                raise ValueError("truncated SPK3 during clip")
            out_f.write(spk3.META.pack(spk3.MAGIC, float(scale)))
            while True:
                buf = fin.read(4 * 1024 * 1024)
                if not buf:
                    break
                out_f.write(buf)
        return src_size

    if magic == krum_stream.SPK2_MAGIC:
        with open(src_path, "rb") as fin:
            hdr = fin.read(krum_stream.SPK2_HEADER_BYTES)
            (chunk, _n_chunks, _total, m_full, m_last, n_full, _last_clen,
             full_off_b, full_code_b, full_stride, last_off_b, last_code_b, last_stride,
             _need_total) = krum_stream._parse_spk2_header(hdr, model_size)
            out_f.write(hdr)
            cent_off_full = full_off_b + full_code_b
            for c0 in range(0, n_full, krum_stream._SPK2_DECODE_BATCH):
                n_rows = min(krum_stream._SPK2_DECODE_BATCH, n_full - c0)
                raw = bytearray(fin.read(n_rows * full_stride))
                mat = np.frombuffer(raw, dtype=np.uint8).reshape(n_rows, full_stride)
                cents = np.ascontiguousarray(mat[:, cent_off_full:]).view("<f2").astype(np.float32) * np.float32(scale)
                mat[:, cent_off_full:] = np.ascontiguousarray(cents.astype("<f2")).view(np.uint8)
                out_f.write(raw)
            raw_last = bytearray(fin.read(last_stride))
            cent_off_last = last_off_b + last_code_b
            mat_last = np.frombuffer(raw_last, dtype=np.uint8).reshape(1, last_stride)
            cents = np.ascontiguousarray(mat_last[:, cent_off_last:]).view("<f2").astype(np.float32) * np.float32(scale)
            mat_last[:, cent_off_last:] = np.ascontiguousarray(cents.astype("<f2")).view(np.uint8)
            out_f.write(raw_last)
        return src_size

    # SPK1 streaming scale
    with open(src_path, "rb") as fin:
        hdr = fin.read(krum_stream.SPARSE_HEADER_BYTES)
        count, _total = struct.unpack("<II", hdr[4:krum_stream.SPARSE_HEADER_BYTES])
        out_f.write(hdr)
        rem_idx = count * 4
        while rem_idx > 0:
            take = min(4 * 1024 * 1024, rem_idx)
            out_f.write(fin.read(take))
            rem_idx -= take
        rem_vals = count
        while rem_vals > 0:
            take = min(_BAND_ELEMS, rem_vals)
            vraw = fin.read(take * 2)
            v = torch.frombuffer(bytearray(vraw), dtype=torch.uint16).view(torch.bfloat16).float()
            v.mul_(float(scale))
            out_f.write(v.to(torch.bfloat16).contiguous().view(torch.uint16).numpy().tobytes())
            rem_vals -= take
    return src_size


class CanaryRuntime:
    """Single-process runtime coordinating all disk-backed canary tracks."""

    def __init__(self, root_dir: Path, host: Any, *, enabled: bool = False,
                 env_hard_disable: bool = False):
        self.root_dir = Path(root_dir)
        self.tracks_dir = self.root_dir / "tracks"
        self.tracks_dir.mkdir(parents=True, exist_ok=True)
        self.host = host
        self.registry = CANARY_POLICY.CanaryRegistry(
            self.root_dir, enabled=enabled, env_hard_disable=env_hard_disable
        )
        self._lock = threading.RLock()
        self._track_pubs: Dict[str, PublicLog] = {}
        self._track_refs: Dict[str, CANARY_POLICY.SoloRefStats] = {}
        self._track_datasets: Dict[str, dict] = {}
        self._active_tasks: Dict[str, dict] = {}          # task_id -> task metadata dict
        self._client_task_map: Dict[str, str] = {}        # client_key -> active canary task_id
        self._queued_deltas: Dict[str, List[dict]] = {}   # track_id -> list of accepted delta dicts
        self._completed_tasks: Dict[str, dict] = {}       # (client_key|task_id) -> outcome dict
        self._client_last_submit: Dict[str, float] = {}   # client_key -> last canary submit ts
        self._submit_counts_client: Dict[Tuple[int, str], int] = {}
        self._submit_counts_subnet: Dict[Tuple[int, str], int] = {}
        self._hf_upload_ts: Dict[str, float] = {}
        self._hf_locks: Dict[str, threading.Lock] = {}
        self._chunk_cache: Dict[str, Tuple[float, List[int]]] = {}
        self._elig_cache: Dict[tuple, Tuple[float, float]] = {}
        self._agg_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="canary-agg")
        self._hf_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="canary-hf")
        self._agg_futures: Dict[str, List[Future]] = {}
        self._load_all_tracks_runtime()

    def track_dir(self, track_id: str) -> Path:
        safe = CANARY_POLICY.validate_track_id(track_id)
        root_norm = os.path.normpath(os.path.abspath(str(self.tracks_dir)))
        root_prefix = root_norm if root_norm.endswith(os.sep) else root_norm + os.sep
        full = os.path.normpath(os.path.join(root_norm, safe))
        if not full.startswith(root_prefix):
            raise ValueError(f"Invalid track path for {track_id!r}")
        resolved_root = self.tracks_dir.resolve()
        resolved_full = Path(full).resolve()
        try:
            resolved_full.relative_to(resolved_root)
        except ValueError:
            raise ValueError(f"Invalid track path for {track_id!r}")
        return Path(full)

    def checkpoint_dir(self, track_id: str) -> Path:
        return self.track_dir(track_id) / "checkpoints"

    def model_file(self, track_id: str) -> Path:
        return self.checkpoint_dir(track_id) / "model_latest.bin"

    def engram_file(self, track_id: str) -> Path:
        return self.checkpoint_dir(track_id) / "engram_latest.bin"

    def momentum_file(self, track_id: str) -> Path:
        return self.checkpoint_dir(track_id) / "outer_momentum.f32"

    def mla_file(self, track_id: str) -> Path:
        return self.checkpoint_dir(track_id) / "outer_mla_prev.f32"

    def pending_deltas_dir(self, track_id: str) -> Path:
        return self.checkpoint_dir(track_id) / "pending_deltas"

    def queued_deltas_file(self, track_id: str) -> Path:
        return self.checkpoint_dir(track_id) / "queued_deltas.json"

    def ref_stats_file(self, track_id: str) -> Path:
        return self.checkpoint_dir(track_id) / "solo_ref_stats.json"

    def dataset_state_file(self, track_id: str) -> Path:
        return self.track_dir(track_id) / "data" / "dataset_state.json"

    def _ensure_track_dirs(self, track_id: str) -> Path:
        tdir = self.track_dir(track_id)
        (tdir / "checkpoints" / "pending_deltas").mkdir(parents=True, exist_ok=True)
        (tdir / "data").mkdir(parents=True, exist_ok=True)
        return tdir

    def _hf_lock_for(self, track_id: str) -> threading.Lock:
        with self._lock:
            lk = self._hf_locks.get(track_id)
            if lk is None:
                lk = threading.Lock()
                self._hf_locks[track_id] = lk
            return lk

    def _load_queued_deltas(self, track_id: str) -> List[dict]:
        p = self.queued_deltas_file(track_id)
        if not p.exists():
            return []
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []
        if not isinstance(raw, list):
            return []
        out: List[dict] = []
        for item in raw:
            if isinstance(item, dict) and item.get("path") and os.path.exists(item["path"]):
                out.append(item)
        return out

    def _save_queued_deltas(self, track_id: str) -> None:
        q = self._queued_deltas.get(track_id)
        if q is not None:
            try:
                CANARY_POLICY._write_json_atomic(self.queued_deltas_file(track_id), list(q))
            except Exception as exc:
                log.warning(f"⚠️ Canary {track_id}: could not persist queued_deltas.json: {exc}")

    def _load_all_tracks_runtime(self) -> None:
        tracks = self.registry.list_tracks()
        with self._lock:
            for track in tracks:
                tid = track.track_id
                if track.status == "promoted":
                    # Promoted track is owned by canonical server PUB/state.
                    continue
                self._ensure_track_dirs(tid)
                self._track_pubs[tid] = PublicLog(self.track_dir(tid))
                self._track_refs[tid] = CANARY_POLICY.SoloRefStats.load(
                    self.ref_stats_file(tid), model_size=track.model_size
                )
                self._track_datasets[tid] = self._load_track_dataset_state(tid)
                self._queued_deltas[tid] = self._load_queued_deltas(tid)
        # Clear stale in-memory active_task_id pointers on leases after process restart
        # so clients re-acquire a fresh solo task cleanly on their next poll.
        with self.registry._lock:
            dirty = False
            for lease in self.registry.leases.values():
                if lease.active_task_id:
                    lease.active_task_id = None
                    dirty = True
            if dirty:
                self.registry.save()

    def _load_track_dataset_state(self, track_id: str) -> dict:
        p = self.dataset_state_file(track_id)
        default = {"epoch": 0, "permutation": [], "permutationPos": 0, "currentChunkIdx": 0}
        if not p.exists():
            return default
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                return {**default, **raw}
        except (OSError, ValueError):
            pass
        return default

    def _save_track_dataset_state(self, track_id: str) -> None:
        ds = self._track_datasets.get(track_id)
        if ds is not None:
            CANARY_POLICY._write_json_atomic(self.dataset_state_file(track_id), ds)

    def _cached_hf_chunk_indices(self, repo_id: str) -> Optional[List[int]]:
        now = time.time()
        with self._lock:
            cached = self._chunk_cache.get(repo_id)
            if cached is not None and (now - cached[0]) < _CHUNK_CACHE_TTL_S:
                return list(cached[1])
        # Fetch OUTSIDE self._lock so HF HTTP latency never stalls request threads.
        fetched = self.host.discover_hf_chunk_indices(repo_id)
        if fetched:
            clean = sorted({int(x) for x in fetched})
            with self._lock:
                self._chunk_cache[repo_id] = (time.time(), clean)
            return list(clean)
        with self._lock:
            cached = self._chunk_cache.get(repo_id)
            return list(cached[1]) if cached else None

    def _resolve_chunk_indices_unlocked(self, track: CANARY_POLICY.CanaryTrack) -> List[int]:
        cinfo = self.host.get_canonical_info()
        if not track.dataset_repo_id or track.dataset_repo_id == cinfo.get("dataset_repo_id"):
            ds_info = cinfo.get("dataset_info") or {}
            indices = list(ds_info.get("validChunkIndices") or [])
            if not indices and int(ds_info.get("totalChunks") or 0) > 0:
                indices = list(range(int(ds_info["totalChunks"])))
            return indices
        fetched = self._cached_hf_chunk_indices(track.dataset_repo_id)
        return list(fetched) if fetched else []

    def _allocate_chunk_locked(self, track_id: str, indices: Sequence[int]) -> Optional[Tuple[int, int, int]]:
        if not indices:
            return None
        state = self._track_datasets.setdefault(
            track_id,
            {"epoch": 0, "permutation": [], "permutationPos": 0, "currentChunkIdx": 0},
        )
        perm = list(state.get("permutation") or [])
        pos = int(state.get("permutationPos") or 0)
        if not perm or pos >= len(perm):
            perm = list(indices)
            random.shuffle(perm)
            if state.get("permutation"):
                state["epoch"] = int(state.get("epoch", 0)) + 1
            pos = 0
        else:
            known = set(perm)
            new_chunks = [c for c in indices if c not in known]
            if new_chunks:
                tail = perm[pos + 1:] + new_chunks
                random.shuffle(tail)
                perm = perm[:pos + 1] + tail
        chunk_idx = int(perm[pos])
        state["permutation"] = perm
        state["permutationPos"] = pos + 1
        state["currentChunkIdx"] = chunk_idx
        self._save_track_dataset_state(track_id)
        return chunk_idx, len(indices), int(state.get("epoch", 0))

    # ------------------------------------------------------------------ Background dispatch helpers
    def _dispatch_apply(self, track_id: str, *, force: bool = False) -> Future:
        fut = self._agg_executor.submit(self.apply_queued_deltas, track_id, force=force)
        with self._lock:
            lst = self._agg_futures.setdefault(track_id, [])
            lst[:] = [f for f in lst if not f.done()]
            lst.append(fut)
        return fut

    def _dispatch_hf_upload(self, track_id: str, *, force: bool = False) -> Future:
        return self._hf_executor.submit(self.upload_track_to_hf, track_id, force=force)

    def wait_for_aggregations(self, track_id: Optional[str] = None, *, timeout: float = 120.0) -> None:
        """Wait for pending background canary aggregations to finish; raises ``TimeoutError`` on timeout."""
        with self._lock:
            if track_id is not None:
                futs = list(self._agg_futures.get(track_id) or [])
            else:
                futs = [f for fl in self._agg_futures.values() for f in fl]
        deadline = time.monotonic() + max(0.1, float(timeout))
        for fut in futs:
            rem = max(0.0, deadline - time.monotonic())
            try:
                fut.result(timeout=rem)
            except TimeoutError:
                raise
            except Exception as exc:
                log.warning(f"⚠️ Canary background aggregation error: {exc}")

    # ------------------------------------------------------------------ Track CRUD
    def create_track(self, spec: dict) -> dict:
        if not isinstance(spec, dict):
            raise ValueError("Request body must be a JSON object")
        cinfo = self.host.get_canonical_info()
        base_preset = str(spec.get("basePreset") or spec.get("base_preset") or "v1.7").strip().lower()
        presets = self.host.get_model_presets()
        if base_preset not in presets:
            raise ValueError(f"Unknown basePreset {base_preset!r} (expected one of {sorted(presets)})")
        model_cfg = dict(presets[base_preset])
        overrides = spec.get("modelConfig") or spec.get("model_config") or {}
        if overrides:
            if not isinstance(overrides, dict):
                raise ValueError("modelConfig must be an object")
            model_cfg.update(overrides)

        track_mv = str(spec.get("modelVersion") or spec.get("model_version") or "v1.8").strip() or "v1.8"
        if "modelVersion" not in overrides:
            model_cfg["modelVersion"] = track_mv

        explicit_model_size = spec.get("modelSize") or spec.get("model_size")
        if explicit_model_size is not None:
            model_size = int(explicit_model_size)
        else:
            model_size = int(self.host.calculate_model_size(model_cfg))
        engram_buckets = int(model_cfg.get("engramBuckets", 0) or 0)
        engram_dim = int(model_cfg.get("engramDim", model_cfg.get("dim", 0)) or 0)
        if engram_buckets > 0 and engram_dim <= 0:
            raise ValueError(f"engramDim must be > 0 when engramBuckets={engram_buckets}")
        engram_params = engram_buckets * engram_dim

        use_spk3 = bool(spec.get("useSpk3", spec.get("use_spk3", False)))
        if use_spk3:
            if model_size != spk3.MODEL:
                raise ValueError(f"use_spk3 requires model_size={spk3.MODEL}, got {model_size}")
            if float(self.host.client_sparse_frac()) != 0.0625:
                raise ValueError(f"use_spk3 requires client_sparse_frac=0.0625, got {self.host.client_sparse_frac()}")
            _val_layout = getattr(self.host, "validate_spk3_layout", None)
            if callable(_val_layout):
                _val_layout(model_cfg)

        init_mode = str(spec.get("initMode") or spec.get("init_mode") or "ln_identity").strip().lower()
        if init_mode == "clone_canonical":
            if model_size != int(cinfo["model_size"]) or engram_params != int(cinfo["engram_params"]):
                raise ValueError(
                    f"clone_canonical requires exact canonical dimensions "
                    f"(got model={model_size}, engram={engram_params}; "
                    f"canonical model={cinfo['model_size']}, engram={cinfo['engram_params']})"
                )

        raw_mla = spec.get("outerMlaAlpha", spec.get("outer_mla_alpha", None))
        norm_mv = CANARY_POLICY.normalize_track_model_version(track_mv)
        _arch_cfg = str(model_cfg.get("architecture") or "").strip()
        _is_v18_default = (_arch_cfg == "CrowdV18") if _arch_cfg else (norm_mv == "v1.8" or norm_mv.startswith("v1.8-"))
        est_mla_alpha = (
            (0.9 if _is_v18_default else 0.0)
            if raw_mla is None
            else CANARY_POLICY._validate_float(raw_mla, "outer_mla_alpha", lo=0.0, hi=2.0)
        )
        # Require enough free disk for model + outer_momentum (+ optional mla_prev) + atomic staging copies + engram.
        mla_extra_bytes = (model_size * 4 * 2) if est_mla_alpha > 0.0 else 0
        need_bytes = model_size * 4 * 3 + mla_extra_bytes + engram_params * 4 * 2
        if self.host.free_disk_bytes() < need_bytes:
            raise ValueError(f"Insufficient disk space for canary track (need ~{need_bytes / 2**30:.2f} GiB)")

        desired_status = str(spec.get("status") or "active").strip().lower()
        if desired_status not in ("active", "paused"):
            raise ValueError("initial status must be 'active' or 'paused'")

        dataset_repo = str(spec.get("datasetRepoId") or spec.get("dataset_repo_id") or cinfo["dataset_repo_id"]).strip()
        # Two-phase creation: register as "initializing" so clients can NEVER route to this track
        # before weights, engram, PublicLog, and runtime dicts are completely initialized!
        track = self.registry.create_track(
            track_id=spec.get("trackId") or spec.get("track_id"),
            model_version=spec.get("modelVersion") or spec.get("model_version") or "v1.8",
            model_config=model_cfg,
            model_size=model_size,
            engram_buckets=engram_buckets,
            engram_dim=engram_dim,
            canonical_hf_repo_id=str(cinfo.get("hf_repo_id") or ""),
            label=str(spec.get("label") or ""),
            hf_repo_id=str(spec.get("hfRepoId") or spec.get("hf_repo_id") or ""),
            dataset_repo_id=dataset_repo,
            status="initializing",
            traffic_share=spec.get("trafficShare", spec.get("traffic_share", CANARY_POLICY.DEFAULT_TRAFFIC_SHARE)),
            lease_tasks=spec.get("leaseTasks", spec.get("lease_tasks", CANARY_POLICY.DEFAULT_LEASE_TASKS)),
            lease_ttl_s=spec.get("leaseTtlSeconds", spec.get("lease_ttl_s", CANARY_POLICY.DEFAULT_LEASE_TTL_S)),
            max_concurrent_leases_cap=spec.get("maxConcurrentLeases", spec.get("max_concurrent_leases", 0)),
            max_leases_per_user=spec.get("maxLeasesPerUser", spec.get("max_leases_per_user", CANARY_POLICY.DEFAULT_MAX_LEASES_PER_USER)),
            min_client_version=str(spec.get("minClientVersion") or spec.get("min_client_version") or ""),
            required_capabilities=spec.get("requiredCapabilities") or spec.get("required_capabilities") or (),
            init_mode=init_mode,
            target_lr=spec.get("targetLr", spec.get("target_lr", 4e-4)),
            target_warmup_steps=spec.get("targetWarmupSteps", spec.get("target_warmup_steps", 10)),
            target_local_steps=spec.get("targetLocalSteps", spec.get("target_local_steps", 500)),
            target_batch_size=spec.get("targetBatchSize", spec.get("target_batch_size", 2)),
            target_accum_steps=spec.get("targetAccumSteps", spec.get("target_accum_steps", 8)),
            target_optimizer=str(spec.get("targetOptimizer") or spec.get("target_optimizer") or "any"),
            target_autocast=str(spec.get("targetAutocast") or spec.get("target_autocast") or "any"),
            server_lr=spec.get("serverLr", spec.get("server_lr", 0.7)),
            outer_momentum=spec.get("outerMomentum", spec.get("outer_momentum", 0.5)),
            wte_outer_momentum=spec.get("wteOuterMomentum", spec.get("wte_outer_momentum", 0.0)),
            outer_mla_alpha=raw_mla,
            weight_decay=spec.get("weightDecay", spec.get("weight_decay", 0.0)),
            online_step_tokens=spec.get("onlineStepTokens", spec.get("online_step_tokens", 75_000_000)),
            min_agg_deltas=spec.get("minAggDeltas", spec.get("min_agg_deltas", 1)),
            max_delta_apply_norm=spec.get("maxDeltaApplyNorm", spec.get("max_delta_apply_norm", 500.0)),
            max_weight_norm=spec.get("maxWeightNorm", spec.get("max_weight_norm", 2000.0)),
            solo_weight=spec.get("soloWeight", spec.get("solo_weight", 1.0)),
            use_spk3=use_spk3,
            eval_url=str(spec.get("evalUrl") or spec.get("eval_url") or ""),
            round_duration_hours=spec.get("roundDurationHours", spec.get("round_duration_hours", 6.0)),
        )

        # Initialize disk-backed weights without raising resident RAM.
        try:
            self._ensure_track_dirs(track.track_id)
            mpath = self.model_file(track.track_id)
            epath = self.engram_file(track.track_id)
            if init_mode == "clone_canonical":
                wnorm = self.host.clone_canonical_weights_to(mpath, epath if engram_params > 0 else None)
            else:
                const_slices, res_slices, res_gain, extra_slices = self.host.init_slices_for_config(model_cfg)
                wnorm = stream_init_weights_to_file(
                    mpath,
                    model_size,
                    mode=init_mode,
                    const_slices=const_slices,
                    res_slices=res_slices,
                    res_gain=res_gain,
                    extra_scaled_slices=extra_slices,
                    seed=int(spec.get("initSeed", 42)),
                    drop_cache_fn=self.host.drop_page_cache,
                )
                if engram_params > 0:
                    engram_std = 0.01 if self.host.is_v17_like_config(model_cfg) else 0.02
                    stream_init_engram_to_file(
                        epath,
                        engram_params,
                        std=engram_std,
                        seed=int(spec.get("initSeed", 42)) + 1,
                        drop_cache_fn=self.host.drop_page_cache,
                    )
            pub = PublicLog(self.track_dir(track.track_id))
            with self._lock:
                track.weight_norm = float(wnorm)
                self._track_pubs[track.track_id] = pub
                self._track_refs[track.track_id] = CANARY_POLICY.SoloRefStats(model_size=model_size)
                self._track_datasets[track.track_id] = {"epoch": 0, "permutation": [], "permutationPos": 0, "currentChunkIdx": 0}
                self._queued_deltas[track.track_id] = []
                self._elig_cache.clear()
            self.registry.finish_initializing(track.track_id, desired_status)
            pub.event(
                "canary_created",
                track=track.track_id,
                modelVersion=track.model_version,
                initMode=init_mode,
                trafficShare=track.traffic_share,
                norm=round(wnorm, 4),
            )
            pub.export_static()
        except Exception:
            with self._lock:
                self._track_pubs.pop(track.track_id, None)
                self._track_refs.pop(track.track_id, None)
                self._track_datasets.pop(track.track_id, None)
                self._queued_deltas.pop(track.track_id, None)
            with self.registry._lock:
                self.registry.tracks.pop(track.track_id, None)
                self.registry.save()
            shutil.rmtree(self.track_dir(track.track_id), ignore_errors=True)
            raise

        if bool(spec.get("pushHf", spec.get("push_hf", False))) and track.hf_repo_id and self.host.hf_enabled():
            self.upload_track_to_hf(track.track_id, force=True)

        log.info(
            f"🐤 Canary track created: {track.track_id} ({track.model_version}, "
            f"size={track.model_size:,}, share={track.traffic_share:.0%}, "
            f"lease={track.lease_tasks} tasks, init={init_mode}, ‖W‖={track.weight_norm:.2f})"
        )
        return self.track_summary(track.track_id)

    def update_track(self, track_id: str, patch: dict) -> dict:
        if not isinstance(patch, dict):
            raise ValueError("Request body must be a JSON object")
        key_map = {
            "trafficShare": "traffic_share",
            "leaseTasks": "lease_tasks",
            "leaseTtlSeconds": "lease_ttl_s",
            "maxConcurrentLeases": "max_concurrent_leases",
            "maxLeasesPerUser": "max_leases_per_user",
            "minClientVersion": "min_client_version",
            "requiredCapabilities": "required_capabilities",
            "targetLr": "target_lr",
            "targetWarmupSteps": "target_warmup_steps",
            "targetLocalSteps": "target_local_steps",
            "serverLr": "server_lr",
            "outerMomentum": "outer_momentum",
            "wteOuterMomentum": "wte_outer_momentum",
            "outerMlaAlpha": "outer_mla_alpha",
            "minAggDeltas": "min_agg_deltas",
            "evalUrl": "eval_url",
            "roundDurationHours": "round_duration_hours",
        }
        norm_patch = {key_map.get(k, k): v for k, v in (patch or {}).items()}
        if "outer_mla_alpha" in norm_patch and norm_patch["outer_mla_alpha"] is not None:
            want_mla = CANARY_POLICY._validate_float(norm_patch["outer_mla_alpha"], "outer_mla_alpha", lo=0.0, hi=2.0)
            cur_track = self.registry.get_track(track_id)
            if cur_track is not None and float(cur_track.outer_mla_alpha) <= 0.0 and want_mla > 0.0:
                need_mla_bytes = int(cur_track.model_size) * 4 * 2
                if self.host.free_disk_bytes() < need_mla_bytes:
                    raise ValueError(f"Insufficient disk space to enable outerMlaAlpha (need ~{need_mla_bytes / 2**30:.2f} GiB)")
        rflags: dict = {}
        track, reset_mom = self.registry.update_track(track_id, norm_patch, reset_flags=rflags)
        reset_mla = bool(rflags.get("reset_mla", reset_mom))
        if reset_mom or reset_mla:
            with self.host.apply_lock:
                if reset_mom:
                    mp = self.momentum_file(track.track_id)
                    for fp in (mp, mp.with_suffix(".meta.json")):
                        if fp.exists():
                            try:
                                fp.unlink()
                            except OSError:
                                pass
                if reset_mla:
                    mlap = self.mla_file(track.track_id)
                    for fp in (mlap, mlap.with_suffix(".meta.json")):
                        if fp.exists():
                            try:
                                fp.unlink()
                            except OSError:
                                pass
        with self._lock:
            self._elig_cache.clear()
            pub = self._track_pubs.get(track.track_id)
        if pub is not None:
            pub.event("canary_updated", track=track.track_id, status=track.status, trafficShare=track.traffic_share)
            pub.export_static()
        return self.track_summary(track.track_id)

    def delete_track(self, track_id: str, *, purge_files: bool = False) -> dict:
        tid = CANARY_POLICY.validate_track_id(track_id)
        track = self.registry.get_track(tid)
        if track is None:
            raise KeyError(f"Unknown track {tid!r}")
        if track.status in ("promoted", "promoting", "initializing"):
            raise ValueError(f"Cannot delete track in status {track.status!r}")
        if track.status != "retired":
            self.registry.update_track(tid, {"status": "retired"})
        purged = False
        if purge_files:
            try:
                self.wait_for_aggregations(tid, timeout=30.0)
            except TimeoutError:
                raise ValueError(f"Track {tid!r} still has a background aggregation running; retry purge shortly")
            hf_lk = self._hf_lock_for(tid)
            if not hf_lk.acquire(blocking=False):
                raise ValueError(f"Track {tid!r} still has a Hugging Face upload running; retry purge shortly")
            try:
                with self._lock:
                    in_flight = [t for t in self._active_tasks.values() if t.get("trackId") == tid]
                    if in_flight:
                        raise ValueError(f"Track {tid!r} still has {len(in_flight)} active in-flight task(s)")
                    self._track_pubs.pop(tid, None)
                    self._track_refs.pop(tid, None)
                    self._track_datasets.pop(tid, None)
                    self._queued_deltas.pop(tid, None)
                tdir_str = os.path.normpath(str(self.track_dir(track.track_id)))
                root_norm = os.path.normpath(os.path.abspath(str(self.tracks_dir)))
                root_prefix = root_norm if root_norm.endswith(os.sep) else root_norm + os.sep
                if not tdir_str.startswith(root_prefix):
                    raise ValueError(f"Invalid track path for {track.track_id!r}")
                shutil.rmtree(tdir_str, ignore_errors=True)
                purged = True
            finally:
                hf_lk.release()
        return {"status": "retired", "trackId": tid, "purgedFiles": purged}

    def purge_user(self, user_id: str) -> int:
        """Purge all canary leases, pins, active tasks, queued deltas, and calibration rows for ``user_id``."""
        uid = str(user_id or "").strip()
        if not uid:
            return 0
        purged_deltas = 0
        with self._lock:
            for tid, task in list(self._active_tasks.items()):
                if task.get("userId") == uid or CANARY_POLICY.extract_user_id_from_client_key(task.get("clientKey", "")) == uid:
                    self._active_tasks.pop(tid, None)
                    ck = task.get("clientKey")
                    if ck and self._client_task_map.get(ck) == tid:
                        self._client_task_map.pop(ck, None)
            for trk_id, q in list(self._queued_deltas.items()):
                kept = []
                changed = False
                for item in q:
                    md = item.get("meta") or {}
                    item_uid = md.get("userId") or CANARY_POLICY.extract_user_id_from_client_key(md.get("nodeKey", ""))
                    if item_uid == uid:
                        p = item.get("path")
                        if p and os.path.exists(p):
                            try:
                                os.unlink(p)
                            except OSError:
                                pass
                        purged_deltas += 1
                        changed = True
                    else:
                        kept.append(item)
                if changed:
                    self._queued_deltas[trk_id] = kept
                    self._save_queued_deltas(trk_id)
            for trk_id, ref in list(self._track_refs.items()):
                if ref.remove_user(uid):
                    try:
                        ref.save(self.ref_stats_file(trk_id))
                    except Exception:
                        pass
            self._elig_cache.clear()
        self.registry.revoke_user(uid, clear_pins=True)
        return purged_deltas

    # ------------------------------------------------------------------ Client routing
    def _client_context(self, request: Request, client_key: str) -> dict:
        uinfo = self.host.get_user_info(client_key)
        solo_ok, solo_reason = CANARY_POLICY.is_solo_eligible_user(
            uinfo.get("user_record"),
            uinfo["adaptive_cfg"],
            verified_submissions=int(uinfo.get("verified_submissions") or 0),
            banned=bool(uinfo.get("banned")),
        )
        supported = self.host.parse_client_model_versions(request.headers.get("X-Client-Model-Versions"))
        raw_caps = request.headers.get("X-Client-Capabilities") or ""
        caps = {c.strip().lower() for c in raw_caps.split(",") if c.strip()}
        if request.headers.get("X-Client-SPK3") == spk3.TAG:
            caps.add("spk3")
        else:
            # /fl/round_status may omit X-Client-SPK3 even when /fl/task previously advertised it.
            hw = self.host.get_client_hardware(client_key) or {}
            if hw.get("spk3"):
                caps.add("spk3")
        return {
            "user_id": uinfo.get("user_id"),
            "solo_eligible": solo_ok,
            "solo_reason": solo_reason,
            "supported_versions": supported,
            "client_version": (request.headers.get("X-Client-Version") or "").strip(),
            "capabilities": caps,
        }

    def _eligible_fraction_for_track(self, track: CANARY_POLICY.CanaryTrack) -> float:
        key = (track.model_version, tuple(track.required_capabilities), track.min_client_version)
        now = time.time()
        with self._lock:
            cached = self._elig_cache.get(key)
            if cached is not None and (now - cached[0]) < _ELIG_CACHE_TTL_S:
                return cached[1]
        frac = float(self.host.get_eligible_client_fraction(
            model_version=track.model_version,
            required_capabilities=track.required_capabilities,
        ))
        with self._lock:
            self._elig_cache[key] = (now, frac)
        return frac

    def _eligible_fractions_map(self) -> Dict[str, float]:
        """Compute cached eligible fractions per active track OUTSIDE ``registry._lock`` (no lock inversion)."""
        out: Dict[str, float] = {}
        for t in self.registry.list_tracks():
            if t.status == "active" and t.traffic_share > 0.0:
                out[t.track_id] = self._eligible_fraction_for_track(t)
        return out

    def route_round_status(self, request: Request, client_key: str) -> Optional[dict]:
        """Return a canary track's ``/fl/round_status`` response if ``client_key`` is routed to canary."""
        if not self.registry.has_tracks():
            return None
        if not self.registry.enabled and not self.registry.has_leased_client_fast(client_key):
            return None
        ctx = self._client_context(request, client_key)
        canonical_locked = self.host.is_canonical_locked(client_key)
        fleet_size = max(1, int(self.host.get_active_client_count()))
        # Precompute eligible fractions BEFORE acquiring registry._lock (prevents AB-BA deadlock!).
        elig_map = (
            self._eligible_fractions_map()
            if (ctx["solo_eligible"] and not canonical_locked and not self.registry.has_leased_client_fast(client_key))
            else None
        )
        track, reason = self.registry.resolve_track_for_client(
            client_key,
            user_id=ctx["user_id"],
            solo_eligible=ctx["solo_eligible"],
            canonical_locked=canonical_locked,
            supported_versions=ctx["supported_versions"],
            client_version=ctx["client_version"],
            capabilities=ctx["capabilities"],
            fleet_size=fleet_size,
            eligible_fractions=elig_map,
            allow_new_lease=True,
        )
        if track is None:
            return None
        return self._build_round_status(track, reason)

    def _build_round_status(self, track: CANARY_POLICY.CanaryTrack, route_reason: str) -> dict:
        now = time.time()
        elapsed_h = max(0.0, (now - float(track.round_start_time)) / 3600.0)
        time_left = float(track.round_duration_hours) - elapsed_h
        max_round_hours = float(track.round_duration_hours) if time_left < 0.25 else elapsed_h + 1.0
        with self._lock:
            active_tasks = sum(1 for t in self._active_tasks.values() if t.get("trackId") == track.track_id)
            queued = len(self._queued_deltas.get(track.track_id) or [])
        return {
            "current_round": track.round_number,
            "round_elapsed_hours": elapsed_h,
            "max_round_hours": max_round_hours,
            "round_duration_hours": float(track.round_duration_hours),
            "clients_in_round": active_tasks,
            "submitted_clients": int(track.accepted_submissions),
            "in_cooldown": False,
            "global_step": int(track.global_step),
            "modelVersion": track.model_version,
            "canary": True,
            "canaryTrackId": track.track_id,
            "canaryRouteReason": route_reason,
            "next_round_ready": True,
            "is_aggregating": False,
            "force_end_at": None,
            "hfDirectDownloads": bool(self._build_hf_weights_metadata(track)),
            "requiredDeltaCodec": self.host.client_codec(),
            "sparseFrac": self.host.client_sparse_frac(),
            "engramCodec": self.host.client_engram_codec(),
            "engramCodecPolicy": self.host.engram_codec_policy(),
            "outerMomentum": float(track.outer_momentum),
            "wteOuterMomentum": float(track.wte_outer_momentum),
            "outerMlaAlpha": round(float(track.outer_mla_alpha), 4),
            "cohortSize": 1,
            "maxCohortSize": 1,
            "matchmaking": {
                "poolSize": 1,
                "activePools": active_tasks,
                "formingPools": 0,
                "trainingPools": active_tasks,
                "readyPools": queued,
            },
        }

    def has_active_canary_lease_fast(self, client_key: str) -> bool:
        """Lock-free O(1) lease presence check safe on the asyncio event loop."""
        return self.registry.has_leased_client_fast(client_key)

    def has_active_canary_lease(self, client_key: str) -> bool:
        """True if ``client_key`` already holds an active canary lease (granted at ``/fl/round_status``)."""
        if not self.registry.has_tracks():
            return False
        lease = self.registry.get_lease(client_key)
        if lease is None:
            return False
        t = self.registry.get_track(lease.track_id)
        if t is None:
            return False
        if lease.active_task_id:
            return True
        return bool(lease.tasks_remaining > 0 and lease.expires_at > time.time() and t.status in ("active", "paused"))

    def has_compatible_canary_for_request(self, request: Request, client_key: str) -> bool:
        """True if ``client_key`` holds an active canary lease compatible with the request headers."""
        if not self.registry.has_tracks():
            return False
        ctx = self._client_context(request, client_key)
        lease = self.registry.get_lease(client_key)
        if lease is not None:
            t = self.registry.get_track(lease.track_id)
            if t is not None and t.model_version in ctx["supported_versions"]:
                if lease.active_task_id or (lease.tasks_remaining > 0 and lease.expires_at > time.time()):
                    return True
        return False

    def _pace_solo_steps(self, track: CANARY_POLICY.CanaryTrack, hw: dict) -> int:
        base_steps = int(track.target_local_steps)
        vram_gb = float(hw.get("vram_gb") or 8.0)
        hw_mult = max(0.25, vram_gb / 8.0)
        steps = max(max(1, base_steps // 5), min(base_steps * 2, int(base_steps * hw_mult)))
        accum = max(1, int(track.target_accum_steps))
        tok_s = hw.get("tok_s_bf16") or hw.get("tok_s") or hw.get("tok_s_fp32")
        bs = int(track.target_batch_size) or max(1, int(hw.get("bs") or 1))
        seq_len = int(track.model_config.get("maxSeqLen") or 4096)
        if tok_s and float(tok_s) > 0.0 and bs > 0 and seq_len > 0:
            budget_s = 0.75 * 4500.0
            fit = int(budget_s * float(tok_s) // (bs * seq_len))
            if fit < steps:
                steps = min(steps, max(2 * accum, (fit // accum) * accum))
        if steps >= accum:
            steps = max(accum, (steps // accum) * accum)
        return max(1, int(steps))

    def _build_hf_weights_metadata(self, track: CANARY_POLICY.CanaryTrack) -> Optional[dict]:
        if not track.hf_repo_id or not track.hf_revision or not track.hf_files_info:
            return None
        files = {}
        roles = [("model", "model_bf16.safetensors")]
        if track.engram_params > 0:
            roles.append(("engram", "engram_bf16.safetensors"))
        for role, fn in roles:
            fi = track.hf_files_info.get(fn)
            if not fi or not fi.get("size"):
                return None
            files[role] = {
                "path": fn,
                "size": int(fi["size"]),
                "dtype": "bf16",
                "layout": "flat",
                "tensorKey": "weights",
                "sha256": fi.get("sha256"),
                "url": f"https://huggingface.co/{track.hf_repo_id}/resolve/{track.hf_revision}/{fn}",
            }
        return {
            "source": "huggingface",
            "repo": track.hf_repo_id,
            "revision": track.hf_revision,
            "step": int(track.hf_revision_step),
            "format": "bf16",
            "files": files,
        }

    def maybe_serve_task(
        self,
        request: Request,
        client_key: str,
        *,
        fmt: str = "bf16",
        skip_weights: bool = False,
    ) -> Optional[Response]:
        """Serve a solo canary task if ``client_key`` holds an existing canary lease, else ``None``.

        ``allow_new_lease=False`` is enforced here so ``/fl/task`` NEVER flips a
        client mid-round onto a disjoint canary round number after ``/fl/round_status``
        returned canonical (which would trigger an immediate ``HeartbeatManager`` abort).
        """
        if not self.registry.has_tracks():
            return None
        ctx = self._client_context(request, client_key)
        canonical_locked = self.host.is_canonical_locked(client_key)
        fleet_size = max(1, int(self.host.get_active_client_count()))
        track, reason = self.registry.resolve_track_for_client(
            client_key,
            user_id=ctx["user_id"],
            solo_eligible=ctx["solo_eligible"],
            canonical_locked=canonical_locked,
            supported_versions=ctx["supported_versions"],
            client_version=ctx["client_version"],
            capabilities=ctx["capabilities"],
            fleet_size=fleet_size,
            allow_new_lease=False,
        )
        if track is None:
            return None

        # Pre-fetch chunk indices OUTSIDE self._lock so HF HTTP never stalls other tracks.
        pre_indices: Optional[List[int]] = None
        now_pre = time.time()
        with self._lock:
            existing_tid = self._client_task_map.get(client_key)
            existing_task = self._active_tasks.get(existing_tid) if existing_tid else None
            need_new = not (
                existing_task is not None
                and existing_task.get("trackId") == track.track_id
                and existing_task.get("round") == track.round_number
                and float(existing_task.get("expiresAtS", 0.0)) > now_pre + 60.0
            )
        if need_new:
            pre_indices = self._resolve_chunk_indices_unlocked(track)

        now = time.time()
        with self._lock:
            existing_tid = self._client_task_map.get(client_key)
            task = self._active_tasks.get(existing_tid) if existing_tid else None
            cur_track = self.registry.get_track(track.track_id)
            if cur_track is None or cur_track.status in ("promoting", "promoted"):
                if existing_tid:
                    self._active_tasks.pop(existing_tid, None)
                    if self._client_task_map.get(client_key) == existing_tid:
                        self._client_task_map.pop(client_key, None)
                self.registry.revoke_client_lease(client_key)
                return Response(
                    content=json.dumps({
                        "status": "wait",
                        "message": f"Canary track {track.track_id} is transitioning; returning to canonical",
                    }).encode(),
                    media_type="application/json",
                    headers={"X-Status": "wait"},
                )
            track = cur_track
            if (
                task is not None
                and task.get("trackId") == track.track_id
                and task.get("round") == track.round_number
                and float(task.get("expiresAtS", 0.0)) > now + 60.0
            ):
                pass
            else:
                # Clear stale task (e.g. from prior round after rollover) and re-validate full lease
                # eligibility before minting a new task so stale active_task_id can never bypass
                # kill-switch, lease expiry, or de-graduation!
                if existing_tid:
                    self._active_tasks.pop(existing_tid, None)
                    if self._client_task_map.get(client_key) == existing_tid:
                        self._client_task_map.pop(client_key, None)
                if reason == "active_task":
                    self.registry.clear_active_task_on_lease(client_key, existing_tid)
                    re_track, re_reason = self.registry.resolve_track_for_client(
                        client_key,
                        user_id=ctx["user_id"],
                        solo_eligible=ctx["solo_eligible"],
                        canonical_locked=canonical_locked,
                        supported_versions=ctx["supported_versions"],
                        client_version=ctx["client_version"],
                        capabilities=ctx["capabilities"],
                        fleet_size=fleet_size,
                        allow_new_lease=False,
                    )
                    if re_track is None or re_track.track_id != track.track_id:
                        return None
                    track, reason = re_track, re_reason
                if (track.status in ("draining", "retired", "promoting", "promoted", "initializing")
                        or (track.status == "paused" and reason != "admin_pin")):
                    self.registry.revoke_client_lease(client_key)
                    return Response(
                        content=json.dumps({
                            "status": "wait",
                            "message": f"Canary track {track.track_id} is unavailable; returning to canonical",
                        }).encode(),
                        media_type="application/json",
                        headers={"X-Status": "wait"},
                    )
                chunk_alloc = self._allocate_chunk_locked(track.track_id, pre_indices or [])
                if chunk_alloc is None:
                    return Response(
                        content=json.dumps({
                            "status": "wait",
                            "message": f"Canary track {track.track_id}: waiting for dataset chunks",
                        }).encode(),
                        media_type="application/json",
                        headers={"X-Status": "wait"},
                    )
                chunk_idx, total_chunks, epoch = chunk_alloc
                hw = self.host.get_client_hardware(client_key) or {}
                target_steps = self._pace_solo_steps(track, hw)
                pool_id = f"p{int(now * 1000)}_{secrets.token_hex(3)}"
                task_id = CANARY_POLICY.make_canary_task_id(track.track_id, track.round_number, pool_id)
                target_seed = secrets.randbelow(2**31 - 1) + 1

                cli_backend = str(hw.get("backend") or "").upper()
                cli_ac = track.target_autocast
                if cli_ac == "any" and cli_backend != "MPS":
                    native_ac = str(hw.get("autocast") or "").strip().lower()
                    if native_ac in ("bf16", "fp32"):
                        cli_ac = native_ac
                cli_dn = "torch" if cli_ac == "fp32" else (
                    str(hw.get("deltanet_kernel") or "auto").strip().lower() if cli_backend != "MPS" else "auto"
                )
                task = {
                    "taskId": task_id,
                    "trackId": track.track_id,
                    "poolId": pool_id,
                    "shardId": pool_id,
                    "clientKey": client_key,
                    "userId": ctx["user_id"],
                    "round": track.round_number,
                    "localRound": track.local_round,
                    "chunkIdx": chunk_idx,
                    "totalChunks": total_chunks,
                    "epoch": epoch,
                    "baseStep": int(track.global_step),
                    "createdAt": int(now * 1000),
                    "createdAtS": now,
                    "expiresAtS": now + _TASK_TIMEOUT_S,
                    "targetSeed": target_seed,
                    "targetLocalSteps": target_steps,
                    "targetBatchSize": int(track.target_batch_size),
                    "targetAccumSteps": int(track.target_accum_steps),
                    "targetAutocast": cli_ac,
                    "targetOptimizer": track.target_optimizer,
                    "targetLr": float(track.target_lr),
                    "targetWarmupSteps": int(track.target_warmup_steps),
                    "targetDeltaNetKernel": cli_dn,
                    "ticketId": f"ctk_{secrets.token_hex(12)}",
                    "routeReason": reason,
                }
                self._active_tasks[task_id] = task
                self._client_task_map[client_key] = task_id
                self.registry.mark_task_started(client_key, track.track_id, task_id, now=now)
                pub = self._track_pubs.get(track.track_id)
                if pub is not None:
                    pub.event(
                        "canary_task_start",
                        track=track.track_id,
                        pool=pool_id,
                        chunk=chunk_idx,
                        steps=target_steps,
                        route=reason,
                    )

        hf_meta = self._build_hf_weights_metadata(track)
        reported_step = int(hf_meta["step"]) if hf_meta else int(track.global_step)
        metadata = {
            "taskId": task["taskId"],
            "globalStep": reported_step,
            "currentRound": task["round"],
            "createdAt": task["createdAt"],
            "modelVersion": track.model_version,
            "modelSize": int(track.model_size),
            "engramParams": int(track.engram_params),
            "modelConfig": dict(track.model_config),
            "weightFormat": "bf16",
            "canary": {
                "trackId": track.track_id,
                "label": track.label,
                "routeReason": task["routeReason"],
                "solo": True,
            },
            "datasetConfig": {
                "repoId": track.dataset_repo_id or self.host.get_canonical_info()["dataset_repo_id"],
                "chunkIdx": task["chunkIdx"],
                "totalChunks": task["totalChunks"],
                "subChunkSize": 10 * 1024 * 1024,
                "epoch": task["epoch"],
                "tokensPerSample": int(track.model_config.get("maxSeqLen", 4096)) + 1,
                "tokenBytes": 2 if self.host.is_v17_like_config(track.model_config) else 4,
            },
            "shardConfig": {"shardId": task["poolId"], "slot": 0, "total": 1},
            "roundConfig": {
                "maxHours": float(track.round_duration_hours),
                "targetDurationHours": float(track.round_duration_hours),
            },
            "crossCheck": {
                "enabled": True,
                "cohortSize": 1,
                "cohortPosition": 0,
                "targetSeed": task["targetSeed"],
                "targetLocalSteps": task["targetLocalSteps"],
                "targetBatchSize": task["targetBatchSize"],
                "targetAccumSteps": task["targetAccumSteps"],
                "targetAutocast": task["targetAutocast"],
                "targetOptimizer": task["targetOptimizer"],
                "targetLr": task["targetLr"],
                "targetWarmupSteps": task["targetWarmupSteps"],
                "targetDeltaNetKernel": task["targetDeltaNetKernel"],
                "deadlineInS": int(max(60.0, task["expiresAtS"] - time.time())),
                "targetDeltaCodec": self.host.client_codec(),
                "targetSparseFrac": self.host.client_sparse_frac(),
                **({"controlCodec": spk3.TAG} if track.use_spk3 else {}),
                "targetEngramCodec": self.host.client_engram_codec(),
                "harmonizeMode": "strict" if task["targetBatchSize"] > 0 else "per_client_bs",
            },
            "ticket": {"ticketId": task["ticketId"], "taskId": task["taskId"]},
            "weights": hf_meta or {"source": "coordinator", "reason": "canary_disk_stream"},
        }
        headers = {
            "X-Task-Id": task["taskId"],
            "X-Round": str(task["round"]),
            "X-Global-Step": str(reported_step),
            "X-Pool-Id": task["poolId"],
            "X-Pool-Size": "1",
            "X-Canary-Track": track.track_id,
        }
        if skip_weights:
            return JSONResponse(metadata, headers=headers)
        if self.host.block_coordinator_weight_streams() and self.host.hf_enabled():
            return Response(
                content=json.dumps({
                    "status": "wait",
                    "message": "Direct coordinator weight streaming disabled; use Hugging Face weights",
                }).encode(),
                media_type="application/json",
                headers={"X-Status": "wait"},
            )
        return StreamingResponse(
            self._stream_track_weights(track, metadata, fmt),
            media_type="application/octet-stream",
            headers=headers,
        )

    def _stream_track_weights(self, track: CANARY_POLICY.CanaryTrack, metadata: dict, fmt: str):
        """Async weight stream pinned to consistent open FDs under ``apply_lock`` via ``run_bulk``."""
        mpath = self.model_file(track.track_id)
        epath = self.engram_file(track.track_id) if track.engram_params > 0 else None

        # Open both descriptors atomically under apply_lock so concurrent os.replace
        # during streaming keeps reading a consistent inode snapshot without tearing.
        with self.host.apply_lock:
            step_snap = int(track.global_step)
            metadata = dict(metadata)
            metadata["globalStep"] = step_snap
            m_fh = open(mpath, "rb")
            e_fh = None
            try:
                if epath is not None and epath.exists():
                    e_fh = open(epath, "rb")
            except Exception:
                m_fh.close()
                raise

        meta_bytes = json.dumps(metadata).encode("utf-8")
        hdr = struct.pack("<I", len(meta_bytes)) + meta_bytes
        piece = 4_000_000

        def _read_encode(fh, count: int) -> bytes:
            arr = np.fromfile(fh, dtype="<f4", count=count)
            if arr.size == 0:
                return b""
            return self.host.encode_f32_array(arr, fmt)

        async def _gen():
            try:
                yield hdr
                for fh, total in ((m_fh, int(track.model_size)), (e_fh, int(track.engram_params))):
                    if fh is None or total <= 0:
                        continue
                    left = total
                    evict_b = 0
                    fd = fh.fileno()
                    while left > 0:
                        take = min(piece, left)
                        chunk = await self.host.run_bulk(_read_encode, fh, take)
                        if not chunk:
                            break
                        yield chunk
                        left -= take
                        evict_b += take * 4
                        if evict_b >= _FADV_FLUSH_BYTES:
                            _fadvise_dontneed_fd(fd, 0, fh.tell(), sync=False)
                            evict_b = 0
                    _fadvise_dontneed_fd(fd, 0, 0, sync=False)
            finally:
                for fh in (m_fh, e_fh):
                    if fh is not None:
                        try:
                            _fadvise_dontneed_fd(fh.fileno(), 0, 0, sync=False)
                            fh.close()
                        except Exception:
                            pass

        return _gen()

    def heartbeat(self, task_id: str, client_key: str) -> dict:
        with self._lock:
            task = self._active_tasks.get(task_id)
            alive = bool(task is not None and task.get("clientKey") == client_key and time.time() < task.get("expiresAtS", 0.0))
        return {"status": "ok", "task": "active" if alive else "gone"}

    def is_task_completed(self, client_key: str, task_id: str) -> bool:
        with self._lock:
            return f"{client_key}|{task_id}" in self._completed_tasks

    def completed_response(self, client_key: str, task_id: str) -> dict:
        with self._lock:
            rec = self._completed_tasks.get(f"{client_key}|{task_id}")
        track_id = (rec or {}).get("trackId") or CANARY_POLICY.parse_canary_task_id(task_id)
        t = self.registry.get_track(track_id) if track_id else None
        return {
            "status": (rec or {}).get("status", "success"),
            "duplicate": True,
            "reason": (rec or {}).get("reason", "already_submitted"),
            "globalStep": int(t.global_step) if t else int((rec or {}).get("globalStep", 0)),
            "round": t.round_number if t else int((rec or {}).get("round", 0)),
            "canaryTrackId": track_id,
            "normalized": False,
            "loss": (rec or {}).get("loss"),
            "savedPath": None,
        }

    def release_task(self, task_id: str, client_key: str) -> Tuple[str, Optional[str]]:
        """Release an active canary solo task cleanly."""
        with self._lock:
            if f"{client_key}|{task_id}" in self._completed_tasks:
                return "already_submitted", None
            task = self._active_tasks.get(task_id)
            if task is None or task.get("clientKey") != client_key:
                return "not_found", None
            self._active_tasks.pop(task_id, None)
            if self._client_task_map.get(client_key) == task_id:
                self._client_task_map.pop(client_key, None)
            track_id = task["trackId"]
        self.registry.mark_task_finished(client_key, task_id, accepted=True, consume_task=False, revoke_lease=False)
        return "released", track_id

    def validate_submit_init(self, task_id: str, client_key: str, engram_sparse_count: int) -> dict:
        with self._lock:
            if f"{client_key}|{task_id}" in self._completed_tasks:
                return {"alreadySubmitted": True}
            task = self._active_tasks.get(task_id)
            if task is None:
                raise HTTPException(status_code=404, detail="Task expired")
            if time.time() >= float(task.get("expiresAtS", 0.0)):
                raise HTTPException(status_code=404, detail="Task expired")
            if task.get("clientKey") != client_key:
                raise HTTPException(status_code=403, detail="Not a member of this canary task")
            track = self.registry.get_track(task["trackId"])
            if track is None or track.status in ("promoting", "promoted"):
                raise HTTPException(status_code=409, detail="Canary track unavailable")
            if engram_sparse_count < 0 or engram_sparse_count > int(track.engram_buckets):
                raise HTTPException(status_code=400, detail="Invalid engramSparseCount")
            return {"task": dict(task), "track": track}

    def _check_canary_submission_quota(self, round_no: int, client_key: str, client_ip: str) -> Optional[str]:
        harden = self.host.harden()
        lc = int(harden.get("MAX_SUBMISSIONS_PER_CLIENT_ROUND", 0) or 0)
        ls = int(harden.get("MAX_SUBMISSIONS_PER_SUBNET_ROUND", 0) or 0)
        sn = self.host.get_subnet(client_ip)
        with self._lock:
            if lc > 0 and self._submit_counts_client.get((round_no, client_key), 0) >= lc:
                return "client_round_limit"
            if ls > 0 and self._submit_counts_subnet.get((round_no, sn), 0) >= ls:
                return "subnet_round_limit"
        return None

    def _count_canary_submission(self, round_no: int, client_key: str, client_ip: str) -> None:
        sn = self.host.get_subnet(client_ip)
        with self._lock:
            self._submit_counts_client[(round_no, client_key)] = self._submit_counts_client.get((round_no, client_key), 0) + 1
            self._submit_counts_subnet[(round_no, sn)] = self._submit_counts_subnet.get((round_no, sn), 0) + 1
            if len(self._submit_counts_client) > 5000:
                self._submit_counts_client.clear()
                self._submit_counts_subnet.clear()

    def _projection_required_for_track(self, track: CANARY_POLICY.CanaryTrack) -> bool:
        try:
            if float(track.model_config.get("embShared", 0.1)) >= 1.0:
                return False
        except (TypeError, ValueError):
            pass
        return bool(self.host.projection_required_now())

    # ------------------------------------------------------------------ Canary delta ingest & aggregation
    def process_decompressed_payload(
        self,
        dec_path: str,
        client_ip: str,
        client_key: str,
        request: Request,
        init_meta: Optional[dict],
        task_id_hint: str,
    ) -> dict:
        now = time.time()
        with self._lock:
            if f"{client_key}|{task_id_hint}" in self._completed_tasks:
                return self.completed_response(client_key, task_id_hint)
            task = self._active_tasks.get(task_id_hint)
            if task is None:
                raise HTTPException(status_code=404, detail="Task expired")
            if now >= float(task.get("expiresAtS", 0.0)):
                raise HTTPException(status_code=404, detail="Task expired")
            if task.get("clientKey") != client_key:
                raise HTTPException(status_code=403, detail="Not a member of this canary task")
            track = self.registry.get_track(task["trackId"])
            if track is None:
                raise HTTPException(status_code=404, detail="Canary track not found")
            if track.status in ("promoting", "promoted"):
                raise HTTPException(status_code=503, detail="Canary track promoting; retry next round",
                                    headers={"Retry-After": "60"})
            task_snap = dict(task)

        track_id = track.track_id
        model_size = int(track.model_size)
        eng_buckets = int(track.engram_buckets)
        eng_dim = int(track.engram_dim)
        harden = self.host.harden()
        fl_cfg = self.host.fl_config()

        temp_sparse_path: Optional[str] = None
        temp_delta_path: Optional[str] = None
        temp_engram_path: Optional[str] = None
        final_delta_path: Optional[str] = None
        try:
            with open(dec_path, "rb") as dec_f:
                plen_raw = dec_f.read(4)
                if len(plen_raw) < 4:
                    raise HTTPException(status_code=400, detail="Invalid payload")
                plen = struct.unpack("<I", plen_raw)[0]
                if plen == 0 or plen > 4 * 1024 * 1024:
                    raise HTTPException(status_code=400, detail="Header too large")
                raw_hdr = dec_f.read(plen)
                if len(raw_hdr) < plen:
                    raise HTTPException(status_code=400, detail="Incomplete JSON header")
                try:
                    body = json.loads(raw_hdr.decode("utf-8"))
                except (UnicodeDecodeError, ValueError):
                    raise HTTPException(status_code=400, detail="Malformed JSON header")
                if not isinstance(body, dict):
                    raise HTTPException(status_code=400, detail="JSON header must be an object")

                if body.get("taskId") != task_snap["taskId"]:
                    raise HTTPException(status_code=400, detail="TaskId mismatch")

                # Ticket check (when supplied or required by HARDEN["REQUIRE_TASK_TICKET"]).
                supplied_ticket = (init_meta or {}).get("ticketId") or body.get("ticketId")
                expected_ticket = task_snap.get("ticketId")
                if supplied_ticket is not None and str(supplied_ticket) != str(expected_ticket):
                    raise HTTPException(status_code=403, detail={"reason": "ticket_mismatch"})
                if not supplied_ticket and harden.get("REQUIRE_TASK_TICKET"):
                    raise HTTPException(status_code=403, detail={"reason": "ticket_missing"})

                # Init-vs-body metadata consistency (including engramCodec).
                if init_meta:
                    for k in ("taskId", "weightFormat", "hasEngram", "engramSparseCount"):
                        if k in init_meta and body.get(k) != init_meta.get(k):
                            raise HTTPException(status_code=400, detail=f"Init mismatch: {k}")
                    if "engramCodec" in init_meta:
                        init_ec = str(init_meta.get("engramCodec") or "bf16").strip().lower()
                        body_ec = str(body.get("engramCodec") or "bf16").strip().lower()
                        if body_ec != init_ec:
                            raise HTTPException(status_code=400, detail="Init mismatch: engramCodec")

                # Anti-abuse timing & per-round submission quotas.
                min_train_s = float(harden.get("MIN_TRAIN_TIME_S", 0) or 0)
                if min_train_s > 0.0:
                    elapsed = now - float(task_snap.get("createdAtS", now))
                    if elapsed < min_train_s:
                        retry_after = int(min_train_s - elapsed) + 1
                        raise HTTPException(
                            status_code=429,
                            detail=f"Minimum training time not met: {elapsed:.0f}s",
                            headers={"Retry-After": str(retry_after), "X-Status": "wait"},
                        )
                min_interval_s = float(harden.get("MIN_SUBMIT_INTERVAL_S", 0) or 0)
                if min_interval_s > 0.0:
                    with self._lock:
                        last_sub = float(self._client_last_submit.get(client_key, 0.0))
                    if last_sub > 0.0 and (now - last_sub) < min_interval_s:
                        retry_after = int(min_interval_s - (now - last_sub)) + 1
                        raise HTTPException(
                            status_code=429,
                            detail=f"Minimum submit interval not met: {now - last_sub:.0f}s",
                            headers={"Retry-After": str(retry_after), "X-Status": "wait"},
                        )
                quota_err = self._check_canary_submission_quota(int(task_snap["round"]), client_key, client_ip)
                if quota_err:
                    return {
                        "status": "success",
                        "duplicate": True,
                        "reason": quota_err,
                        "canaryTrackId": track_id,
                        "globalStep": int(track.global_step),
                        "round": track.round_number,
                        "normalized": False,
                        "loss": None,
                        "savedPath": None,
                    }

                delta_schema = str(body.get("deltaSchema") or "").strip()
                if self._projection_required_for_track(track) and delta_schema != "embproj1":
                    raise HTTPException(
                        status_code=426,
                        detail={
                            "status": "update_required",
                            "minVersion": "4.13",
                            "reason": "projection_required",
                            "message": "This delta has no embedding projection; update the client to 4.13+.",
                        },
                    )

                fmt = str(body.get("weightFormat", "bf16"))
                if fmt not in ("bf16", "fp16", "fp8", "fp32"):
                    raise HTTPException(status_code=400, detail=f"Unsupported format: {fmt}")
                bpp = {"fp8": 1, "bf16": 2, "fp16": 2, "fp32": 4}[fmt]
                has_engram = bool(body.get("hasEngram", False))
                try:
                    engram_sparse_count = int(body.get("engramSparseCount", 0) or 0)
                except (TypeError, ValueError):
                    raise HTTPException(status_code=400, detail="Invalid engramSparseCount")
                if engram_sparse_count < 0 or engram_sparse_count > eng_buckets:
                    raise HTTPException(status_code=400, detail="Invalid engramSparseCount")
                engram_codec = str(body.get("engramCodec") or "bf16").strip().lower()
                if engram_codec not in ("bf16", "q4"):
                    raise HTTPException(status_code=400, detail=f"Unsupported engram codec: {engram_codec}")
                if (has_engram and engram_sparse_count > 0
                        and self.host.client_engram_codec() == "q4"
                        and engram_codec != "q4"
                        and self.host.engram_codec_policy() == "reject"):
                    raise HTTPException(
                        status_code=426,
                        detail={
                            "status": "update_required",
                            "reason": "engram_q4_required",
                            "detail": "bf16 engram deltas are refused: update client.py (engramCodec=q4)",
                            "requires": {"engramCodec": "q4"},
                        },
                    )

                delta_codec = str(body.get("deltaCodec") or "off")
                base_codec = str(body.get("baseCodec") or "dense")
                if delta_codec not in ("off", "sparse") or base_codec not in ("dense", "sparse"):
                    raise HTTPException(status_code=400, detail=f"Unsupported delta codec: {delta_codec}/{base_codec}")
                if track.use_spk3 and (base_codec != "sparse" or body.get("controlCodec") != spk3.TAG):
                    raise HTTPException(status_code=400, detail="SPK3 required")

                dense_deprecated = False
                if self.host.client_codec() == "sparse" and base_codec != "sparse":
                    if self.host.dense_delta_policy() == "reject":
                        raise HTTPException(
                            status_code=426,
                            detail={
                                "reason": "sparse_delta_required",
                                "detail": "dense deltas are refused: update client.py (deltaCodec=sparse, baseCodec=sparse)",
                                "requires": {"deltaCodec": "sparse", "sparseFrac": self.host.client_sparse_frac()},
                            },
                        )
                    dense_deprecated = True

                sparse_magic: Optional[bytes] = None
                sparse_count = 0
                if base_codec == "sparse":
                    if fmt != "bf16":
                        raise HTTPException(status_code=400, detail="Sparse deltas must be bf16")
                    try:
                        base_bytes = int(body.get("baseBytes") or 0)
                    except (TypeError, ValueError):
                        base_bytes = 0
                    if base_bytes < krum_stream.SPARSE_HEADER_BYTES or base_bytes > krum_stream.SPARSE_HEADER_BYTES + model_size * 6:
                        raise HTTPException(status_code=400, detail="Invalid baseBytes")
                    if track.use_spk3 and base_bytes != spk3.block_bytes():
                        raise HTTPException(status_code=400, detail="Invalid sparse delta: wrong SPK3 block size")

                    # Stream raw sparse block straight to disk (~4 MiB buffer; never materializes 500+ MB arrays!).
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".cspk", dir=str(self.pending_deltas_dir(track_id))) as tsf:
                        temp_sparse_path = tsf.name
                    rem_b = base_bytes
                    with open(temp_sparse_path, "wb") as sp_out:
                        while rem_b > 0:
                            take = min(4 * 1024 * 1024, rem_b)
                            chunk = dec_f.read(take)
                            if not chunk:
                                raise HTTPException(status_code=400, detail="Truncated sparse block")
                            sp_out.write(chunk)
                            rem_b -= len(chunk)

                    try:
                        delta_norm, sparse_count, is_nan_inf, is_canon, sparse_magic = _validate_sparse_file_streaming(
                            Path(temp_sparse_path), base_bytes, model_size, use_spk3=track.use_spk3
                        )
                    except ValueError as exc:
                        raise HTTPException(status_code=400, detail=f"Invalid sparse delta: {exc}")

                    if is_nan_inf:
                        self.host.record_user_violation(
                            task_snap.get("userId"), client_key, client_ip,
                            f"canary:{track_id}:nan_inf", ban_on_nan=True,
                        )
                        raise HTTPException(status_code=400, detail="Invalid delta (NaN/Inf)")

                    if not is_canon and sparse_magic == krum_stream.SPARSE_MAGIC:
                        need_gb = (sparse_count * 16) / (1024 ** 3)
                        if not self.host.mem_guard(max(0.2, need_gb), f"canary {track_id} canonicalize SPK1"):
                            raise HTTPException(status_code=503, detail="Server busy", headers={"Retry-After": "60"})
                        raw_spk = Path(temp_sparse_path).read_bytes()
                        s_idx, s_vals = krum_stream._parse_sparse(raw_spk, model_size)
                        del raw_spk
                        if not bool(torch.isfinite(s_vals).all()):
                            self.host.record_user_violation(
                                task_snap.get("userId"), client_key, client_ip,
                                f"canary:{track_id}:nan_inf", ban_on_nan=True,
                            )
                            raise HTTPException(status_code=400, detail="Invalid delta (NaN/Inf)")
                        s_idx, s_vals, _ = self.host.canonical_sparse(s_idx, s_vals)
                        canon_bytes = self.host.encode_sparse_block(s_idx, s_vals, model_size)
                        Path(temp_sparse_path).write_bytes(canon_bytes)
                        delta_norm = math.sqrt(max(0.0, float(torch.sum(s_vals.double() * s_vals.double()).item())))
                        sparse_count = int(s_idx.numel())
                        del s_idx, s_vals, canon_bytes
                else:
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".cdelta", dir=str(self.pending_deltas_dir(track_id))) as tdf:
                        temp_delta_path = tdf.name
                    norm_sq = 0.0
                    offset = 0
                    with open(temp_delta_path, "wb") as td:
                        while offset < model_size:
                            take = min(_BAND_ELEMS, model_size - offset)
                            chunk_bytes = dec_f.read(take * bpp)
                            if len(chunk_bytes) < take * bpp:
                                raise HTTPException(status_code=400, detail="Incomplete base delta payload")
                            td.write(chunk_bytes)
                            chunk_t = self.host.decode_delta_chunk(bytearray(chunk_bytes), fmt)
                            if not bool(torch.isfinite(chunk_t).all()):
                                self.host.record_user_violation(
                                    task_snap.get("userId"), client_key, client_ip,
                                    f"canary:{track_id}:nan_inf", ban_on_nan=True,
                                )
                                raise HTTPException(status_code=400, detail="Invalid delta (NaN/Inf)")
                            norm_sq += float(torch.sum(chunk_t.double() * chunk_t.double()).item())
                            offset += take
                            del chunk_t
                    delta_norm = math.sqrt(max(0.0, norm_sq))

                submitted_norm = float(delta_norm)
                if submitted_norm <= 0.0 or not math.isfinite(submitted_norm):
                    raise HTTPException(status_code=400, detail="Zero or non-finite delta")

                # Strip deprecated bf16 dense deltas to SPK1 at CLIENT_SPARSE_FRAC when configured.
                sparse_frac = float(self.host.client_sparse_frac())
                if dense_deprecated and fmt == "bf16" and sparse_frac > 0.0 and temp_delta_path is not None:
                    stripped = self.host.dense_delta_to_spk1(temp_delta_path, model_size, sparse_frac)
                    if stripped is not None:
                        s_idx, s_vals = stripped
                        canon_bytes = self.host.encode_sparse_block(s_idx, s_vals, model_size)
                        with tempfile.NamedTemporaryFile(delete=False, suffix=".cspk", dir=str(self.pending_deltas_dir(track_id))) as tsf:
                            temp_sparse_path = tsf.name
                        Path(temp_sparse_path).write_bytes(canon_bytes)
                        delta_norm = math.sqrt(max(0.0, float(torch.sum(s_vals.double() * s_vals.double()).item())))
                        sparse_count = int(s_idx.numel())
                        sparse_magic = krum_stream.SPARSE_MAGIC
                        try:
                            os.unlink(temp_delta_path)
                        except OSError:
                            pass
                        temp_delta_path = None
                        del s_idx, s_vals, canon_bytes

                engram_indices = None
                if has_engram and engram_sparse_count > 0:
                    idx_bytes = _read_exact(dec_f, engram_sparse_count * 4)
                    if len(idx_bytes) < engram_sparse_count * 4:
                        raise HTTPException(status_code=400, detail="Incomplete engram payload")
                    engram_indices = np.frombuffer(bytearray(idx_bytes), dtype=np.uint32)
                    if np.any(engram_indices >= eng_buckets) or len(np.unique(engram_indices)) != len(engram_indices):
                        raise HTTPException(status_code=400, detail="Invalid or duplicate engram indices")
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".ceng", dir=str(self.pending_deltas_dir(track_id))) as tef:
                        temp_engram_path = tef.name
                    row_lim = float(harden.get("ENGRAM_ROW_NORM_MAX", 8.0))
                    q4_rb = self.host.engram_q4_row_bytes(eng_dim) if engram_codec == "q4" else 0
                    done_rows = 0
                    with open(temp_engram_path, "wb") as eng_out:
                        while done_rows < engram_sparse_count:
                            take = min(_ENGRAM_IO_ROWS, engram_sparse_count - done_rows)
                            if engram_codec == "q4":
                                raw_e = _read_exact(dec_f, take * q4_rb)
                                if len(raw_e) < take * q4_rb:
                                    raise HTTPException(status_code=400, detail="Incomplete engram q4 payload")
                                try:
                                    ev32 = self.host.decode_engram_q4_rows(raw_e, take, eng_dim)
                                except ValueError as exc:
                                    raise HTTPException(status_code=400, detail=f"Invalid engram q4 payload: {exc}")
                            else:
                                raw_e = _read_exact(dec_f, take * eng_dim * bpp)
                                if len(raw_e) < take * eng_dim * bpp:
                                    raise HTTPException(status_code=400, detail="Incomplete engram payload")
                                ev32 = self.host.decode_delta_chunk(bytearray(raw_e), fmt).reshape(take, eng_dim)
                            if not bool(torch.isfinite(ev32).all()):
                                self.host.record_user_violation(
                                    task_snap.get("userId"), client_key, client_ip,
                                    f"canary:{track_id}:nan_inf_engram", ban_on_nan=True,
                                )
                                raise HTTPException(status_code=400, detail="Invalid engram delta (NaN/Inf)")
                            rn = ev32.norm(dim=1)
                            over = rn > row_lim
                            if bool(over.any()):
                                ev32.mul_(torch.clamp(row_lim / rn.clamp_min(1e-12), max=1.0).unsqueeze(1))
                            eng_out.write(ev32.to(torch.bfloat16).contiguous().view(torch.uint16).numpy().tobytes())
                            done_rows += take

                # Strict server-bounded steps, optimizerSteps, and tokens (prevents SoloRefStats bypass).
                try:
                    raw_local = int(body.get("localSteps", 1) or 1)
                except (TypeError, ValueError):
                    raw_local = 1
                local_steps = max(1, min(raw_local, int(harden.get("MAX_LOCAL_STEPS", 50000))))
                assigned_steps = int(task_snap.get("targetLocalSteps") or 0)
                if 0 < assigned_steps < local_steps:
                    local_steps = assigned_steps

                target_accum = max(1, int(task_snap.get("targetAccumSteps") or 1))
                try:
                    client_accum = max(0, int(body.get("accum") or 0))
                except (TypeError, ValueError):
                    client_accum = 0
                accum = max(target_accum, client_accum) if client_accum > 0 else target_accum
                # Cap optimizerSteps by ceil(local_steps / targetAccumSteps) so a malicious client
                # cannot claim optimizerSteps == local_steps to inflate SoloRefStats norm allowance.
                max_opt_steps = max(1, int(math.ceil(local_steps / float(target_accum))))
                try:
                    raw_opt = int(body.get("optimizerSteps") or 0)
                except (TypeError, ValueError):
                    raw_opt = 0
                opt_steps = max(0, min(raw_opt, max_opt_steps))
                eff_opt_steps = opt_steps if opt_steps > 0 else max(1, int(math.ceil(local_steps / float(accum))))

                tgt_bs = int(task_snap.get("targetBatchSize") or 0)
                if tgt_bs > 0:
                    bs_used = tgt_bs
                else:
                    hw = self.host.get_client_hardware(client_key) or {}
                    bs_used = max(1, min(128, int(hw.get("bs") or 1)))
                seq_len = int(track.model_config.get("maxSeqLen") or 4096)
                assigned_tok_cap = max(1, local_steps * bs_used * seq_len)
                age_s = max(1.0, now - float(task_snap.get("createdAtS", now)))
                wall_tok_cap = max(1, int(age_s * float(harden.get("MAX_TOKENS_PER_SEC", 1_000_000.0))))
                try:
                    claimed_tokens = max(1, int(body.get("tokensProcessed") or assigned_tok_cap))
                except (TypeError, ValueError):
                    claimed_tokens = assigned_tok_cap
                tokens_processed = min(claimed_tokens, assigned_tok_cap, wall_tok_cap)

                loss_raw = body.get("loss", (init_meta or {}).get("loss"))
                loss_float = None
                if loss_raw is not None:
                    try:
                        lf = float(loss_raw)
                        if math.isfinite(lf) and 0.0 <= lf <= 100.0:
                            loss_float = lf
                        else:
                            raise HTTPException(status_code=400, detail={"reason": "implausible_loss"})
                    except (TypeError, ValueError):
                        loss_float = None

                # Norm tripwire & per-submission clipping matching canonical process_decompressed_payload.
                dim_full = int(track.model_config.get("dim", 1536) or 1536)
                try:
                    rank = int(body.get("loraRank") or dim_full)
                except (TypeError, ValueError):
                    rank = dim_full
                if rank <= 0:
                    rank = dim_full
                max_allowed = float(self.host.compute_max_allowed_norm(local_steps, rank, full_rank=dim_full))
                abs_max = max(float(fl_cfg.get("DELTA_NORM_ABSOLUTE_MAX", 5000.0)), max_allowed * 3.0)
                if submitted_norm > abs_max:
                    with self._lock:
                        self._active_tasks.pop(task_snap["taskId"], None)
                        if self._client_task_map.get(client_key) == task_snap["taskId"]:
                            self._client_task_map.pop(client_key, None)
                    self.host.record_user_violation(
                        task_snap.get("userId"), client_key, client_ip,
                        f"canary:{track_id}:delta_too_large", ban_on_nan=False,
                    )
                    self.registry.mark_task_finished(client_key, task_snap["taskId"], accepted=False, revoke_lease=True)
                    raise HTTPException(status_code=400, detail=f"Delta too large ({submitted_norm:.2f})")

                clip_scale = 1.0
                normalized = False
                unclipped_norm = None
                if delta_norm > max_allowed > 0.0:
                    clip_scale = max_allowed / delta_norm
                    normalized = True
                    unclipped_norm = float(delta_norm)
                    delta_norm = float(max_allowed)

                ts_ms = int(time.time() * 1000)
                final_delta_path = str(
                    self.pending_deltas_dir(track_id)
                    / f"delta_{_safe_key(client_key)}_{ts_ms}_{secrets.token_hex(4)}.bin"
                )
                delta_meta: Dict[str, Any] = {
                    "nodeKey": client_key,
                    "nodeIp": client_ip,
                    "userId": task_snap.get("userId"),
                    "trackId": track_id,
                    "taskId": task_snap["taskId"],
                    "shardId": task_snap["poolId"],
                    "deltaSchema": delta_schema,
                    "delta_norm": float(delta_norm),
                    "loss": loss_float,
                    "localSteps": local_steps,
                    "optimizerSteps": eff_opt_steps,
                    "accum": accum,
                    "tokensProcessed": tokens_processed,
                    "normalized": normalized,
                    "submittedAt": ts_ms,
                    "weightFormat": "bf16",
                    "targetSteps": assigned_steps,
                    "targetAccumSteps": target_accum,
                    "targetLr": float(task_snap["targetLr"]),
                    "targetWarmupSteps": int(task_snap["targetWarmupSteps"]),
                    "baseStep": int(task_snap["baseStep"]),
                }
                if unclipped_norm is not None:
                    delta_meta["unclipped_norm"] = unclipped_norm
                if dense_deprecated:
                    delta_meta["deprecated"] = "dense"
                    delta_meta["submittedNorm"] = round(submitted_norm, 4)
                if has_engram and engram_sparse_count > 0:
                    delta_meta["engramCodec"] = engram_codec

                if temp_sparse_path is not None and sparse_magic is not None:
                    sp_bytes = Path(temp_sparse_path).stat().st_size
                    delta_meta.update({"baseCodec": "sparse", "baseBytes": sp_bytes, "baseCount": int(sparse_count)})
                    with open(final_delta_path, "wb") as out_f:
                        mb = json.dumps(delta_meta).encode("utf-8")
                        out_f.write(struct.pack("<I", len(mb)))
                        out_f.write(mb)
                        _write_sparse_file_to_out(
                            Path(temp_sparse_path), out_f,
                            magic=sparse_magic, model_size=model_size, scale=clip_scale,
                        )
                        self.host.write_engram_tail_from_file(out_f, engram_indices, temp_engram_path, eng_dim, clip_scale)
                else:
                    with open(temp_delta_path, "rb") as in_f, open(final_delta_path, "wb") as out_f:
                        mb = json.dumps(delta_meta).encode("utf-8")
                        out_f.write(struct.pack("<I", len(mb)))
                        out_f.write(mb)
                        offset = 0
                        while offset < model_size:
                            take = min(_BAND_ELEMS, model_size - offset)
                            cb = in_f.read(take * bpp)
                            if len(cb) < take * bpp:
                                raise HTTPException(status_code=400, detail="Incomplete delta during copy")
                            if fmt == "bf16" and clip_scale >= 1.0 - 1e-12:
                                out_f.write(cb)
                            else:
                                ct = self.host.decode_delta_chunk(bytearray(cb), fmt)
                                if clip_scale < 1.0 - 1e-12:
                                    ct.mul_(clip_scale)
                                out_f.write(self.host.encode_float32_to_bf16_bytes(ct))
                                del ct
                            offset += take
                        self.host.write_engram_tail_from_file(out_f, engram_indices, temp_engram_path, eng_dim, clip_scale)

            # Remove temporary staging files now that final_delta_path is written.
            for p in (temp_sparse_path, temp_delta_path, temp_engram_path):
                if p and os.path.exists(p):
                    try:
                        os.unlink(p)
                    except OSError:
                        pass
            temp_sparse_path = temp_delta_path = temp_engram_path = None

            # Evaluate CPU statistical solo gate (distinct-user SoloRefStats + fleet velocity cosine).
            uinfo = self.host.get_user_info(client_key)
            acfg = uinfo["adaptive_cfg"]
            df = krum_stream.open_delta(final_delta_path, model_size)
            fp = self._fingerprint_delta_against_track(track, df, acfg.profile_bands)

            with self._lock:
                solo_ref = self._track_refs.setdefault(track_id, CANARY_POLICY.SoloRefStats(model_size=model_size))
                ref_view = solo_ref.as_paired_ref_view()
            verdict = ADAPTIVE_POLICY.evaluate_solo_stats(
                norm=fp["norm"] if fp.get("finite") else 0.0,
                opt_steps=eff_opt_steps,
                band_norms=fp.get("band_norms"),
                fleet_cos=fp.get("fleet_cos"),
                ref_stats=ref_view,
                cfg=acfg,
                warmup_steps=int(task_snap["targetWarmupSteps"]),
                target_lr=float(task_snap["targetLr"]),
            )
            if not verdict["accepted"] and verdict.get("reason") == "cold_start":
                # Canary tracks run exclusively poolSize=1 solo tasks from already-graduated /
                # power / admin-pinned accounts; allow the initial distinct-user submissions
                # (after finiteness and fleet_cos checks) to bootstrap SoloRefStats.
                verdict = {**verdict, "accepted": True, "reason": "ok_cold_start"}

            # Atomically claim the active task under self._lock so concurrent duplicate submits
            # on the same taskId can NEVER double-credit or double-queue!
            ck_tid = f"{client_key}|{task_snap['taskId']}"
            with self._lock:
                if ck_tid in self._completed_tasks or self._active_tasks.pop(task_snap["taskId"], None) is None:
                    try:
                        os.unlink(final_delta_path)
                    except OSError:
                        pass
                    final_delta_path = None
                    return self.completed_response(client_key, task_snap["taskId"])
                if self._client_task_map.get(client_key) == task_snap["taskId"]:
                    self._client_task_map.pop(client_key, None)

                cur_track = self.registry.get_track(track_id)
                if cur_track is None or cur_track.status in ("promoting", "promoted"):
                    try:
                        os.unlink(final_delta_path)
                    except OSError:
                        pass
                    final_delta_path = None
                    raise HTTPException(status_code=503, detail="Canary track promoted during upload")
                track = cur_track
                track.total_submissions += 1
                self._client_last_submit[client_key] = time.time()
                self._count_canary_submission(int(task_snap["round"]), client_key, client_ip)
                pub = self._track_pubs.get(track_id)

                if not verdict["accepted"]:
                    reason = verdict["reason"]
                    try:
                        os.unlink(final_delta_path)
                    except OSError:
                        pass
                    final_delta_path = None
                    track.rejected_submissions += 1
                    track.updated_at = time.time()
                    self._completed_tasks[ck_tid] = {
                        "ts": track.updated_at,
                        "status": "rejected",
                        "reason": f"canary_solo:{reason}",
                        "trackId": track_id,
                        "globalStep": int(track.global_step),
                        "round": track.round_number,
                        "loss": loss_float,
                    }
                    self._prune_completed_tasks_locked()
                    self.registry.save()
                    rejected_resp = {
                        "status": "rejected",
                        "duplicate": True,
                        "reason": f"canary_solo:{reason}",
                        "canaryTrackId": track_id,
                        "globalStep": int(track.global_step),
                        "round": track.round_number,
                        "loss": loss_float,
                    }
                else:
                    rejected_resp = None
                    uid = task_snap.get("userId")
                    if uid and fp.get("finite") and fp.get("band_norms") is not None:
                        if solo_ref.record(
                            user_id=uid,
                            norm=fp["norm"],
                            opt_steps=eff_opt_steps,
                            band_norms=fp["band_norms"],
                            warmup_steps=int(task_snap["targetWarmupSteps"]),
                            target_lr=float(task_snap["targetLr"]),
                            model_size=model_size,
                        ):
                            try:
                                solo_ref.save(self.ref_stats_file(track_id))
                            except Exception:
                                pass
                    track.accepted_submissions += 1
                    track.total_tokens += int(tokens_processed)
                    track.total_steps += int(local_steps)
                    if loss_float is not None and loss_float > 0.0:
                        track.last_loss = float(loss_float)
                        track.loss_history.append(float(loss_float))
                        track.loss_history = track.loss_history[-100:]
                    track.updated_at = time.time()
                    self._queued_deltas.setdefault(track_id, []).append({
                        "path": final_delta_path,
                        "meta": delta_meta,
                        "tokens": int(tokens_processed),
                        "opt_steps": int(eff_opt_steps),
                        "base_step": int(task_snap["baseStep"]),
                    })
                    self._save_queued_deltas(track_id)
                    final_delta_path = None
                    should_apply = len(self._queued_deltas[track_id]) >= int(track.min_agg_deltas)
                    self._completed_tasks[ck_tid] = {
                        "ts": track.updated_at,
                        "status": "success",
                        "reason": "already_submitted",
                        "trackId": track_id,
                        "globalStep": int(track.global_step),
                        "round": track.round_number,
                        "loss": loss_float,
                    }
                    self._prune_completed_tasks_locked()
                    self.registry.save()

            if rejected_resp is not None:
                self.registry.mark_task_finished(client_key, task_snap["taskId"], accepted=False, revoke_lease=True)
                if verdict.get("penalize", True):
                    self.host.record_user_violation(
                        task_snap.get("userId"), client_key, client_ip,
                        f"canary_solo:{track_id}:{verdict['reason']}", ban_on_nan=False,
                    )
                if pub is not None:
                    pub.event("canary_solo_rejected", track=track_id, reason=verdict["reason"])
                    pub.export_static()
                log.warning(f"🚫 Canary {track_id}: solo delta from {client_key} REJECTED ({verdict['reason']})")
                return rejected_resp

            if pub is not None:
                pub.note_pool_losses(
                    track.round_number,
                    task_snap["poolId"],
                    [(loss_float, int(tokens_processed))],
                    int(track.global_step),
                )
                pub.event(
                    "canary_solo_accepted",
                    track=track_id,
                    pool=task_snap["poolId"],
                    workIds=int(tokens_processed),
                    loss=round(loss_float, 5) if loss_float is not None else None,
                    norm=round(float(delta_norm), 4),
                )
                pub.export_static()

            uid = task_snap.get("userId")
            if uid:
                self.host.credit_user_submission(uid, client_key, int(tokens_processed), int(local_steps), True)
            self.registry.mark_task_finished(client_key, task_snap["taskId"], accepted=True, consume_task=True)

            # Dispatch aggregation asynchronously so upload_slots and HTTP finalize never block on multi-GB disk I/O!
            if should_apply:
                self._dispatch_apply(track_id)

            return {
                "status": "success",
                "canaryTrackId": track_id,
                "globalStep": int(track.global_step),
                "normalized": bool(delta_meta.get("normalized")),
                "aggregationDispatched": bool(should_apply),
                "round": track.round_number,
                "loss": loss_float,
            }
        finally:
            for p in (temp_sparse_path, temp_delta_path, temp_engram_path, final_delta_path):
                if p and os.path.exists(p):
                    try:
                        os.unlink(p)
                    except OSError:
                        pass
            gc.collect()
            self.host.trim_heap()

    def _prune_completed_tasks_locked(self) -> None:
        if len(self._completed_tasks) > 4000:
            oldest = sorted(self._completed_tasks, key=lambda k: self._completed_tasks[k].get("ts", 0.0))[:1000]
            for k in oldest:
                self._completed_tasks.pop(k, None)

    def _fingerprint_delta_against_track(self, track: CANARY_POLICY.CanaryTrack, df, n_bands: int) -> dict:
        """Compute delta fingerprint; serialize outer_momentum memmap access under apply_lock and evict immediately."""
        mom = float(track.outer_momentum)
        wte_end = int(track.model_config.get("vocabSize", 0) or 0) * int(track.model_config.get("dim", 0) or 0)
        wte_mom = float(track.wte_outer_momentum) if wte_end > 0 else mom
        mpath = self.momentum_file(track.track_id)
        size_bytes = int(track.model_size) * 4

        if (mom > 0.0 or wte_mom > 0.0) and mpath.exists() and mpath.stat().st_size == size_bytes:
            ref_start = wte_end if (wte_end > 0 and wte_mom <= 0.0 and mom > 0.0) else 0
            with self.host.apply_lock:
                mm = None
                fh = None
                try:
                    if mpath.exists() and mpath.stat().st_size == size_bytes:
                        fh = open(mpath, "rb")
                        mm = np.memmap(fh, dtype=np.float32, mode="r", shape=(int(track.model_size),))
                        return krum_stream.delta_fingerprint(
                            df,
                            n_bands=n_bands,
                            ref_vec=mm,
                            ref_start=ref_start,
                            ref_sign=-1.0,
                        )
                except Exception:
                    pass
                finally:
                    if mm is not None:
                        try:
                            self.host.evict_memmap(mm, mpath)
                        except Exception:
                            pass
                        try:
                            mm._mmap.close()
                        except Exception:
                            pass
                    if fh is not None:
                        try:
                            fh.close()
                        except Exception:
                            pass
        return krum_stream.delta_fingerprint(df, n_bands=n_bands)

    def apply_queued_deltas(self, track_id: str, *, force: bool = False, allow_promoting: bool = False) -> dict:
        """Apply queued accepted solo deltas for ``track_id`` using disk-backed banded streaming."""
        with self._lock:
            track = self.registry.get_track(track_id)
            if track is None:
                return {"applied": False, "reason": "unknown_track"}
            if track.status == "promoted" or (track.status == "promoting" and not allow_promoting):
                return {"applied": False, "reason": f"track_{track.status}"}
            queue = self._queued_deltas.get(track_id) or []
            if not queue or (not force and len(queue) < int(track.min_agg_deltas)):
                return {"applied": False, "reason": "below_min_batch", "queued": len(queue)}
            batch = list(queue)
            self._queued_deltas[track_id] = []
            self._save_queued_deltas(track_id)

        if not self.host.mem_guard(0.4, f"canary {track_id} aggregation"):
            # Re-queue so accepted work is not silently dropped under temporary memory pressure.
            with self._lock:
                self._queued_deltas[track_id] = batch + (self._queued_deltas.get(track_id) or [])
                self._save_queued_deltas(track_id)
            return {"applied": False, "reason": "memory_guard"}

        # Serialize with canonical aggregation so peak memory never stacks.
        with self.host.apply_lock:
            # Re-verify track status AFTER acquiring apply_lock so a background aggregation that
            # waited behind canonical can NEVER overwrite a newly-promoted canonical checkpoint!
            cur_t = self.registry.get_track(track_id)
            if cur_t is None or cur_t.status == "promoted" or (cur_t.status == "promoting" and not allow_promoting):
                for item in batch:
                    try:
                        if os.path.exists(item["path"]):
                            os.unlink(item["path"])
                    except OSError:
                        pass
                return {"applied": False, "reason": f"track_{cur_t.status if cur_t else 'deleted'}"}
            track = cur_t
            validated = []
            engram_specs = []
            applied_pw = 0.0
            total_tokens = 0
            denom = float(track.online_step_tokens) if int(track.online_step_tokens) > 0 else 0.0
            batch_tokens = sum(max(1, int(item["tokens"])) for item in batch)
            cap = float(track.max_delta_apply_norm)
            cur_step = int(track.global_step)
            half_steps = float(self.host.stale_damp_half_steps())
            default_accum = max(1, int(track.target_accum_steps))
            try:
                for item in batch:
                    path = item["path"]
                    if not os.path.exists(path):
                        continue
                    try:
                        df = krum_stream.open_delta(path, int(track.model_size))
                    except Exception:
                        continue
                    tok = max(1, int(item["tokens"]))
                    if denom > 0.0:
                        pw = min(1.0, tok / denom)
                    else:
                        pw = tok / max(1.0, float(batch_tokens))

                    # Staleness damping matching canonical apply_round_aggregation.
                    base_step = item.get("base_step")
                    if half_steps > 0.0 and base_step is not None:
                        lag = max(0, cur_step - int(base_step))
                        if lag > 0:
                            pw *= 1.0 / (1.0 + lag / half_steps)

                    # Step-scale normalization matching canonical _step_scale (clamped to [0.5, 2.0]).
                    md = item.get("meta") or {}
                    tgt_steps = int(md.get("targetSteps") or track.target_local_steps or 0)
                    tgt_acc = max(1, int(md.get("targetAccumSteps") or default_accum))
                    n_ref = max(1, int(math.ceil(tgt_steps / float(tgt_acc)))) if tgt_steps > 0 else 0
                    n_opt = int(item.get("opt_steps") or md.get("optimizerSteps") or 0)
                    step_scale = min(2.0, max(0.5, float(n_ref) / float(n_opt))) if (n_ref > 0 and n_opt > 0) else 1.0

                    dnorm = float(md.get("delta_norm") or 0.0)
                    clip_scale = (cap / dnorm) if (dnorm > cap > 0.0) else 1.0
                    eff = pw * float(track.solo_weight) * step_scale * clip_scale
                    validated.append((path, df, eff))
                    engram_specs.append((path, df, float(track.solo_weight), eff))
                    applied_pw += pw * float(track.solo_weight)
                    total_tokens += tok

                if not validated:
                    return {"applied": False, "reason": "no_readable_deltas"}

                step_fraction = min(1.0, max(0.0, applied_pw))
                wte_end = _track_wte_slice_end(track)
                ok, pre_norm, post_norm, reason = apply_deltas_disk_banded(
                    self.model_file(track_id),
                    self.momentum_file(track_id),
                    validated,
                    model_size=int(track.model_size),
                    lr=float(track.server_lr),
                    wd=float(track.weight_decay),
                    applied_pw=applied_pw,
                    mom=float(track.outer_momentum),
                    wte_mom=float(track.wte_outer_momentum),
                    wte_end=wte_end,
                    step_fraction=step_fraction,
                    max_weight_norm=float(track.max_weight_norm),
                    mom_sig=_outer_momentum_sig_for_track(track),
                    mla_path=self.mla_file(track_id),
                    mla_alpha=float(track.outer_mla_alpha),
                    mla_sig=_outer_mla_sig_for_track(track),
                    drop_cache_fn=self.host.drop_page_cache,
                )
                if ok and engram_specs and track.engram_params > 0:
                    apply_engram_tails_disk(
                        self.engram_file(track_id),
                        engram_specs,
                        engram_dim=int(track.engram_dim),
                        engram_buckets=int(track.engram_buckets),
                        row_lim=float(self.host.harden().get("ENGRAM_ROW_NORM_MAX", 8.0)),
                        lr=float(track.server_lr),
                        ftw=float(self.host.harden().get("ENGRAM_FULL_TRUST_WEIGHT", 0.2)),
                        drop_cache_fn=self.host.drop_page_cache,
                    )
            finally:
                for item in batch:
                    try:
                        if os.path.exists(item["path"]):
                            os.unlink(item["path"])
                    except OSError:
                        pass
                gc.collect()
                self.host.trim_heap()

        with self._lock:
            pub = self._track_pubs.get(track_id)
        if not ok:
            log.error(f"🚨 Canary {track_id}: aggregation reverted ({reason}, norm {pre_norm:.2f} → {post_norm:.2f})")
            if pub is not None:
                pub.event("canary_agg_reverted", track=track_id, reason=reason, preNorm=round(pre_norm, 3), postNorm=round(post_norm, 3))
                pub.export_static()
            return {"applied": False, "reason": reason, "preNorm": pre_norm, "postNorm": post_norm}

        with self._lock:
            track.global_step += 1
            track.weight_norm = float(post_norm)
            track.last_aggregation_time = time.time()
            track.updated_at = track.last_aggregation_time
            step_now = int(track.global_step)
            self.registry.save()
        if pub is not None:
            pub.event(
                "canary_aggregation",
                track=track_id,
                step=step_now,
                deltas=len(validated),
                workIds=total_tokens,
                norm=round(post_norm, 4),
                dt=round(step_fraction, 4),
                outerMlaAlpha=round(float(track.outer_mla_alpha), 4),
            )
            pub.export_static()
        log.info(
            f"🐤 Canary {track_id} step {step_now}: applied {len(validated)} solo delta(s), "
            f"tokens={total_tokens:,}, ‖W‖ {pre_norm:.2f} → {post_norm:.2f} (dt={step_fraction:.4f}"
            + (f", mla={track.outer_mla_alpha:.2f})" if float(track.outer_mla_alpha) > 0.0 else ")")
        )
        return {"applied": True, "step": step_now, "deltas": len(validated), "preNorm": pre_norm, "postNorm": post_norm}

    # ------------------------------------------------------------------ Eval, HF upload, Maintenance, Promotion
    def evaluate_track(self, track_id: str) -> dict:
        tid = CANARY_POLICY.validate_track_id(track_id)
        track = self.registry.get_track(tid)
        if track is None:
            raise KeyError(f"Unknown track {tid!r}")
        raw_url = (track.eval_url or self.host.eval_url() or "").strip()
        if not raw_url:
            raise ValueError("No eval_url configured on track or CROWDGPT_EVAL_URL")
        # Re-validate eval_url at call time to enforce SSRF allowlist consistently.
        url = CANARY_POLICY.validate_eval_url(raw_url)
        mpath = self.model_file(tid)
        if not mpath.exists():
            raise ValueError(f"Checkpoint file missing for track {tid!r}")
        r = requests.post(
            url.rstrip("/") + "/eval",
            json={
                "trackId": tid,
                "modelVersion": track.model_version,
                "modelConfig": track.model_config,
                "round": track.round_number,
                "globalStep": int(track.global_step),
                "checkpoint": str(mpath),
            },
            timeout=float(os.getenv("CROWDGPT_EVAL_TIMEOUT_S", "1800")),
            allow_redirects=False,
        )
        if not r.ok:
            log.error(f"❌ Canary {tid} evaluator returned HTTP {r.status_code}: {r.text[:300]}")
            raise RuntimeError(f"Evaluator failed with HTTP {r.status_code}")
        body = r.json()
        loss = body.get("loss")
        if loss is None:
            raise RuntimeError("Evaluator response missing 'loss'")
        result = {
            "loss": float(loss),
            "ciLow": body.get("ciLow"),
            "ciHigh": body.get("ciHigh"),
            "windows": body.get("windows"),
            "manifestSha256": body.get("manifestSha256"),
            "modelSha256": body.get("modelSha256"),
            "globalStep": int(track.global_step),
            "totalTokens": int(track.total_tokens),
            "evaluatedAt": datetime.now(timezone.utc).isoformat(),
        }
        with self._lock:
            track.heldout_eval = result
            track.updated_at = time.time()
            self.registry.save()
            pub = self._track_pubs.get(tid)
        if pub is not None:
            pub.event("canary_eval", track=tid, step=int(track.global_step), heldoutLoss=round(float(loss), 6))
            pub.export_static()
        return result

    def upload_track_to_hf(self, track_id: str, *, force: bool = False) -> bool:
        tid = CANARY_POLICY.validate_track_id(track_id)
        track = self.registry.get_track(tid)
        if track is None or not track.hf_repo_id or not self.host.hf_enabled():
            return False
        lk = self._hf_lock_for(tid)
        if not lk.acquire(blocking=force):
            return False
        try:
            track = self.registry.get_track(tid)
            if track is None or not track.hf_repo_id or track.status in ("promoting", "promoted", "retired"):
                return False
            now = time.time()
            if not force and (now - self._hf_upload_ts.get(tid, 0.0)) < _HF_MIN_UPLOAD_INTERVAL_S:
                return False
            if not force and track.hf_revision_step == track.global_step and track.hf_revision:
                return False
            mpath = self.model_file(tid)
            if not mpath.exists() or mpath.stat().st_size != int(track.model_size) * 4:
                return False
            self._hf_upload_ts[tid] = now
            tmp_dir = Path(tempfile.mkdtemp(prefix=f"hf_canary_{tid}_", dir=str(self.checkpoint_dir(tid))))
            try:
                with self.host.apply_lock:
                    cur = self.registry.get_track(tid)
                    if cur is None or cur.status in ("promoting", "promoted", "retired"):
                        return False
                    step_snap = int(cur.global_step)
                    round_snap = cur.round_number
                    self.host.save_flat_safetensors_from_f32_file(
                        tmp_dir / "model_bf16.safetensors", mpath, int(cur.model_size), torch.bfloat16
                    )
                    epath = self.engram_file(tid)
                    if cur.engram_params > 0 and epath.exists() and epath.stat().st_size == int(cur.engram_params) * 4:
                        self.host.save_flat_safetensors_from_f32_file(
                            tmp_dir / "engram_bf16.safetensors", epath, int(cur.engram_params), torch.bfloat16
                        )
                state_json = {
                    "trackId": tid,
                    "modelVersion": track.model_version,
                    "modelConfig": track.model_config,
                    "outerMlaAlpha": round(float(track.outer_mla_alpha), 4),
                    "globalStep": step_snap,
                    "round": round_snap,
                    "modelSize": int(track.model_size),
                    "engramParams": int(track.engram_params),
                    "totalTokens": int(track.total_tokens),
                    "uploadedAt": datetime.now(timezone.utc).isoformat(),
                }
                (tmp_dir / "training_state.json").write_text(json.dumps(state_json, indent=2), encoding="utf-8")
                cur = self.registry.get_track(tid)
                if cur is None or cur.status in ("promoting", "promoted", "retired"):
                    return False
                rev, files_info = self.host.upload_dir_to_hf(
                    track.hf_repo_id, tmp_dir, f"Canary {tid} step {step_snap} round {round_snap}"
                )
                if rev:
                    with self._lock:
                        track.hf_revision = rev
                        track.hf_revision_step = step_snap
                        track.hf_files_info = files_info or {}
                        track.updated_at = time.time()
                        self.registry.save()
                    log.info(f"🤗 Canary {tid}: uploaded step {step_snap} to {track.hf_repo_id} ({rev[:12]})")
                    return True
                return False
            except Exception as exc:
                _san = getattr(self.host, "sanitize_hf_error", None)
                err_txt = _san(exc) if callable(_san) else str(exc)
                log.error(f"❌ Canary {tid} HF upload failed: {err_txt}")
                return False
            finally:
                shutil.rmtree(tmp_dir, ignore_errors=True)
        finally:
            lk.release()

    def _sweep_stale_temp_files(self, now: float) -> int:
        swept = 0
        cutoff = now - _STALE_TMP_AGE_S
        for track in self.registry.list_tracks():
            if track.status == "promoted":
                continue
            ckpt = self.checkpoint_dir(track.track_id)
            if not ckpt.exists():
                continue
            try:
                for entry in ckpt.iterdir():
                    name = entry.name
                    if name.startswith("hf_canary_") and entry.is_dir():
                        if entry.stat().st_mtime < cutoff:
                            shutil.rmtree(entry, ignore_errors=True)
                            swept += 1
                    elif name.endswith(".tmp") and entry.is_file():
                        if entry.stat().st_mtime < cutoff:
                            entry.unlink(missing_ok=True)
                            swept += 1
            except OSError:
                pass
            pdir = self.pending_deltas_dir(track.track_id)
            if pdir.exists():
                with self._lock:
                    referenced = {os.path.abspath(item["path"]) for item in (self._queued_deltas.get(track.track_id) or []) if item.get("path")}
                try:
                    for entry in pdir.iterdir():
                        if not entry.is_file():
                            continue
                        if os.path.abspath(str(entry)) not in referenced and entry.stat().st_mtime < cutoff:
                            entry.unlink(missing_ok=True)
                            swept += 1
                except OSError:
                    pass
        return swept

    def maintenance_tick(self, *, now: Optional[float] = None) -> dict:
        """Expire abandoned canary tasks/leases, roll canary rounds, sweep temp files, and dispatch flushes."""
        ts = float(time.time() if now is None else now)
        expired_tasks = 0
        rolled_rounds = 0
        with self._lock:
            for tid, task in list(self._active_tasks.items()):
                if ts >= float(task.get("expiresAtS", 0.0)):
                    self._active_tasks.pop(tid, None)
                    ck = task.get("clientKey")
                    if ck and self._client_task_map.get(ck) == tid:
                        self._client_task_map.pop(ck, None)
                    if ck:
                        self.registry.mark_task_finished(ck, tid, accepted=False, consume_task=False, revoke_lease=True)
                    expired_tasks += 1
        pruned_leases = self.registry.prune_expired(now=ts)

        tracks_to_roll: List[str] = []
        for track in self.registry.list_tracks():
            if track.status not in ("active", "draining"):
                continue
            elapsed_h = (ts - float(track.round_start_time)) / 3600.0
            if elapsed_h >= float(track.round_duration_hours):
                tracks_to_roll.append(track.track_id)

        for tid in tracks_to_roll:
            pub_to_export = None
            has_queued = False
            with self._lock:
                track = self.registry.get_track(tid)
                if track is None or track.status not in ("active", "draining"):
                    continue
                has_queued = bool(self._queued_deltas.get(tid))
                old_round = track.round_number
                track.local_round += 1
                track.round_start_time = ts
                track.updated_at = ts
                pub = self._track_pubs.get(tid)
                if pub is not None:
                    pub.end_round(old_round, int(track.global_step), bool(has_queued or track.global_step > 0))
                    pub_to_export = pub
                self.registry.save()
                rolled_rounds += 1
            if pub_to_export is not None:
                pub_to_export.export_static()
            if has_queued:
                self._dispatch_apply(tid, force=True)
            self._dispatch_hf_upload(tid, force=False)

        swept = self._sweep_stale_temp_files(ts)
        return {
            "expiredTasks": expired_tasks,
            "prunedLeases": pruned_leases,
            "rolledRounds": rolled_rounds,
            "sweptTempFiles": swept,
        }

    def promote_track(
        self,
        track_id: str,
        *,
        push_hf: bool = False,
        retire_other_canaries: bool = True,
    ) -> dict:
        """Promote a winning canary track to canonical atomically and durably across restarts."""
        tid = CANARY_POLICY.validate_track_id(track_id)
        # Exclusive promotion fence: blocks new tasks, submits, and concurrent promotions!
        track, prev_status = self.registry.begin_promotion(tid)
        hf_lk = self._hf_lock_for(tid)
        hf_locked = hf_lk.acquire(blocking=False)
        if not hf_locked:
            self.registry.abort_promotion(tid, prev_status)
            raise HTTPException(409, "Canary Hugging Face upload in progress; retry promotion shortly")
        try:
            # Drain any in-flight background aggregation, then flush remaining queued deltas synchronously.
            try:
                self.wait_for_aggregations(tid, timeout=120.0)
            except TimeoutError:
                raise HTTPException(409, "Canary aggregation still running; retry promotion shortly")
            self.apply_queued_deltas(tid, force=True, allow_promoting=True)

            mpath = self.model_file(tid)
            if not mpath.exists() or mpath.stat().st_size != int(track.model_size) * 4:
                raise ValueError(f"Canary checkpoint {mpath} missing or size mismatch")
            if track.engram_params > 0:
                epath = self.engram_file(tid)
                if not epath.exists() or epath.stat().st_size != int(track.engram_params) * 4:
                    raise ValueError(f"Canary engram checkpoint {epath} missing or size mismatch")

            cinfo = self.host.get_canonical_info()
            tdir = self.track_dir(tid)
            override = CANARY_POLICY.CanonicalOverride(
                track_id=tid,
                model_version=track.model_version,
                model_config=dict(track.model_config),
                state_dir=str(tdir.resolve()),
                hf_repo_id=track.hf_repo_id or str(cinfo.get("hf_repo_id") or ""),
                dataset_repo_id=track.dataset_repo_id or str(cinfo.get("dataset_repo_id") or ""),
                target_lr=float(track.target_lr),
                target_warmup_steps=int(track.target_warmup_steps),
                target_local_steps=int(track.target_local_steps),
                target_batch_size=int(track.target_batch_size),
                target_accum_steps=int(track.target_accum_steps),
                target_optimizer=str(track.target_optimizer),
                target_autocast=str(track.target_autocast),
                server_lr=float(track.server_lr),
                outer_momentum=float(track.outer_momentum),
                wte_outer_momentum=float(track.wte_outer_momentum),
                outer_mla_alpha=float(track.outer_mla_alpha),
                weight_decay=float(track.weight_decay),
                online_step_tokens=int(track.online_step_tokens),
                max_delta_apply_norm=float(track.max_delta_apply_norm),
                max_weight_norm=float(track.max_weight_norm),
                model_size=int(track.model_size),
                use_spk3=bool(track.use_spk3),
                previous_model_version=str(cinfo.get("model_version") or ""),
                previous_state_dir=str(cinfo.get("state_dir") or ""),
                previous_hf_repo_id=str(cinfo.get("hf_repo_id") or ""),
            )

            # Write track's global_state.json so canonical load_global_state() / restart sees exact step/stats.
            gs_file = self.checkpoint_dir(tid) / "global_state.json"
            CANARY_POLICY._write_json_atomic(gs_file, {
                "globalStep": int(track.global_step),
                "globalStats": {
                    "totalTokens": int(track.total_tokens),
                    "totalSteps": int(track.total_steps),
                    "lastLoss": float(track.last_loss),
                    "lossHistory": list(track.loss_history[-100:]),
                },
                "loraStats": {
                    "total_submissions": int(track.accepted_submissions),
                    "rank_distribution": {},
                    "avg_effective_rank": 0,
                    "last_update": datetime.now(timezone.utc).isoformat(),
                },
                "promotedFromCanary": tid,
            })

            # Execute rollback-safe locked canonical swap (persists canonical_override.json inside _apply_lock).
            swap_result = self.host.promote_canonical(
                track,
                tdir,
                override,
                push_hf=bool(push_hf),
            )
        except Exception:
            self.registry.abort_promotion(tid, prev_status)
            raise
        finally:
            hf_lk.release()

        # Clear any in-flight canary task pointers and hand PublicLog ownership cleanly to canonical PUB.
        with self._lock:
            for k, task in list(self._active_tasks.items()):
                if task.get("trackId") == tid:
                    self._active_tasks.pop(k, None)
                    ck = task.get("clientKey")
                    if ck and self._client_task_map.get(ck) == k:
                        self._client_task_map.pop(ck, None)
            self._track_pubs.pop(tid, None)
            self._elig_cache.clear()

        self.registry.mark_promoted(
            tid,
            retire_others=bool(retire_other_canaries),
            previous_summary={
                "modelVersion": cinfo.get("model_version"),
                "globalStep": cinfo.get("global_step"),
                "totalTokens": cinfo.get("total_tokens"),
                "stateDir": str(cinfo.get("state_dir") or ""),
                "hfRepoId": cinfo.get("hf_repo_id"),
            },
        )
        log.warning(
            f"🚀 PROMOTED canary track {tid} ({track.model_version}) to CANONICAL "
            f"(step={track.global_step}, tokens={track.total_tokens:,}, "
            f"previous={cinfo.get('model_version')} @ step {cinfo.get('global_step')})"
        )
        return {
            "status": "promoted",
            "promotedTrackId": tid,
            "modelVersion": track.model_version,
            "globalStep": int(track.global_step),
            "totalTokens": int(track.total_tokens),
            "stateDir": str(tdir.resolve()),
            "hfRepoId": override.hf_repo_id,
            "previousCanonical": {
                "modelVersion": cinfo.get("model_version"),
                "globalStep": cinfo.get("global_step"),
                "stateDir": str(cinfo.get("state_dir") or ""),
            },
            **(swap_result or {}),
        }

    # ------------------------------------------------------------------ Observability snapshots
    def track_summary(self, track_id: str) -> dict:
        tid = CANARY_POLICY.validate_track_id(track_id)
        track = self.registry.get_track(tid)
        if track is None:
            raise KeyError(f"Unknown track {tid!r}")
        lease_counts = self.registry.active_lease_counts()
        with self._lock:
            active_tasks = sum(1 for t in self._active_tasks.values() if t.get("trackId") == tid)
            queued = len(self._queued_deltas.get(tid) or [])
        return track.public_summary(
            active_leases=lease_counts.get(tid, 0),
            active_tasks=active_tasks,
            queued_deltas=queued,
        )

    def public_status(self) -> dict:
        cinfo = self.host.get_canonical_info()
        override = CANARY_POLICY.load_canonical_override(self.root_dir)
        tracks_out = [self.track_summary(t.track_id) for t in self.registry.list_tracks()]
        with self.registry._lock:
            raw_hist = list(self.registry.promotion_history[-10:])
            enabled = bool(self.registry.enabled)
        # Never expose internal server filesystem paths (previous.stateDir) on the public endpoint.
        hist = []
        for entry in raw_hist:
            item = dict(entry)
            prev = item.get("previous")
            if isinstance(prev, dict) and "stateDir" in prev:
                item["previous"] = {k: v for k, v in prev.items() if k != "stateDir"}
            hist.append(item)
        return {
            "enabled": enabled,
            "canonical": {
                "trackId": override.track_id if override else "canonical",
                "modelVersion": cinfo["model_version"],
                "architecture": str((cinfo.get("model_config") or {}).get("architecture") or ""),
                "modelSize": int(cinfo["model_size"]),
                "hfRepoId": cinfo.get("hf_repo_id") or None,
                "currentRound": int(cinfo["current_round"]),
                "globalStep": int(cinfo["global_step"]),
                "totalTokens": int(cinfo["total_tokens"]),
                "lastLoss": float(cinfo["last_loss"]),
                "activeGpus": int(cinfo["active_gpus"]),
            },
            "tracks": tracks_out,
            "traffic": self.registry.traffic_snapshot(),
            "promotionHistory": hist,
        }

    def admin_status(self) -> dict:
        pub = self.public_status()
        with self.registry._lock:
            leases = [l.to_dict() for l in self.registry.leases.values()]
            pins = dict(self.registry.pins)
            env_hard_disabled = bool(self.registry._env_hard_disable)
            full_hist = list(self.registry.promotion_history[-10:])
        override = CANARY_POLICY.load_canonical_override(self.root_dir)
        return {
            **pub,
            "promotionHistory": full_hist,
            "envHardDisabled": env_hard_disabled,
            "leases": leases,
            "pins": pins,
            "canonicalOverride": override.to_dict() if override else None,
        }

    def track_loss_history(self, track_id: str, *, rounds: int = 2000, pools: int = 2000) -> dict:
        tid = CANARY_POLICY.validate_track_id(track_id)
        track = self.registry.get_track(tid)
        if track is None:
            raise KeyError(f"Unknown track {tid!r}")
        if track.status == "promoted":
            pub = self.host.canonical_pub()
        else:
            with self._lock:
                pub = self._track_pubs.get(tid)
        if pub is None:
            return {"trackId": tid, "rounds": [], "pools": []}
        with pub._lock:
            r = list(pub.rounds)[-max(1, min(rounds, 20000)):]
            p = list(pub.pools)[-max(1, min(pools, 20000)):]
        return {"trackId": tid, "rounds": r, "pools": p}

    def track_public_log(self, track_id: str, *, limit: int = 200, event_type: str = "", since: int = 0) -> dict:
        tid = CANARY_POLICY.validate_track_id(track_id)
        track = self.registry.get_track(tid)
        if track is None:
            raise KeyError(f"Unknown track {tid!r}")
        if track.status == "promoted":
            pub = self.host.canonical_pub()
        else:
            with self._lock:
                pub = self._track_pubs.get(tid)
        if pub is None:
            return {"trackId": tid, "events": []}
        return {"trackId": tid, "events": pub.tail(limit, event_type, since)}
