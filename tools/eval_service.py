#!/usr/bin/env python3
"""HTTP wrapper around ``eval_local.py`` for the orchestrator's eval URL.

    CROWDGPT_EVAL_MANIFEST=/data/manifest.json python tools/eval_service.py --port 7400
    # then set CROWDGPT_EVAL_URL=http://127.0.0.1:7400 on the orchestrator

The service is deliberately stateless: one POST evaluates the current
checkpoint and returns its JSON report. It does not cache by round, so a
retried request cannot silently reuse a stale loss.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

from fastapi import FastAPI, HTTPException

ROOT = Path(__file__).resolve().parents[1]
APP = FastAPI(title="CrowdGPT eval sidecar")
MAX_CHECKPOINT_CHARS = 4096
MAX_EVAL_WINDOWS = 1024


def _run_checkpoint_roots(runs_dir: Path) -> list[str]:
    """Return canonical ``<runs_dir>/<run>/checkpoints`` and canary track checkpoint dirs inside ``runs_dir``."""
    if not runs_dir.is_dir() or runs_dir.is_symlink():
        return []
    runs_real = os.path.normpath(os.path.normcase(os.path.realpath(str(runs_dir))))
    runs_prefix = runs_real if runs_real.endswith(os.sep) else runs_real + os.sep
    found: list[str] = []
    try:
        entries = sorted(runs_dir.iterdir(), key=lambda p: p.name)
    except OSError:
        return []
    for run_dir in entries:
        if run_dir.is_symlink() or not run_dir.is_dir():
            continue
        ckpt_dir = run_dir / "checkpoints"
        if ckpt_dir.is_symlink():
            continue
        resolved = os.path.normpath(os.path.normcase(os.path.realpath(str(ckpt_dir))))
        if resolved.startswith(runs_prefix) and resolved not in found:
            found.append(resolved)
    canary_dir = runs_dir / "canary"
    canary_tracks = canary_dir / "tracks"
    if (canary_dir.is_dir() and not canary_dir.is_symlink()
            and canary_tracks.is_dir() and not canary_tracks.is_symlink()):
        try:
            track_entries = sorted(canary_tracks.iterdir(), key=lambda p: p.name)
        except OSError:
            track_entries = []
        for track_dir in track_entries:
            if track_dir.is_symlink() or not track_dir.is_dir():
                continue
            ckpt_dir = track_dir / "checkpoints"
            if ckpt_dir.is_symlink():
                continue
            resolved = os.path.normpath(os.path.normcase(os.path.realpath(str(ckpt_dir))))
            if resolved.startswith(runs_prefix) and resolved not in found:
                found.append(resolved)
    return found


def _default_home() -> Path:
    value = (os.getenv("CROWDGPT_HOME", "") or "").strip()
    return Path(value).expanduser() if value else Path.cwd()


def _allowed_checkpoint_roots() -> tuple[str, ...]:
    """Return canonical directory prefixes allowed for ``checkpoint`` paths."""
    override = (os.getenv("CROWDGPT_EVAL_CHECKPOINT_ROOT", "") or "").strip()
    if override:
        raw_roots = [part.strip() for part in override.split(os.pathsep) if part.strip()]
    else:
        home = _default_home()
        raw_roots = [
            str(home / "checkpoints"),
            *_run_checkpoint_roots(home / "runs"),
            str(Path.cwd() / "checkpoints"),
            *_run_checkpoint_roots(Path.cwd() / "runs"),
            str(ROOT / "checkpoints"),
            *_run_checkpoint_roots(ROOT / "runs"),
        ]
        state_dir = (os.getenv("CROWDGPT_STATE_DIR", "") or "").strip()
        if state_dir:
            raw_roots.append(str(Path(state_dir) / "checkpoints"))
        data_root = (os.getenv("CROWDGPT_DATA_ROOT", "") or "").strip()
        if data_root:
            data_path = Path(data_root)
            raw_roots.append(str(data_path / "checkpoints"))
            raw_roots.extend(_run_checkpoint_roots(data_path / "runs"))
    roots: list[str] = []
    for entry in raw_roots:
        resolved = os.path.normpath(os.path.normcase(os.path.realpath(entry)))
        if resolved not in roots:
            roots.append(resolved)
    return tuple(roots)


def _resolve_checkpoint_path(raw: object) -> str:
    """Validate and canonicalize ``checkpoint`` inside an allowed checkpoint root."""
    roots = _allowed_checkpoint_roots()
    if not roots:
        raise HTTPException(503, {"reason": "eval_checkpoint_root_not_configured"})
    if raw is None or raw == "":
        default_dir = (
            roots[0]
            if (os.getenv("CROWDGPT_EVAL_CHECKPOINT_ROOT", "") or "").strip()
            else str(_default_home() / "checkpoints")
        )
        raw_str = os.path.join(default_dir, "model_latest.bin")
    else:
        if not isinstance(raw, str) or not raw.strip() or len(raw) > MAX_CHECKPOINT_CHARS or "\x00" in raw:
            raise HTTPException(400, {"reason": "invalid_checkpoint"})
        raw_str = raw
    candidate = os.path.normpath(os.path.normcase(os.path.realpath(raw_str)))
    for root_dir in roots:
        root_norm = os.path.normpath(os.path.normcase(root_dir))
        root_prefix = root_norm if root_norm.endswith(os.sep) else root_norm + os.sep
        if candidate.startswith(root_prefix):
            return candidate
    raise HTTPException(400, {"reason": "checkpoint_outside_allowed_root"})


def _parse_windows(raw: object) -> int:
    if raw is None:
        return 16
    if isinstance(raw, bool) or isinstance(raw, float):
        raise HTTPException(400, {"reason": "invalid_windows"})
    try:
        value = int(raw)
    except (TypeError, ValueError):
        raise HTTPException(400, {"reason": "invalid_windows"})
    if not 1 <= value <= MAX_EVAL_WINDOWS:
        raise HTTPException(400, {"reason": "invalid_windows"})
    return value


@APP.get("/health")
async def health():
    return {"ok": True, "manifest": os.getenv("CROWDGPT_EVAL_MANIFEST")}


@APP.post("/eval")
async def evaluate_round(body: dict):
    manifest = os.getenv("CROWDGPT_EVAL_MANIFEST", "")
    if not manifest:
        raise HTTPException(503, {"reason": "eval_manifest_not_configured"})
    checkpoint = _resolve_checkpoint_path(body.get("checkpoint"))
    windows = _parse_windows(body.get("windows", 16))
    root = os.getenv("CROWDGPT_EVAL_ROOT") or str(Path(manifest).parent)
    cmd = [sys.executable, str(ROOT / "tools" / "eval_local.py"),
           "--manifest", manifest, "--root", root, "--checkpoint", checkpoint,
           "--mode", os.getenv("CROWDGPT_EVAL_MODE", "checkpoint"),
           "--windows", str(windows),
           "--device", os.getenv("CROWDGPT_EVAL_DEVICE", "cpu")]
    try:
        proc = await asyncio.to_thread(
            subprocess.run, cmd, capture_output=True, text=True, timeout=1800,
        )
    except subprocess.TimeoutExpired:
        raise HTTPException(504, {"reason": "eval_timed_out"})
    if proc.returncode != 0:
        raise HTTPException(500, {"reason": "eval_failed", "stderr": proc.stderr[-500:]})
    try:
        return json.loads(proc.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        raise HTTPException(500, {"reason": "eval_output_invalid"})


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=7400)
    args = parser.parse_args()
    import uvicorn
    uvicorn.run(APP, host="127.0.0.1", port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
