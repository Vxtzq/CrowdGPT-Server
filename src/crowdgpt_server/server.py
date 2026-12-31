#!/usr/bin/env python3
"""
CrowdGPT Server - Continuous FL Coordinator (Matchmaking Pools)

v2.3 — strict pooling, mandatory cross-check, FP32-first, solo-pool re-matching:
  - Pools require EXACT backend match.
  - Optimizer matching normalizes aliases (adamw32/adamw_fp32/adamw → adamw_fp32,
    adamw8/adamw_8bit/8bit → adamw8bit) and allows fp32/8bit AdamW to mix
    in the same pool ('any' stays a wildcard on both sides). Real divergence
    is caught by the mandatory cross-check (5x threshold).
  - Autocast matching is ASYMMETRIC:
      * FP32 pools accept any compatible client (bf16 joiners are forced to
        fp32 training via the task payload's crossCheck.targetAutocast).
      * BF16 pools accept only bf16-native clients.
  - Cross-check is MANDATORY. Pools that can't be verified are discarded.
  - Threshold: 5× core_dist or 2% floor (whichever is larger).
  - Matchmaking priority: FP32 forming pools > BF16 forming pools >
    new pool with client's native autocast.
  - v2.3: solo forming pools are re-matched on every poll (client escapes
    to a better-compatible pool immediately). Training pools and forming
    pools with 2+ clients remain locked.
  - Solo BF16 pools dissolve after BF16_SOLO_DISSOLVE_S (default 30 min).
  - Solo FP32 pools dissolve after FP32_SOLO_DISSOLVE_S (default 60 min).
"""

import os as _cap_os
# Containers with a low pids.max die with "libgomp: Thread creation failed" + heap corruption when
# torch/OpenMP spawn too many threads. Cap them BEFORE torch/numpy load. Raise with CROWDGPT_TORCH_THREADS.
_CAP_N = _cap_os.environ.get("CROWDGPT_TORCH_THREADS", "4")
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    _cap_os.environ.setdefault(_k, _CAP_N)

# RSS ratchet mitigation (glibc only). Every worker thread gets its own malloc arena and the
# dynamic mmap threshold drifts up after the first big free, so mid-size buffers (8-32 MB chunks,
# per-row engram tensors) end up on fragmented heaps that malloc_trim cannot give back.
# M_ARENA_MAX=2 and a fixed 1 MiB mmap threshold keep large buffers on mmap, which is returned to
# the OS on free. Tunable/disable with CROWDGPT_MALLOC_TUNE=0.
if (_cap_os.environ.get("CROWDGPT_MALLOC_TUNE") or "1").strip().lower() not in ("0", "false", "no", "off"):
    try:
        import ctypes as _cap_ct
        _libc = _cap_ct.CDLL("libc.so.6")
        _libc.mallopt(-8, int(_cap_os.environ.get("CROWDGPT_MALLOC_ARENAS", "2")))   # M_ARENA_MAX
        _libc.mallopt(-3, 1 << 20)                                                   # M_MMAP_THRESHOLD (fixes it, no drift)
    except Exception:
        pass   # musl / non-Linux: nothing to tune

import os, sys, io, json, zlib, gzip, time, struct, secrets, threading, requests
import math, random, hashlib, uuid, shutil, tempfile, gc, atexit, re
import asyncio, functools
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Optional, Dict, List, Tuple

import logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s', datefmt='%H:%M:%S')
log = logging.getLogger(__name__)

# Bumped on every merge into main, with its entry at the top of CHANGELOG.md
# (tests/test_server_version.py checks that the two agree).
SERVER_VERSION = "3.54"

import numpy as np
import torch
try:
    torch.set_num_threads(max(1, int(_CAP_N)))
    torch.set_num_interop_threads(1)
except Exception: pass
from fastapi import FastAPI, Request, Response, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, JSONResponse, FileResponse, HTMLResponse
import anyio
from starlette.concurrency import run_in_threadpool
from starlette.requests import ClientDisconnect
import ipaddress
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

try:
    import psutil
    _HAS_PSUTIL = True
except ImportError:
    _HAS_PSUTIL = False

try:
    from huggingface_hub import HfApi, login, hf_hub_download, CommitOperationAdd
    from safetensors.torch import save_file
    HF_AVAILABLE = True
except ImportError:
    HF_AVAILABLE = False
    log.warning("⚠️ huggingface_hub not installed - HF uploads disabled")

def read_exact(file_obj, num_bytes):
    data = bytearray()
    while len(data) < num_bytes:
        chunk = file_obj.read(num_bytes - len(data))
        if not chunk: break
        data.extend(chunk)
    return bytes(data)

from crowdgpt_server import checkpoint_diff, spk3
from crowdgpt_server.krum_stream import (plan_round, stream_add_base_delta, stream_add_base_delta_pair,
                          read_engram_tail, open_delta, streaming_pairwise_sq_l2,
                          _parse_sparse as _parse_sparse_block)
try:
    from crowdgpt_server.krum_stream import (sparse_norm_and_validate as _sparse_norm_and_validate,
                             open_base_delta_band_reader as _open_base_delta_band_reader,
                             delta_fingerprint as _delta_fingerprint)
except ImportError:
    _sparse_norm_and_validate = None
    _open_base_delta_band_reader = None
    _delta_fingerprint = None
from crowdgpt_server.anchor_step import (anchor_state as _anchor_state, resolve_every as _resolve_anchor_every,
                         should_anchor as _should_anchor)
from crowdgpt_server.outer_step import nesterov_update as _outer_nesterov_update, resolve_momentum as _resolve_outer_momentum, \
    resolve_mla_alpha as _resolve_outer_mla_alpha, streaming_scales as _outer_scales, buffer_bytes as _outer_buffer_bytes
from crowdgpt_server import pool_policy as POOL_POLICY
from crowdgpt_server import adaptive_replication as ADAPTIVE_POLICY
from crowdgpt_server import canary as CANARY_POLICY
from crowdgpt_server import canary_runtime as CANARY_RUNTIME
from crowdgpt_server import token_wsd
from crowdgpt_server.solo_check import (DEFAULT_FLOOR, accept_unmeasured, check_round_modules,
                        check_round_paradigms, gate_state, select_by_objective,
                        summarise, verdict_by_replay)
from crowdgpt_server.paths import home as _home
from crowdgpt_server.public_log import PUB, PublicLog   # public event log + loss history
from crowdgpt_server.password_recovery import RESET_PATH, RESET_SECONDS, ResetMailer, mailbox, recovery_page

_ENV_TRUE = ("1", "true", "yes", "on")
_ENV_FALSE = ("0", "false", "no", "off")

def _env_bool(name, default):
    """Read an on/off env var. 1/true/yes/on and 0/false/no/off both work, anything else
    (or unset) gives the default, which may be a bool or "1"/"0"."""
    if isinstance(default, str):
        default = default.strip().lower() in _ENV_TRUE
    raw = (os.getenv(name) or "").strip().lower()
    if raw in _ENV_TRUE:
        return True
    if raw in _ENV_FALSE:
        return False
    if raw:
        log.warning(f"{name}={raw!r} is not an on/off word, using the default ({bool(default)})")
    return bool(default)

def _normalize_model_version(raw: Optional[str]) -> str:
    """Default to Crowd-v1.7. Legacy v1.6 or canary v1.8 runs must select explicitly."""
    v = (raw or "").strip().lower() or "v1.7"
    if v in ("1.6", "v1.6"):
        return "v1.6"
    if v in ("1.7", "v1.7"):
        return "v1.7"
    if v in ("1.8", "v1.8"):
        return "v1.8"
    raise ValueError(f"Unsupported CROWDGPT_MODEL_VERSION={raw!r} (expected 'v1.6', 'v1.7', or 'v1.8')")

def _resolve_state_dir(base_dir: Path, model_version: str, env_override: str = "", data_root: str = "") -> Path:
    """Isolate non-v1.6 training state under ``runs/<version>`` so flipping CROWDGPT_MODEL_VERSION
    never collides with existing v1.6 checkpoints, momentum, EMA, dataset state, or loss history.
    v1.6 stays on ``base_dir`` unchanged; user accounts (users.json) remain shared on ``base_dir``.
    In Docker (where ``CROWDGPT_DATA_ROOT=/data`` is mounted on a persistent volume), non-v1.6
    runs automatically persist under ``<data_root>/runs/<version>`` unless ``CROWDGPT_STATE_DIR``
    explicitly overrides the directory.
    """
    override = (env_override or "").strip()
    if override:
        return Path(override)
    if model_version == "v1.6":
        return base_dir
    root = (data_root or "").strip()
    if root:
        return Path(root) / "runs" / model_version
    return base_dir / "runs" / model_version


def _resolve_orchestrator_db_path(state_dir: Path, model_version: str, env_override: str = "", data_root: str = "") -> Path:
    """Resolve SQLite orchestrator DB path without leaking Docker's v1.6 path into non-v1.6 runs."""
    override = (env_override or "").strip()
    if override:
        return Path(override)
    root = (data_root or "").strip()
    if model_version == "v1.6" and root:
        return Path(root) / "orchestrator_state.sqlite3"
    return state_dir / "orchestrator_state.sqlite3"


def _resolve_object_dir(data_dir: Path, model_version: str, env_override: str = "", data_root: str = "") -> Path:
    """Resolve local object store path without leaking Docker's v1.6 path into non-v1.6 runs."""
    override = (env_override or "").strip()
    if override:
        return Path(override)
    root = (data_root or "").strip()
    if model_version == "v1.6" and root:
        return Path(root) / "objects"
    return data_dir / "objects"

# An updated launcher without an explicit model flag must stay on the v1.7 run.
MODEL_VERSION = _normalize_model_version(os.getenv("CROWDGPT_MODEL_VERSION"))
DATA_ROOT = (os.getenv("CROWDGPT_DATA_ROOT", "") or "").strip()

# ============ CONFIGURATION ============
PORT = int(os.getenv("CROWDGPT_PORT", "5006") or "5006")
# Checkpoints, users.json, logs and the orchestrator files: CROWDGPT_HOME, else the working directory
# (crowdgpt_server.paths). Never beside this source file.
BASE_DIR = _home()
CANARY_ROOT = (Path(DATA_ROOT) / "runs" / "canary") if DATA_ROOT else (BASE_DIR / "runs" / "canary")
_BOOT_CANONICAL_OVERRIDE = (
    None
    if _env_bool("CROWDGPT_IGNORE_CANONICAL_PROMOTION", "0")
    else CANARY_POLICY.load_canonical_override(CANARY_ROOT)
)


def _apply_boot_canonical_override_paths() -> None:
    ov = _BOOT_CANONICAL_OVERRIDE
    if ov is None:
        return
    globals()["MODEL_VERSION"] = ov.model_version
    globals()["STATE_DIR"] = Path(ov.state_dir)


STATE_DIR = _resolve_state_dir(BASE_DIR, MODEL_VERSION, os.getenv("CROWDGPT_STATE_DIR", ""), DATA_ROOT)
_apply_boot_canonical_override_paths()
STATE_DIR.mkdir(parents=True, exist_ok=True)
if STATE_DIR.resolve() != BASE_DIR.resolve():
    PUB = PublicLog(STATE_DIR)
CHECKPOINT_DIR = STATE_DIR / "checkpoints"
DATA_DIR = STATE_DIR / "data"
LATEST_CHECKPOINT_FILE = CHECKPOINT_DIR / "model_latest.bin"
ENGRAM_CHECKPOINT_FILE = CHECKPOINT_DIR / "engram_latest.bin"
GLOBAL_STATE_FILE = CHECKPOINT_DIR / "global_state.json"
DATASET_CACHE_FILE = DATA_DIR / "dataset_info.json"
USERS_DB_FILE = BASE_DIR / "users.json"

CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)
DELTA_TEMP_DIR = CHECKPOINT_DIR / "pending_deltas"
DELTA_TEMP_DIR.mkdir(parents=True, exist_ok=True)
UPLOAD_DIR = STATE_DIR / "pending_uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
WORK_TMP = STATE_DIR / "work_tmp"; WORK_TMP.mkdir(parents=True, exist_ok=True)
tempfile.tempdir = str(WORK_TMP)   # NamedTemporaryFile(...) now lands here: swept at startup and by the cleanup loop

# Durable orchestrator core (P1.1).  The package is optional so a deployment
# that only copied server.py still boots; persistence is then a no-op.
try:
    from crowdgpt_server.orchestrator import Orchestrator
    from crowdgpt_server.orchestrator.objects import LocalObjectStore
    from crowdgpt_server.orchestrator.nodes import NodeRegistry, local_node_record, node_id_for
    from crowdgpt_server.orchestrator.records import (build_round_record, digest_of, merkle_root,
                                      record_hash, sign_record)
    from crowdgpt_server.orchestrator.adversarial import plausible_loss
except Exception as _orch_import_err:  # pragma: no cover - exercised by legacy deployments
    Orchestrator = None
    _ORCH_IMPORT_ERROR = _orch_import_err
    def plausible_loss(x):   # fallback when the orchestrator package is absent (the real one is imported above otherwise)
        try: v = float(x); return math.isfinite(v) and 0.0 <= v <= 100.0
        except (TypeError, ValueError): return False
else:
    _ORCH_IMPORT_ERROR = None
    LocalObjectStore = LocalObjectStore
ORCH = None
OBJECT_STORE = None
CONTROL_PLANE = {"requests": 0, "bytesIn": 0, "bytesOut": 0, "round": 1}
ROUND_BYTES_START = {"requests": 0, "bytesIn": 0, "bytesOut": 0}
NODE_ID = None
ORCH_DB_PATH = _resolve_orchestrator_db_path(
    STATE_DIR, MODEL_VERSION, os.getenv("CROWDGPT_ORCHESTRATOR_DB", ""), DATA_ROOT
)

# Password recovery mail. Fill these in on the deployed copy; leave them empty in git.
# A value written above wins; an empty value falls back to the environment (Docker/.env).
CROWDGPT_PUBLIC_URL = ""
CROWDGPT_SMTP_HOST = ""
CROWDGPT_SMTP_PORT = ""
CROWDGPT_SMTP_FROM = ""
CROWDGPT_SMTP_USERNAME = ""
CROWDGPT_SMTP_PASSWORD = ""
CROWDGPT_PUBLIC_URL = CROWDGPT_PUBLIC_URL or os.getenv("CROWDGPT_PUBLIC_URL", "")
CROWDGPT_SMTP_HOST = CROWDGPT_SMTP_HOST or os.getenv("CROWDGPT_SMTP_HOST", "")
CROWDGPT_SMTP_PORT = CROWDGPT_SMTP_PORT or os.getenv("CROWDGPT_SMTP_PORT", "587")
CROWDGPT_SMTP_FROM = CROWDGPT_SMTP_FROM or os.getenv("CROWDGPT_SMTP_FROM", "")
CROWDGPT_SMTP_USERNAME = CROWDGPT_SMTP_USERNAME or os.getenv("CROWDGPT_SMTP_USERNAME", "")
CROWDGPT_SMTP_PASSWORD = CROWDGPT_SMTP_PASSWORD or os.getenv("CROWDGPT_SMTP_PASSWORD", "")

def _open_orchestrator():
    global ORCH, OBJECT_STORE
    if Orchestrator is None:
        log.warning(f"⚠️ orchestrator package unavailable ({_ORCH_IMPORT_ERROR}); state is memory-only")
        return None
    try:
        ORCH = Orchestrator.open(ORCH_DB_PATH,
                                 publication_jsonl=DATA_DIR / "public_rounds.jsonl",
                                 identity_path=BASE_DIR / "orchestrator_node_key.pem")
        log.info(f"🗄️ Orchestrator state: {ORCH_DB_PATH} (SQLite WAL, schema {ORCH.store.schema_version()})")
        if Orchestrator is not None and "LocalObjectStore" in globals():
            obj_dir = _resolve_object_dir(
                DATA_DIR, MODEL_VERSION, os.getenv("CROWDGPT_OBJECT_DIR", ""), DATA_ROOT
            )
            secret_path = BASE_DIR / "orchestrator_object_secret"
            if secret_path.exists():
                secret = secret_path.read_bytes()
            else:
                secret = secrets.token_bytes(32)
                tmp_secret = secret_path.with_name(
                    f".{secret_path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp"
                )
                try:
                    fd = os.open(
                        tmp_secret,
                        os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0),
                        0o600,
                    )
                    try:
                        os.write(fd, secret)
                        try: os.fsync(fd)
                        except OSError: pass
                    finally:
                        os.close(fd)
                    try: os.chmod(tmp_secret, 0o600)
                    except OSError: pass
                    os.replace(tmp_secret, secret_path)
                finally:
                    if tmp_secret.exists():
                        try: tmp_secret.unlink()
                        except OSError: pass
            OBJECT_STORE = LocalObjectStore(
                obj_dir, secret=secret,
                url_base=os.getenv("CROWDGPT_OBJECT_URL_BASE", "/fl/object"))
            log.info(f"📦 Object store: {obj_dir} (presigned PUT)")
        try:
            global NODE_ID
            reg = NodeRegistry(ORCH.store)
            rec = local_node_record(ORCH.identity,
                endpoints=[CROWDGPT_PUBLIC_URL or "http://localhost:5006"],
                roles=["leader", "witness", "validator"],
                software_version=globals().get("SERVER_VERSION", "unknown"),
                started_at=datetime.now(timezone.utc).isoformat())
            reg.register(rec)
            NODE_ID = rec["node_id"]
            log.info(f"🪪 Node identity: {NODE_ID}")
        except Exception as e:
            log.warning(f"⚠️ node registration failed: {e}")
        return ORCH
    except Exception as e:
        log.error(f"❌ Could not open orchestrator state {ORCH_DB_PATH}: {e}")
        ORCH = None
        return None
_open_orchestrator()

MAX_CHUNK_BYTES = 80 * 1024 * 1024
MAX_DIRECT_BODY_BYTES = 90 * 1024 * 1024
MAX_SUBMIT_HEADER_BYTES = 4 * 1024 * 1024   # a submit header is metadata JSON, never delta bytes
MAX_TOTAL_UPLOAD_BYTES = 3 * 1024 * 1024 * 1024
MAX_DECOMPRESSED_BYTES = 4 * 1024 * 1024 * 1024
MAX_CHUNKS = 512
UPLOAD_TTL_SECONDS = int(os.getenv("CROWDGPT_UPLOAD_TTL_S", "1800"))   # inactivity TTL

import socket
hostname = socket.gethostname()
try: local_ip = socket.gethostbyname(hostname)
except Exception: local_ip = "unknown"
print(f"🌐 Container hostname: {hostname}")
print(f"🌐 Container local IP: {local_ip}")
print(f"🌐 Listening on: 0.0.0.0:{PORT}")
print("=" * 60)

HF_TOKEN = ""
# A token written above wins. Left empty, HF_TOKEN from the environment is used
# (README, docker-compose.yml).
HF_TOKEN = HF_TOKEN or os.getenv("HF_TOKEN", "")
HF_REPO_ID = os.getenv("CROWDGPT_HF_REPO_ID") or (
    "CrowdGPT/Crowd-v1.8-cand1" if MODEL_VERSION == "v1.8"
    else ("CrowdGPT/Crowd-v1.7" if MODEL_VERSION != "v1.6" else "Vxtzq/Crowd-v1.6")
)
DATASET_REPO_ID = os.getenv("CROWDGPT_DATASET_REPO_ID") or (
    "CrowdGPT/CrowdGPT-v2-600B" if MODEL_VERSION != "v1.6" else "Vxtzq/CrowdGPT"
)

def _parse_aux_pool_prob(raw: str) -> float:
    s = (raw or "").strip()
    if not s:
        return 0.0
    try:
        v = float(s)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(v) or v <= 0.0:
        return 0.0
    return min(1.0, v)

# Optional auxiliary binary dataset pool mixing (disabled by default when unset or prob=0).
# Every peer in a pool assigned an auxiliary chunk receives the same repoId/chunkIdx/epoch
# via datasetConfig so cross-check cohorts stay 100% deterministic with zero client changes.
# A power user can opt in with CROWDGPT_POWER_SOLO_MATHMIX=1 to force their solo pool onto
# this auxiliary dataset (defaulting to MathMix when no auxiliary repo is configured).
def _resolve_aux_dataset_repo(raw: str, power_solo: bool) -> str:
    repo = (raw or "").strip()
    if not repo and power_solo:
        return "CrowdGPT/CrowdGPT-v2-MathMix-10B"
    return repo

def _parse_aux_max_tokens(raw: str, default: int = 10_000_000_000) -> int:
    s = (raw or "").strip()
    if not s:
        return default
    try:
        v = int(s)
    except (TypeError, ValueError):
        return default
    return max(0, v)

POWER_SOLO_MATHMIX = _env_bool("CROWDGPT_POWER_SOLO_MATHMIX", "0")
POWER_SOLO_MATHMIX_MAX_TOKENS = _parse_aux_max_tokens(
    os.getenv("CROWDGPT_POWER_SOLO_MATHMIX_MAX_TOKENS", ""),
    10_000_000_000,
)
AUX_DATASET_REPO_ID = _resolve_aux_dataset_repo(os.getenv("CROWDGPT_AUX_DATASET_REPO_ID") or "", POWER_SOLO_MATHMIX)
AUX_POOL_PROB = _parse_aux_pool_prob(os.getenv("CROWDGPT_AUX_POOL_PROB", "0"))


def _apply_boot_canonical_override_repos() -> None:
    ov = _BOOT_CANONICAL_OVERRIDE
    if ov is None:
        return
    if ov.hf_repo_id:
        globals()["HF_REPO_ID"] = ov.hf_repo_id
    if ov.dataset_repo_id:
        globals()["DATASET_REPO_ID"] = ov.dataset_repo_id


_apply_boot_canonical_override_repos()
HF_UPLOAD_INTERVAL_HOURS = 2
HF_ENABLED = HF_AVAILABLE and bool(HF_TOKEN)
# The literal is the source of truth: an unset CROWDGPT_ADMIN_SECRET used to resolve this to
# "" through `os.getenv(...) or ADMIN_SECRET`, and every /admin call answered 403.
ADMIN_SECRET = ""
# So the environment is only read when the literal is empty: a secret written above always
# wins, and the Docker and systemd deploys (CROWDGPT_ADMIN_SECRET) still get a panel.
ADMIN_SECRET = ADMIN_SECRET or os.getenv("CROWDGPT_ADMIN_SECRET", "")
os.environ.setdefault("CROWDGPT_TRUSTED_PROXIES", "127.0.0.1/32,::1/128")
HF_WEIGHT_FILES = ["model_bf16.safetensors", "engram_bf16.safetensors"]
_HF_DIFF = checkpoint_diff.Publisher.from_env(MODEL_VERSION, HF_ENABLED)

# ============ AGGREGATION MODE ============
# "round"  : one update per round, the N deltas of the round are token-averaged into it
#            (the historical behaviour).  With ~117 deltas x 500 optimizer steps per round
#            that collapses ~58 500 AdamW steps into a single update.
# "online" : one update per completed pool, so the same deltas become ~117 updates.  Each
#            pool is scaled by tokens_pool / TARGET_TOKENS_PER_ROUND, so SERVER_LR keeps the
#            same meaning in both modes and the per-round distance stays comparable.
CROWDGPT_AGG_MODE = "online"

# Outer momentum, as DiLoCo defines it (outer_step.streaming_scales).  The algebra is:
#     w += carry * v                       # once, at the start of every update
#     v *= decay                           # beta: preserves velocity EMA v_t = beta*v_{t-1} + g_t
#     per delta: w += weight * eff * d ; v += buffer * eff * d      # buffer = -1
# With carry = -lr*beta^2, decay = beta, weight = lr*(1+beta), that matches PyTorch
# SGD(lr, momentum=beta, nesterov=True) exactly.  Note: server.py and outer_step.py must be
# deployed together (an outdated outer_step.py without `decay` previously raised KeyError).
# 0.5 (~2.0x steady-state gain, lr_eff=1.40 at lr=0.7) delivers ~2x faster progress than 0.0
# while avoiding delayed-gradient valley-wall overshoot when online pools arrive with HF lag.
CROWDGPT_OUTER_MOMENTUM = 0.5
# Keep outer_momentum.f32 warm in Linux page cache (~1.56 GiB trunk) while available RAM stays
# above this threshold. Evicting + synchronously flushing 1.56 GiB on every single online step
# throttled VPS disk IOPS to ~15 MB/s (~199 s/step). Set higher (e.g. 99) to force eviction.

# Max queued online pools coalesced into a single apply_round_aggregation() call when busy.


# Decoupled outer momentum for the leading tied embedding table (`wte`, first vocabSize*dim
# params). With a 151k multilingual vocab, wte receives dense coherent softmax drift and ate
# 96.9% of update energy under beta=0.85 while the 24-layer trunk got 3.1%. Setting this to 0.0
# keeps Nesterov momentum on the trunk (CROWDGPT_OUTER_MOMENTUM) while removing momentum
# overshoot on wte.
# Override via CROWDGPT_WTE_OUTER_MOMENTUM (float in [0, 0.99], or "inherit" to match trunk).
CROWDGPT_WTE_OUTER_MOMENTUM = 0.0
# Trunk-only Momentum Lookahead (MLA) async staleness compensation:
# d_eff = d + alpha * (d - d_prev) on trunk params [wte_end:]. Off (0.0) on v1.6/v1.7; 0.9 on v1.8.
CROWDGPT_OUTER_MLA_ALPHA = 0.9 if MODEL_VERSION == "v1.8" else 0.0

# Disk-backed weight averaging (EMA) of weights + engram for clean evals/releases.
# Default mode is continuous-time EDM2 PowerEMA (Karras et al. 2024): over any batched disk
# pass from clock `t_prev` to `t_now`, the retention factor `d_eff = (t_prev / t_now) ** (gamma + 1)`
# telescopes across `min_dt` right-endpoint batching with 0 GB fixed RAM (streamed chunked I/O,
# no mmap). When token-WSD is active, the clock is cumulative applied tokens (invariant to
# online batch coalescing and identical in `round` vs `online` mode; falls back to `global_step`
# when WSD is absent). At gamma=64 (`sigma_rel ~= 1.5%`), mean lag is ~500M tokens (~68 steps /
# ~1.5h) at 33B tokens and scales smoothly as training matures. Set CROWDGPT_WEIGHT_EMA_MODE=fixed
# to restore legacy constant-decay EMA (`d_eff = decay ** pending_dt`), or set
# CROWDGPT_WEIGHT_EMA_MODE=off / CROWDGPT_WEIGHT_EMA_DECAY=0 / CROWDGPT_WEIGHT_EMA_POWER_GAMMA=0
# to disable.
CROWDGPT_WEIGHT_EMA_MODE = "power"
CROWDGPT_WEIGHT_EMA_POWER_GAMMA = 64.0
CROWDGPT_V18_WEIGHT_EMA_POWER_GAMMA = 16.97
CROWDGPT_WEIGHT_EMA_DECAY = 0.95
# Minimum accumulated effective step fraction before streaming an EMA disk pass in online
# mode (0.5 = ~25M-90M tokens / ~10 pools; cuts disk I/O ~10x via right-endpoint batching).
# Override via CROWDGPT_WEIGHT_EMA_MIN_DT (0 updates every step).
CROWDGPT_WEIGHT_EMA_MIN_DT = 0.5

# Fixed token budget representing ONE full DiLoCo outer step (dt = 1.0) in online mode
# (default 75M tokens = ~267 true DiLoCo outer steps per 20B tokens, using server-assigned
# pool token bounds). Balances fast learning pace with bounded outer-step lag under 2x
# capped pools and triggers a clean outer-momentum reset when upgraded from 100M. Set
# CROWDGPT_ONLINE_STEP_TOKENS=0 to fall back to the legacy adaptive round-EMA denominator.
ONLINE_STEP_TOKENS = int(os.getenv("CROWDGPT_ONLINE_STEP_TOKENS", "75000000") or 0)

# Denominator for the legacy adaptive online per-pool scale (when ONLINE_STEP_TOKENS == 0).
TARGET_TOKENS_PER_ROUND = 200_000_000
_ROUND_TOKENS = {"est": float(TARGET_TOKENS_PER_ROUND), "seen": 0}

# How far ONE round may move the model, in "rounds of work".  `est` above is the PREVIOUS
# round's token count, so a fleet that grows makes sum(pool_w) exceed 1.0 — measured at 2.634
# on 2026-12-02, i.e. the model moved 2.6x per round while SERVER_LR said 1x.  Two
# consequences: the LR stopped being a rate, and the momentum carry fired 2.6x too often.
# Above ~1.25 you must lower SERVER_LR by the same factor or you are back where you started.
ROUND_WEIGHT_BUDGET = 1.0
_ROUND_WEIGHT = {"applied": 0.0}

# `est` started memory-only, so a restart reset it to the 200 M default.  That divided every
# pool weight by ~26 and flattened `moved` from +0.3531 % to +0.0000 % of ||W|| for identical
# deltas — a restart silently multiplied the learning rate by 1/26.  It is now on disk.
_ROUND_TOKENS_FILE = str(CHECKPOINT_DIR / "round_tokens.json")


def _save_round_tokens():
    try:
        os.makedirs(os.path.dirname(_ROUND_TOKENS_FILE), exist_ok=True)
        _tmp = _ROUND_TOKENS_FILE + ".tmp"
        with open(_tmp, "w", encoding="utf-8") as fh:
            json.dump({"est": float(_ROUND_TOKENS["est"]),
                       "savedAt": datetime.now(timezone.utc).isoformat()}, fh)
        os.replace(_tmp, _ROUND_TOKENS_FILE)
    except Exception as e:
        log.warning(f"round_tokens: not persisted ({e})")


def _load_round_tokens():
    try:
        with open(_ROUND_TOKENS_FILE, encoding="utf-8") as fh:
            _v = float(json.load(fh).get("est") or 0.0)
        if _v > 0:
            _ROUND_TOKENS["est"] = _v
            log.info(f"🔢 Round token budget restored: est={_v:,.0f} tokens per 1.0 pool weight")
    except FileNotFoundError:
        log.info(f"🔢 No {_ROUND_TOKENS_FILE}; est starts at {TARGET_TOKENS_PER_ROUND:,.0f}")
    except Exception as e:
        log.warning(f"round_tokens: not restored ({e})")


_load_round_tokens()

# How many online updates a client's ticket may lag behind before it is refused.  Without
# this, advancing global_step per update invalidates every in-flight ticket and the whole
# fleet gets 403 "base_weights_changed".
CROWDGPT_MAX_STALE_STEPS = int(os.getenv("CROWDGPT_MAX_STALE_STEPS", "128") or 128)

# Pool lag: how many updates the model has taken since a pool's members downloaded their base
# weights, counted when that pool's delta is applied.  It is the number _stale_pool_scale damps
# by, and asynchronous Local-SGD is sensitive to it (arXiv:2401.09135;
# research/V2_STALENESS_CORRECTIONS.md in the client repo), so this measures it.  "outer" is the
# same lag in DiLoCo outer steps: the sum of the dt of the updates in between.  Memory only, so
# a restart starts the window over.
POOL_LAG_WINDOW = 200
_POOL_LAG = {"recent": [], "dt": {}}


def _record_update_dt(step, dt):
    """Remember the outer-step fraction applied by the update that started at `step`."""
    hist = _POOL_LAG["dt"]
    step = int(step)
    # >= step: a reverted update re-uses its step number.
    for s in [s for s in hist if s >= step or s < step - 4 * CROWDGPT_MAX_STALE_STEPS]:
        del hist[s]
    hist[step] = float(dt)


def _pool_lag(base_step, step_before):
    """(updates, outer steps) between a pool's base weights and the update that applies it.
    Outer steps is None when the dt history does not reach back to base_step (after a restart)."""
    try:
        base, now = int(base_step), int(step_before)
    except (TypeError, ValueError):
        return None, None
    if base > now:
        return None, None
    hist = _POOL_LAG["dt"]
    steps = range(base, now)
    outer = sum(hist[s] for s in steps) if all(s in hist for s in steps) else None
    return now - base, outer


def _note_pool_lags(ready_pool_list, applied_ids, step_before, step_fraction, now=None):
    """Record the lag of each pool the update starting at `step_before` applied, then that
    update's dt.  Returns [(updates, outer), ...] for the log and the public event."""
    now = time.time() if now is None else now
    out = []
    for pr in ready_pool_list:
        if pr.get("pool_id") not in applied_ids: continue
        lag, outer = _pool_lag(pr.get("base_step"), step_before)
        if lag is None: continue
        act = pr.get("activated_at")
        _POOL_LAG["recent"].append({"updates": lag, "outer": outer,
                                    "ageS": (now - float(act)) if act is not None else None})
        out.append((lag, outer))
    del _POOL_LAG["recent"][:-POOL_LAG_WINDOW]
    _record_update_dt(step_before, step_fraction)
    return out


def _pool_lag_summary():
    """p50/p90/max of the last POOL_LAG_WINDOW pool lags, for /api/stats."""
    recent = list(_POOL_LAG["recent"])
    def dist(vals, nd):
        vals = sorted(v for v in vals if v is not None)
        if not vals: return None
        pick = lambda q: vals[min(len(vals) - 1, int(q * len(vals)))]
        return {"p50": round(pick(0.5), nd), "p90": round(pick(0.9), nd), "max": round(vals[-1], nd)}
    return {"pools": len(recent), "maxAllowed": CROWDGPT_MAX_STALE_STEPS,
            "updates": dist([r["updates"] for r in recent], 0),
            "outerSteps": dist([r["outer"] for r in recent], 3),
            "ageMinutes": dist([r["ageS"] / 60.0 for r in recent if r["ageS"] is not None], 1)}

# In online mode handle_checkpoints() would otherwise write 4 GB per update.
AGG_CHECKPOINT_EVERY = 10

# What an unmeasured round does with its deltas. "legacy" runs the geometric gate, which needs
# no model: a two-delta pool is compared member against member and a pair that agrees within
# 10% of the smaller norm is kept; anything that diverges more is discarded. That is the
# historical cross-check, and it stays in force when no replay evaluator is registered.
CROWDGPT_GATE_FALLBACK = "legacy"

# ---- what the clients should ship -------------------------------------------------
# Announced in every task payload (`crossCheck.targetDeltaCodec`, `targetSparseFrac`), so a
# fleet of volunteers does not each need CROWDGPT_DELTA_CODEC set on the machine. A dense bf16
# delta is 1.26 GB; at this density the same delta is ~48 MB, written once.
#
# 0.03125 = 1/32 is the density SparseLoCo actually measures, not a round number we picked.
# arXiv 2508.15706 Table 1 (512M, R=8, H=15) sweeps dyadic densities and the result is NOT
# monotone: 0.78% (1/128) gives loss 2.79 -- *worse* than dense DiLoCo's 2.76 -- while 3.12%
# (1/32) gives 2.70, better than dense, for 17.21 MB against 512.40 MB. Anything between those
# two (2%, say) was never evaluated, so the documented operating point is the one to ship.
#
# A client whose own env sets CROWDGPT_DELTA_CODEC keeps its value; "off" makes the fleet ship
# dense again.
CLIENT_CODEC = "sparse"
try:
    _sf_env = float(os.getenv("CROWDGPT_SPARSE_FRAC", "0.0625"))
    CLIENT_SPARSE_FRAC = _sf_env if (math.isfinite(_sf_env) and 0.0 < _sf_env <= 1.0) else 0.0625
except Exception:
    CLIENT_SPARSE_FRAC = 0.0625

# What the coordinator does with a delta that arrives DENSE while it is asking for sparse.
#
#   "reject"     answer 426. Right for a 100-client deployment on a 150 GB disk, and what the
#                2026-12-01 rollout did. Measured cost over 24 h: 176 refusals across 8 peers,
#                one of them retrying for twelve hours — every one of those was a full training
#                cycle discarded, and it is what left pools sitting at 1/2 and 1/3. The disk
#                budget it was protecting is not real here: 5.2 TB free.
#   "deprecated" accept it, aggregate it exactly like any other delta, and mark it deprecated:
#                recorded in the delta metadata, counted, published, logged. The peer's work
#                counts and the upgrade stays a nudge instead of a veto.
DENSE_DELTA_POLICY = (os.getenv("CROWDGPT_DENSE_DELTA_POLICY", "deprecated") or "deprecated").strip().lower()
if DENSE_DELTA_POLICY not in ("reject", "deprecated"): DENSE_DELTA_POLICY = "deprecated"

# Engram delta tail wire codec:
#   "q4"    4-bit per-128-block symmetric [-7, +7] with fp16 block scales (~792 B/row at d=1536,
#           3.88x smaller raw / ~2.2-3.8x smaller gzipped than bf16, cos ~0.994).
#   "bf16"  raw bfloat16 rows (3072 B/row, legacy format).
# Announced in `/fl/task` as `crossCheck.targetEngramCodec`. Clients <= 4.23 ignore it and keep
# sending bf16. With ENGRAM_CODEC_POLICY="prefer" (default) both q4 and bf16 are accepted so
# rolling upgrades never break; switch CROWDGPT_ENGRAM_CODEC_POLICY=reject once the fleet updates
# to refuse legacy bf16 engram senders with HTTP 426 (which triggers client auto-update).
CLIENT_ENGRAM_CODEC = (os.getenv("CROWDGPT_ENGRAM_CODEC", "q4") or "q4").strip().lower()
if CLIENT_ENGRAM_CODEC not in ("q4", "bf16"): CLIENT_ENGRAM_CODEC = "q4"
ENGRAM_CODEC_POLICY = (os.getenv("CROWDGPT_ENGRAM_CODEC_POLICY", "prefer") or "prefer").strip().lower()
if ENGRAM_CODEC_POLICY not in ("prefer", "reject"): ENGRAM_CODEC_POLICY = "prefer"

# ============ MODEL ============
def _is_v17_config(cfg: Optional[dict]) -> bool:
    if not cfg:
        return False
    arch = str(cfg.get("architecture") or "").strip()
    if arch:
        return arch == "CrowdV17"
    ver = str(cfg.get("modelVersion") or "").strip().lower()
    if ver == "v1.8" or ver.startswith("v1.8-"):
        return False
    return ver == "v1.7" or ver.startswith("v1.7-") or ("numCoreLayers" in cfg)


def _is_v18_config(cfg: Optional[dict]) -> bool:
    if not cfg:
        return False
    arch = str(cfg.get("architecture") or "").strip()
    if arch:
        return arch == "CrowdV18"
    ver = str(cfg.get("modelVersion") or "").strip().lower()
    return ver == "v1.8" or ver.startswith("v1.8-")


def _is_v17_family_config(cfg: Optional[dict]) -> bool:
    return _is_v17_config(cfg) or _is_v18_config(cfg)

MODEL_PRESETS = {
    "v1.6": {
        "vocabSize": 151669, "dim": 1536, "nLayers": 24, "nHeads": 16,
        "nKvHeads": 4, "headDim": 96, "maxSeqLen": 2048, "mlpHidden": 2560,
        "weightTying": True, "architecture": "SotaGPT",
        "features": {"groupedQueryAttention": True, "rotaryPositionEmbedding": True,
                     "swiGLU": True, "weightTying": True, "chunkedAttention": True},
    },
    "v1.7": {
        "modelVersion": "v1.7",
        "architecture": "CrowdV17",
        "vocabSize": 65536, "dim": 1536, "nLayers": 20,
        "numEntryLayers": 6, "numCoreLayers": 8, "numExitLayers": 6,
        "numLoops": 2, "maxLoops": 3, "effectiveLayers": 28,
        "nHeads": 16, "nKvHeads": 4, "headDim": 96,
        "maxSeqLen": 4096, "mlpHidden": 4352,
        "ropeTheta": 50000.0, "rmsNormEps": 1e-6,
        "qkNorm": True, "useLoopFilm": True, "useValueResidual": True,
        "useDeltanet": True, "deltanetFullEvery": 4, "deltanetChunkSize": 64,
        "mtpWeight": 0.2, "zLossWeight": 1e-4, "chunkedCeTokens": 1024,
        "engramBuckets": 683593, "engramDim": 512, "engramLayer": 2,
        "embShared": float(os.getenv("CROWDGPT_EMB_SHARED", "0.1")),
        "weightTying": True,
        "features": {
            "groupedQueryAttention": True, "rotaryPositionEmbedding": True,
            "swiGLU": True, "weightTying": True, "chunkedAttention": True,
            "gatedDeltaNet": True, "loopedTransformer": True,
            "multiTokenPrediction": True, "valueResidual": True,
            "engram23Gram": True,
        },
    },
    "v1.8": {
        "modelVersion": "v1.8",
        "architecture": "CrowdV18",
        "vocabSize": 65536, "dim": 1536, "nLayers": 20,
        "numEntryLayers": 6, "numCoreLayers": 8, "numExitLayers": 6,
        "numLoops": 2, "maxLoops": 2, "effectiveLayers": 28,
        "nHeads": 16, "nKvHeads": 4, "headDim": 96,
        "maxSeqLen": 4096,
        "mlpAct": "relu2", "mlpHidden": 6528,
        "mlpEntryWidths": [6528, 6528, 4864, 4864, 4864, 4864],
        "mlpCoreWidths": [8192, 8192, 8192, 8192, 8192, 8192, 8192, 8192],
        "mlpExitWidths": [4864, 4864, 4864, 4864, 6528, 6528],
        "ropeTheta": 50000.0, "rmsNormEps": 1e-6,
        "qkNorm": True, "useLoopFilm": True, "useValueResidual": True,
        "v0RmsNorm": True, "embScale": 1.0,
        "loopCore": True, "loopAnchors": True, "muddBoundaries": True,
        "attnGateHeadwise": True, "attnGateBias": 2.0,
        "useDeltanet": True, "deltanetFullEvery": 4, "deltanetChunkSize": 64,
        "deltanetBetaScale": 1.90, "deltanetS0Rank": 8, "deltanetS0MaxFrob": 2.2,
        "deltanetConv": 4, "deltanetConvSilu": True, "deltanetMomentum": True,
        "loopDistillWeight": 0.25, "mtpWeight": 0.0, "zLossWeight": 1e-4,
        "chunkedCeTokens": 1024,
        "engramBuckets": 683593, "engramDim": 512, "engramLayer": 2,
        "ctxEngram": True, "ctxEngramBias": -2.0, "engramMode": "2only", "engramN1Canon": True,
        "innerOptimizer": "normuon",
        "muonLrScale": 1.25 / 1.40, "muonWeightDecay": 0.03,
        "muonNsMode": "polar_express", "muonCautiousWd": True,
        "adamBeta2": 0.999,
        "embShared": float(os.getenv("CROWDGPT_EMB_SHARED", "0.1")),
        "weightTying": True,
        "features": {
            "groupedQueryAttention": True, "rotaryPositionEmbedding": True,
            "relu2CoreRealloc": True, "weightTying": True, "chunkedAttention": True,
            "gatedDeltaNetV18": True, "loopedTransformer": True,
            "muddBoundaries": True, "v0RmsNorm": True, "headwiseAttnGate": True,
            "loopSelfDistillation": True, "valueResidual": True,
            "contextGatedEngram2Only": True, "engramN1Canon": True,
            "norMuonPolarExpressCwd": True, "onlineMlaLookahead": True,
        },
    },
}
MODEL_CONFIG = dict(
    _BOOT_CANONICAL_OVERRIDE.model_config
    if _BOOT_CANONICAL_OVERRIDE is not None
    else MODEL_PRESETS[MODEL_VERSION]
)
LORA_CONFIG = {
    "FULL_RANK": MODEL_CONFIG["dim"],
    "RANK_TIERS": {"minimal": 32, "low": 64, "medium": 128, "high": 256,
                   "ultra": 512, "extreme": 1024, "max": 2048, "full": MODEL_CONFIG["dim"]},
    "DEFAULT_RANK": MODEL_CONFIG["dim"], "WEIGHT_BY_RANK": True, "LOG_EFFECTIVE_RANK": True,
}
_FALLBACK_CHUNKS_RAW = (os.getenv("CROWDGPT_FALLBACK_CHUNKS", "") or "").strip()
_DEFAULT_FALLBACK_CHUNKS = (
    int(_FALLBACK_CHUNKS_RAW) if _FALLBACK_CHUNKS_RAW.isdigit()
    else (0 if MODEL_VERSION != "v1.6" else 5659)
)
DATASET_CONFIG = {
    "repoId": DATASET_REPO_ID,
    # Offline fallback only when HF discovery, local chunks/, and cached dataset_info.json are all
    # unavailable. For v1.7+ (growing dataset), defaults to 0 so the server never fabricates guessed
    # chunk IDs unless CROWDGPT_FALLBACK_CHUNKS is explicitly configured; v1.6 keeps 5659 unchanged.
    "totalChunks": _DEFAULT_FALLBACK_CHUNKS,
    "subChunkMB": 10,
    "tokensPerSample": MODEL_CONFIG["maxSeqLen"] + 1,
    "tokenBytes": 2 if MODEL_VERSION != "v1.6" else 4,
}
# Periodic HF dataset refresh interval for growing datasets (default 30 min; 0 disables)
DATASET_REFRESH_INTERVAL_S = int(os.getenv("CROWDGPT_DATASET_REFRESH_S", "1800") or "1800")
AUX_DATASET_CONFIG = {
    "repoId": AUX_DATASET_REPO_ID,
    "poolProb": AUX_POOL_PROB,
    "powerSolo": POWER_SOLO_MATHMIX,
    "powerSoloMaxTokens": POWER_SOLO_MATHMIX_MAX_TOKENS,
}
# Admin-only custom datasets: user_id -> dataset assignment. A match is trained solo
# and gets its extra dataset spec in /fl/task datasetConfig.custom; no pool mixing.
CUSTOM_DATASET_ASSIGNMENTS = {}
CUSTOM_DATASET_LOCK = threading.Lock()


def _v17_effective_layers(cfg: dict) -> int:
    if cfg.get("effectiveLayers"):
        return int(cfg["effectiveLayers"])
    n_entry = int(cfg.get("numEntryLayers", 6))
    n_core = int(cfg.get("numCoreLayers", 8))
    n_exit = int(cfg.get("numExitLayers", 6))
    n_loops = max(1, int(cfg.get("numLoops", 2)))
    if cfg.get("maxLoops") is not None:
        n_loops = min(n_loops, max(1, int(cfg["maxLoops"])))
    return n_entry + n_core * n_loops + n_exit


def _v17_param_layout(cfg: dict):
    """Exact flat parameter walk matching HF CrowdV17ForCausalLM.core_named_parameters().

    Returns list of ``(offset, numel, kind, value)`` where:
      - ``kind == "rand"``     : N(0, 0.02)
      - ``kind == "res"``      : N(0, 0.02 / sqrt(2 * effective_layers))
      - ``kind == "eng_proj"`` : N(0, 0.01)  (gain 0.5 relative to 0.02)
      - ``kind == "const"``    : filled uniformly with ``value``
    """
    d = int(cfg["dim"])
    h = int(cfg.get("mlpHidden", 4352))
    hd = int(cfg["headDim"])
    nh = int(cfg["nHeads"])
    nkv = int(cfg["nKvHeads"])
    n_entry = int(cfg.get("numEntryLayers", 6))
    n_core = int(cfg.get("numCoreLayers", 8))
    n_exit = int(cfg.get("numExitLayers", 6))
    max_loops = int(cfg.get("maxLoops", 3))
    use_film = bool(cfg.get("useLoopFilm", True))
    use_vres = bool(cfg.get("useValueResidual", True))
    qk_norm = bool(cfg.get("qkNorm", True))
    use_dn = bool(cfg.get("useDeltanet", True))
    dn_every = int(cfg.get("deltanetFullEvery", 4))
    eng_buckets = int(cfg.get("engramBuckets", 683593))
    eng_dim = int(cfg.get("engramDim", 512))

    out = []
    off = 0

    def _add(n: int, kind: str, val: float = 0.0):
        nonlocal off
        out.append((off, n, kind, val))
        off += n

    # 1. embed_tokens.weight (strictly index 0 for wte momentum decoupling & embShared)
    _add(int(cfg["vocabSize"]) * d, "rand")

    def _add_block(is_core: bool, is_dn: bool, accept_vres: bool):
        if is_core and use_film:
            _add(max_loops * d, "const", 0.0)        # loop_film_attn
            _add(max_loops * d, "const", 0.0)        # loop_film_mlp
        if (not is_dn) and use_vres and accept_vres:
            _add(1, "const", 0.5)                    # v_res_alpha
        _add(d, "const", 1.0)                        # norm1.weight
        _add(d, "const", 1.0)                        # norm2.weight
        qkv_d = nh * hd
        if is_dn:
            _add(qkv_d * d, "rand")                  # deltanet.q_proj.weight
            _add(qkv_d * d, "rand")                  # deltanet.k_proj.weight
            _add(qkv_d * d, "rand")                  # deltanet.v_proj.weight
            _add(qkv_d * d, "rand")                  # deltanet.g_proj.weight
            _add(nh * d, "rand")                     # deltanet.alpha_proj.weight
            _add(nh, "const", 2.8)                   # deltanet.alpha_proj.bias
            _add(nh * d, "rand")                     # deltanet.beta_proj.weight
            _add(nh, "const", -1.6)                  # deltanet.beta_proj.bias
            _add(hd, "const", 1.0)                   # deltanet.o_norm.weight
            _add(d * qkv_d, "res")                   # deltanet.proj.weight
        else:
            _add(qkv_d * d, "rand")                  # q_proj.weight
            _add((nkv * hd) * d, "rand")             # k_proj.weight
            _add((nkv * hd) * d, "rand")             # v_proj.weight
            _add(d * qkv_d, "res")                   # o_proj.weight
            if qk_norm:
                _add(hd, "const", 1.0)               # q_norm.weight
                _add(hd, "const", 1.0)               # k_norm.weight
        _add(h * d, "rand")                          # gate_proj.weight
        _add(h * d, "rand")                          # up_proj.weight
        _add(d * h, "res")                           # down_proj.weight

    # 2. entry_blocks, core_blocks, exit_blocks
    for i in range(n_entry):
        _add_block(False, False, i > 0)
    for i in range(n_core):
        is_dn = use_dn and ((i + 1) % dn_every != 0)
        _add_block(True, is_dn, True)
    for _ in range(n_exit):
        _add_block(False, False, True)

    # 3. loop_cond
    _add(max_loops * d, "const", 0.0)                # loop_cond.loop_emb
    _add(max_loops, "const", 0.8)                    # loop_cond.loop_alpha
    _add(d, "const", 1.0)                            # loop_cond.loop_norm.weight

    # 4. final RMSNorm + optional untied lm_head (before mtp_head & engram, matching CrowdV17)
    _add(d, "const", 1.0)                            # norm.weight
    if not cfg.get("weightTying", True):
        _add(int(cfg["vocabSize"]) * d, "rand")      # untied lm_head.weight

    # 5. mtp_head (only registered when mtpWeight > 0, matching CrowdV17)
    if float(cfg.get("mtpWeight", 0.2) or 0.0) > 0.0:
        _add(d, "const", 1.0)                        # mtp_head.norm_h.weight
        _add(d, "const", 1.0)                        # mtp_head.norm_e.weight
        _add(d * (2 * d), "rand")                    # mtp_head.proj.weight
        _add(d, "const", 1.0)                        # mtp_head.out_norm.weight

    # 6. engram core projections (engram.table lives separately in engram_bf16)
    if eng_buckets > 0:
        _add(1, "const", 0.0)                        # engram.gate
        _add(eng_dim, "const", 1.0)                  # engram.norm.weight
        _add(d * eng_dim, "eng_proj", 0.5)           # engram.proj.weight (std=0.01)
    return out


def _v18_beta_bias_for_scale(beta_scale: float, base_bias: float = -1.6) -> float:
    s = float(beta_scale)
    if not math.isfinite(s) or s <= 0.0:
        raise ValueError(f"deltanetBetaScale must be a positive finite number, got {beta_scale!r}")
    p_target = (1.0 / (1.0 + math.exp(-float(base_bias)))) / s
    p_target = min(max(p_target, 1e-6), 1.0 - 1e-6)
    return math.log(p_target / (1.0 - p_target))


def _v18_resolve_widths(spec, n: int, default_w: int, default_tuple: tuple) -> list:
    if spec is None:
        if len(default_tuple) == n and default_w == 6528:
            ws = list(default_tuple)
        else:
            ws = [int(default_w)] * n
    elif isinstance(spec, (int, float)):
        ws = [int(spec)] * n
    else:
        ws = [int(v) for v in spec]
    if len(ws) != n:
        raise ValueError(f"Expected {n} MLP widths, got {len(ws)} ({ws!r})")
    if any(w <= 0 for w in ws):
        raise ValueError(f"MLP widths must be positive, got {ws!r}")
    return ws


def _v18_param_layout(cfg: dict):
    """Exact flat parameter walk matching ``CrowdV18.core_named_parameters()``."""
    d = int(cfg["dim"])
    default_h = int(cfg.get("mlpHidden", 6528))
    mlp_act = str(cfg.get("mlpAct", "relu2") or "relu2").strip().lower()
    hd = int(cfg["headDim"])
    nh = int(cfg["nHeads"])
    nkv = int(cfg["nKvHeads"])
    n_entry = int(cfg.get("numEntryLayers", 6))
    n_core = int(cfg.get("numCoreLayers", 8))
    n_exit = int(cfg.get("numExitLayers", 6))
    max_loops = max(1, int(cfg.get("maxLoops", 2)))
    num_loops = max(1, min(int(cfg.get("numLoops", 2)), max_loops))
    use_film = bool(cfg.get("useLoopFilm", True))
    use_vres = bool(cfg.get("useValueResidual", True))
    qk_norm = bool(cfg.get("qkNorm", True))
    loop_core = bool(cfg.get("loopCore", True))
    loop_anchors = bool(cfg.get("loopAnchors", True) and loop_core)
    mudd_boundaries = bool(cfg.get("muddBoundaries", True))
    attn_gate_hw = bool(cfg.get("attnGateHeadwise", True))
    attn_gate_bias = float(cfg.get("attnGateBias", 2.0))
    use_dn = bool(cfg.get("useDeltanet", True))
    dn_every = max(1, int(cfg.get("deltanetFullEvery", 4)))
    beta_scale = float(cfg.get("deltanetBetaScale", 1.90))
    b_init = _v18_beta_bias_for_scale(beta_scale, -1.6)
    s0_rank = int(cfg.get("deltanetS0Rank", 8))
    if s0_rank < 0 or (s0_rank > 0 and (s0_rank % 2) != 0):
        raise ValueError(f"deltanetS0Rank must be 0 or a positive even integer, got {s0_rank}")
    gdn_conv = int(cfg.get("deltanetConv", 4))
    gdn_momentum = bool(cfg.get("deltanetMomentum", True))
    eng_buckets = int(cfg.get("engramBuckets", 683593))
    eng_dim = int(cfg.get("engramDim", 512))
    vocab_size = int(cfg["vocabSize"])
    if vocab_size <= 0 or d <= 0 or hd <= 0 or nh <= 0 or nkv <= 0:
        raise ValueError(f"Invalid CrowdV18 geometry: vocabSize={vocab_size}, dim={d}, headDim={hd}, nHeads={nh}, nKvHeads={nkv}")
    if n_entry < 0 or n_core < 0 or n_exit < 0:
        raise ValueError(f"Invalid CrowdV18 layer counts: entry={n_entry}, core={n_core}, exit={n_exit}")
    if s0_rank > hd:
        raise ValueError(f"deltanetS0Rank ({s0_rank}) cannot exceed headDim ({hd})")
    if gdn_conv not in (0, 4):
        raise ValueError(f"deltanetConv must be 0 or 4, got {gdn_conv}")
    if eng_buckets < 0:
        raise ValueError(f"engramBuckets must be >= 0, got {eng_buckets}")
    if eng_buckets > 0 and eng_dim <= 0:
        raise ValueError(f"engramDim must be > 0 when engramBuckets={eng_buckets}")
    ctx_eng_bias = float(cfg.get("ctxEngramBias", -2.0))

    entry_ws = _v18_resolve_widths(cfg.get("mlpEntryWidths"), n_entry, default_h, (6528, 6528, 4864, 4864, 4864, 4864))
    core_ws = _v18_resolve_widths(cfg.get("mlpCoreWidths"), n_core, default_h, (8192,) * 8)
    exit_ws = _v18_resolve_widths(cfg.get("mlpExitWidths"), n_exit, default_h, (4864, 4864, 4864, 4864, 6528, 6528))

    out = []
    off = 0

    def _add(n: int, kind: str, val: float = 0.0):
        nonlocal off
        out.append((off, n, kind, val))
        off += n

    # 1. embed_tokens.weight (strictly index 0)
    _add(int(cfg["vocabSize"]) * d, "rand")

    def _add_block(is_core: bool, is_dn: bool, accept_vres: bool, h_mlp: int):
        # Direct nn.Parameter attributes on _v18_Block first:
        if is_core and use_film:
            _add(max_loops * d, "const", 0.0)        # loop_film_attn
            _add(max_loops * d, "const", 0.0)        # loop_film_mlp
        if (not is_dn) and use_vres and accept_vres:
            _add(max_loops if (is_core and loop_core) else 1, "const", 0.5)
        if (not is_dn) and attn_gate_hw:
            _add((max_loops * nh) if (is_core and loop_core) else nh, "const", attn_gate_bias)
        # Child modules on _v18_Block:
        _add(d, "const", 1.0)                        # norm1.weight
        _add(d, "const", 1.0)                        # norm2.weight
        qkv_d = nh * hd
        if is_dn:
            per_loop_ab = is_core and loop_core
            if per_loop_ab:
                for _ in range(max_loops):
                    _add(nh, "const", 2.8)           # ab_bias[lp, :nh]
                    _add(nh, "const", b_init)        # ab_bias[lp, nh:]
            if s0_rank > 0:
                m = s0_rank // 2
                s0_gain = (hd ** -0.5) / 0.02
                for _ in range(max_loops * nh):      # s0_a: [:m] ~ N(0, hd^-0.5), [m:] = 0
                    _add(m * hd, "scaled", s0_gain)
                    _add(m * hd, "const", 0.0)
                for _ in range(max_loops * nh):      # s0_b: [:m] = 0, [m:] ~ N(0, hd^-0.5)
                    _add(m * hd, "const", 0.0)
                    _add(m * hd, "scaled", s0_gain)
            if gdn_conv == 4:
                c_conv = 3 * qkv_d
                _add(c_conv, "const", 1.0)           # conv_w[0]
                _add(3 * c_conv, "const", 0.0)       # conv_w[1:4]
                _add(c_conv, "const", 0.0)           # conv_b
            if gdn_momentum:
                _add(max_loops * 2 * nh, "const", 0.0)  # mom_p
            _add(qkv_d * d, "rand")                  # deltanet.q_proj.weight
            _add(qkv_d * d, "rand")                  # deltanet.k_proj.weight
            _add(qkv_d * d, "rand")                  # deltanet.v_proj.weight
            _add(qkv_d * d, "rand")                  # deltanet.g_proj.weight
            _add(nh * d, "rand")                     # deltanet.alpha_proj.weight
            if not per_loop_ab:
                _add(nh, "const", 2.8)
            _add(nh * d, "rand")                     # deltanet.beta_proj.weight
            if not per_loop_ab:
                _add(nh, "const", b_init)
            _add(hd, "const", 1.0)                   # deltanet.o_norm.weight
            _add(d * qkv_d, "res")                   # deltanet.proj.weight
        else:
            _add(qkv_d * d, "rand")                  # q_proj.weight
            _add((nkv * hd) * d, "rand")             # k_proj.weight
            _add((nkv * hd) * d, "rand")             # v_proj.weight
            _add(d * qkv_d, "res")                   # o_proj.weight
            if qk_norm:
                _add(hd, "const", 1.0)               # q_norm.weight
                _add(hd, "const", 1.0)               # k_norm.weight
            if attn_gate_hw:
                _add(nh * d, "rand")                 # o_gate.weight
        if mlp_act == "relu2":
            _add(h_mlp * d, "rand")                  # up_proj.weight
            _add(d * h_mlp, "res")                   # down_proj.weight
        else:
            _add(h_mlp * d, "rand")                  # gate_proj.weight
            _add(h_mlp * d, "rand")                  # up_proj.weight
            _add(d * h_mlp, "res")                   # down_proj.weight

    # 2. entry_blocks, core_blocks, exit_blocks
    for i in range(n_entry):
        _add_block(False, False, i > 0, entry_ws[i])
    for i in range(n_core):
        is_dn = use_dn and ((i + 1) % dn_every != 0)
        _add_block(True, is_dn, True, core_ws[i])
    for i in range(n_exit):
        _add_block(False, False, True, exit_ws[i])

    # 3. loop_cond (+ loop_alpha_vec & scalar core anchors)
    _add(max_loops * d, "const", 0.0)                # loop_cond.loop_emb
    if loop_core and max_loops >= 2:
        _add((max_loops - 1) * d, "const", 0.8)      # loop_cond.loop_alpha_vec
    else:
        _add(max_loops, "const", 0.8)                # loop_cond.loop_alpha
    if loop_anchors:
        _add(n_core * max_loops, "const", 1.0)       # loop_cond.core_resid_lambda
        _add(n_core * max_loops, "const", 0.0)       # loop_cond.core_x0_lambda
    _add(d, "const", 1.0)                            # loop_cond.loop_norm.weight

    # 4. mudd_boundaries generators (L1..L{K-1} + PostCore)
    if mudd_boundaries:
        cur_j = 1
        mudd_js = []
        for lp in range(num_loops):
            if lp > 0:
                cur_j += 1
                mudd_js.append(cur_j)
            cur_j += n_core
        mudd_js.append(cur_j)
        w1_gain = (d ** -0.5) / 0.02
        for j_cnt in mudd_js:
            k_hid = max(16, 2 * j_cnt)
            _add(j_cnt, "const", 0.0)                # mudd.a
            _add(d, "const", 1.0)                    # mudd.norm.weight
            _add(k_hid * d, "scaled", w1_gain)       # mudd.w1.weight (std=d^-0.5)
            _add(j_cnt * k_hid, "const", 0.0)        # mudd.w2.weight (zero init)

    # 5. final norm + optional untied lm_head
    _add(d, "const", 1.0)                            # norm.weight
    if not cfg.get("weightTying", True):
        _add(int(cfg["vocabSize"]) * d, "rand")

    # 6. optional mtp_head
    if float(cfg.get("mtpWeight", 0.0) or 0.0) > 0.0:
        _add(d, "const", 1.0)
        _add(d, "const", 1.0)
        _add(d * (2 * d), "rand")
        _add(d, "const", 1.0)

    # 7. context-gated engram core params (engram.table lives separately)
    if eng_buckets > 0:
        _add(d, "const", 1.0)                        # engram.w_k
        _add(d, "const", 1.0)                        # engram.w_h
        _add(1, "const", ctx_eng_bias)               # engram.gate_bias (-2.0)
        _add(eng_dim, "const", 1.0)                  # engram.e_norm.weight
        _add(d * eng_dim, "scaled", (eng_dim ** -0.5) / 0.02)  # engram.k_proj.weight
        _add(d * eng_dim, "eng_proj", 0.5)           # engram.v_proj.weight (std=0.01)
    return out


def calculate_model_size(cfg: dict) -> int:
    if _is_v18_config(cfg):
        layout = _v18_param_layout(cfg)
        return (layout[-1][0] + layout[-1][1]) if layout else 0
    if _is_v17_config(cfg):
        layout = _v17_param_layout(cfg)
        return (layout[-1][0] + layout[-1][1]) if layout else 0
    size = cfg["vocabSize"] * cfg["dim"]
    for _ in range(cfg["nLayers"]):
        d = cfg["dim"]
        size += d * 2 + d * (cfg["nHeads"] * cfg["headDim"]) + d * (cfg["nKvHeads"] * cfg["headDim"]) * 2 + d * d + d * 2
        mlp_hidden = cfg.get("mlpHidden", 4 * d)
        size += d * mlp_hidden * 2 + mlp_hidden * d
    size += cfg["dim"] * 2
    if not cfg.get("weightTying", False): size += cfg["dim"] * cfg["vocabSize"]
    return size

MODEL_SIZE = (
    int(_BOOT_CANONICAL_OVERRIDE.model_size)
    if (_BOOT_CANONICAL_OVERRIDE is not None and int(getattr(_BOOT_CANONICAL_OVERRIDE, "model_size", 0) or 0) > 0)
    else calculate_model_size(MODEL_CONFIG)
)

USE_SPK3 = (
    bool(_BOOT_CANONICAL_OVERRIDE.use_spk3)
    if _BOOT_CANONICAL_OVERRIDE is not None
    else (MODEL_VERSION == "v1.7" and _env_bool("CROWDGPT_V17_SPK3", "0"))
)
if USE_SPK3:
    if MODEL_SIZE != spk3.MODEL or CLIENT_SPARSE_FRAC != 0.0625:
        raise ValueError("SPK3 requires the pinned v1.7 layout and 1/16 density")
    spk3.layout_bytes((o, n) for o, n, *_ in _v17_param_layout(MODEL_CONFIG) if n <= spk3.MAX_CONTROL_SIZE)
log.info(f"🧮 {MODEL_CONFIG['architecture']} ({MODEL_VERSION}) size: {MODEL_SIZE:,} params (~{MODEL_SIZE*4/1024/1024:.2f} MB FP32)")
ENG_NUM_BUCKETS = int(MODEL_CONFIG.get("engramBuckets", 227865))
ENG_DIM = int(MODEL_CONFIG.get("engramDim", MODEL_CONFIG["dim"]))
ENG_PARAMS = ENG_NUM_BUCKETS * ENG_DIM
log.info(f"🧠 Engram size: {ENG_PARAMS:,} params ({ENG_NUM_BUCKETS:,} x {ENG_DIM}, ~{ENG_PARAMS*4/1024/1024:.2f} MB FP32)")

# Fresh-run initialisation (PLAN.md §4): N(0,0.02) for every weight matrix, LayerNorm
# weight 1 / bias 0.  "flat" keeps the pre-v2 behaviour of drawing N(0,0.02) for *all*
# base parameters, LayerNorm included — that is what v1 actually ran with, and its
# ln1.weight started at rms 0.02 instead of 1.  Kept selectable so the two runs stay
# comparable; the documented init is the default.
INIT_MODE = (os.getenv("CROWDGPT_INIT_MODE", "ln_identity") or "ln_identity").strip().lower()
if INIT_MODE not in ("ln_identity", "flat"): INIT_MODE = "ln_identity"

def flat_ln_slices(cfg: dict):
    """(offset, numel, fill) of every constant-initialized norm/gate/bias slice in flat weights.

    For SotaGPT: LayerNorm weight=1.0 / bias=0.0 in client `named_parameters()` order.
    For CrowdV17: RMSNorm weights=1.0, zero-filled FiLM/loop_emb/engram.gate, plus exact
    constant biases/gates (`v_res_alpha=0.5`, `alpha_proj.bias=2.8`, `beta_proj.bias=-1.6`,
    `loop_alpha=0.8`).
    """
    if _is_v18_config(cfg):
        return [(off, n, val) for off, n, kind, val in _v18_param_layout(cfg) if kind == "const"]
    if _is_v17_config(cfg):
        return [(off, n, val) for off, n, kind, val in _v17_param_layout(cfg) if kind == "const"]
    d = cfg["dim"]; h = cfg.get("mlpHidden", 4 * d)
    hd = cfg["headDim"]; nh = cfg["nHeads"]; nkv = cfg["nKvHeads"]
    out = []
    off = cfg["vocabSize"] * d
    for _ in range(cfg["nLayers"]):
        out.append((off, d, 1.0)); off += d          # ln1.weight
        out.append((off, d, 0.0)); off += d          # ln1.bias
        off += d * nh * hd + d * nkv * hd * 2 + d * d
        out.append((off, d, 1.0)); off += d          # ln2.weight
        out.append((off, d, 0.0)); off += d          # ln2.bias
        off += d * h * 2 + h * d
    out.append((off, d, 1.0)); off += d              # ln.weight
    out.append((off, d, 0.0)); off += d              # ln.bias
    assert off == calculate_model_size(cfg), (off, calculate_model_size(cfg))
    return out


def flat_residual_out_slices(cfg: dict):
    """(offset, numel) of the projections that write back into the residual stream.

    Same walk as flat_ln_slices, returning attention out-proj (`wo` / `o_proj` / `deltanet.proj`)
    and MLP out-proj (`w3` / `down_proj`) scaled by `1/sqrt(2*effective_layers)`.
    """
    if _is_v18_config(cfg):
        return [(off, n) for off, n, kind, _ in _v18_param_layout(cfg) if kind == "res"]
    if _is_v17_config(cfg):
        return [(off, n) for off, n, kind, _ in _v17_param_layout(cfg) if kind == "res"]
    d = cfg["dim"]; h = cfg.get("mlpHidden", 4 * d)
    hd = cfg["headDim"]; nh = cfg["nHeads"]; nkv = cfg["nKvHeads"]
    out = []
    off = cfg["vocabSize"] * d
    for _ in range(cfg["nLayers"]):
        off += d + d                       # ln1.weight, ln1.bias
        off += d * nh * hd + d * nkv * hd * 2      # q, k, v
        out.append((off, d * d)); off += d * d     # o
        off += d + d                       # ln2.weight, ln2.bias
        off += d * h * 2                   # w1, w2
        out.append((off, h * d)); off += h * d     # w3
    # the walk stops before the final ln.weight/ln.bias, which flat_ln_slices covers
    assert off + 2 * d == calculate_model_size(cfg), (off, calculate_model_size(cfg))
    assert len(out) == 2 * cfg["nLayers"]
    return out


def flat_extra_scaled_slices(cfg: dict):
    """(offset, numel, gain) of non-residual projections with custom init std."""
    if _is_v18_config(cfg):
        return [(off, n, val) for off, n, kind, val in _v18_param_layout(cfg) if kind in ("eng_proj", "scaled")]
    if _is_v17_config(cfg):
        return [(off, n, val) for off, n, kind, val in _v17_param_layout(cfg) if kind == "eng_proj"]
    return []


def residual_init_gain(cfg: dict) -> float:
    """1/sqrt(2*effective_layers): the residual-output scale that keeps ||x|| flat across depth."""
    eff_layers = _v17_effective_layers(cfg) if _is_v17_family_config(cfg) else cfg["nLayers"]
    return 1.0 / math.sqrt(2.0 * max(1, eff_layers))


def expected_init_norm(cfg: dict, mode: Optional[str] = None) -> float:
    """‖W‖ a fresh run should report from its initialisation (G0)."""
    mode = (mode or INIT_MODE)
    total = calculate_model_size(cfg)
    if mode == "flat":
        return math.sqrt(4e-4 * total)
    slices = flat_ln_slices(cfg)
    const_n = sum(n for _o, n, _f in slices)
    const_sq = sum(n * (float(f) * float(f)) for _o, n, f in slices)
    var = 4e-4 * (total - const_n)
    if mode == "ln_identity":
        # the residual out-projections no longer carry the full 4e-4 variance
        g = residual_init_gain(cfg)
        scaled = sum(n for _o, n in flat_residual_out_slices(cfg))
        var += 4e-4 * (g * g - 1.0) * scaled
        for _o, n, eg in flat_extra_scaled_slices(cfg):
            var += 4e-4 * (eg * eg - 1.0) * n
    return math.sqrt(var + const_sq)


_WN_CACHE = {"step": None, "t": 0.0, "v": 0.0}
_WN_LOCK = threading.Lock()

def _weight_norm_for_stats(ttl_s: float = 120.0) -> float:
    """Cached ||global_weights|| for /api/stats.

    Computing it walks all ~657M parameters in float64 (seconds of CPU, GIL-heavy) and it
    raced with aggregation rewriting the tensor ("RuntimeError: unknown parameter type"
    -> HTTP 500 on /api/stats). Stats are display-only, so: recompute at most every
    `ttl_s` seconds, never while aggregating, never let an error escape, and serve the
    last good value otherwise.
    """
    c = _WN_CACHE
    now = time.time()
    if global_weights is None: return 0.0
    if c["step"] == global_step and now - c["t"] < ttl_s: return c["v"]
    if round_state.get("is_aggregating", False): return c["v"]
    if not _WN_LOCK.acquire(blocking=False): return c["v"]
    try:
        v = flat_norm(global_weights)
        c.update(step=global_step, t=now, v=v)
    except Exception as e:
        log.warning(f"weightNorm unavailable ({e}); serving last value")
        c["t"] = now - ttl_s + 15.0   # retry in ~15 s instead of on every request
    finally:
        _WN_LOCK.release()
    return c["v"]

def flat_norm(t, chunk: int = 10_000_000) -> float:
    """‖·‖ of a flat buffer accumulated in float64.

    ``Tensor.norm()`` accumulates the whole buffer in float32: at 657 M parameters it
    under-reports by ~12 % (519.4 instead of the true 581.7), which is enough to fail the
    G0 gate on a perfectly good initialisation. Chunked double accumulation matches
    ``t.double().norm()`` to ~1e-9 without materialising a second full-size copy.
    """
    flat = t.reshape(-1)
    total = float(flat.numel())
    if total == 0:
        return 0.0
    sq = 0.0
    for i in range(0, flat.numel(), chunk):
        c = flat[i:i + chunk].to(torch.float64)
        sq += float((c * c).sum())
    return math.sqrt(sq)


def build_init_weights(cfg: Optional[dict] = None, mode: Optional[str] = None):
    """The exact buffer a fresh run starts from (seeded, so it is reproducible)."""
    cfg = cfg or MODEL_CONFIG
    mode = (mode or INIT_MODE)
    total = calculate_model_size(cfg)
    torch.manual_seed(42)
    w = (torch.randn(total) * 0.02).float()
    if mode == "ln_identity":
        g = residual_init_gain(cfg)
        for off, n in flat_residual_out_slices(cfg):
            w[off:off + n] *= g
        for off, n, eg in flat_extra_scaled_slices(cfg):
            w[off:off + n] *= eg
        for off, n, fill in flat_ln_slices(cfg):
            w[off:off + n] = fill
    return w


# ============ MEMORY GUARDS ============
def _rss_mb() -> float:
    """Resident set size in MB — the number an OOM actually measures."""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass  # no /proc outside Linux (macOS dev machines); psutil covers it below
    if _HAS_PSUTIL:
        return psutil.Process().memory_info().rss / (1024.0 * 1024.0)
    return 0.0


def _trim_heap() -> float:
    """Return freed arenas to the OS instead of keeping them in the heap.

    A round boundary allocates and drops several full-model buffers: a delta read
    is ~1.3 GB raw plus ~1.3 GB converted plus a 2.5 GB fp32 view, and a
    checkpoint save is another 2.5 GB fp32. CPython frees them and glibc keeps the
    arena, so VmRSS ratchets a few GB per round while the live heap stays flat —
    which is how a 2.5 GB model walks into OOM after three rounds. malloc_trim(0)
    releases the free tops back to the kernel. Returns the RSS afterwards, in MB.
    """
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass
    return _memory_report("trim")


_RSS_MARK = 0.0


def _gc_trim() -> float:
    """Collect Python cycles and return freed glibc arenas to the OS."""
    gc.collect(); return _trim_heap()


def _drop_page_cache(path_or_fd, sync: bool = False) -> None:
    """Advise the Linux kernel to drop file pages from the page cache.

    In Docker/cgroup containers, file pages from multi-GB checkpoints, bf16
    snapshots, safetensors uploads, EMA files, and the outer-momentum memmap
    count toward cgroup `memory.current`. On Linux, `POSIX_FADV_DONTNEED`
    silently ignores dirty pages, so write paths pass ``sync=True`` to
    `fdatasync` before advising eviction.
    """
    fadvise = getattr(os, "posix_fadvise", None)
    dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
    fdatasync = getattr(os, "fdatasync", None) or getattr(os, "fsync", None)
    if fadvise is None or dontneed is None:
        return
    try:
        if isinstance(path_or_fd, int):
            if sync and fdatasync is not None:
                fdatasync(path_or_fd)
            fadvise(path_or_fd, 0, 0, dontneed)
            return
        mode = "r+b" if sync else "rb"
        try:
            _f = open(path_or_fd, mode)
        except OSError:
            _f = open(path_or_fd, "rb")
        with _f:
            fd = _f.fileno()
            if sync and fdatasync is not None:
                fdatasync(fd)
            fadvise(fd, 0, 0, dontneed)
    except Exception:
        pass


def _evict_memmap(mm_obj, path) -> None:
    """Flush a MAP_SHARED numpy memmap to disk, unmap its PTEs, and evict its page cache.

    Calling `posix_fadvise(DONTNEED)` alone does NOT release dirty or actively
    mapped `np.memmap` pages from Linux cgroup `memory.current` / VmRSS.
    Flushing (`msync`), then advising `MADV_DONTNEED` on the underlying
    `MAP_SHARED` mapping, then `fdatasync` + `POSIX_FADV_DONTNEED` returns the
    multi-GB backing pages to the OS while keeping the tensor handle valid.
    """
    mm_target = getattr(mm_obj, "_outer_mm", mm_obj) if mm_obj is not None else None
    if mm_target is not None:
        if hasattr(mm_target, "flush"):
            try:
                mm_target.flush()
            except Exception:
                pass
        try:
            import mmap as _mmap
            madv_dontneed = getattr(_mmap, "MADV_DONTNEED", None)
            backing = getattr(mm_target, "_mmap", None)
            if madv_dontneed is not None and backing is not None and hasattr(backing, "madvise"):
                backing.madvise(madv_dontneed)
        except Exception:
            pass
    if path is not None:
        _drop_page_cache(path, sync=True)


def _active_upload_bytes() -> int:
    """Buffered/in-flight bytes of chunked uploads that have not been finalised.

    Supports both legacy in-memory chunk lists (`chunks: [bytes, ...]`) and
    disk-backed chunked upload records (`chunks: int`, `bytes_received: int`).
    """
    total = 0
    for entry in list((globals().get("_active_uploads") or {}).values()):
        try:
            chunks = entry.get("chunks")
            if isinstance(chunks, (list, tuple)):
                total += sum(len(b) for b in chunks)
            else:
                total += int(entry.get("bytes_received", 0) or 0)
        except Exception:
            total += 0
    return total


def _memory_report(stage: str) -> float:
    """One line per round boundary: RSS, its delta, container headroom, and retainers."""
    global _RSS_MARK
    rss = _rss_mb()
    delta = rss - _RSS_MARK
    _RSS_MARK = rss
    uploads = globals().get("_active_uploads") or {}
    snaps = len(globals().get("_WEIGHT_SNAPSHOTS") or {})
    serving = (globals().get("_SERVING") or {}).get("n", 0)
    avail = _avail_mem_gb()
    log.info("📈 memory %s: RSS %.0f MB (delta %+.0f MB), avail=%.1f GB, uploads=%d buffered=%.0f MB, pools=%d, snaps=%d, serving=%d",
             stage, rss, delta, avail, len(uploads),
             _active_upload_bytes() / (1024.0 * 1024.0),
             len(globals().get("pools") or {}), snaps, serving)
    return rss


def _cgroup_avail_mem_gb() -> Optional[float]:
    """Return available RAM in GiB inside a Linux cgroup v2 or v1 container, or None."""
    cands = []
    # cgroup v2: walk from process cgroup path up to /sys/fs/cgroup
    try:
        v2_dirs = []
        if os.path.exists("/proc/self/cgroup"):
            with open("/proc/self/cgroup", "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split(":", 2)
                    if len(parts) == 3 and parts[0] == "0" and parts[1] == "":
                        rel = parts[2].lstrip("/")
                        cur = os.path.join("/sys/fs/cgroup", rel) if rel else "/sys/fs/cgroup"
                        while True:
                            v2_dirs.append(cur)
                            if os.path.normpath(cur) == "/sys/fs/cgroup":
                                break
                            parent = os.path.dirname(cur)
                            if parent == cur:
                                break
                            cur = parent
                        break
        if "/sys/fs/cgroup" not in v2_dirs and os.path.exists("/sys/fs/cgroup/memory.max"):
            v2_dirs.append("/sys/fs/cgroup")
        for d in v2_dirs:
            max_p = os.path.join(d, "memory.max")
            cur_p = os.path.join(d, "memory.current")
            if not (os.path.exists(max_p) and os.path.exists(cur_p)):
                continue
            raw_max = open(max_p, "r", encoding="utf-8").read().strip()
            if not raw_max or raw_max == "max":
                continue
            limit = int(raw_max)
            if limit <= 0 or limit >= (1 << 60):
                continue
            current = int(open(cur_p, "r", encoding="utf-8").read().strip())
            reclaimable = 0
            stat_p = os.path.join(d, "memory.stat")
            if os.path.exists(stat_p):
                with open(stat_p, "r", encoding="utf-8") as sf:
                    for sline in sf:
                        sp = sline.split()
                        if len(sp) == 2 and sp[0] == "inactive_file":
                            reclaimable = int(sp[1])
                            break
            used = max(0, current - reclaimable)
            cands.append(max(0.0, (limit - used) / (1024.0 ** 3)))
    except Exception:
        pass
    # cgroup v1 fallback
    try:
        lim_p = "/sys/fs/cgroup/memory/memory.limit_in_bytes"
        use_p = "/sys/fs/cgroup/memory/memory.usage_in_bytes"
        if os.path.exists(lim_p) and os.path.exists(use_p):
            limit = int(open(lim_p, "r", encoding="utf-8").read().strip())
            if 0 < limit < (1 << 60):
                usage = int(open(use_p, "r", encoding="utf-8").read().strip())
                reclaimable = 0
                stat_p = "/sys/fs/cgroup/memory/memory.stat"
                if os.path.exists(stat_p):
                    with open(stat_p, "r", encoding="utf-8") as sf:
                        stats = {}
                        for sline in sf:
                            sp = sline.split()
                            if len(sp) == 2:
                                stats[sp[0]] = int(sp[1])
                        reclaimable = stats.get("total_inactive_file", stats.get("inactive_file", 0))
                used = max(0, usage - reclaimable)
                cands.append(max(0.0, (limit - used) / (1024.0 ** 3)))
    except Exception:
        pass
    return min(cands) if cands else None


def _avail_mem_gb() -> float:
    """Available RAM in GiB, respecting host, Linux cgroup v1/v2, and CROWDGPT_MEM_LIMIT_GB."""
    cands = []
    if _HAS_PSUTIL:
        try:
            cands.append(psutil.virtual_memory().available / (1024.0 ** 3))
        except Exception:
            pass
    if not cands:
        try:
            with open('/proc/meminfo') as f:
                for line in f:
                    if line.startswith('MemAvailable:'):
                        cands.append(int(line.split()[1]) / (1024.0 * 1024.0))
                        break
        except Exception:
            pass
    cg = _cgroup_avail_mem_gb()
    if cg is not None:
        cands.append(cg)
    try:
        env_lim = float(os.getenv("CROWDGPT_MEM_LIMIT_GB", "0") or 0)
        if env_lim > 0:
            cands.append(max(0.0, env_lim - _rss_mb() / 1024.0))
    except Exception:
        pass
    return min(cands) if cands else 999.0

def _mem_guard(min_gb: float, context: str) -> bool:
    avail = _avail_mem_gb()
    if avail < min_gb:
        log.warning(f"⚠️ Memory guard: '{context}' needs ~{min_gb:.1f} GB, only {avail:.1f} GB free — SKIPPING")
        return False
    log.info(f"✅ Memory guard: '{context}' has {avail:.1f} GB free (need {min_gb:.1f} GB)")
    return True

# ============ QUANTIZATION ============
def float32_to_bf16_array(a): return torch.from_numpy(a.astype(np.float32)).to(torch.bfloat16).view(torch.uint16).numpy()
def float32_to_fp16_array(a): return np.clip(np.ascontiguousarray(a, dtype=np.float32), -65504.0, 65504.0).astype(np.float16).view(np.uint16)
def float32_to_fp8_array(a): return torch.from_numpy(a.astype(np.float32)).to(torch.float8_e4m3fn).view(torch.uint8).numpy()
def compress_weights_bf16(w): return float32_to_bf16_array(w).tobytes()
def compress_weights_fp16(w): return float32_to_fp16_array(w).tobytes()
def compress_weights_fp8(w): return float32_to_fp8_array(w).tobytes()

def _bytes_per_param(fmt: str) -> int:
    if fmt in ("bf16", "fp16"): return 2
    if fmt == "fp8": return 1
    if fmt == "fp32": return 4
    raise HTTPException(status_code=400, detail=f"Unsupported weight format: {fmt}")

def _decode_delta_chunk(buf: bytearray, fmt: str) -> torch.Tensor:
    if fmt == "fp8": return torch.frombuffer(buf, dtype=torch.uint8).view(torch.float8_e4m3fn).to(torch.float32)
    if fmt == "fp16": return torch.frombuffer(buf, dtype=torch.uint16).view(torch.float16).to(torch.float32)
    if fmt == "fp32": return torch.frombuffer(buf, dtype=torch.float32)
    return torch.frombuffer(buf, dtype=torch.uint16).view(torch.bfloat16).to(torch.float32)

def _encode_float32_to_bf16_bytes(t: torch.Tensor) -> bytes: return t.to(torch.bfloat16).view(torch.uint16).numpy().tobytes()

# ---- sparse (SPK1) delta container -------------------------------------------------
# The client's `crowd_sparse` sends top-k entries carrying GLOBAL indices into the flat
# server vector.  Storing them as-is is what makes a 100-client, 150 GB deployment fit:
# a dense bf16 delta is MODEL_SIZE * 2 = 1.26 GB, and the old path wrote it twice (a temp
# expansion, then the final copy) — 2.5 GB of disk per submission, per client.  At 2% of
# coordinates the same delta is ~79 MB, written once, and the aggregation scatters it with
# `index_add_` into the weights it already holds.
SPARSE_MAGIC = b"SPK1"
SPARSE_HEADER_BYTES = 12          # magic(4) + uint32 entry count + uint32 flat length
SPARSE_ENTRY_BYTES = 6            # uint32 index + bf16 value


def _encode_sparse_block(idx: torch.Tensor, vals: torch.Tensor, model_size: int) -> bytes:
    """Serialise (indices, values) back to the client's `SPK1` layout."""
    i = idx.detach().to("cpu", torch.int64).numpy().astype(np.uint32)
    v = vals.detach().to("cpu", torch.bfloat16).view(torch.int16).numpy().astype(np.uint16)
    return (SPARSE_MAGIC + struct.pack('<II', int(i.size), int(model_size))
            + i.tobytes() + v.tobytes())


def _dense_delta_to_spk1(path: str, model_size: int, frac: float):
    """Reduce a stored bf16 dense delta to the top `frac` of its coordinates.

    A peer that cannot ship sparse still gets its work counted, but the delta must arrive at
    the same density as the sparse path or the pool mean is biased: the L2 norm of a full
    bf16 delta is ~sqrt(1/frac) ≈ 5.7x that of a top-1/32 truncation, so a duo of one dense
    and one sparse peer would silently weight the dense one 5.7x, and any distance-based check
    comparing them is comparing two different scales.  Stripping restores that: every stored
    delta is a top-k at `CLIENT_SPARSE_FRAC`, whatever the client could send.

    Selection is on |value| and exactly `ceil(frac * model_size)` entries are kept — the same
    `Q(Top-k(e))` the client would have applied.  It is done on the bf16 BIT PATTERN: bf16 is
    sign-magnitude, so ordering the low 15 bits as an integer orders |x| exactly, which keeps
    the whole pass in uint16 (1.26 GB) instead of a 2.6 GB fp32 copy.

    NOTE there is no error feedback here: the client owns that state.  A dense peer therefore
    loses the coordinates it did not keep, once per round, which is strictly better than the
    delta being refused, and worse than the same peer shipping sparse.

    Returns ``(indices, values)`` ascending and unique, or None when the buffer cannot be
    allocated — the caller then keeps the dense delta instead of losing it.
    """
    k = max(1, int(math.ceil(frac * model_size)))
    if k >= model_size: return None
    need_gb = (model_size * 5 + k * 8) / (1024 ** 3)
    if not _mem_guard(need_gb, "dense delta -> top-k"):
        return None
    try:
        # Threshold pass on a working copy: `partition` reorders its input in place, so it must
        # not run on the array whose positions we are about to read back.
        mag = np.fromfile(path, dtype=np.uint16)
        if mag.size != model_size:
            log.warning(f"dense->top-k: {path} has {mag.size} values, expected {model_size}")
            return None
        mag &= np.uint16(0x7FFF)            # sign-magnitude: this orders |x| exactly
        probe = mag.copy()
        probe.partition(probe.size - k)      # in place, on the throwaway copy
        thr = probe[probe.size - k]
        del probe
        # Keep every strictly larger entry first; only break ties at `thr` by index so
        # bf16 ties in `wte` (early indices) cannot evict strictly larger block deltas.
        gt = np.flatnonzero(mag > thr)
        if gt.size < k:
            eq = np.flatnonzero(mag == thr)[:k - gt.size]
            keep = np.union1d(gt, eq)
        else:
            keep = gt[:k]
        del mag
        # Second read for the sign bits: the magnitude array above is masked, the values are not.
        bits = np.fromfile(path, dtype=np.uint16)
        idx = torch.from_numpy(keep.astype(np.int64))
        vals = torch.from_numpy(bits[keep].copy()).view(torch.bfloat16).to(torch.float32)
        return idx, vals
    except Exception as e:
        log.warning(f"⚠️ dense->top-k failed ({e}); keeping the dense delta")
        return None


def _canonical_sparse(idx: torch.Tensor, vals: torch.Tensor):
    """Sort by index and sum repeats → strictly ascending, duplicate-free.

    Done once, on the write path, so every later reader may assume order and uniqueness:
    the cross-check's `searchsorted` needs ascending, and the norm of the entry list then
    *is* the norm of the scattered vector.  Summing repeats matters for more than tidiness:
    `index_add_` adds them, so a peer that shipped one coordinate k times would otherwise
    pass a per-delta norm cap computed from the entry list while writing k× the value.

    Returns ``(idx, vals, was_already_canonical)``.
    """
    n = idx.numel()
    if n <= 1: return idx, vals, True
    if bool((idx[1:] > idx[:-1]).all()): return idx, vals, True
    order = torch.argsort(idx)
    i = idx[order]; v = vals[order]
    first = torch.ones(n, dtype=torch.bool); first[1:] = i[1:] != i[:-1]
    seg = torch.cumsum(first.to(torch.int64), 0) - 1
    i_u = i[first]
    v_u = torch.zeros(int(i_u.numel()), dtype=torch.float32).index_add_(0, seg, v)
    return i_u, v_u, False


def _write_engram_tail(out_f, engram_indices, engram_values, scale: float = 1.0) -> None:
    """The sparse-engram trailer every delta ends with. One implementation, so a delta
    written by the sparse path and one written by the dense path are byte-identical.

    ``scale`` is the norm-clip factor: a clipped delta has always clipped its engram rows
    by the same amount, so the two parts stay in proportion.
    """
    if engram_indices is not None and len(engram_indices) > 0:
        out_f.write(struct.pack('<I', len(engram_indices)))
        out_f.write(engram_indices.tobytes())
        ev = engram_values if scale == 1.0 else engram_values.float().mul(scale).to(engram_values.dtype)
        out_f.write(ev.contiguous().view(torch.uint16).numpy().tobytes())
    else:
        out_f.write(struct.pack('<I', 0))


_ENGRAM_IO_ROWS = 4096      # 4096 * 1536 * 4 B = 25 MB fp32 working set
_ENGRAM_BAND_BUCKETS = 8192 # 8192 * 1536 * 4 B = 50 MB fp32 band accumulator
ENGRAM_Q4_BLOCK = 128       # per-block symmetric 4-bit quantization group size
ENGRAM_Q4_LEVELS = 7        # signed levels in [-7, +7], stored as nibble (q + 8) in [1, 15]


def _engram_q4_row_bytes(dim: int) -> int:
    """Wire size in bytes of one row-major q4 engram row of width ``dim``."""
    if dim <= 0:
        raise ValueError(f"Invalid engram dim: {dim}")
    n_blocks = (dim + ENGRAM_Q4_BLOCK - 1) // ENGRAM_Q4_BLOCK
    packed_bytes = (dim + 1) // 2
    return n_blocks * 2 + packed_bytes


def _encode_engram_q4_rows(rows_f32: torch.Tensor) -> bytes:
    """Encode ``(n_rows, dim)`` float32 engram deltas into row-major q4 bytes.

    Each row is ``n_blocks`` little-endian float16 scales followed by ``(dim + 1) // 2``
    packed uint8 nibble bytes (low nibble = even column, high nibble = odd column,
    ``nibble = q + 8`` for ``q in [-7, +7]``). Row-major layout lets the coordinator
    stream-decode bounded ``_ENGRAM_IO_ROWS`` chunks directly to disk.
    """
    t = rows_f32 if isinstance(rows_f32, torch.Tensor) else torch.as_tensor(rows_f32)
    if t.ndim != 2:
        raise ValueError(f"Expected 2D tensor, got shape {tuple(t.shape)}")
    n_rows, dim = int(t.shape[0]), int(t.shape[1])
    row_bytes = _engram_q4_row_bytes(dim)
    if n_rows == 0:
        return b""
    n_blocks = (dim + ENGRAM_Q4_BLOCK - 1) // ENGRAM_Q4_BLOCK
    pad_dim = n_blocks * ENGRAM_Q4_BLOCK
    out = np.empty((n_rows, row_bytes), dtype=np.uint8)
    for start in range(0, n_rows, _ENGRAM_IO_ROWS):
        end = min(n_rows, start + _ENGRAM_IO_ROWS)
        blk = t[start:end].detach().to(device="cpu", dtype=torch.float32)
        m = end - start
        if pad_dim > dim:
            padded = torch.zeros((m, pad_dim), dtype=torch.float32)
            padded[:, :dim] = blk
        else:
            padded = blk
        grouped = padded.view(m, n_blocks, ENGRAM_Q4_BLOCK)
        max_abs = grouped.abs().amax(dim=2)
        scales_f16 = (max_abs / float(ENGRAM_Q4_LEVELS)).clamp(max=65504.0).to(torch.float16)
        scales_eff = scales_f16.float()
        inv = torch.where(scales_eff > 0.0, 1.0 / scales_eff.clamp_min(1e-30), torch.zeros_like(scales_eff))
        if dim == pad_dim:
            q = torch.round(grouped * inv.unsqueeze(2)).clamp(-ENGRAM_Q4_LEVELS, ENGRAM_Q4_LEVELS).view(m, dim)
        else:
            inv_col = inv.repeat_interleave(ENGRAM_Q4_BLOCK, dim=1)[:, :dim]
            q = torch.round(blk * inv_col).clamp(-ENGRAM_Q4_LEVELS, ENGRAM_Q4_LEVELS)
        u = (q.to(torch.int16) + 8).to(torch.uint8)
        if dim % 2 == 1:
            u_pad = torch.full((m, dim + 1), 8, dtype=torch.uint8)
            u_pad[:, :dim] = u
            u = u_pad
        packed = (u[:, 0::2] | (u[:, 1::2] << 4)).numpy()
        scale_bytes = scales_f16.numpy().astype("<f2", copy=False).view(np.uint8).reshape(m, n_blocks * 2)
        out[start:end, :n_blocks * 2] = scale_bytes
        out[start:end, n_blocks * 2:] = packed
    return out.tobytes()


def _decode_engram_q4_rows(raw_bytes, n_rows: int, dim: int) -> torch.Tensor:
    """Decode ``n_rows`` row-major q4 engram rows of width ``dim`` into float32."""
    if n_rows < 0:
        raise ValueError(f"Invalid n_rows: {n_rows}")
    row_bytes = _engram_q4_row_bytes(dim)
    if n_rows == 0:
        if len(raw_bytes) != 0:
            raise ValueError(f"Expected 0 bytes for 0 rows, got {len(raw_bytes)}")
        return torch.empty((0, dim), dtype=torch.float32)
    expected = n_rows * row_bytes
    if len(raw_bytes) != expected:
        raise ValueError(f"Expected {expected} q4 bytes for {n_rows}x{dim}, got {len(raw_bytes)}")
    n_blocks = (dim + ENGRAM_Q4_BLOCK - 1) // ENGRAM_Q4_BLOCK
    packed_bytes = (dim + 1) // 2
    scale_len = n_blocks * 2
    mat = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(n_rows, row_bytes)
    scales_np = np.ascontiguousarray(mat[:, :scale_len]).view("<f2").astype(np.float32)
    if bool((scales_np < 0.0).any()):
        raise ValueError("Negative q4 engram block scale")
    packed = torch.from_numpy(np.array(mat[:, scale_len:], dtype=np.uint8, copy=True))
    low = (packed & 0x0F).to(torch.int16) - 8
    high = ((packed >> 4) & 0x0F).to(torch.int16) - 8
    q = torch.stack((low, high), dim=2).reshape(n_rows, packed_bytes * 2)[:, :dim].clamp_(
        -ENGRAM_Q4_LEVELS, ENGRAM_Q4_LEVELS
    ).float()
    scales_t = torch.from_numpy(scales_np)
    if dim % ENGRAM_Q4_BLOCK == 0:
        q.view(n_rows, n_blocks, ENGRAM_Q4_BLOCK).mul_(scales_t.unsqueeze(2))
    else:
        q.mul_(scales_t.repeat_interleave(ENGRAM_Q4_BLOCK, dim=1)[:, :dim])
    return q


def _write_engram_tail_from_file(out_f, engram_indices, val_path: Optional[str], dim: int, scale: float = 1.0) -> None:
    """Stream validated bf16 engram rows from ``val_path`` into ``out_f`` in bounded chunks."""
    if engram_indices is None or len(engram_indices) == 0 or not val_path:
        out_f.write(struct.pack('<I', 0))
        return
    n_rows = len(engram_indices)
    out_f.write(struct.pack('<I', n_rows))
    out_f.write(np.asarray(engram_indices, dtype=np.uint32).tobytes())
    row_bytes = dim * 2
    chunk_bytes = _ENGRAM_IO_ROWS * row_bytes
    with open(val_path, 'rb') as in_f:
        if scale == 1.0:
            rem = n_rows * row_bytes
            while rem > 0:
                buf = in_f.read(min(chunk_bytes, rem))
                if not buf:
                    break
                out_f.write(buf)
                rem -= len(buf)
        else:
            done = 0
            while done < n_rows:
                take = min(_ENGRAM_IO_ROWS, n_rows - done)
                raw = in_f.read(take * row_bytes)
                if len(raw) < take * row_bytes:
                    raise RuntimeError("Short read from temp engram file")
                t = torch.frombuffer(bytearray(raw), dtype=torch.uint16).view(torch.bfloat16).reshape(take, dim).float()
                t.mul_(scale)
                out_f.write(t.to(torch.bfloat16).contiguous().view(torch.uint16).numpy().tobytes())
                del t
                done += take


def _read_engram_tail_header(f, tail_offset: int, dim: int, num_buckets: int):
    """Read only the tiny uint32 index header (<= 0.9 MB) of a delta's engram tail."""
    f.seek(tail_offset)
    hdr = f.read(4)
    if len(hdr) < 4:
        return None, 0
    eng_count = struct.unpack('<I', hdr)[0]
    if eng_count <= 0:
        return None, 0
    idx_bytes = f.read(eng_count * 4)
    if len(idx_bytes) < eng_count * 4:
        return None, 0
    val_off = tail_offset + 4 + eng_count * 4
    f.seek(0, os.SEEK_END)
    if f.tell() < val_off + eng_count * dim * 2:
        return None, 0
    eng_idx = np.frombuffer(idx_bytes, dtype=np.uint32).copy()
    return eng_idx, val_off


def _accumulate_engram_band(f, val_off: int, src_idx: np.ndarray, band: np.ndarray,
                            dim: int, acc: torch.Tensor, w_acc: np.ndarray,
                            eff_acc: Optional[np.ndarray], weight: float, eff: float,
                            row_lim: Optional[float] = None) -> None:
    """Stream matching rows from one delta file into the current sorted bucket band (<= 25 MB temp)."""
    pos = np.searchsorted(band, src_idx)
    in_range = pos < len(band)
    matched = np.flatnonzero(in_range)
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
        # Coalesce disk reads within one _ENGRAM_IO_ROWS window (<= 12.6 MB bf16 raw)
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
        if row_lim is not None:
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
            rscale = torch.clamp(row_lim / rn.clamp_min(1e-12), max=1.0)
            vals.mul_(rscale.unsqueeze(1))
            del rn, rscale
        if eff != 1.0:
            vals.mul_(eff)
        acc.index_add_(0, torch.from_numpy(sub_dst.astype(np.int64)), vals)
        np.add.at(w_acc, sub_dst, weight)
        if eff_acc is not None:
            np.add.at(eff_acc, sub_dst, eff)
        del vals
        k = k2


def _merge_engram_tails_streaming(fds, dfs, weights, dim: int, num_buckets: int, out_f) -> int:
    """Merge sparse engram tails across a pool in bounded bucket bands (~55 MB peak RAM)."""
    sources = []
    idx_parts = []
    for f, df, w in zip(fds, dfs, weights):
        tail_off = df.base_offset + getattr(df, "base_bytes", MODEL_SIZE * 2)
        eng_idx, val_off = _read_engram_tail_header(f, tail_off, dim, num_buckets)
        if eng_idx is None or eng_idx.size == 0:
            continue
        sources.append((f, val_off, eng_idx, float(w)))
        idx_parts.append(eng_idx)
    if not idx_parts:
        out_f.write(struct.pack('<I', 0))
        return 0
    union_idx = np.unique(np.concatenate(idx_parts))
    del idx_parts
    out_f.write(struct.pack('<I', len(union_idx)))
    out_f.write(union_idx.astype(np.uint32).tobytes())
    for b0 in range(0, len(union_idx), _ENGRAM_BAND_BUCKETS):
        band = union_idx[b0:b0 + _ENGRAM_BAND_BUCKETS]
        acc = torch.zeros((len(band), dim), dtype=torch.float32)
        wsum = np.zeros(len(band), dtype=np.float64)
        for f, val_off, eng_idx, w in sources:
            _accumulate_engram_band(f, val_off, eng_idx, band, dim, acc, wsum, None, w, w, row_lim=None)
        inv = np.where(wsum > 0.0, 1.0 / np.where(wsum > 0.0, wsum, 1.0), 1.0).astype(np.float32)
        acc.mul_(torch.from_numpy(inv).unsqueeze(1))
        out_f.write(acc.to(torch.bfloat16).contiguous().view(torch.uint16).numpy().tobytes())
        del acc, wsum, inv
    return int(len(union_idx))


def _apply_engram_tails_streaming(delta_specs, dim: int, num_buckets: int, row_lim: float,
                                  lr: float, ftw: float, target_engram: torch.Tensor) -> int:
    """Apply validated engram tails directly into ``target_engram`` in bounded bands (~65 MB peak)."""
    sources = []
    idx_parts = []
    fds = []
    try:
        for path, df, weight, eff in delta_specs:
            if weight <= 0:
                continue
            try:
                f = open(path, 'rb')
                fds.append(f)
                tail_off = df.base_offset + getattr(df, "base_bytes", MODEL_SIZE * 2)
                eng_idx, val_off = _read_engram_tail_header(f, tail_off, dim, num_buckets)
                if eng_idx is None or eng_idx.size == 0:
                    continue
                valid_mask = eng_idx < num_buckets
                if not bool(valid_mask.all()):
                    eng_idx_valid = eng_idx[valid_mask]
                else:
                    eng_idx_valid = eng_idx
                if eng_idx_valid.size == 0:
                    continue
                sources.append((f, val_off, eng_idx, float(weight), float(eff)))
                idx_parts.append(eng_idx_valid)
            except Exception as e:
                log.error(f"Failed to open engram tail {path}: {e}")
        if not idx_parts:
            return 0
        union_idx = np.unique(np.concatenate(idx_parts))
        del idx_parts
        log.info(f"🧠 Updating {len(union_idx)} engram buckets")
        eng_2d = target_engram.view(num_buckets, dim)
        # Fast single-pass sequential path: client engram tails are ordered by row update
        # magnitude (not bucket index), so the banded path below re-reads every unsorted
        # delta tail once per 8,192-bucket band (~25x disk I/O amplification). Whenever
        # ftw <= 0 or every source alone satisfies weight >= ftw (all 1-5 peer pools at the
        # default ftw=0.2), trust[b] == 1.0 identically for every bucket with >=1 finite row,
        # so each file can be streamed once sequentially in bounded _ENGRAM_IO_ROWS chunks.
        if ftw <= 0.0 or all(w >= ftw for _, _, _, w, _ in sources):
            row_bytes = dim * 2
            for f, val_off, eng_idx, _weight, eff in sources:
                scale = float(lr) * float(eff)
                if scale == 0.0:
                    continue
                n_rows = int(eng_idx.size)
                f.seek(val_off)
                for r0 in range(0, n_rows, _ENGRAM_IO_ROWS):
                    take = min(_ENGRAM_IO_ROWS, n_rows - r0)
                    raw = f.read(take * row_bytes)
                    if len(raw) < take * row_bytes:
                        break
                    sub_idx = eng_idx[r0:r0 + take]
                    in_bounds = sub_idx < num_buckets
                    if not bool(in_bounds.any()):
                        continue
                    vals = torch.frombuffer(bytearray(raw), dtype=torch.uint16).view(torch.bfloat16).reshape(take, dim).float()
                    del raw
                    if not bool(in_bounds.all()):
                        vals = vals[torch.from_numpy(in_bounds)]
                        sub_idx = sub_idx[in_bounds]
                    if row_lim is not None:
                        rn = vals.norm(dim=1)
                        ok = torch.isfinite(rn)
                        if not bool(ok.all()):
                            ok_np = ok.numpy()
                            vals = vals[ok]
                            rn = rn[ok]
                            sub_idx = sub_idx[ok_np]
                        if vals.numel() == 0:
                            continue
                        rscale = torch.clamp(row_lim / rn.clamp_min(1e-12), max=1.0)
                        vals.mul_(rscale.unsqueeze(1))
                        del rn, rscale
                    else:
                        ok = torch.isfinite(vals).all(dim=1)
                        if not bool(ok.all()):
                            vals = vals[ok]
                            sub_idx = sub_idx[ok.numpy()]
                        if vals.numel() == 0:
                            continue
                    if scale != 1.0:
                        vals.mul_(scale)
                    eng_2d.index_add_(0, torch.from_numpy(sub_idx.astype(np.int64)), vals)
                    del vals
            return int(len(union_idx))
        for b0 in range(0, len(union_idx), _ENGRAM_BAND_BUCKETS):
            band = union_idx[b0:b0 + _ENGRAM_BAND_BUCKETS]
            vs = torch.zeros((len(band), dim), dtype=torch.float32)
            ws = np.zeros(len(band), dtype=np.float64)
            weff = np.zeros(len(band), dtype=np.float64)
            for f, val_off, eng_idx, weight, eff in sources:
                _accumulate_engram_band(f, val_off, eng_idx, band, dim, vs, ws, weff, weight, eff, row_lim=row_lim)
            active = weff > 0.0
            if bool(active.any()):
                if ftw > 0:
                    trust = np.minimum(1.0, ws / ftw)
                else:
                    trust = np.ones_like(ws)
                scale = np.where(active, lr * trust, 0.0).astype(np.float32)
                vs.mul_(torch.from_numpy(scale).unsqueeze(1))
                eng_2d.index_add_(0, torch.from_numpy(band.astype(np.int64)), vs)
            del vs, ws, weff
        return int(len(union_idx))
    finally:
        for f in fds:
            try:
                f.close()
            except Exception:
                pass

# ============ DISK-BASED DELTA STORAGE ============
def save_delta_to_disk(client_ip, delta, engram_indices, engram_values, metadata):
    ts = int(time.time() * 1000)
    safe_ip = client_ip.replace(".", "_").replace(":", "_")
    fname = DELTA_TEMP_DIR / f"delta_{safe_ip}_{ts}.bin"
    with open(fname, 'wb') as f:
        meta_bytes = json.dumps(metadata).encode('utf-8')
        f.write(struct.pack('<I', len(meta_bytes))); f.write(meta_bytes)
        chunk_size = 10_000_000
        for i in range(0, MODEL_SIZE, chunk_size):
            chunk = delta[i:i + chunk_size].cpu().view(torch.uint16).numpy()
            f.write(chunk.tobytes())
        if engram_indices is not None and len(engram_indices) > 0:
            f.write(struct.pack('<I', len(engram_indices)))
            f.write(engram_indices.tobytes())
            f.write(engram_values.cpu().view(torch.uint16).numpy().tobytes())
        else:
            f.write(struct.pack('<I', 0))
    return str(fname)

def load_delta_from_disk(filepath):
    with open(filepath, 'rb') as f:
        meta_len = struct.unpack('<I', f.read(4))[0]
        metadata = json.loads(f.read(meta_len).decode('utf-8'))
        delta = torch.zeros(MODEL_SIZE, dtype=torch.bfloat16)
        chunk_size = 10_000_000
        offset = 0; bytes_per_param = 2
        while offset < MODEL_SIZE:
            read_params = min(chunk_size, MODEL_SIZE - offset)
            chunk_bytes = f.read(read_params * bytes_per_param)
            if not chunk_bytes: break
            buf = bytearray(chunk_bytes)
            chunk_t = torch.frombuffer(buf, dtype=torch.uint16).view(torch.bfloat16).clone()
            delta[offset:offset + read_params] = chunk_t
            offset += read_params
        eng_count = struct.unpack('<I', f.read(4))[0]
        if eng_count > 0:
            _eng_dim = int(MODEL_CONFIG.get("engramDim", MODEL_CONFIG["dim"]))
            idx_bytes = f.read(eng_count * 4)
            val_bytes = f.read(eng_count * _eng_dim * 2)
            engram_indices = np.frombuffer(bytearray(idx_bytes), dtype=np.uint32)
            val_buf = bytearray(val_bytes)
            engram_values = torch.frombuffer(val_buf, dtype=torch.uint16).view(torch.bfloat16).reshape(-1, _eng_dim).clone()
        else:
            engram_indices = None; engram_values = None
    return metadata, delta, engram_indices, engram_values

def _client_ip_for(client_key: str) -> str:
    """Best-effort source IP for a client key.
    Falls back to the `ip:` prefix when client_hardware has been GC'd."""
    if client_key.startswith("ip:"):
        return client_key[3:]
    hw = client_hardware.get(client_key)
    return (hw.get("client_ip") if hw else "") or ""


def _pool_contains_same_actor(pool: dict, client_key: str) -> bool:
    """True if adding client_key to this pool would let one actor
    (same user UUID, OR same source IP) occupy two or more slots.

    One actor filling a pool defeats the mandatory cross-check: they
    can submit N colluding or identical deltas and pass verification.
    Applies to both logged-in clients (same UUID across devices) and
    anonymous clients (same IP across 'identities')."""
    my_uid = _user_id_from_key(client_key)
    my_ip  = _client_ip_for(client_key)
    for c in pool.get("clients", []):
        if c == client_key:
            continue
        if my_uid and _user_id_from_key(c) == my_uid:
            return True
        if my_ip and _client_ip_for(c) == my_ip:
            return True
    return False

# ============ GLOBAL STATE ============
db = {"tasks": {}, "pendingSubmissions": {}, "shardMeta": {}}
active_clients: Dict[str, float] = {}
blacklisted_subnets: Dict[str, float] = {}
byzantine_flag_counts: Dict[str, int] = {}
_subnet_ban_lock = threading.Lock()


def _snapshot_byzantine_flag_counts() -> dict:
    _lock = globals().get("_subnet_ban_lock")
    if _lock is not None:
        with _lock:
            return dict(byzantine_flag_counts)
    return dict(byzantine_flag_counts)
client_hardware: Dict[str, dict] = {}
banned_users: Dict[str, dict] = {}
banned_client_keys: Dict[str, float] = {}

global_weights: Optional[torch.Tensor] = None
global_engram_weights: Optional[torch.Tensor] = None
global_step = 0
# Immutable bf16 copy of the resident weights, republished after each aggregation.
# /fl/task used to serialise 8 MB chunks of the live fp32 tensor while aggregation mutated it
# in place with add_: a download spanning an update stitched two checkpoints into one client's
# base, so two members of a pool trained from different mosaics and their deltas were unrelated.
_WEIGHT_SNAPSHOT = {"model": None, "engram": None, "model_path": None, "engram_path": None, "step": None, "refs": 0, "evicted": False}
_WEIGHT_SNAPSHOTS: Dict[int, dict] = {}
SNAPSHOT_DIR = CHECKPOINT_DIR / "snapshots"
# Default 1 preserves minimal disk footprint; disk-backed snapshots use ~0 MB anonymous RAM
# even when many slow clients stream overlapping steps simultaneously.
SNAPSHOT_RING_MAX = max(1, int(os.getenv("CROWDGPT_SNAPSHOT_RING", "1")))
_LAST_SAVED_STEP: Optional[int] = None
_STREAM_STEP: Dict[str, int] = {}
global_stats = {"totalTokens": 0, "totalSteps": 0, "lastLoss": 0.0, "lossHistory": []}
lora_stats = {"total_submissions": 0, "rank_distribution": {}, "avg_effective_rank": 0, "last_update": None}

dataset_info = {
    "repoId": DATASET_CONFIG["repoId"], "totalChunks": 0, "validChunkIndices": [],
    "subChunkBytes": DATASET_CONFIG["subChunkMB"] * 1024 * 1024,
    "initialized": False, "lastChecked": None,
}
data_position = {"currentChunkIdx": 0, "epoch": 0, "totalSamplesSeen": 0,
    "permutation": [], "permutationPos": 0, "consumed_through_pos": -1}
current_data_shard = {"chunkIdx": 0, "assignedClients": [], "shardId": None,
    "createdAt": None, "round": None, "consumed": False}
dataset_stats = {"totalShardsProcessed": 0, "epochsCompleted": 0, "samplesProcessed": 0, "lastUpdate": None}
aux_dataset_info = {
    "repoId": AUX_DATASET_CONFIG["repoId"], "totalChunks": 0, "validChunkIndices": [],
    "initialized": False, "lastChecked": None,
}
aux_data_position = {"currentChunkIdx": 0, "epoch": 0,
    "permutation": [], "permutationPos": 0, "consumed_through_pos": -1}
aux_dataset_stats = {"totalShardsProcessed": 0, "epochsCompleted": 0, "totalTokensTrained": 0, "lastUpdate": None}

round_state = {"current_round": 1, "round_start_time": time.time(), "round_duration_hours": 4.0,
    "participating_clients": {}, "aggregations_this_round": 0,
    "last_aggregation_time": 0, "pending_deltas": [], "is_aggregating": False, "force_end_at": None}

# ============ DURABLE STATE ADAPTER (P1.1) ============
# The HTTP layer keeps its fast in-memory view.  Every mutation that matters
# after a restart is mirrored here; boot reconstructs the in-memory view from
# SQLite instead of starting a fresh round with empty pools.
def _orch():
    return ORCH

def _persist_round_state(state: str = "open"):
    if ORCH is None: return
    try:
        with shard_lock:
            ORCH.scheduling.save_round(
                round_state["current_round"], state=state,
                started_at=round_state["round_start_time"],
                duration_hours=round_state["round_duration_hours"],
                last_aggregation_at=round_state.get("last_aggregation_time", 0.0),
                force_end_at=round_state.get("force_end_at"),
                global_step=global_step,
                participating=dict(round_state.get("participating_clients", {})),
            )
    except Exception as e:
        log.warning(f"⚠️ round state persist failed: {e}")

def _persist_pool_created(pool: dict):
    if ORCH is None: return
    try:
        ORCH.scheduling.create_pool(pool["pool_id"], pool.get("round", round_state["current_round"]),
                                    pool["clients"][0], hardware_sig=pool.get("hardware_sig", ()),
                                    status=pool.get("status", "forming"),
                                    created_at=pool.get("created_at"))
        for i, c in enumerate(pool.get("clients", [])[1:], start=1):
            ORCH.scheduling.join_pool(pool["pool_id"], c, i)
        if pool.get("power") or pool.get("adaptive_solo"):
            ORCH.scheduling.set_pool_status(
                pool["pool_id"], pool["status"],
                power=bool(pool.get("power")),
                adaptive_solo=bool(pool.get("adaptive_solo")),
            )
    except Exception as e:
        log.warning(f"⚠️ pool persist failed for {pool.get('pool_id')}: {e}")

def _persist_pool_join(pool: dict, client_key: str):
    if ORCH is None: return
    try:
        ORCH.scheduling.join_pool(pool["pool_id"], client_key, len(pool["clients"]) - 1)
    except Exception as e:
        log.warning(f"⚠️ pool join persist failed: {e}")

def _pool_network_tag(pool_id: str, address: str) -> str:
    # Remember same-network conflicts even when a delivered peer never polls
    # after restart. Tags stay in private pool state and expire with the pool.
    return hashlib.sha256(f"{pool_id}:{address}".encode()).hexdigest() if address else ""


def _persist_pool_activated(pool: dict):
    # A formerly forming pool activated after a restart is a new assignment.
    pool.pop("restored", None)
    if ORCH is None: return
    try:
        pool["network_tags"] = [_pool_network_tag(pool["pool_id"], _client_ip_for(c))
                                for c in pool.get("clients", [])]
        _recovery = {"version": 1, "network_tags": pool["network_tags"]}
        for _dk in ("complete_s", "dataset_repo_id", "dataset_total_chunks", "dataset_epoch"):
            if pool.get(_dk) is not None:
                _recovery[_dk] = pool[_dk]
        ORCH.scheduling.activate_pool(
            pool["pool_id"], chunk_idx=pool.get("chunk_idx"), task_id=pool.get("task_id"),
            recovery=_recovery,
            target_seed=pool.get("target_seed"), target_autocast=pool.get("target_autocast"),
            target_optimizer=pool.get("target_optimizer"), target_steps=pool.get("target_steps"),
            target_lr=pool.get("target_lr"),
            target_warmup_steps=pool.get("target_warmup_steps"),
            target_deltanet_kernel=pool.get("target_deltanet_kernel"),
            base_step=pool.get("base_step"))
        if pool.get("power") or pool.get("adaptive_solo"):
            ORCH.scheduling.set_pool_status(
                pool["pool_id"], pool["status"],
                power=bool(pool.get("power")),
                adaptive_solo=bool(pool.get("adaptive_solo")),
            )
    except Exception as e:
        log.warning(f"⚠️ pool activation persist failed: {e}")

def _persist_pool_weight_step(pool: dict):
    if ORCH is None: return
    try: ORCH.scheduling.set_pool_weight_step(pool["pool_id"], pool["weight_step"], pool.get("pinned_hf"))
    except Exception as e: log.warning(f"⚠️ pool weight step persist failed: {e}")

def _persist_rescue(pool: dict) -> bool:
    """Save both membership and the single-use seat under pool_lock."""
    if ORCH is None: return True
    if pool.get("restored") and not pool.get("recovery_known"): return False
    state = {k: pool[k] for k in ("rescue", "left", "left_why", "network_tags", "complete_s",
                                  "dataset_repo_id", "dataset_total_chunks", "dataset_epoch") if k in pool}
    try:
        ORCH.scheduling.save_recovery(pool["pool_id"], pool["clients"], {"version": 1, **state})
        return True
    except Exception as e:
        log.warning(f"Could not persist rescue for {pool['pool_id']}: {e}")
        return False


def _persist_pool_status(pool: dict, status: Optional[str] = None):
    if ORCH is None: return
    try:
        ORCH.scheduling.set_pool_status(
            pool["pool_id"], status or pool["status"],
            power=bool(pool.get("power")),
            adaptive_solo=bool(pool.get("adaptive_solo")),
        )
    except Exception as e:
        log.warning(f"⚠️ pool status persist failed: {e}")

def _persist_pool_removed(pool_id: str):
    if ORCH is None: return
    try: ORCH.scheduling.remove_pool(pool_id)
    except Exception as e: log.warning(f"⚠️ pool removal persist failed: {e}")

def _persist_agg_queued(entry: dict) -> None:
    """Record a pool waiting for its online aggregation, so a restart does not lose it."""
    if ORCH is None: return
    try: entry["queue_id"] = ORCH.scheduling.enqueue_aggregation(entry)
    except Exception as e: log.warning(f"⚠️ aggregation queue persist failed: {e}")

def _persist_agg_started(batch: List[dict]) -> None:
    if ORCH is None: return
    try: ORCH.scheduling.start_aggregation([e["queue_id"] for e in batch if "queue_id" in e])
    except Exception as e: log.warning(f"⚠️ aggregation start persist failed: {e}")

def _persist_agg_finished(batch: List[dict]) -> None:
    if ORCH is None: return
    try: ORCH.scheduling.finish_aggregation([e["queue_id"] for e in batch if "queue_id" in e])
    except Exception as e: log.warning(f"⚠️ aggregation finish persist failed: {e}")

def _restore_agg_queue() -> int:
    """Put the pools that were waiting for an online aggregation back in the queue.

    A batch that was running is not repeated: emergency_save() writes the resident weights without
    waiting for it, so the checkpoint may already hold part of it, and a batch that got the process
    killed would do it again on every boot.
    """
    if ORCH is None: return 0
    try:
        interrupted = ORCH.scheduling.load_aggregation_queue("applying")
        ready, dropped = [], []
        for entry in ORCH.scheduling.load_aggregation_queue("queued"):
            # A base step ahead of the model means the run was reset or an older checkpoint loaded.
            usable = ((entry.get("weight_step") or 0) <= global_step
                      and all(os.path.exists(path) for path, _w in entry["deltas"]))
            (ready if usable else dropped).append(entry)
        _persist_agg_finished(interrupted + dropped)
        with pool_lock:
            _protect_agg_deltas(ready)
            _online_agg_queue.extend(ready)
        if ready or interrupted or dropped:
            log.info(f"🗄️ Aggregation queue: {len(ready)} pool(s) restored, {len(interrupted)} lost in "
                     f"an interrupted batch, {len(dropped)} dropped (delta missing or other weights)")
        return len(ready)
    except Exception as e:
        log.error(f"❌ Aggregation queue restore failed: {e}")
        return 0

def _clear_pending_deltas() -> None:
    """Delete the stored deltas of a round that was not restored, except the queued ones."""
    for f in DELTA_TEMP_DIR.glob("*.bin"):
        if str(f) not in _inflight_agg_deltas: f.unlink()

def _ticket_key(client_key: str, task_id: str) -> str:
    return f"{client_key}|{task_id}"

def _remember_ticket(client_key: str, task_id: str, ticket) -> None:
    """Keep the ticket that was issued for this (client, task) pair."""
    if ticket is None: return
    with shard_lock:
        tickets_by_task[_ticket_key(client_key, task_id)] = ticket
        if len(tickets_by_task) > 5000:
            now = time.time()
            for k, v in list(tickets_by_task.items()):
                if getattr(v, "expires_at", 0) < now: tickets_by_task.pop(k, None)
            if len(tickets_by_task) > 5000:
                for k, _ in sorted(tickets_by_task.items(),
                                   key=lambda kv: getattr(kv[1], "expires_at", 0))[:1000]:
                    tickets_by_task.pop(k, None)

def _ticket_for_task(client_key: str, task_id: str):
    """The ticket this client was given for this exact task, if it is still valid."""
    if not task_id: return None
    key = _ticket_key(client_key, task_id)
    lock = globals().get("shard_lock")
    if lock is not None: lock.acquire()
    try:
        t = tickets_by_task.get(key)
        if t is None: return None
        if getattr(t, "expires_at", 0) < time.time():
            tickets_by_task.pop(key, None)
            return None
        return t
    finally:
        if lock is not None: lock.release()

def _persist_ticket(client_key: str, task_id: str, pool: Optional[dict] = None):
    if ORCH is None: return None
    try:
        ticket = ORCH.admission.issue(client_key, task_id, round_state["current_round"],
                                     pool_id=(pool or {}).get("pool_id"),
                                     step_budget=(pool or {}).get("target_steps", CROSS_CHECK["TARGET_LOCAL_STEPS"]),
                                     token_budget=HARDEN["MAX_TOKENS_PER_STEP"] * max(1, (pool or {}).get("target_steps", 1)),
                                     ttl_s=MATCHMAKING["POOL_TIMEOUT_S"],
                                     base_weights=f"step:{global_step}")
        _remember_ticket(client_key, task_id, ticket)
        t = task_tickets.get(client_key)
        if t is not None and t.get("taskId") == task_id:
            t["expiresAt"] = ticket.expires_at
            t["ticketId"] = ticket.ticket_id
            t["signature"] = ticket.signature
            t["publicKey"] = ticket.public_key
        return ticket
    except Exception as e:
        log.warning(f"⚠️ ticket persist failed: {e}")
        return None

def _ticket_info(client_key: str, task_id: str) -> Optional[dict]:
    if ORCH is None: return None
    try:
        t = ORCH.admission.get(client_key)
        if not t or t.task_id != task_id: t = _ticket_for_task(client_key, task_id)
        if t is None: return None
        return {"schema": "ng-ticket-1", "ticketId": t.ticket_id, "nonce": t.nonce,
                "round": t.round, "taskId": t.task_id, "poolId": t.pool_id,
                "stepBudget": t.step_budget, "tokenBudget": t.token_budget,
                "createdAt": t.created_at, "expiresAt": t.expires_at,
                "baseWeights": t.base_weights,
                "signature": t.signature, "publicKey": t.public_key}
    except Exception as e:
        log.warning(f"⚠️ ticket lookup failed: {e}")
        return None

def _ticket_rejection(client_key: str, task_id: Optional[str] = None,
                      ticket_id: Optional[str] = None) -> Optional[str]:
    """Return a machine-readable reason when the ticket cannot be used."""
    if ORCH is None:
        t = task_tickets.get(client_key)
        if t is None: return None if not HARDEN["REQUIRE_TASK_TICKET"] else "ticket_missing"
        if task_id and t.get("taskId") != task_id: return "ticket_task_mismatch"
        exp = t.get("expiresAt")
        if exp is not None and exp < time.time(): return "ticket_expired"
        return None
    try:
        t = ORCH.admission.get(client_key)
        # The client re-polls /fl/task as soon as a task ends, which replaces its single
        # admission ticket while the delta of the previous task is still uploading.  The
        # submission is legitimate: validate it against the ticket issued for that task.
        if t is None or (task_id and t.task_id != task_id):
            t = _ticket_for_task(client_key, task_id or "") or t
        if t is None: return "ticket_missing" if HARDEN["REQUIRE_TASK_TICKET"] else None
        if ticket_id and t.ticket_id != ticket_id: return "ticket_mismatch"
        if task_id and t.task_id != task_id: return "ticket_task_mismatch"
        if t.base_weights:
            _bs = None
            try: _bs = int(str(t.base_weights).split(":")[-1])
            except (TypeError, ValueError): _bs = None
            # Equality would refuse every ticket the moment global_step advances, and in online
            # mode it advances once per pool.  Refuse only training that is genuinely stale.
            if _bs is not None and global_step - _bs > CROWDGPT_MAX_STALE_STEPS:
                return "base_weights_changed"
        if t.expires_at < time.time(): return "ticket_expired"
        if t.consumed: return "ticket_consumed"
        return None
    except Exception as e:
        log.warning(f"⚠️ ticket validation failed: {e}")
        return "ticket_unavailable"

def _capture_client_key(client_key: str, request: Request) -> None:
    pub = (request.headers.get("X-Client-Pubkey") or "").lower().strip()
    if ORCH is None or len(pub) != 64 or any(c not in "0123456789abcdef" for c in pub):
        return
    try: ORCH.receipts.register_key(client_key, pub)
    except Exception as e: log.warning(f"⚠️ client key persist failed: {e}")

def _check_receipt(client_key: str, init_meta: Optional[dict]) -> Optional[str]:
    receipt = (init_meta or {}).get("receipt")
    if not receipt: return None
    if ORCH is None: return "receipt_unavailable"
    sig = (init_meta or {}).get("receiptSig") or ""
    pub = (init_meta or {}).get("clientPubkey") or ""
    if not sig or len(pub) != 64: return "receipt_signature_missing"
    ok, reason = ORCH.receipts.verify_and_record(client_key, receipt, sig, pub)
    if not ok: return reason
    ticket = ORCH.admission.get(client_key)
    if ticket is None: return "receipt_ticket_missing"
    if receipt.get("ticket_id") != ticket.ticket_id: return "receipt_ticket_mismatch"
    if int(receipt.get("round", -1)) != round_state["current_round"]: return "receipt_round_mismatch"
    # The receipt carries sha256("step:N"), not N, so a staleness window means hashing the
    # recent steps.  ~64 short hashes, microseconds, and it keeps the anti-staleness check
    # alive while global_step advances per pool in online mode.
    _claimed = receipt.get("base_weights")
    _lo = max(0, global_step - CROWDGPT_MAX_STALE_STEPS)
    _ok_base = any(hashlib.sha256(f"step:{s}".encode()).hexdigest() == _claimed
                   for s in range(_lo, global_step + 1))
    if not _ok_base: return "receipt_base_mismatch"
    fr = receipt.get("fingerprint_root")
    if fr is not None and (not isinstance(fr, str) or len(fr) != 64):
        return "receipt_fingerprint_invalid"
    return None

def _persist_ticket_consumed(client_key: str, task_id: Optional[str]):
    if ORCH is None: return
    try: ORCH.admission.consume(client_key, task_id)
    except Exception as e: log.warning(f"⚠️ ticket consume persist failed: {e}")

def _persist_submission(pool: dict, client_key: str, delta_path: str, meta: dict,
                        user_uuid: Optional[str] = None):
    if ORCH is None: return
    try:
        content = meta.get("checksum")
        if content:
            key = hashlib.sha256(f"{meta.get('ticketId') or 'no-ticket'}:{content}".encode()).hexdigest()
        else:
            key = hashlib.sha256(f"path:{pool['pool_id']}:{client_key}:{delta_path}".encode()).hexdigest()
        ticket = ORCH.admission.get(client_key)
        loss = meta.get("loss")
        ORCH.submission.record_submission(
            client_key=client_key, round_no=round_state["current_round"],
            content_sha256=key, ticket_id=(ticket.ticket_id if ticket else None),
            pool_id=pool["pool_id"], delta_path=delta_path,
            tokens=int(meta.get("tokensProcessed", 0) or 0),
            steps=int(meta.get("localSteps", 0) or 0),
            loss_reported=None if loss is None else f"{float(loss):.6f}",
            user_uuid=user_uuid,
        )
    except Exception as e:
        log.warning(f"⚠️ submission persist failed: {e}")

def _restore_orchestrator_state() -> bool:
    """Rebuild pools, members, tickets, tasks, and the open round from SQLite."""
    if ORCH is None: return False
    try:
        rnd = ORCH.scheduling.load_round()
        if rnd is None:
            return False
        # Rounds that end without an update advance the round number but not the
        # step, so compare the step saved with the round, not round == step + 1. Online mode
        # advances the step with every batch of pools and the round stays open, so the saved step
        # is usually behind. Ahead means the run was reset or an older checkpoint was put back.
        if rnd.state != "open" or rnd.global_step > global_step:
            log.info(f"🗄️ Not restoring round {rnd.round} (state={rnd.state}, "
                     f"savedStep={rnd.global_step}, globalStep={global_step})")
            return False
        pools_view = ORCH.scheduling.load_pools(round_no=rnd.round,
                                                statuses=("forming", "training"))
        tickets = ORCH.admission.load_all(rnd.round)
        submissions = ORCH.submission.load_submissions(round_no=rnd.round)
        by_pool = {}
        for sub in submissions:
            if sub.pool_id and sub.delta_path and os.path.exists(sub.delta_path):
                by_pool.setdefault(sub.pool_id, {})[sub.client_key] = sub.delta_path
        with pool_lock:
            pools.clear(); client_pool_map.clear(); ready_pools.clear()
            for pv in pools_view:
                _restored_lr = pv.target_lr if pv.target_lr is not None else LEGACY_CLIENT_LR
                _restored_warmup = int(pv.target_warmup_steps) if pv.target_warmup_steps is not None else 0
                p = {
                    "pool_id": pv.pool_id, "clients": list(pv.clients),
                    "hardware_sig": tuple(pv.hardware_sig), "status": pv.status,
                    "created_at": pv.created_at, "last_activity": pv.last_activity,
                    "chunk_idx": pv.chunk_idx, "task_id": pv.task_id,
                    "target_seed": pv.target_seed, "target_autocast": pv.target_autocast,
                    "target_optimizer": pv.target_optimizer, "target_steps": pv.target_steps,
                    "target_lr": _restored_lr,
                    "target_warmup_steps": _restored_warmup,
                    **({"target_deltanet_kernel": pv.target_deltanet_kernel}
                       if getattr(pv, "target_deltanet_kernel", None) is not None else {}),
                    "base_step": pv.base_step, "weight_step": pv.weight_step,
                    "restored": True,
                    "round": pv.round, "deltas": dict(by_pool.get(pv.pool_id, {})),
                    "power": pv.power,
                    "adaptive_solo": bool(getattr(pv, "adaptive_solo", False)),
                }
                if pv.activated_at: p["activated_at"] = pv.activated_at
                recovery = pv.recovery or {}
                if recovery.get("version") == 1:
                    p["recovery_known"] = True
                    for k in ("left", "left_why", "network_tags", "rescue", "complete_s",
                              "dataset_repo_id", "dataset_total_chunks", "dataset_epoch"):
                        if k in recovery: p[k] = recovery[k]
                    if pv.pinned_hf and pv.pinned_hf.get("step") == pv.weight_step:
                        p["pinned_hf"] = pv.pinned_hf
                pools[pv.pool_id] = p
                for c in pv.clients:
                    # Nobody could poll while the server was down. Count the silence from now, or
                    # the first cleanup pass evicts every member.
                    active_clients[c] = time.time()
                    if c not in p["deltas"]: client_pool_map[c] = pv.pool_id
                if pv.task_id:
                    db["tasks"][pv.task_id] = {
                        "poolId": pv.pool_id, "shardId": pv.pool_id,
                        "chunkIdx": pv.chunk_idx, "round": pv.round,
                        "createdAt": int((pv.activated_at or pv.created_at) * 1000), "poolClients": list(pv.clients),
                        "targetSeed": pv.target_seed,
                        "targetLocalSteps": pv.target_steps or CROSS_CHECK["TARGET_LOCAL_STEPS"],
                        "targetBatchSize": CROSS_CHECK["TARGET_BATCH_SIZE"],
                        "targetAccumSteps": CROSS_CHECK["TARGET_ACCUM_STEPS"],
                        "targetAutocast": pv.target_autocast or CROSS_CHECK["TARGET_AUTOCAST"],
                        "targetOptimizer": pv.target_optimizer or CROSS_CHECK["TARGET_OPTIMIZER"],
                        "targetLr": _restored_lr,
                        "targetWarmupSteps": _restored_warmup,
                        **({"targetDeltaNetKernel": pv.target_deltanet_kernel}
                           if getattr(pv, "target_deltanet_kernel", None) is not None else {}),
                        **({"datasetRepoId": p["dataset_repo_id"]}
                           if p.get("dataset_repo_id") else {}),
                        "baseStep": pv.base_step,
                    }
        with shard_lock:
            task_tickets.clear()
            for client_key, t in tickets.items():
                if t.round == rnd.round and not t.consumed and t.expires_at > time.time():
                    task_tickets[client_key] = {"taskId": t.task_id, "createdAt": t.created_at,
                                                "round": t.round}
            round_state["current_round"] = rnd.round
            round_state["round_start_time"] = rnd.started_at
            round_state["round_duration_hours"] = rnd.duration_hours
            round_state["last_aggregation_time"] = rnd.last_aggregation_at
            round_state["force_end_at"] = rnd.force_end_at
            round_state["participating_clients"] = dict(rnd.participating)
            round_state["is_aggregating"] = False
        log.info(f"🗄️ Restored round {rnd.round}: {len(pools_view)} pool(s), "
                 f"{len(task_tickets)} live ticket(s), {len(submissions)} submission record(s)")
        return True
    except Exception as e:
        log.error(f"❌ Orchestrator restore failed: {e}")
        import traceback; traceback.print_exc()
        return False

FL_CONFIG = {
    "CONSENSUS_REQUIRED": 1, "CHECKPOINT_INTERVAL": 1,
    "MAX_CHECKPOINTS": int(os.getenv("CROWDGPT_MAX_CHECKPOINTS", "1")),
    "DELTA_NORM_BASE": 500.0, "DELTA_NORM_ABSOLUTE_MAX": 5000.0,
    # DiLoCo's standard outer LR with true Nesterov momentum (beta=0.9) is 0.7 (arXiv 2311.08105).
    # Overridable via CROWDGPT_SERVER_LR.
    "SERVER_LR": 0.7, "WEIGHT_DECAY": 0.00,
    "MAX_WEIGHT_NORM": 10000000000.0,
    # A3: per-delta clip is a tripwire, not a routine nonlinearity (~10x the norm a normal
    # round produces).  When it fires it is logged; tune it from the sweep's measured ‖Δ‖.
    "MAX_DELTA_APPLY_NORM": 12000.0,
    "LR_DECAY_STEPS": 50_000, "MIN_LR_MULT": 0.05,
    "IP_TIMEOUT_S": 900, "SHARD_TIMEOUT_S": 1800, "CLEANUP_INTERVAL_S": 60,
    "SHUFFLE_CHUNKS": True,
}
ROUND_CONFIG = {
    "MAX_ROUND_HOURS": 3.0, "TARGET_SUBMISSION_HOURS": 1.0,
    "MIN_CLIENTS_TO_AGGREGATE": 1, "CLIENT_TIMEOUT_HOURS": 2.5,
    "AGGREGATION_COOLDOWN_SEC": 120, "ULTIMATUM_THRESHOLD": 0.90, "ULTIMATUM_TIMEOUT_MIN": 30,
}

# ============ HARDENING ============
def _env_int(name, default):
    try: return int(os.getenv(name, str(default)))
    except Exception: return default
def _env_float(name, default):
    try: return float(os.getenv(name, str(default)))
    except Exception: return default
ONLINE_AGG_MAX_BATCH = max(1, _env_int("CROWDGPT_ONLINE_AGG_MAX_BATCH", 8))
OUTER_MEMMAP_EVICT_BELOW_GB = _env_float("CROWDGPT_OUTER_EVICT_BELOW_GB", 3.5)
# Smooth async staleness damping for online pools:
# When true outer-step movement (`outer_lag`) is known and STALE_DAMP_HALF_OUTER > 0,
#   scale = 1 / (1 + outer_lag / half_outer)
# so smaller bounded pools are not double-penalized by raw update count. Falls back to
# update-count damping `1 / (1 + lag_steps / half_steps)` when `outer_lag` is unavailable
# (e.g. immediately after a restart) or when STALE_DAMP_HALF_OUTER <= 0.
STALE_DAMP_HALF_STEPS = _env_float("CROWDGPT_STALE_DAMP_HALF_STEPS", 32.0)
STALE_DAMP_HALF_OUTER = _env_float("CROWDGPT_STALE_DAMP_HALF_OUTER", 1.5)
# FL_CONFIG is built before _env_float exists; apply the env overrides here.
FL_CONFIG["MAX_DELTA_APPLY_NORM"] = _env_float("CROWDGPT_MAX_DELTA_APPLY_NORM",
                                               FL_CONFIG["MAX_DELTA_APPLY_NORM"])
FL_CONFIG["SERVER_LR"] = _env_float("CROWDGPT_SERVER_LR", FL_CONFIG["SERVER_LR"])
def _parse_cidrs(raw):
    nets = []
    for part in (raw or "").split(","):
        part = part.strip()
        if not part: continue
        try: nets.append(ipaddress.ip_network(part, strict=False))
        except Exception: pass
    return nets

HARDEN = {
    "MIN_TRAIN_TIME_S": _env_int("CROWDGPT_MIN_TRAIN_TIME_S", 900),
    "MIN_SUBMIT_INTERVAL_S": _env_int("CROWDGPT_MIN_SUBMIT_INTERVAL_S", 0),
    "TRUSTED_PROXY_NETS": _parse_cidrs(os.getenv("CROWDGPT_TRUSTED_PROXIES", "")),
    "MAX_SUBMISSIONS_PER_CLIENT_ROUND": _env_int("CROWDGPT_MAX_SUBMISSIONS_PER_CLIENT_ROUND", 0),
    "MAX_SUBMISSIONS_PER_SUBNET_ROUND": _env_int("CROWDGPT_MAX_SUBMISSIONS_PER_SUBNET_ROUND", 500),
    "MAX_LOCAL_STEPS": _env_int("CROWDGPT_MAX_LOCAL_STEPS", 200_000),
    "MAX_TOKENS_PER_STEP": _env_int("CROWDGPT_MAX_TOKENS_PER_STEP", int(128 * DATASET_CONFIG["tokensPerSample"] * 1.25)),
    "MAX_TOKENS_PER_SEC": _env_float("CROWDGPT_MAX_TOKENS_PER_SEC", 1_000_000.0),
    "REQUIRE_TASK_TICKET": _env_bool("CROWDGPT_REQUIRE_TASK_TICKET", "0"),
    "ENGRAM_ROW_NORM_MAX": _env_float("CROWDGPT_ENGRAM_ROW_NORM_MAX", 8.0),
    "ENGRAM_FULL_TRUST_WEIGHT": _env_float("CROWDGPT_ENGRAM_FULL_TRUST_WEIGHT", 0.2),
    "KRUM_F": _env_int("CROWDGPT_KRUM_F", 1),
    # 1.5 GiB holds 2-3 sparse deltas at sparseFrac=0.0625 (~941 MB for a duo). A bigger cohort
    # is compared band by band, which is slower and never skipped.
    "KRUM_RAM_BYTES": _env_int("CROWDGPT_KRUM_RAM_BYTES", 1536 * 1024 * 1024),
    "TOKEN_CAP_FACTOR": _env_float("CROWDGPT_TOKEN_CAP_FACTOR", 3.0),
    "DUP_REL_DIST": _env_float("CROWDGPT_DUP_REL_DIST", 0.02),
    "MIN_FREE_DISK_TASK_BYTES": _env_int("CROWDGPT_MIN_FREE_DISK_TASK_BYTES", 10 * 1024**3),
    "MIN_FREE_DISK_UPLOAD_BYTES": _env_int("CROWDGPT_MIN_FREE_DISK_UPLOAD_BYTES", 4 * 1024**3),
    "MAX_OPEN_UPLOADS": _env_int("CROWDGPT_MAX_OPEN_UPLOADS", 0),   # 0 = no cap, everyone can upload
    # Direct (/fl/submit) uploads one sender may have in flight; its body is stored before the ticket
    # can be read. The client answers 429 by switching to the chunked path. 0 = no cap.
    "DIRECT_UPLOADS_PER_SENDER": _env_int("CROWDGPT_DIRECT_UPLOADS_PER_SENDER", 2),
    "MAX_CONCURRENT_UPLOADS": _env_int("CROWDGPT_MAX_CONCURRENT_UPLOADS", 6),
    "UPLOAD_SLOT_WAIT_S": _env_int("CROWDGPT_UPLOAD_SLOT_WAIT_S", 60),
    # The async finalize runs on a background thread with no proxy in front of it, so it
    # waits for a slot instead of failing fast: the client polls /fl/submit/status until
    # its 900 s deadline (SUBMIT_TRANSIENT_BUDGET_S, client.py `_await_async_finalize`)
    # and treats a stored 503 as a lost round. That budget must also cover assembly
    # (which precedes the wait) and processing after the slot is acquired, so the wait
    # defaults to 480 s, leaving ~420 s of headroom.
    "UPLOAD_SLOT_WAIT_ASYNC_S": _env_int("CROWDGPT_UPLOAD_SLOT_WAIT_ASYNC_S", 480),
    "MAX_PENDING_DELTAS": _env_int("CROWDGPT_MAX_PENDING_DELTAS", 0),
    "LOSS_CHECK_MODE": os.getenv("CROWDGPT_LOSS_CHECK_MODE", "off").strip().lower(),
    "LOSS_CHECK_URL": os.getenv("CROWDGPT_LOSS_CHECK_URL", "").strip(),
    "LOSS_CHECK_TOKEN": os.getenv("CROWDGPT_LOSS_CHECK_TOKEN", "").strip(),
    "LOSS_TOLERANCE": _env_float("CROWDGPT_LOSS_TOLERANCE", 0.0),
    "LOSS_FAIL_OPEN": _env_bool("CROWDGPT_LOSS_FAIL_OPEN", "1"),
    "LOSS_TIMEOUT_S": _env_int("CROWDGPT_LOSS_TIMEOUT_S", 1800),
    "PUBLIC_URL": (CROWDGPT_PUBLIC_URL or "https://server.crowdgpt.net").rstrip("/"),
}
if HARDEN["LOSS_CHECK_MODE"] not in ("off", "log", "enforce"): HARDEN["LOSS_CHECK_MODE"] = "off"
# Deliberately NOT re-reading CROWDGPT_ADMIN_SECRET here: ADMIN_SECRET is resolved once,
# next to its literal, and a literal that is filled in is never replaced by the environment.

def _admin_ok(secret: str) -> bool:
    return bool(secret) and secrets.compare_digest(str(secret).encode(), str(ADMIN_SECRET).encode())

def _admin_secret(request: Optional[Request], secret: str = "") -> str:
    """Admin secret from a header, falling back to the deprecated `?secret=` parameter.

    A secret in a query string is copied into every proxy access log, the admin's
    browser history and any `Referer` a page emits, and it survives in shell
    history. The header is the supported form:

        X-Admin-Secret: <secret>
        Authorization: Bearer <secret>

    The query parameter keeps working so existing scripts and bookmarks do not
    break. A header always wins when both are present.
    """
    if request is not None:
        for name in ("x-admin-secret", "X-Admin-Secret"):
            try: value = str(request.headers.get(name) or "").strip()
            except Exception: value = ""
            if value: return value
        try: auth = str(request.headers.get("authorization") or request.headers.get("Authorization") or "").strip()
        except Exception: auth = ""
        if auth[:7].lower() == "bearer ":
            token = auth[7:].strip()
            if token: return token
    return secret

class _RedactQuerySecrets(logging.Filter):
    """uvicorn.access logs each path with its query string, and the deprecated `?secret=` and the
    candidate download's `?token=` are still accepted. Their values must not reach the log."""
    _PATTERN = re.compile(r"([?&](?:secret|token)=)[^&\s]*", re.I)

    def filter(self, record):
        args = record.args
        if isinstance(args, tuple) and len(args) >= 3 and isinstance(args[2], str) and "=" in args[2]:
            record.args = args[:2] + (self._PATTERN.sub(r"\1<redacted>", args[2]),) + args[3:]
        return True

# On the logger, not a handler: uvicorn.run() replaces the handlers but keeps logger filters.
logging.getLogger("uvicorn.access").addFilter(_RedactQuerySecrets())

# ============ CROSS-CHECK CONFIG ============
LEGACY_CLIENT_LR = 1e-4
MAX_TARGET_LR = 1e-2
DEFAULT_TARGET_WARMUP_STEPS = 10
MAX_TARGET_WARMUP_STEPS = 32


def _configured_target_lr(model_version: str) -> float:
    """Use the model default unless the operator supplied an explicit peak."""
    raw = os.getenv("CROWDGPT_TARGET_LR", "").strip()
    if not raw:
        return 4e-4 if model_version in ("v1.7", "v1.8") else LEGACY_CLIENT_LR
    try:
        peak = float(raw)
    except ValueError:
        return LEGACY_CLIENT_LR
    return peak if 0.0 < peak <= MAX_TARGET_LR else LEGACY_CLIENT_LR


CROSS_CHECK = {
    "ENABLED": _env_bool("CROWDGPT_CROSS_CHECK_ENABLED", "1"),
    "COHORT_SIZE": _env_int("CROWDGPT_COHORT_SIZE", 3),
    "MAX_OVERFLOW": _env_int("CROWDGPT_COHORT_MAX_OVERFLOW", 1),
    "TARGET_BATCH_SIZE": _env_int("CROWDGPT_TARGET_BATCH_SIZE", 2),
    "TARGET_ACCUM_STEPS": _env_int("CROWDGPT_TARGET_ACCUM_STEPS", 8),
    "TARGET_LOCAL_STEPS": _env_int("CROWDGPT_TARGET_LOCAL_STEPS", 500),
    "TARGET_AUTOCAST": os.getenv("CROWDGPT_TARGET_AUTOCAST", "any").strip().lower(),
    "TARGET_OPTIMIZER": os.getenv("CROWDGPT_TARGET_OPTIMIZER", "any").strip().lower(),
    "TARGET_LR": _configured_target_lr(MODEL_VERSION),
    "TARGET_WARMUP_STEPS": _env_int("CROWDGPT_TARGET_WARMUP_STEPS", DEFAULT_TARGET_WARMUP_STEPS),
    # v2.0: threshold raised to 5.0 — cross-arch tolerated, same backend/prec/optim
    "DISTANCE_THRESHOLD_RATIO": _env_float("CROWDGPT_CROSS_CHECK_THRESHOLD", 5.0),
    "BAN_THRESHOLD": _env_int("CROWDGPT_BYZANTINE_BAN_THRESHOLD", 3),
}


_CANONICAL_OVERRIDE_ACTIVE = (_BOOT_CANONICAL_OVERRIDE is not None)


def _apply_canonical_override_hyperparams(ov) -> None:
    """Apply all persisted Canary->Canonical hyperparameters (used at boot and live promotion)."""
    if ov is None:
        return
    globals()["_CANONICAL_OVERRIDE_ACTIVE"] = True
    CROSS_CHECK["TARGET_LR"] = float(ov.target_lr)
    CROSS_CHECK["TARGET_WARMUP_STEPS"] = int(ov.target_warmup_steps)
    CROSS_CHECK["TARGET_LOCAL_STEPS"] = int(ov.target_local_steps)
    CROSS_CHECK["TARGET_BATCH_SIZE"] = int(ov.target_batch_size)
    CROSS_CHECK["TARGET_ACCUM_STEPS"] = int(ov.target_accum_steps)
    if getattr(ov, "target_optimizer", None):
        CROSS_CHECK["TARGET_OPTIMIZER"] = str(ov.target_optimizer).strip().lower()
    if getattr(ov, "target_autocast", None):
        CROSS_CHECK["TARGET_AUTOCAST"] = str(ov.target_autocast).strip().lower()
    FL_CONFIG["SERVER_LR"] = float(ov.server_lr)
    FL_CONFIG["WEIGHT_DECAY"] = float(ov.weight_decay)
    FL_CONFIG["MAX_DELTA_APPLY_NORM"] = float(ov.max_delta_apply_norm)
    FL_CONFIG["MAX_WEIGHT_NORM"] = float(ov.max_weight_norm)
    globals()["CROWDGPT_OUTER_MOMENTUM"] = float(ov.outer_momentum)
    globals()["CROWDGPT_WTE_OUTER_MOMENTUM"] = float(ov.wte_outer_momentum)
    _default_mla = 0.9 if _is_v18_config(ov.model_config) else 0.0
    globals()["CROWDGPT_OUTER_MLA_ALPHA"] = float(getattr(ov, "outer_mla_alpha", _default_mla))
    globals()["ONLINE_STEP_TOKENS"] = int(ov.online_step_tokens)
    dim_v = int((ov.model_config or {}).get("dim") or LORA_CONFIG["FULL_RANK"])
    LORA_CONFIG["FULL_RANK"] = dim_v
    LORA_CONFIG["DEFAULT_RANK"] = dim_v
    LORA_CONFIG["RANK_TIERS"]["full"] = dim_v
    if int(globals().get("ENG_PARAMS", 0) or 0) <= 0 and "checkpoint_diff" in globals():
        globals()["_HF_DIFF"] = checkpoint_diff.Publisher("off")


_apply_canonical_override_hyperparams(_BOOT_CANONICAL_OVERRIDE)

# Two-delta pools have no core pair to calibrate a 5x threshold against, so judge the two
# failure modes separately instead of on a raw L2 distance:
#   * norm ratio: a delta much smaller than its partner means one client ran far fewer steps,
#     or a 4.12 (full drift) sits next to a projected 4.13 (~5x smaller). Reject above 4x.
#   * cosine: the directions genuinely disagree. Reject below 0.5 (more than 60 degrees).
# A raw distance conflated the two, and after the 4.13 projection the honest deltas are small
# enough that a legitimate step-count difference looked like divergence.
N2_MAX_NORM_RATIO = _env_float("CROWDGPT_N2_MAX_NORM_RATIO", 4.0)
N2_MIN_COS = _env_float("CROWDGPT_N2_MIN_COS", 0.5)

# bf16 in cross-checked pools. bf16 matmuls differ between GPU models/kernels, and over a few hundred
# steps the tiny differences grow, so honest members get flagged as divergent.
#   "off"    every cross-checked pool trains in fp32 (clients with bf16 are told to disable autocast)
#   "arch"   (default) bf16 only between members of the SAME GPU generation (same arch class AND same compute
#            capability, e.g. Ada with Ada); anything else -> fp32
#   "strict" like "arch" but also the same card model (4090 with 4090 only)
#   "on"     previous behaviour (bf16 pools may mix generations)
# Power-solo pools are not cross-checked, so they keep the client's native precision in every mode.
POOL_BF16 = (os.getenv("CROWDGPT_POOL_BF16", "arch") or "arch").strip().lower()
if POOL_BF16 not in ("off", "arch", "strict", "on"): POOL_BF16 = "arch"
# Unified Crowd-v1.7 cross-check pool (default on for v1.7, off for v1.6).
# Empirical SPK3 cross-checks across NVIDIA Ampere/Ada/Blackwell, AMD RDNA4/CDNA4, Apple MPS,
# BF16 vs strict IEEE FP32, FLA vs Torch, AdamW8bit vs FP32 AdamW, compiled vs eager, and
# Windows vs Linux all pass the n=2 gate (cos >= 0.50) at cos 0.85-0.96. In unified mode,
# desktop PyTorch backends share one pool, keep their own native precision/optimizer/DeltaNet
# kernel (targetAutocast="any", targetOptimizer="any", targetDeltaNetKernel="auto"), and prefer
# speed-similar peers without forcing slower paths. Set CROWDGPT_UNIFIED_POOL=0 to restore
# legacy per-backend/per-arch/per-kernel/per-optimizer silos.
_unified_raw = (os.getenv("CROWDGPT_UNIFIED_POOL") or "").strip().lower()
if _unified_raw in ("1", "true", "yes", "on"):
    UNIFIED_POOL = True
elif _unified_raw in ("0", "false", "no", "off"):
    UNIFIED_POOL = False
else:
    UNIFIED_POOL = (MODEL_VERSION in ("v1.7", "v1.8"))
if _BOOT_CANONICAL_OVERRIDE is not None and not _unified_raw:
    UNIFIED_POOL = (MODEL_VERSION != "v1.6")
# Backends eligible for the unified Crowd-v1.7 pool:
# - Default desktop PyTorch client (no X-Client-Engine): CUDA, ROCM, MPS, XPU, DIRECTML, CPU.
# - Allowlisted external engines (X-Client-Engine base name in UNIFIED_ENGINES, default
#   "crowdgpt-v2" on v1.7): native desktop backends CUDA, ROCM, VULKAN, METAL, CPU.
# Unlisted external engines (e.g. crowdgpt-rs), Burn (BURN-*), and WebGPU stay strictly isolated.
# Set CROWDGPT_UNIFIED_ENGINES=none to restrict unified pooling to PyTorch clients only.
_UNIFIED_PYTORCH_BACKENDS = ("CUDA", "ROCM", "MPS", "XPU", "DIRECTML", "CPU")
_UNIFIED_ENGINE_BACKENDS = ("CUDA", "ROCM", "VULKAN", "METAL", "CPU")

def _parse_unified_engines(raw: Optional[str], model_version: str = MODEL_VERSION) -> frozenset:
    if raw is None or not str(raw).strip():
        return frozenset({"crowdgpt-v2"}) if model_version != "v1.6" else frozenset()
    s = str(raw).strip().lower()
    if s in ("0", "false", "no", "off", "none"):
        return frozenset()
    return frozenset(p.strip().split("/", 1)[0] for p in s.split(",") if p.strip())

UNIFIED_ENGINES = _parse_unified_engines(os.getenv("CROWDGPT_UNIFIED_ENGINES"), MODEL_VERSION)

def _unified_member_ok(backend: str, engine: Optional[str]) -> bool:
    be = str(backend or "").strip().upper()
    eng = str(engine or "").strip().lower().split("/", 1)[0]
    if not eng:
        return be in globals().get("_UNIFIED_PYTORCH_BACKENDS", ("CUDA", "ROCM", "MPS", "XPU", "DIRECTML", "CPU"))
    engines = globals().get("UNIFIED_ENGINES")
    if engines is None:
        engines = frozenset({"crowdgpt-v2"}) if globals().get("MODEL_VERSION", "v1.6") != "v1.6" else frozenset()
    return eng in engines and be in globals().get("_UNIFIED_ENGINE_BACKENDS", ("CUDA", "ROCM", "VULKAN", "METAL", "CPU"))

def _pool_unified_ok(pool: dict) -> bool:
    sig = pool.get("hardware_sig") or ()
    clients = pool.get("clients") or []
    known = [client_hardware[c] for c in clients if c in client_hardware]
    if not known and not sig:
        return False
    if sig:
        sig_eng = sig[10] if len(sig) > 10 else ""
        if not _unified_member_ok(sig[0], sig_eng):
            return False
    return all(_unified_member_ok(hw.get("backend"), hw.get("engine")) for hw in known)
# Allow post-fix WebGPU browsers (X-Client-Train-Recipe: desktop-v2, with FP32 control
# tensors + deterministic BF16 stochastic rounding) to fall back into non-WebGPU fp32 pools
# after FALLBACK_WAIT_S. Disabled by default until live cohort cross-check parity between
# desktop-v2 WebGPU and desktop FP32 peers is verified; legacy pre-fix "desktop" tabs are
# never allowed to cross-pair with desktop FP32 pools.
WEBGPU_DESKTOP_FALLBACK = _env_bool("CROWDGPT_WEBGPU_DESKTOP_FALLBACK", "0")
if CROSS_CHECK["TARGET_BATCH_SIZE"] < 0: CROSS_CHECK["TARGET_BATCH_SIZE"] = 0
if CROSS_CHECK["DISTANCE_THRESHOLD_RATIO"] < 1.01: CROSS_CHECK["DISTANCE_THRESHOLD_RATIO"] = 1.01
if CROSS_CHECK["TARGET_AUTOCAST"] not in ("bf16", "fp32", "any"): CROSS_CHECK["TARGET_AUTOCAST"] = "bf16"
if CROSS_CHECK["TARGET_OPTIMIZER"] not in ("adamw_fp32", "adamw8bit", "any"):
    CROSS_CHECK["TARGET_OPTIMIZER"] = "any"
if CROSS_CHECK["TARGET_WARMUP_STEPS"] < 0 or CROSS_CHECK["TARGET_WARMUP_STEPS"] > MAX_TARGET_WARMUP_STEPS:
    CROSS_CHECK["TARGET_WARMUP_STEPS"] = DEFAULT_TARGET_WARMUP_STEPS

# Always measure v1.7 work so an operator can enable decay later.
# File-only deployment: uncomment the next line to enable, then restart.
# os.environ["CROWDGPT_WSD"] = "1"
WSD = token_wsd.Schedule.from_env(os.environ) if MODEL_VERSION != "v1.6" else None
_wsd_progress = token_wsd.Progress()


def _wsd_status():
    if WSD is None:
        return {}
    progress = _wsd_progress
    peak = CROSS_CHECK["TARGET_LR"]
    phase, offer = WSD.offer(progress.tokens, peak)
    return {"wsd": {"enabled": WSD.enabled, **progress.snapshot(), "phase": phase,
                    "peakLr": peak, "nextTargetLr": offer, "totalTokens": WSD.total,
                    "warmupTokens": WSD.warmup, "decayTokens": WSD.decay,
                    "minRatio": WSD.floor}}


def _wsd_metadata():
    return {"wsdProgress": _wsd_progress.snapshot()} if WSD is not None else {}


def _wsd_checkpoint_paths():
    if int(globals().get("ENG_PARAMS", 0) or 0) > 0:
        return (LATEST_CHECKPOINT_FILE, ENGRAM_CHECKPOINT_FILE)
    return (LATEST_CHECKPOINT_FILE,)


def _record_wsd_checkpoint():
    global _LAST_SAVED_STEP
    if WSD is not None:
        token_wsd.save_latest(CHECKPOINT_DIR, _wsd_checkpoint_paths(),
                              global_step, _wsd_progress)
        _LAST_SAVED_STEP = int(global_step)


def _read_wsd_checkpoint(step):
    return token_wsd.load_latest(
        CHECKPOINT_DIR, _wsd_checkpoint_paths(),
        step, WSD.enabled, log, os.getenv("CROWDGPT_WSD_PRIOR_TOKENS") or None)


def _load_wsd_checkpoint():
    global _wsd_progress
    if WSD is not None:
        _wsd_progress = _read_wsd_checkpoint(global_step)
        log.info("v1.7 client LR schedule %s", _wsd_status()["wsd"])


# ============ MATCHMAKING CONFIG ============
# A pool whose training runs past the round boundary is force-completed by the watchdog with
# however many deltas arrived, and a single delta is never merged: that is how ~25% of pools
# were discarded (a 30-45 min task started at a uniform point in a 180 min round crosses the
# end one time in four).  So a pool is only activated with a step count that fits the round
# that is left, and no task is handed out when the remaining time cannot hold training plus
# the upload.  MARGIN is the reserve for the delta upload and the merge; MIN_TRAIN is the
# shortest training that is still worth a pool.
ROUND_END_MARGIN_S = _env_int("CROWDGPT_ROUND_END_MARGIN_S", 300)
ROUND_END_MIN_TRAIN_S = _env_int("CROWDGPT_ROUND_END_MIN_TRAIN_S", 600)

MATCHMAKING = {
    # A pool is a DUO.  The rescue seat made it a trio whenever anybody was starved, and a
    # trio needs 3/3 deltas before it can complete: measured on 2026-12-02 with 22 clients,
    # 4 of the 6 training pools were trios and none of them completed, while every
    # submission landed as "1/3" or "2/3".  A third client only has a job when the two
    # members DISAGREE (arbitration), never as an up-front seat.
    "POOL_SIZE":         _env_int("CROWDGPT_POOL_SIZE", 2),
    # Kept as the raw string so pool_policy can parse it (it also takes "1.0").
    "POOL_OVERFLOW_MAX": os.getenv("CROWDGPT_POOL_OVERFLOW_MAX", "0"),
    "STARVED_ADMIT_S":   _env_int("CROWDGPT_STARVED_ADMIT_S", 600),
    # POOL_TIMEOUT_S is the *ticket* TTL and stays longer than a round on purpose: a CPU peer
    # legitimately needs hours, and shortening it here would answer its upload with 403
    # ticket_expired.  POOL_COMPLETE_S is the separate completion deadline: a duo must
    # resolve inside its round instead of waiting for a member that will never deliver.
    "POOL_TIMEOUT_S":    _env_int("CROWDGPT_POOL_TIMEOUT_S", 4 * 60 * 60),
    "POOL_COMPLETE_S":   _env_int("CROWDGPT_POOL_COMPLETE_S", 75 * 60),
    # Share of POOL_COMPLETE_S a pool's slowest MEASURED member may spend training (clients
    # that send X-Client-Tokens-Per-Sec).  The rest is for the weight download, the upload
    # and the partner.  0 turns the throughput cap off; values above 1 are clamped to 1.
    "STEP_BUDGET_FRACTION": _env_float("CROWDGPT_STEP_BUDGET_FRACTION", 0.6),
    # Share of remaining post-margin round time `_round_step_cap` may budget for training
    # (the rest absorbs download, torch.compile, encode/upload, and throughput jitter).
    "ROUND_BUDGET_FRACTION": _env_float("CROWDGPT_ROUND_BUDGET_FRACTION", 0.75),
    # Share of remaining post-margin rescue time a rescue peer's projected training may use.
    "RESCUE_BUDGET_FRACTION": _env_float("CROWDGPT_RESCUE_BUDGET_FRACTION", 0.75),
    # Assumed tok/s for a member that sent NO measured throughput (first task on a
    # device, or a client too old to send X-Client-Tokens-Per-Sec).  Such a member
    # used to be ignored by both step caps, so a fast-looking peer (or nobody)
    # sized its task and a slow unmeasured member trained flat-out into the
    # round/pool deadline and had its work discarded.  Now it BINDS at this
    # assumed rate -- the slowest GPU/CPU measured in the fleet (890M iGPU ~450
    # tok/s, CPU ~150 tok/s) -- until its first measured task replaces the
    # assumption.  0 restores the old ignore-unmeasured behaviour.
    "UNMEASURED_TOK_S": _env_float("CROWDGPT_UNMEASURED_TOK_S", 450.0),
    "UNMEASURED_CPU_TOK_S": _env_float("CROWDGPT_UNMEASURED_CPU_TOK_S", 150.0),
    "FORMING_TIMEOUT_S": _env_int("CROWDGPT_FORMING_TIMEOUT_S", 30 * 60),
    "HW_BS_TOLERANCE":   _env_float("CROWDGPT_HW_BS_TOLERANCE", 1.0),
    # v2.2: solo BF16 pools dissolve after BF16_SOLO_DISSOLVE_S.
    "BF16_SOLO_DISSOLVE_S": _env_int("CROWDGPT_BF16_SOLO_DISSOLVE_S", 30 * 60),
    # v2.2: solo FP32 pools dissolve after FP32_SOLO_DISSOLVE_S.
    # Default = 60 min so bf16 clients in solo bf16 pools (dissolving at 30 min)
    # have time to free up and join a still-forming fp32 pool before it dissolves.
    # Prevents the pathological loop where 1 fp32 + 1 bf16 client both dissolve
    # at the same time, both retry, both create solo pools, repeat forever.
    "FP32_SOLO_DISSOLVE_S": _env_int("CROWDGPT_FP32_SOLO_DISSOLVE_S", 60 * 60),
    # After waiting solo for FALLBACK_WAIT_S, allow cross-generation bf16 peers to pair in
    # forced-fp32 and adamw8bit/adamw_fp32 peers to pair in forced-adamw_fp32 so multi-GPU
    # and mixed-hardware fleets don't deadlock for 30 min. Same-actor guard and mandatory
    # cross-check remain strictly enforced. 0 disables fallback.
    "FALLBACK_WAIT_S": _env_int("CROWDGPT_MATCH_FALLBACK_S", 90),
    # Total preference window from the older waiter's arrival, not an extra
    # timeout after FALLBACK_WAIT_S. Zero keeps ranking but adds no delay.
    "V17_FAST_WAIT_S": max(0, _env_int("CROWDGPT_V17_FAST_WAIT_S", 180)),
    # Give a newly arrived BF16 or FLA peer its own short opportunity to match.
    # This overlaps the existing wait. Either side reaching starvation ends it.
    "V17_PEER_GRACE_S": max(0, _env_int("CROWDGPT_V17_PEER_GRACE_S", 90)),
    # Under UNIFIED_POOL, peers within this native throughput ratio pair immediately.
    # Extreme speed gaps (e.g. a high-end GPU vs a CPU) hold up to FALLBACK_WAIT_S for a
    # closer-speed peer before pairing anyway so slow nodes never starve. 0 disables the hold.
    "SPEED_MATCH_MAX_RATIO": max(0.0, _env_float("CROWDGPT_SPEED_MATCH_MAX_RATIO", 4.0)),
    # When a duo is left with one useful member (the other went silent, handed its task back,
    # or is too slow for POOL_COMPLETE_S), the empty seat is offered with the SAME task to
    # another client instead of discarding the delta already delivered.  Unlike the old
    # overflow seat this never grows the pool's target: it still closes at POOL_SIZE deltas.
    "RESCUE_ENABLED":     _env_bool("CROWDGPT_POOL_RESCUE", "1"),
    # Round time a rescue seat needs to be worth opening, after ROUND_END_MARGIN_S.
    "RESCUE_MIN_LEFT_S":  _env_int("CROWDGPT_RESCUE_MIN_LEFT_S", 15 * 60),
    # Added to a candidate's projected training time for the weight download.
    "RESCUE_DL_MARGIN_S": _env_int("CROWDGPT_RESCUE_DL_MARGIN_S", 300),
    # Cooldown keeping a BF16-capable client out of FP32 fallback pools and FP32 rescue
    # seats after it rapidly releases an FP32 pool (e.g. OOM / CohortAbort under FP32).
    "FP32_RELEASE_COOLDOWN_S": max(0, _env_int("CROWDGPT_FP32_RELEASE_COOLDOWN_S", 30 * 60)),
    # Maximum elapsed time after activation/rescue-claim for an FP32 release to trigger
    # the cooldown above (0 applies to any FP32 release).
    "FP32_RELEASE_FAST_S": max(0, _env_int("CROWDGPT_FP32_RELEASE_FAST_S", 5 * 60)),
}
if MATCHMAKING["FALLBACK_WAIT_S"] < 0: MATCHMAKING["FALLBACK_WAIT_S"] = 0
if MATCHMAKING["POOL_SIZE"] < 2: MATCHMAKING["POOL_SIZE"] = 2
if MATCHMAKING["BF16_SOLO_DISSOLVE_S"] < 60: MATCHMAKING["BF16_SOLO_DISSOLVE_S"] = 60
if MATCHMAKING["FP32_SOLO_DISSOLVE_S"] < 60: MATCHMAKING["FP32_SOLO_DISSOLVE_S"] = 60
_sbf = MATCHMAKING["STEP_BUDGET_FRACTION"]
MATCHMAKING["STEP_BUDGET_FRACTION"] = min(1.0, max(0.0, _sbf)) if math.isfinite(_sbf) else 0.6
for _fk, _fd in (("ROUND_BUDGET_FRACTION", 0.75), ("RESCUE_BUDGET_FRACTION", 0.75)):
    _fv = MATCHMAKING[_fk]
    MATCHMAKING[_fk] = min(1.0, _fv) if (math.isfinite(_fv) and _fv > 0.0) else _fd
for _uk, _ud in (("UNMEASURED_TOK_S", 450.0), ("UNMEASURED_CPU_TOK_S", 150.0)):
    _uv = MATCHMAKING[_uk]
    MATCHMAKING[_uk] = _uv if (math.isfinite(_uv) and _uv >= 0) else _ud
# Sanity: fp32 solo must outlast bf16 solo, otherwise the mixed-client
# infinite-loop case comes back. If someone configured them backwards,
# bump FP32 to BF16 + FORMING_TIMEOUT_S.
if MATCHMAKING["FP32_SOLO_DISSOLVE_S"] <= MATCHMAKING["BF16_SOLO_DISSOLVE_S"]:
    MATCHMAKING["FP32_SOLO_DISSOLVE_S"] = (
        MATCHMAKING["BF16_SOLO_DISSOLVE_S"] + MATCHMAKING["FORMING_TIMEOUT_S"]
    )
MATCHMAKING["POOL_OVERFLOW_MAX"] = POOL_POLICY.resolve_overflow_max(MATCHMAKING["POOL_OVERFLOW_MAX"], default=0)
MATCHMAKING["STARVED_ADMIT_S"] = POOL_POLICY.resolve_starved_s(MATCHMAKING["STARVED_ADMIT_S"])
# Matchmaking only looks at POOL_SIZE and POOL_OVERFLOW_MAX. The public crossCheck blocks read
# these two keys, so point them at the real numbers instead of CROWDGPT_COHORT_SIZE and
# CROWDGPT_COHORT_MAX_OVERFLOW, which no longer change anything.
CROSS_CHECK["COHORT_SIZE"] = MATCHMAKING["POOL_SIZE"]
CROSS_CHECK["MAX_OVERFLOW"] = MATCHMAKING["POOL_OVERFLOW_MAX"]

# Peers currently waiting for a task, with the moment they started waiting. The
# server stamps this itself: a client cannot claim to have been starved, so the
# rescue seat cannot be requested by asking nicely.
_WAITERS: dict = {}


def _mark_waiting(client_key: str, hw_sig) -> None:
    _WAITERS.setdefault(client_key, {"since": time.time(), "hw": hw_sig})


def _clear_waiting(client_key: str) -> None:
    _WAITERS.pop(client_key, None)


def _waited_s(client_key: str) -> float:
    entry = _WAITERS.get(client_key)
    if entry is None:
        return 0.0
    return max(0.0, time.time() - float(entry.get("since", time.time())))


# Where volunteer time goes, for /api/stats: how long a client asks for work before it gets a task,
# how long each pool member takes from activation to its delta (download, training and upload), how
# far apart a pool's deltas land, how long completion takes, and how pools end. In memory only, over
# the last POOL_TIMES_HOURS. A wait starts when /fl/task first hears from a client without a task,
# so "server aggregating" and "round closing" answers count too. This stamp ends on task
# delivery. The matchmaking wait ends earlier, when the pool activates.
POOL_TIMES_HOURS = 24
POOL_TIMES_MAX = 5000
_POOL_TIMES = {"waits": [], "members": [], "pools": [], "missing": []}
_POOL_TIMES_LOCK = threading.Lock()
_TASK_WAIT_SINCE: dict = {}     # client -> [first ask, last ask] while it has no task


def _times_append(kind: str, rec: tuple) -> None:
    with _POOL_TIMES_LOCK:
        rows = _POOL_TIMES[kind]
        rows.append(rec)
        if len(rows) > POOL_TIMES_MAX:
            del rows[:len(rows) - POOL_TIMES_MAX]


def _note_task_ask(client_key: str, now: Optional[float] = None) -> None:
    """/fl/task heard from a client. Its wait starts at the first ask; one that went quiet for
    longer than IP_TIMEOUT_S left, and starts a new wait when it comes back."""
    now = time.time() if now is None else float(now)
    quiet = float(FL_CONFIG["IP_TIMEOUT_S"])
    st = _TASK_WAIT_SINCE.get(client_key)
    if st is None or now - st[1] > quiet:
        _TASK_WAIT_SINCE[client_key] = [now, now]
    else:
        st[1] = now
    if len(_TASK_WAIT_SINCE) > POOL_TIMES_MAX:
        for key, (_first, last) in list(_TASK_WAIT_SINCE.items()):
            if now - last > quiet:
                _TASK_WAIT_SINCE.pop(key, None)


def _note_task_issued(client_key: str, pool: dict, now: Optional[float] = None) -> None:
    """A client is being handed its pool's task: record how long it asked for work first.
    Fetching the same task again (after a failed download) is not a new wait."""
    now = time.time() if now is None else float(now)
    st = _TASK_WAIT_SINCE.pop(client_key, None)
    issued = pool.setdefault("issued_to", [])
    if client_key in issued:
        return
    issued.append(client_key)
    if st is not None:
        _times_append("waits", (now, max(0.0, now - float(st[0]))))


def _note_pool_end(pool: dict, outcome: str, now: Optional[float] = None,
                   missing: Optional[str] = None) -> None:
    """A pool is leaving the table. outcome: complete / partial / discarded / failed (after a
    completion), released (training timed out with no delta), dropped (round ended first),
    dissolved (a solo forming pool that never found a partner), abandoned (every member left
    before a delta came in).
    Each member handed the task that never delivered is counted once with why: silent (stopped
    polling) or released (gave the task back) when it left, else `missing` when given (round
    ended), else deadline (still a member when the pool closed)."""
    now = time.time() if now is None else float(now)
    try:
        act = pool.get("activated_at")
        submitted = pool.get("submitted_at") or {}
        left_why = pool.get("left_why") or {}
        for c in pool.get("issued_to") or ():
            if c not in submitted:
                _times_append("missing", (now, left_why.get(c) or missing or "deadline"))
        subs = sorted(float(t) for t in submitted.values())
        if act is not None:
            for t in subs:
                _times_append("members", (now, max(0.0, t - float(act))))
        spread = subs[-1] - subs[0] if len(subs) > 1 else None
        comp = pool.get("completing_at")
        _times_append("pools", (now, outcome, spread, max(0.0, now - float(comp)) if comp is not None else None))
    except Exception as e:
        log.warning(f"⚠️ pool times not recorded for {pool.get('pool_id')}: {e}")


def _pool_times_summary(now: Optional[float] = None) -> dict:
    now = time.time() if now is None else float(now)
    cut = now - POOL_TIMES_HOURS * 3600
    with _POOL_TIMES_LOCK:
        waits = [sec for t, sec in _POOL_TIMES["waits"] if t >= cut]
        members = [sec for t, sec in _POOL_TIMES["members"] if t >= cut]
        recs = [r for r in _POOL_TIMES["pools"] if r[0] >= cut]
        missing = [why for t, why in _POOL_TIMES["missing"] if t >= cut]

    def minutes(vals):
        vals = sorted(v / 60.0 for v in vals if v is not None)
        if not vals:
            return None
        def q(f): return round(vals[min(len(vals) - 1, int(f * len(vals)))], 1)
        return {"p50": q(0.5), "p90": q(0.9), "max": round(vals[-1], 1)}

    outcomes, missed = {}, {}
    for r in recs:
        outcomes[r[1]] = outcomes.get(r[1], 0) + 1
    for why in missing:
        missed[why] = missed.get(why, 0) + 1
    tw, tm = sum(waits), sum(members)
    return {"hours": POOL_TIMES_HOURS, "tasks": len(waits), "deltas": len(members), "pools": len(recs),
            "waitForTaskMinutes": minutes(waits), "activationToDeltaMinutes": minutes(members),
            "deltaSpreadMinutes": minutes([r[2] for r in recs]),
            "completionMinutes": minutes([r[3] for r in recs]), "outcomes": outcomes,
            "missingDeltas": missed,
            # share of member time spent asking for work rather than holding a task
            "waitShare": round(tw / (tw + tm), 3) if tw + tm > 0 else None}


def _starved_peer_waiting(pool) -> bool:
    """Is a compatible, distinct peer waiting past the admit threshold?

    Drives the activation target: a pool that reaches its nominal size holds for
    one more seat only while somebody is actually starved and could take it.
    """
    starved = float(MATCHMAKING["STARVED_ADMIT_S"])
    for key, entry in list(_WAITERS.items()):
        if key in pool["clients"]:
            continue
        if time.time() - float(entry.get("since", time.time())) < starved:
            continue
        if time.time() - active_clients.get(key, 0) > FL_CONFIG["IP_TIMEOUT_S"]:
            continue  # stopped polling; its entry is pruned by the cleanup loop
        hw = entry.get("hw")
        if hw is None or not _pools_compatible(hw, pool["hardware_sig"]):
            continue
        if _pool_contains_same_actor(pool, key):
            continue
        _rtl_fn = globals().get("_round_time_left_s")
        _eff_fn = globals().get("_effective_tok_s")
        if callable(_rtl_fn) and callable(_eff_fn):
            _rl = _rtl_fn()
            if _rl != float("inf") and _rl == _rl:
                _left = _rl - float(globals().get("ROUND_END_MARGIN_S", 0))
                _cc_cfg = globals().get("CROSS_CHECK") or {}
                _mc_cfg = globals().get("MODEL_CONFIG") or {}
                _seq_len = int(_mc_cfg.get("maxSeqLen") or 0)
                if _seq_len > 0:
                    if _left <= 0:
                        continue
                    _accum = max(1, int(_cc_cfg.get("TARGET_ACCUM_STEPS") or 1))
                    _min_steps = min(
                        2 * _accum,
                        max(1, int(_cc_cfg.get("TARGET_LOCAL_STEPS") or 2 * _accum)),
                    )
                    _ac_fn = globals().get("_pool_target_autocast")
                    _trial = [*pool["clients"], key]
                    _ac = _ac_fn({**pool, "clients": _trial}) if callable(_ac_fn) else None
                    _rate = None
                    for _m in _trial:
                        _r, _ = _eff_fn(client_hardware.get(_m) or {}, _ac)
                        if _r and (_rate is None or _r < _rate):
                            _rate = _r
                    if _rate:
                        _bs = int(_cc_cfg.get("TARGET_BATCH_SIZE") or 0) or max(
                            1, int((client_hardware.get(_trial[0]) or {}).get("bs") or 1)
                        )
                        _raw_rf = MATCHMAKING.get("ROUND_BUDGET_FRACTION", 0.75)
                        _r_frac = (
                            float(_raw_rf)
                            if (isinstance(_raw_rf, (int, float))
                                and not isinstance(_raw_rf, bool)
                                and 0.0 < float(_raw_rf) <= 1.0)
                            else 0.75
                        )
                        _fit = int(_left * _r_frac * _rate // (_bs * _seq_len)) // _accum * _accum
                        if _fit < _min_steps:
                            continue
        return True
    return False


def _cohort_seed(shard_id: str) -> int:
    return int(hashlib.sha256(f"crowdgpt_cohort:{shard_id}".encode()).hexdigest()[:8], 16) % (2**31)

task_tickets: Dict[str, dict] = {}
# The admission store keeps one ticket per client_key, so the next /fl/task replaces the
# ticket of a task whose delta is still uploading and its finalize answers 403
# ticket_task_mismatch.  Keep the last ticket per task as well, for the length of one
# upload, so a legitimate in-flight submission still validates.
tickets_by_task: Dict[str, object] = {}
submit_counts_client: Dict[tuple, int] = {}
submit_counts_subnet: Dict[tuple, int] = {}
client_last_submit: Dict[str, float] = {}
upload_slots = threading.BoundedSemaphore(max(1, HARDEN["MAX_CONCURRENT_UPLOADS"]))
_commit_lock = threading.Lock()

# ---- execution lanes ---------------------------------------------------------------
# Two very different requests share this process and must not share a thread pool.  A
# volunteer parsing a delta occupies a worker for minutes; a heartbeat is a dict read that
# must answer in milliseconds.  With one pool, ~20 concurrent uploads starve every control
# request, the fleet times out, and its retries starve the pool further — which is exactly
# how a 100-client deployment locks up while the CPU sits idle.
#
#   control plane  anyio's default pool (CROWDGPT_REQUEST_THREADS, default 24)
#                  /fl/task, /fl/heartbeat, /fl/round_status, /api/*    — milliseconds
#   upload lane    own ThreadPoolExecutor, sized to the disk concurrency the coordinator
#                  allows.  Waiting for a slot now costs a queue entry, not a held thread.
#   bulk lane      own pool for weight-stream chunk encoding, so 100 downloads do not each
#                  pin a worker for the length of a 1.3 GB response.
_UPLOAD_WORKERS = max(2, int(HARDEN["MAX_CONCURRENT_UPLOADS"]))
_BULK_WORKERS = 8
_UPLOAD_EXEC: Optional[ThreadPoolExecutor] = None
_BULK_EXEC: Optional[ThreadPoolExecutor] = None
_stream_lock = threading.Lock()


def _upload_executor() -> ThreadPoolExecutor:
    global _UPLOAD_EXEC
    with _stream_lock:
        if _UPLOAD_EXEC is None:
            _UPLOAD_EXEC = ThreadPoolExecutor(max_workers=_UPLOAD_WORKERS,
                                              thread_name_prefix="crowd-upload")
        return _UPLOAD_EXEC


def _bulk_executor() -> ThreadPoolExecutor:
    global _BULK_EXEC
    with _stream_lock:
        if _BULK_EXEC is None:
            _BULK_EXEC = ThreadPoolExecutor(max_workers=_BULK_WORKERS,
                                            thread_name_prefix="crowd-bulk")
        return _BULK_EXEC


async def _run_upload(fn, *args):
    """Heavy delta work (decompress, parse, store) — never on the request pool."""
    return await asyncio.get_running_loop().run_in_executor(
        _upload_executor(), functools.partial(fn, *args))


async def _run_bulk(fn, *args):
    """A weight-stream chunk encode: one chunk of work, then the thread is released."""
    return await asyncio.get_running_loop().run_in_executor(
        _bulk_executor(), functools.partial(fn, *args))


shard_lock = threading.RLock()
# Separate lock for multi-second global_weights/global_engram_weights mutations during
# aggregation so /fl/task, _activate_pool (which holds pool_lock!), /fl/submit/finalize,
# and /fl/round_status never stall behind disk-backed outer momentum or aggregation passes.
# Lock hierarchy: hf_upload_lock -> _apply_lock -> pool_lock -> shard_lock -> weights_lock -> stats_lock
# (never acquire shard_lock while holding weights_lock, or pool_lock while holding shard_lock).
weights_lock = threading.RLock()
# In online mode apply_round_aggregation is called from the per-pool completion threads, so
# several can be in flight at once.  shard_lock only serialises individual writes: pre_norm and
# norm are taken in separate locked blocks, so two interleaved aggregations would compare the
# norm across each other's writes and trip the sanity gate at random.  One serialisation point.
_apply_lock = threading.Lock()
# Delta files currently popped out of `pools` / `ready_pools` and queued for or inside
# `apply_round_aggregation()`. Protected by `pool_lock` so `_cleanup_tick()` (every 60s)
# cannot unlink >30-min-old Peer-1 delta files while an online pool waits behind `_apply_lock`.
_inflight_agg_deltas: Dict[str, int] = {}
# Coalescing queue for online pools waiting behind `_apply_lock` (protected by `pool_lock`).
# Drained in bounded batches of ONLINE_AGG_MAX_BATCH so bursts never build multi-hour backlogs.
_online_agg_queue: List[dict] = []


def _protect_agg_deltas(entries) -> None:
    """Pin delta paths handed to apply_round_aggregation against orphan cleanup (hold pool_lock)."""
    for entry in (entries or ()):
        for item in entry.get("deltas", ()):
            p = str(item[0])
            _inflight_agg_deltas[p] = _inflight_agg_deltas.get(p, 0) + 1


def _release_agg_deltas(entries) -> None:
    """Unpin delta paths after apply_round_aggregation completes (hold pool_lock)."""
    for entry in (entries or ()):
        for item in entry.get("deltas", ()):
            p = str(item[0])
            cnt = _inflight_agg_deltas.get(p, 0) - 1
            if cnt <= 0:
                _inflight_agg_deltas.pop(p, None)
            else:
                _inflight_agg_deltas[p] = cnt
# Weight streams in flight.  In round mode the base never moved during a round, so a stream
# could not be torn; online, an update landing mid-stream would give a client half-old,
# half-new weights.  An online update waits for this to reach zero (bounded, see below).
_SERVING = {"n": 0}


def _wait_no_serving(timeout_s: float = 30.0) -> None:
    """Wait, bounded, for weight streams to finish.

    A generator that is abandoned without being closed would leak the counter, so the wait is
    short and says so: better one torn update than every update stalling behind a dead stream.
    """
    t0 = time.time()
    while _SERVING["n"] > 0 and time.time() - t0 < timeout_s:
        time.sleep(0.25)
    if _SERVING["n"] > 0:
        log.warning(f"⚠️ Aggregating with {_SERVING['n']} weight stream(s) still open "
                    f"after {timeout_s:.0f}s")
_cross_check_lock = threading.Lock()

pools: Dict[str, dict] = {}
client_pool_map: Dict[str, str] = {}
ready_pools: List[dict] = []
pool_lock = threading.RLock()

# ============ AUTH ============
users_db = {"users": {}, "tokens": {}}
users_lock = threading.Lock()
PUB.resolver = lambda uid: (users_db["users"].get(uid) or {}).get("username")
stats_lock = threading.Lock()

# ── Per-IP auth rate limiting ──
_register_attempts: Dict[str, list] = {}
_login_attempts: Dict[str, list] = {}
_reset_requests: Dict[str, list] = {}
_reset_attempts: Dict[str, list] = {}
_proposal_create_attempts: Dict[str, list] = {}
_proposal_vote_attempts: Dict[str, list] = {}
_auth_rate_lock = threading.Lock()

_reset_env = {
    "CROWDGPT_PUBLIC_URL": CROWDGPT_PUBLIC_URL,
    "CROWDGPT_SMTP_HOST": CROWDGPT_SMTP_HOST,
    "CROWDGPT_SMTP_PORT": CROWDGPT_SMTP_PORT,
    "CROWDGPT_SMTP_FROM": CROWDGPT_SMTP_FROM,
    "CROWDGPT_SMTP_USERNAME": CROWDGPT_SMTP_USERNAME,
    "CROWDGPT_SMTP_PASSWORD": CROWDGPT_SMTP_PASSWORD,
}
try:
    _reset_mailer = ResetMailer.from_env(_reset_env)
except ValueError:
    _reset_mailer = None
    log.warning("Password recovery disabled: check CROWDGPT_PUBLIC_URL and CROWDGPT_SMTP_* settings")
# Mail delivery must neither occupy the coordinator's request workers nor queue without bound.
_reset_mail_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="crowd-reset-mail")
_reset_mail_slots = threading.BoundedSemaphore(4)

def _rate_limit_auth(ip: str, bucket: dict, max_per_window: int, window_s: int) -> bool:
    """Sliding-window per-IP limiter. Returns True if the request is allowed."""
    now = time.time()
    with _auth_rate_lock:
        arr = [t for t in bucket.get(ip, []) if now - t < window_s]
        if len(arr) >= max_per_window:
            bucket[ip] = arr
            return False
        arr.append(now)
        bucket[ip] = arr
        return True

BAD_WORDS = ["fuck", "shit", "ass", "bitch", "dick", "cock", "pussy", "cunt", "bastard", "damn", "piss", "crap", "twat",
    "nigger", "nigga", "faggot", "fag", "retard", "tranny", "whore", "slut", "rape", "pedo", "nazi", "hitler",
    "porn", "xxx", "hentai", "admin", "administrator", "root", "system", "moderator", "mod", "staff", "official"]

def load_users_db():
    """Raises on an unreadable users.json: starting with an empty DB would overwrite every account on the next save."""
    global users_db
    if USERS_DB_FILE.exists():
        with open(USERS_DB_FILE, 'r', encoding='utf-8') as f: users_db = json.load(f)
        log.info(f"👥 Loaded {len(users_db['users'])} users from disk")
        converted = _hash_stored_sessions(users_db)
        if converted:
            save_users_db()
            log.info(f"🔒 Stored {converted} sessions as hashes")

DAILY_KEEP_DAYS = 35

def _utc_day(ts: Optional[float] = None) -> str:
    return datetime.fromtimestamp(ts if ts is not None else time.time(), tz=timezone.utc).strftime("%Y-%m-%d")

def _credit_daily(stats: dict, tokens: int, steps: int):
    """Per-user per-UTC-day counters kept in users.json (stats["daily"]); call with users_lock held."""
    d = stats.setdefault("daily", {})
    row = d.setdefault(_utc_day(), {"tokens": 0, "steps": 0, "submissions": 0})
    row["tokens"] = row.get("tokens", 0) + int(tokens); row["steps"] = row.get("steps", 0) + int(steps)
    row["submissions"] = row.get("submissions", 0) + 1
    if len(d) > DAILY_KEEP_DAYS:
        for k in sorted(d)[:len(d) - DAILY_KEEP_DAYS]: d.pop(k, None)

def _write_json_atomic(path: Path, obj) -> None:
    """Write to a temp file, fsync, then rename, so a crash mid-write never leaves a truncated file."""
    import secrets as _secrets
    import threading as _threading
    tmp = path.with_name(
        f".{path.name}.{os.getpid()}.{_threading.get_ident()}.{_secrets.token_hex(4)}.tmp"
    )
    try:
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump(obj, f, indent=2); f.flush(); os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try: tmp.unlink()
            except OSError: pass

def save_users_db():
    try: _write_json_atomic(USERS_DB_FILE, users_db)
    except Exception as e: log.error(f"❌ save_users_db: {e}")

# New hashes use OWASP's figure for PBKDF2-HMAC-SHA256. Accounts saved before the count was stored
# used 100k and are rehashed at the current count on their next successful login.
PBKDF2_ITERATIONS = 600000
LEGACY_PBKDF2_ITERATIONS = 100000
PASSWORD_MIN_LEN = 8
_UNKNOWN_USER_SALT = secrets.token_hex(16)

def hash_password(password: str, salt: str, iterations: int = LEGACY_PBKDF2_ITERATIONS) -> str:
    return hashlib.pbkdf2_hmac('sha256', password.encode('utf-8'), salt.encode('utf-8'), iterations).hex()
def generate_token() -> str: return secrets.token_urlsafe(32)

# users.json keeps a SHA-256 of each session token, never the token itself, so a copy of the file
# (a backup, a support dump) can't be used to sign in. Tokens are 256-bit random, so a plain hash is
# enough. Old-style entries are converted by load_users_db().
_SESSION_KEY = re.compile(r"[0-9a-f]{64}")
SESSIONS_PER_ACCOUNT = _env_int("CROWDGPT_SESSIONS_PER_ACCOUNT", 50)   # 0 = no cap

def _session_key(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()

def _session_owner(token: str) -> Optional[str]:
    return users_db["tokens"].get(_session_key(token)) if token else None

def _add_session(token: str, user_uuid: str) -> None:
    """Store a new session and drop the account's oldest ones past the cap. users_lock held.
    users_db["tokens"] keeps insertion order (json keeps it too), so the first keys are the oldest."""
    tokens = users_db["tokens"]
    tokens[_session_key(token)] = user_uuid
    if SESSIONS_PER_ACCOUNT > 0:
        mine = [k for k, owner in tokens.items() if owner == user_uuid]
        for k in mine[:max(0, len(mine) - SESSIONS_PER_ACCOUNT)]:
            del tokens[k]

def _hash_stored_sessions(db: dict) -> int:
    """Replace tokens saved in clear by an older server with their hash. Returns how many changed."""
    tokens = db.get("tokens") or {}
    legacy = sum(1 for k in tokens if not _SESSION_KEY.fullmatch(k))
    if legacy:
        db["tokens"] = {(k if _SESSION_KEY.fullmatch(k) else _session_key(k)): owner for k, owner in tokens.items()}
    return legacy
def contains_bad_word(text: str) -> bool:
    if not text: return False
    lower = text.lower()
    normalized = lower.translate(str.maketrans("013@$", "oieas"))
    for word in BAD_WORDS:
        if word in lower or word in normalized: return True
    return any(c in text for c in ['\n', '\r', '\t'])

def _is_user_banned(user_uuid: str) -> bool:
    b = banned_users.get(user_uuid)
    if not b: return False
    exp = b.get("until", 0)
    if exp and time.time() > exp:
        banned_users.pop(user_uuid, None); return False
    return True
def _is_client_banned(client_key: str) -> bool:
    if client_key not in banned_client_keys: return False
    exp = banned_client_keys[client_key]
    if exp and time.time() > exp:
        banned_client_keys.pop(client_key, None); return False
    return True

def _session_token(request: Request) -> str:
    auth_header = request.headers.get("authorization") or ""
    return auth_header[7:].strip() if auth_header.startswith("Bearer ") else ""

def get_current_user(request: Request) -> Optional[dict]:
    token = _session_token(request)
    if not token: return None
    with users_lock:
        user_uuid = _session_owner(token)
        if not user_uuid: return None
        if _is_user_banned(user_uuid): return None
        return users_db["users"].get(user_uuid)

def compute_trust_score(stats: dict) -> float:
    contributions = stats.get("contributions", 0)
    flags = stats.get("byzantine_flags", 0)
    base = min(1.0, 0.5 + (contributions / 200.0))
    penalty = min(0.5, flags * 0.1)
    return round(max(0.0, base - penalty), 2)

def compute_global_rank(user_uuid: str) -> int:
    with users_lock:
        sorted_users = sorted(users_db["users"].values(), key=lambda u: u["stats"].get("totalTokens", 0), reverse=True)
        for i, u in enumerate(sorted_users):
            if u["uuid"] == user_uuid: return i + 1
    return 0
def _infer_compute_cap(gpu_name: str, backend: str) -> str:
    """Fallback cc inference from GPU name when the client doesn't send
    X-Client-Compute-Cap. Client header (when present) is authoritative."""
    b = (backend or "").upper()
    if b == "ROCM": return "gfx_unknown"
    if b == "DIRECTML": return ""   # name is display-only for DirectML; inferring cc from it would change pooling (see _hw_signature)
    if b == "XPU": return _infer_xpu_family(gpu_name)
    g = (gpu_name or "").lower().strip()
    if not g: return ""
    if any(x in g for x in ("gb10","dgx spark")):                          return "sm_121"
    if any(x in g for x in ("gb200","b100","b200","grace blackwell")):     return "sm_100"
    if "rtx pro" in g and "blackwell" in g:                                 return "sm_120"
    if any(x in g for x in ("5090","5080","5070","5060","5050","rtx 50")): return "sm_120"
    if any(x in g for x in ("h100","h200","gh200","hopper")):              return "sm_90"
    if any(x in g for x in ("4090","4080","4070","4060","4050","rtx 40",
                            "l4 ","l40","rtx 6000 ada")) or g.endswith(" l4"): return "sm_89"
    if "a100" in g:                                                         return "sm_80"
    if any(x in g for x in ("3090","3080","3070","3060","3050","rtx 30",
                            "a6000","a5000","a4000","a10g","a10","a30","a40")): return "sm_86"
    if any(x in g for x in ("2080","2070","2060","rtx 20","t4","titan rtx",
                            "quadro rtx")):                                 return "sm_75"
    if "v100" in g:                                                         return "sm_70"
    if any(x in g for x in ("1080","1070","1060","1050","titan x")):        return "sm_61"
    return ""

def _infer_xpu_family(gpu_name: str) -> str:
    """Intel GPU generation for an XPU client. Clients send no compute cap for
    XPU, and bf16 pools in "arch"/"strict" mode reject an empty one, so without
    this every bf16 XPU client sat alone in its own pool."""
    g = (gpu_name or "").lower()
    if "max" in g and "data center" in g:            return "xe_hpc"
    if "flex" in g and "data center" in g:           return "xe_hpg"
    if re.search(r"\barc\D*\bb\d{2,3}\b", g):        return "xe2_hpg"   # Battlemage: B570, B580, Pro B60
    if re.search(r"\barc\D*\ba\d{2,3}m?\b", g):      return "xe_hpg"    # Alchemist: A380, A770, Pro A60
    if re.search(r"\b1[34]0v\b", g):                 return "xe2_lpg"   # Lunar Lake iGPU
    if "arc" in g:                                   return "xe_lpg"    # Meteor/Arrow Lake iGPU "Arc Graphics"
    return "xpu_unknown"

def _compute_cap_for(client_key: str) -> str:
    return (client_hardware.get(client_key) or {}).get("compute_cap") or ""

def _pool_ccs(pool: dict) -> set:
    """Distinct compute capabilities across the pool's clients. Empty if unknown."""
    return {cc for c in pool["clients"] if (cc := _compute_cap_for(c))}

def _pool_archs(pool: dict) -> set:
    """Distinct GPU arch classes across the pool's clients."""
    out = set()
    for c in pool["clients"]:
        hw = client_hardware.get(c) or {}
        if (hw.get("backend") or "").upper() == "DIRECTML": continue   # display-only name; arch stays unknown (see _hw_signature)
        a = _gpu_arch_class(hw.get("gpu") or "")
        if a and a != "unknown":
            out.add(a)
    return out

def _pool_cards(pool: dict) -> set:
    """Distinct GPU card classes across the pool's clients."""
    out = set()
    for c in pool["clients"]:
        hw = client_hardware.get(c) or {}
        if (hw.get("backend") or "").upper() == "DIRECTML": continue
        card = _gpu_card_class(hw.get("gpu") or "")
        if card and card != "unknown":
            out.add(card)
    return out

def _parse_bool_header(v) -> Optional[bool]:
    if v is None: return None
    s = str(v).strip().lower()
    if s in ("1", "true", "yes"): return True
    if s in ("0", "false", "no"): return False
    return None

def _parse_tokens_per_sec(v) -> Optional[float]:
    """X-Client-Tokens-Per-Sec: training throughput the client measured on its own recent
    tasks.  None when absent, unparsable, non-finite or <= 0; clamped to MAX_TOKENS_PER_SEC.
    Self-reported, so it is only ever used to LOWER a pool's step count (_throughput_step_cap)."""
    if v is None: return None
    try: rate = float(str(v).strip())
    except (TypeError, ValueError): return None
    if not math.isfinite(rate) or rate <= 0: return None
    return min(rate, float(HARDEN["MAX_TOKENS_PER_SEC"]))

_ENGINE_RE = re.compile(r"[a-z0-9._/-]{1,40}")

def _parse_client_engine(v) -> str:
    """X-Client-Engine: the program behind a client, such as `crowdgpt-rs/0.1.0`. The Python
    client and Burn send none. Empty when absent or not a short lowercase name. Reported in
    the stats and the pool log, and its name (not the version) is part of _hw_signature, so
    clients only pool with the same program. Verification ignores it."""
    s = str(v or "").strip().lower()
    return s if _ENGINE_RE.fullmatch(s) else ""

def _client_opt_caps(client_key: str) -> tuple:
    """Returns (can_fp32, can_8bit).
    Preference order:
      1. Explicit X-Client-Optim-Can-Fp32 / X-Client-Optim-Can-8bit headers (v2.6+)
      2. Fallback: infer can_8bit from reported native optimizer
         (can_fp32 is always True — every backend supports torch.optim.AdamW)
    """
    hw = client_hardware.get(client_key) or {}
    can_fp32 = hw.get("optim_can_fp32")
    can_8bit = hw.get("optim_can_8bit")
    if can_fp32 is None: can_fp32 = True
    if can_8bit is None:
        native = (hw.get("optim") or "").lower()
        can_8bit = native in ("adamw8bit", "adamw8", "adamw_8bit", "8bit")
    return bool(can_fp32), bool(can_8bit)

def _norm_opt(s) -> str:
    s = str(s or "any").lower()
    if s in ("adamw32", "adamw_fp32", "adamw", "fp32"): return "adamw_fp32"
    if s in ("adamw8", "adamw_8bit", "8bit", "adamw8bit"): return "adamw8bit"
    return s

def _pool_target_optimizer(pool: dict) -> str:
    """Pool-wide optimizer, decided by the WEAKEST LINK.
    - All members report can_8bit → 'adamw8bit'
    - Any member reports can_8bit=0 → 'adamw_fp32' (everyone downgrades)
    - Solo power user → honor native

    The pool activates with one shared optimizer, so every member runs the
    same algorithm and the cross-check sees the same numerical path.
    """
    if (pool.get("power") or pool.get("adaptive_solo")) and len(pool["clients"]) == 1:
        native = _norm_opt((client_hardware.get(pool["clients"][0]) or {}).get("optim"))
        return "adamw8bit" if native == "adamw8bit" else "adamw_fp32"
    if (bool(globals().get("UNIFIED_POOL", False))
            and globals().get("POOL_BF16", "arch") != "off"):
        _u_pool = globals().get("_pool_unified_ok")
        if callable(_u_pool):
            _pool_ok = _u_pool(pool)
        else:
            _ub = ("CUDA", "ROCM", "MPS", "XPU", "DIRECTML", "CPU")
            _sig = pool.get("hardware_sig") or ()
            _clients = pool.get("clients") or []
            _known = [client_hardware[c] for c in _clients if c in client_hardware]
            _sig_ok = (not _sig) or (_sig[0] in _ub and not (len(_sig) > 10 and _sig[10]))
            _pool_ok = (bool(_known) or bool(_sig)) and _sig_ok and all(
                hw.get("backend") in _ub and not hw.get("engine") for hw in _known
            )
        if _pool_ok:
            return "any"
    for c in pool["clients"]:
        _can_fp32, can_8bit = _client_opt_caps(c)
        if not can_8bit:
            return "adamw_fp32"
    return "adamw8bit"

def _pool_target_warmup_steps(pool: dict, target_steps=None) -> int:
    """Pool-wide cold-start linear LR warmup (in optimizer steps), negotiated by capability.
    - Every member advertised `X-Client-Target-Warmup: 1` → up to `CROSS_CHECK["TARGET_WARMUP_STEPS"]`.
    - Any member is an older client (<= 4.22, no warmup) → return `0` so mixed rolling-upgrade
      cohorts stay aligned for cross-check.
    - Short pools (when `target_steps` or `pool["target_steps"]` is set) cap warmup to at most
      25% of their optimizer steps (floor 2 when `configured >= 2`, or `configured` if 1) so
      cold-start AdamW above `1e-4` still gets a damped first step (`0.5x` LR) without
      spending half or all of a short task in warmup.
    """
    configured = int(CROSS_CHECK.get("TARGET_WARMUP_STEPS") or 0)
    if configured <= 0 or configured > MAX_TARGET_WARMUP_STEPS:
        return 0
    clients = pool.get("clients") or []
    if not clients:
        return 0
    for c in clients:
        if not (client_hardware.get(c) or {}).get("supports_target_warmup"):
            return 0
    raw_steps = target_steps if target_steps is not None else pool.get("target_steps")
    if raw_steps is not None:
        try:
            steps_i = int(raw_steps)
        except (TypeError, ValueError):
            steps_i = 0
        if steps_i > 0:
            accum = max(1, int(CROSS_CHECK.get("TARGET_ACCUM_STEPS") or 1))
            opt_steps = max(1, steps_i // accum)
            # Floor 2 keeps step 0 at 0.5x LR for cold-start AdamW stability above 1e-4
            # (warmup=1 gives scale(0)=min(1, 1/1)=1.0, i.e. no damping on step 0).
            short_cap = max(2, opt_steps // 4)
            configured = min(configured, short_cap)
    return configured

def _pool_target_lr(pool: dict) -> float:
    """Pool-wide inner learning rate, negotiated by client capability.
    - Every member advertised `X-Client-Target-Lr: 1` → eligible for `CROSS_CHECK["TARGET_LR"]`.
    - Whenever `TARGET_LR > 1e-4`, unconditionally require `TARGET_WARMUP_STEPS > 0` AND every
      member advertising `X-Client-Target-Warmup: 1`. Cold-start AdamW without warmup diverges
      on step 1 above `1e-4`, so disabling warmup or pairing any `<= 4.22` client always falls
      back safely to `LEGACY_CLIENT_LR` (`1e-4`).
    """
    configured = float(CROSS_CHECK.get("TARGET_LR", LEGACY_CLIENT_LR))
    if not math.isfinite(configured) or configured <= 0.0 or configured > MAX_TARGET_LR:
        configured = LEGACY_CLIENT_LR
    schedule = globals().get("WSD")
    if abs(configured - LEGACY_CLIENT_LR) <= 1e-12 and not (schedule and schedule.enabled):
        return configured
    clients = pool.get("clients") or []
    if not clients:
        return LEGACY_CLIENT_LR
    if configured > LEGACY_CLIENT_LR:
        warmup_cfg = int(CROSS_CHECK.get("TARGET_WARMUP_STEPS") or 0)
        if warmup_cfg <= 0 or warmup_cfg > MAX_TARGET_WARMUP_STEPS:
            return LEGACY_CLIENT_LR
    for c in clients:
        hw = client_hardware.get(c) or {}
        if not hw.get("supports_target_lr"):
            return LEGACY_CLIENT_LR
        if configured > LEGACY_CLIENT_LR and not hw.get("supports_target_warmup"):
            return LEGACY_CLIENT_LR
    if schedule and schedule.enabled:
        # Pool persistence pins this value for late peers and restarts.
        progress = _wsd_progress
        phase, target = schedule.offer(progress.tokens, configured)
        log.info("WSD phase=%s appliedTokens=%d targetLr=%.9g", phase, progress.tokens, target)
        return target
    return configured

# ============ CLIENT IDENTITY ============
def _peer_in_trusted(request: Request) -> bool:
    peer = request.client.host if request.client else ""
    try: a = ipaddress.ip_address(peer)
    except Exception: return False
    return any(a in n for n in HARDEN["TRUSTED_PROXY_NETS"])

# ════════════════════════════════════════════════════════════════════
# DROP-IN: country detection from Cloudflare CF-IPCountry
# ════════════════════════════════════════════════════════════════════

# ══════════════════════════════════════════════════════════════════════
# PATCH: IP-based country lookup (fallback when cf-ipcountry unavailable)
# Install one of:
#   pip install iptocc     # ~2 MB, data bundled, no external file
#   pip install geoip2     # needs GeoLite2-Country.mmdb next to server.py
# ══════════════════════════════════════════════════════════════════════
_GEOIP_BACKEND = None
_IPT_OCC_LOOKUP = None
_GEOIP2_READER  = None

try:
    from iptocc import country_code as _IPT_OCC_LOOKUP  # noqa: F401
    _GEOIP_BACKEND = "iptocc"
except ImportError:
    _IPT_OCC_LOOKUP = None
    try:
        import geoip2.database as _geoip2  # noqa: F401
        _mmdb = BASE_DIR / "GeoLite2-Country.mmdb"
        if _mmdb.exists():
            _GEOIP2_READER = _geoip2.Reader(str(_mmdb))
            _GEOIP_BACKEND = "geoip2"
    except ImportError:
        _geoip2 = None
        _GEOIP2_READER = None

if _GEOIP_BACKEND:
    log.info(f"🌍 IP country fallback: {_GEOIP_BACKEND}")
else:
    log.info("🌍 IP country fallback: DISABLED (pip install iptocc to enable)")


def _lookup_country_by_ip(ip: str) -> Optional[str]:
    """Best-effort ISO-3166 alpha-2 country from an IP. Returns None on miss."""
    if not ip or ip == "unknown":
        return None
    ip = ip.strip("[]")
    if _GEOIP_BACKEND == "iptocc" and _IPT_OCC_LOOKUP is not None:
        try:
            cc = _IPT_OCC_LOOKUP(ip)
            if cc and len(cc) == 2 and cc.upper() != "XX":
                return cc.upper()
        except Exception:
            return None
    elif _GEOIP_BACKEND == "geoip2" and _GEOIP2_READER is not None:
        try:
            resp = _GEOIP2_READER.country(ip)
            if resp and resp.country.iso_code:
                return resp.country.iso_code.upper()
        except Exception:
            return None
    return None


# ══════════════════════════════════════════════════════════════════════
# PATCH: persistent country store (survives restart, powers mode=all_time)
# ══════════════════════════════════════════════════════════════════════
USER_COUNTRIES_FILE = DATA_DIR / "user_countries.json"
user_countries: Dict[str, dict] = {}
user_countries_lock = threading.Lock()
_country_save_pending = False


def _canonical_country_id(client_key: str) -> str:
    """Dedup per user (3 devices → 1 person). Anonymous stays per-IP."""
    uid = _user_id_from_key(client_key)   # resolved at runtime, fine
    return f"user:{uid}" if uid else client_key


def _load_user_countries():
    global user_countries
    try:
        if USER_COUNTRIES_FILE.exists():
            with open(USER_COUNTRIES_FILE, "r", encoding="utf-8") as f:
                user_countries = json.load(f)
            log.info(f"🌍 Loaded {len(user_countries)} persisted country entries")
    except Exception as e:
        log.warning(f"country load failed: {e}")
        user_countries = {}


def _save_user_countries():
    global _country_save_pending
    _country_save_pending = False
    try:
        with user_countries_lock:
            snapshot = dict(user_countries)
        tmp = USER_COUNTRIES_FILE.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(snapshot, f, indent=2, sort_keys=True)
        os.replace(tmp, USER_COUNTRIES_FILE)
    except Exception as e:
        log.warning(f"country save failed: {e}")


def _schedule_country_save():
    """Debounce: at most one disk write per 60s, covering all changes."""
    global _country_save_pending
    with user_countries_lock:
        if _country_save_pending:
            return
        _country_save_pending = True
    t = threading.Timer(60.0, _save_user_countries)
    t.daemon = True
    t.start()


def _record_user_country(client_key: str, cc: str, ip: str = ""):
    now = time.time()
    cid = _canonical_country_id(client_key)
    with user_countries_lock:
        entry = user_countries.get(cid)
        if entry:
            entry["country"]   = cc
            entry["last_seen"] = now
            if ip: entry["last_ip"] = ip
        else:
            user_countries[cid] = {
                "country":    cc,
                "first_seen": now,
                "last_seen":  now,
                "last_ip":    ip or "",
            }
    _schedule_country_save()

def get_client_country(request: Request) -> Optional[str]:
    """Prefer cf-ipcountry when the peer is trusted.
    Fall back to IP-based lookup so this works even without Cloudflare."""
    raw = request.headers.get("cf-ipcountry")
    if raw:
        cc = raw.strip().upper()
        if len(cc) == 2 and cc != "XX":
            if _peer_in_trusted(request):
                return cc
    return _lookup_country_by_ip(get_client_ip(request))


try:
    import pycountry as _pycountry
except ImportError:
    _pycountry = None

_ALPHA2_NUMERIC: Optional[dict] = None

def _alpha2_to_numeric(cc: str) -> Optional[str]:
    """'US' -> '840'. pycountry when available, else a built-in fallback
    for the ~60 most likely countries (enough to render the map even
    if you don't install pycountry)."""
    global _ALPHA2_NUMERIC
    if _ALPHA2_NUMERIC is None:
        m: dict = {}
        if _pycountry is not None:
            for c in _pycountry.countries:
                a, n = getattr(c, "alpha_2", None), getattr(c, "numeric", None)
                if a and n:
                    m[a.upper()] = n
        if not m:
            m = {
                "US":"840","GB":"826","FR":"250","DE":"276","JP":"392","CN":"156",
                "IN":"356","BR":"076","RU":"643","CA":"124","AU":"036","NL":"528",
                "ES":"724","IT":"380","KR":"410","MX":"484","PL":"616","SE":"752",
                "NO":"578","FI":"246","DK":"208","CH":"756","AT":"040","BE":"056",
                "IE":"372","PT":"620","GR":"300","TR":"792","IL":"376","AE":"784",
                "SA":"682","ZA":"710","NG":"566","EG":"818","KE":"404","AR":"032",
                "CL":"152","CO":"170","PE":"604","VE":"862","UA":"804","CZ":"203",
                "RO":"642","HU":"348","BG":"100","SG":"702","MY":"458","TH":"764",
                "VN":"704","PH":"608","ID":"360","NZ":"554","HK":"344","TW":"158",
                "XK":"383",
            }
        _ALPHA2_NUMERIC = m
    return _ALPHA2_NUMERIC.get((cc or "").upper())


def stamp_client_country(request: Request) -> Optional[str]:
    """Stamp client_hardware[ck]['country'] and persist to user_countries.
    Cheap, idempotent, safe to call on every request."""
    try:
        cc = get_client_country(request)
        if not cc:
            return None
        ck = get_client_key(request)
        hw = client_hardware.get(ck)
        if hw is not None and hw.get("country") != cc:
            hw["country"] = cc
        _record_user_country(ck, cc, get_client_ip(request))
        return cc
    except Exception:
        return None

def get_client_ip(request: Request) -> str:
    # Forwarding headers are only believed from a trusted proxy; anyone else could forge them.
    nets = HARDEN["TRUSTED_PROXY_NETS"]
    if _peer_in_trusted(request):
        cf = request.headers.get("cf-connecting-ip")
        if cf:
            try:
                return str(ipaddress.ip_address(cf.strip()))
            except ValueError:
                pass
        fwd = request.headers.get("x-forwarded-for")
        if fwd:
            for hop in reversed([h.strip() for h in fwd.split(",") if h.strip()]):
                try:
                    ip = ipaddress.ip_address(hop)
                    if not any(ip in n for n in nets): return str(ip)
                except ValueError: continue
    return request.client.host if request.client else "unknown"


def _safe_delta_key(client_key: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "_", str(client_key or "unknown"))

# ============ v2.4: MULTI-DEVICE ============
# A single account can run training on multiple devices. Each device sends a
# stable X-Client-Device header (persisted client-side as device_id.json). The
# server keys every per-client dict on "user:<uuid>:dev:<device>" so two
# devices are treated as distinct training clients (separate pools, separate
# delta slots, separate quotas, separate hardware sigs). User-level operations
# (bans, flags, trust credit, token accounting) still key on the bare UUID.
_DEVICE_ID_RE = re.compile(r'[^A-Za-z0-9_-]')

def _sanitize_device_id(raw: Optional[str]) -> Optional[str]:
    if not raw: return None
    s = _DEVICE_ID_RE.sub('', str(raw))[:32]
    return s or None

def _user_id_from_key(client_key: str) -> Optional[str]:
    """Extract user UUID from 'user:<uuid>' or 'user:<uuid>:dev:<device>'.
    Returns None for 'ip:<ip>' or anything else."""
    if not client_key or not client_key.startswith("user:"):
        return None
    rest = client_key[5:]
    if ":dev:" in rest:
        return rest.split(":dev:", 1)[0] or None
    return rest or None

def get_client_key(request: Request) -> str:
    auth_header = request.headers.get("authorization")
    if auth_header and auth_header.startswith("Bearer "):
        token = auth_header[7:].strip()
        # Runs on the event loop (country middleware); one dict read is atomic, and taking users_lock
        # here would stall every request behind a users.json rewrite.
        user_uuid = _session_owner(token)
        if user_uuid:
            dev = _sanitize_device_id(request.headers.get("X-Client-Device"))
            return f"user:{user_uuid}:dev:{dev}" if dev else f"user:{user_uuid}"
    # Anonymous clients stay ip-keyed — no device suffix, keeps NAT ambiguity intact
    return f"ip:{get_client_ip(request)}"

def _banned_reason(request: Request) -> Optional[str]:
    ck = get_client_key(request)
    if _is_client_banned(ck): return f"client banned ({ck})"
    uid = _user_id_from_key(ck)
    if uid and _is_user_banned(uid): return f"account suspended ({uid})"
    if is_blacklisted(get_client_ip(request)): return "subnet temporarily blacklisted"
    return None

# ============ MINIMUM CLIENT VERSION ============
MIN_CLIENT_VERSION_FILE = CHECKPOINT_DIR / "min_client_version.json"
_min_client_version = ""
_block_unversioned = bool(_HF_DIFF.min_client_version) or _env_bool("CROWDGPT_BLOCK_UNVERSIONED", "1")
# Deltas must carry the 4.13 projection once the anchor has passed. The version header alone
# is not enough: a build that omits it, or a task whose createdAt the client ignored, still
# uploads a `plain` delta and the pool silently pairs it with an `embproj1` one. The server
# never read deltaSchema at all, so that pair only showed up as norm_ratio ~3 and cos ~0.07.
_EMB_SHARED_AT = os.getenv("CROWDGPT_EMB_SHARED_AT", "2026-12-05T18:00:00Z")

def _projection_required() -> bool:
    mc = globals().get("MODEL_CONFIG")
    if isinstance(mc, dict):
        try:
            if float(mc.get("embShared", 0.1)) >= 1.0:
                return False
        except (TypeError, ValueError):
            pass
    try:
        anchor = datetime.fromisoformat(_EMB_SHARED_AT.replace("Z", "+00:00"))
        return datetime.now(timezone.utc) >= anchor
    except Exception:
        return False

def _vtuple(v) -> tuple:
    try: return tuple(int(x) for x in str(v).strip().split("-")[0].split(".")[:4])
    except Exception: return ()

def _effective_min_client_version(file_v: str) -> str:
    env_v = os.getenv("CROWDGPT_MIN_CLIENT_VERSION", "").strip()
    # The empty candidate wins if all versions are invalid or absent.
    return max(("", env_v, file_v, _HF_DIFF.min_client_version), key=_vtuple)

def _load_min_client_version() -> str:
    file_v = ""
    try:
        if MIN_CLIENT_VERSION_FILE.exists():
            file_v = str(json.loads(MIN_CLIENT_VERSION_FILE.read_text()).get("min", "")).strip()
    except Exception:
        file_v = ""
    return _effective_min_client_version(file_v)

def _set_min_client_version(v: str) -> None:
    global _min_client_version
    # Persist only the operator's choice so disabling periodic removes its floor.
    tmp = MIN_CLIENT_VERSION_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps({"min": v, "set_at": time.time()})); os.replace(tmp, MIN_CLIENT_VERSION_FILE)
    _min_client_version = _effective_min_client_version(v)

_min_client_version = _load_min_client_version()

def _version_gate(request: Request):
    if not _min_client_version: return None
    hdr = request.headers.get("X-Client-Version")
    if hdr is None:
        if not _block_unversioned: return None
        cv = (0,)
    else:
        cv = _vtuple(hdr)
        if not cv: cv = (0,)
    if cv >= _vtuple(_min_client_version): return None
    return Response(content=json.dumps({"status": "update_required", "minVersion": _min_client_version,
                                        "message": f"Client {hdr or 'unknown'} is too old; update to {_min_client_version}+"}).encode(),
                    status_code=426, media_type="application/json", headers={"X-Status": "update"})

# ============ DELTA CODEC GATE ============
# Peers that advertised `X-Client-Delta-Codec: sparse` and then uploaded a DENSE delta.
#
# The header is a build-time capability (`CODEC_CAPABILITY`), not the codec the client actually
# used: when `crowd_sparse` is missing or too old next to client.py, `_effective_codec()` falls
# back to dense while the header keeps claiming sparse.  Such a peer passes this gate, trains
# for twenty minutes, uploads 1.26 GB and is refused — measured on the 2026-12-01/02 log as 176
# refusals across 8 peers, one of them retrying for twelve hours straight, and none of it visible
# outside a log.warning in a 117k-line file.  Remembering the peer turns that into a two-second
# refusal and, more importantly, keeps it out of a pool where it holds a seat it cannot fill
# (that is what left pools sitting at 1/2 and 1/3 until the round watchdog discarded them).
_DENSE_LIARS: Dict[str, float] = {}
_DENSE_LIAR_TTL_S = 6 * 3600     # one retry window per peer, so a fixed client recovers by itself
# The writers run on the event loop (routes) while /fl/round_status reads from the threadpool,
# and iterating a dict another thread is resizing raises RuntimeError — which would turn the
# endpoint every client polls into a 500.  One lock, three tiny helpers.
_DENSE_LIARS_LOCK = threading.Lock()


def _mark_dense_liar(client_key: str) -> bool:
    """Record a peer that advertised sparse and uploaded dense. True if it is newly recorded."""
    now = time.time()
    with _DENSE_LIARS_LOCK:
        if len(_DENSE_LIARS) > 512:      # expired entries are read-filtered, so drop them here
            for k in [k for k, t in _DENSE_LIARS.items() if now - t >= _DENSE_LIAR_TTL_S]:
                _DENSE_LIARS.pop(k, None)
        new = client_key not in _DENSE_LIARS
        _DENSE_LIARS[client_key] = now
    return new


def _dense_liar_age(client_key: str) -> Optional[float]:
    with _DENSE_LIARS_LOCK:
        t = _DENSE_LIARS.get(client_key)
    return None if t is None else time.time() - t


def _dense_liars_snapshot(ttl_s: float) -> Dict[str, float]:
    now = time.time()
    with _DENSE_LIARS_LOCK:
        return {k: now - t for k, t in _DENSE_LIARS.items() if now - t < ttl_s}


def _delta_codec_gate(request: Request):
    """Refuse a client that cannot ship the codec this deployment *requires*.

    Only active under `DENSE_DELTA_POLICY == "reject"`.  With "deprecated" nothing is refused
    here: a peer that falls back to dense is allowed to train, and its delta is accepted and
    marked deprecated at submit time.  Refusing at task time was the cheaper half of the
    strict mode (it spent no GPU), but it still turned an upgrade into a lockout — and a
    locked-out peer is indistinguishable from a dead one in every other number this server
    reports.
    """
    if CLIENT_CODEC != "sparse" or DENSE_DELTA_POLICY != "reject": return None
    try: client_key = get_client_key(request)
    except Exception: client_key = ""
    lied_at = _dense_liar_age(client_key) if client_key else None
    if lied_at is not None and lied_at < _DENSE_LIAR_TTL_S:
        log.info(f"🚫 refusing {client_key}: advertises sparse but uploaded a dense delta "
                 f"{int(lied_at / 60)} min ago")
        return Response(content=json.dumps({
            "status": "update_required",
            "reason": "codec_header_lies",
            "detail": ("Your client sends X-Client-Delta-Codec: sparse but uploads a DENSE delta, "
                       "which means crowd_sparse.py next to client.py is missing or from an older "
                       "release. Reinstall both files from the same release."),
            "requires": {"deltaCodec": "sparse", "sparseFrac": CLIENT_SPARSE_FRAC}}).encode(),
            status_code=426, media_type="application/json",
            headers={"X-Status": "update", "X-Required-Codec": "sparse"})
    got = str(request.headers.get("X-Client-Delta-Codec") or "").strip().lower()
    if got == "sparse": return None
    log.info(f"🚫 refusing {client_key or 'a client'} without sparse support "
             f"(X-Client-Delta-Codec={got or 'absent'})")
    return Response(content=json.dumps({
        "status": "update_required",
        "reason": "sparse_delta_required",
        "detail": ("This deployment only accepts sparse (SPK1) deltas: update client.py, "
                   "which then sends X-Client-Delta-Codec: sparse."),
        "requires": {"deltaCodec": "sparse", "sparseFrac": CLIENT_SPARSE_FRAC}}).encode(),
        status_code=426, media_type="application/json",
        headers={"X-Status": "update", "X-Required-Codec": "sparse"})

# ============ ENGRAM CODEC GATE ============
_ENGRAM_LIARS: Dict[str, float] = {}
_ENGRAM_LIAR_TTL_S = 6 * 3600
_ENGRAM_LIARS_LOCK = threading.Lock()


def _mark_engram_liar(client_key: str) -> bool:
    """Record a peer that advertised q4 engram support but uploaded bf16."""
    now = time.time()
    with _ENGRAM_LIARS_LOCK:
        if len(_ENGRAM_LIARS) > 512:
            for k in [k for k, t in _ENGRAM_LIARS.items() if now - t >= _ENGRAM_LIAR_TTL_S]:
                _ENGRAM_LIARS.pop(k, None)
        new = client_key not in _ENGRAM_LIARS
        _ENGRAM_LIARS[client_key] = now
    return new


def _engram_liar_age(client_key: str) -> Optional[float]:
    with _ENGRAM_LIARS_LOCK:
        t = _ENGRAM_LIARS.get(client_key)
    return None if t is None else time.time() - t


def _engram_codec_gate(request: Request):
    """Refuse engram-active clients that cannot ship q4 when ENGRAM_CODEC_POLICY == 'reject'.

    Under the default 'prefer' policy nothing is refused here so rolling upgrades stay seamless:
    updated clients (4.24+) see targetEngramCodec='q4' and ship q4, while older clients keep
    shipping bf16 until the operator flips CROWDGPT_ENGRAM_CODEC_POLICY=reject (or bumps
    min_client_version).
    """
    if CLIENT_ENGRAM_CODEC != "q4" or ENGRAM_CODEC_POLICY != "reject":
        return None
    if str(request.headers.get("X-Client-Engram", "1")).strip() == "0":
        return None
    try: client_key = get_client_key(request)
    except Exception: client_key = ""
    lied_at = _engram_liar_age(client_key) if client_key else None
    if lied_at is not None and lied_at < _ENGRAM_LIAR_TTL_S:
        log.info(f"🚫 refusing {client_key}: advertises q4 engram codec but uploaded bf16 "
                 f"{int(lied_at / 60)} min ago")
        return Response(content=json.dumps({
            "status": "update_required",
            "reason": "engram_codec_header_lies",
            "detail": ("Your client advertises X-Client-Engram-Codec: q4 but uploaded a bf16 "
                       "engram delta. Reinstall client.py from the latest release."),
            "requires": {"engramCodec": "q4"}}).encode(),
            status_code=426, media_type="application/json",
            headers={"X-Status": "update", "X-Required-Engram-Codec": "q4"})
    got = str(request.headers.get("X-Client-Engram-Codec") or "").strip().lower()
    if got == "q4":
        return None
    log.info(f"🚫 refusing {client_key or 'a client'} without q4 engram support "
             f"(X-Client-Engram-Codec={got or 'absent'})")
    return Response(content=json.dumps({
        "status": "update_required",
        "reason": "engram_q4_required",
        "detail": ("This deployment requires 4-bit quantized engram deltas (q4): update client.py, "
                   "which then sends X-Client-Engram-Codec: q4."),
        "requires": {"engramCodec": "q4"}}).encode(),
        status_code=426, media_type="application/json",
        headers={"X-Status": "update", "X-Required-Engram-Codec": "q4"})


def _parse_client_model_versions(raw: Optional[str]) -> set:
    if not raw:
        return set()
    out = set()
    for part in str(raw).split(","):
        p = part.strip().lower()
        if p in ("1.6", "v1.6"):
            out.add("v1.6")
        elif p in ("1.7", "v1.7"):
            out.add("v1.7")
        elif p in ("1.8", "v1.8"):
            out.add("v1.8")
        elif p:
            if p[0].isdigit() and "." in p:
                out.add(f"v{p}")
            else:
                out.add(p)
    return out


def _model_version_gate(request: Request):
    """Refuse clients that do not advertise support for the active model architecture.

    Completely dormant on v1.6 (returns None immediately). When CROWDGPT_MODEL_VERSION=v1.7
    is enabled, requires ``v1.7`` in ``X-Client-Model-Versions`` so pre-4.36 v1.6-only clients
    receive HTTP 426 and auto-update cleanly instead of crashing on a CrowdV17 checkpoint.
    """
    active = globals().get("MODEL_VERSION", "v1.6")
    if active == "v1.6":
        return None
    supported = _parse_client_model_versions(request.headers.get("X-Client-Model-Versions"))
    if active in supported:
        return None
    try: client_key = get_client_key(request)
    except Exception: client_key = ""
    log.info(f"🚫 refusing {client_key or 'a client'} without {active} model support "
             f"(X-Client-Model-Versions={request.headers.get('X-Client-Model-Versions') or 'absent'})")
    return Response(content=json.dumps({
        "status": "update_required",
        "reason": "model_version_required",
        "detail": (f"This deployment is training Crowd-{active}: update client.py to 4.36+, "
                   f"which advertises {active} in X-Client-Model-Versions."),
        "requires": {"modelVersion": active}}).encode(),
        status_code=426, media_type="application/json",
        headers={"X-Status": "update", "X-Required-Model-Version": active})

# ============ SUBNET HELPERS ============
def get_subnet(ip: str) -> str:
    if not ip or ip == "unknown": return "unknown"
    parts = ip.split(".")
    if len(parts) == 4: return ".".join(parts[:3]) + ".0/24"
    return ip
def is_blacklisted(ip: str) -> bool:
    subnet = get_subnet(ip)
    _lock = globals().get("_subnet_ban_lock")
    if _lock is not None: _lock.acquire()
    try:
        if subnet in blacklisted_subnets:
            if time.time() < blacklisted_subnets[subnet]: return True
            del blacklisted_subnets[subnet]
        return False
    finally:
        if _lock is not None: _lock.release()
def ban_subnet(ip: str, reason: str, hours: int = 24):
    PUB.event("subnet_ban", hours=hours, reason=reason)
    subnet = get_subnet(ip)
    _lock = globals().get("_subnet_ban_lock")
    if _lock is not None: _lock.acquire()
    try:
        blacklisted_subnets[subnet] = time.time() + hours * 3600
    finally:
        if _lock is not None: _lock.release()
    log.warning(f"🔨 BANNED {subnet} for {hours}h — {reason}")

def _flag_byzantine(client_key: str, client_ip: str, reason: str):
    PUB.event("flag", user=PUB.who(client_key), reason=reason)
    log.warning(f"🚩 BYZANTINE FLAG: {client_key} ({client_ip}) — {reason}")
    with users_lock:
        uid = _user_id_from_key(client_key)
        if uid and uid in users_db["users"]:
            u = users_db["users"][uid]
            u["stats"]["byzantine_flags"] = u["stats"].get("byzantine_flags", 0) + 1
            u["stats"]["last_flag"] = datetime.now(timezone.utc).isoformat()
            u["stats"]["last_flag_reason"] = reason
            _ap = globals().get("ADAPTIVE_POLICY")
            if _ap is not None:
                _ap.record_violation(u["stats"], reason)
            save_users_db()
    if client_ip and client_ip != "unknown":
        subnet = get_subnet(client_ip)
        _lock = globals().get("_subnet_ban_lock")
        if _lock is not None: _lock.acquire()
        try:
            count = byzantine_flag_counts.get(subnet, 0) + 1
            byzantine_flag_counts[subnet] = count
        finally:
            if _lock is not None: _lock.release()
        if count >= CROSS_CHECK["BAN_THRESHOLD"]:
            ban_subnet(client_ip, f"subnet has {count} byzantine flags")

# Deltas whose client declared an OOM-driven batch reduction. They are still
# judged by the objective gate; they are only spared the byzantine flag, because a
# smaller effective batch is a legitimate hardware response, not an attack. Before
# this, a 16 GB volunteer that halved its batch changed its own hardware signature
# mid-life and its deltas were flagged as cross-check outliers.
_OOM_EXEMPT = {"count": 0}


def _describe_delta_config(md: dict) -> str:
    """The configuration a peer declared when it submitted, on the flag line.

    A flag without the submitter's own numbers is unactionable. Both false-positive
    classes this project has hit looked like cheating from the reason alone: a small
    card halving its batch after an OOM (now declared via oomDownscales) and a
    pre-degraded CPU-head client embedding from a bf16 cast. Neither was visible in
    "cross-check outlier in pool X".
    """
    keys = ("paradigm", "declaredBatchSize", "actualBatchSize", "oomDownscales",
            "actualSteps", "headOnGpu", "headDtype", "streamDtype")
    parts = [f"{k}={md[k]}" for k in keys if md.get(k) is not None]
    loss = md.get("lastLoss")
    if isinstance(loss, (int, float)):
        parts.append(f"loss={float(loss):.4f}")
    tokens = md.get("tokensProcessed")
    if isinstance(tokens, (int, float)):
        parts.append(f"tokens={int(tokens)}")
    return " ".join(parts) if parts else "no declared config"


def _flag_byzantine_from_delta(path: str, reason: str):
    try:
        with open(path, 'rb') as f:
            ml = struct.unpack('<I', f.read(4))[0]
            md = json.loads(f.read(ml).decode('utf-8'))
        downscales = int(md.get("oomDownscales") or 0)
        if downscales > 0:
            _OOM_EXEMPT["count"] += 1
            log.info(f"🩹 {md.get('nodeKey', 'unknown')}: declared {downscales} OOM "
                     f"downscale(s) — not flagging ({reason}); the delta is still judged "
                     f"by the objective gate")
            return
        _flag_byzantine(md.get("nodeKey", "unknown"), md.get("nodeIp", "unknown"),
                        f"{reason} [{_describe_delta_config(md)}]")
    except Exception as e: log.warning(f"Could not flag delta {path}: {e}")

# ============ DATASET STATE ============
def save_dataset_state():
    try:
        payload = {"datasetInfo": dataset_info, "dataPosition": data_position,
                   "datasetStats": dataset_stats}
        _aux_cfg = globals().get("AUX_DATASET_CONFIG") or {}
        if (_aux_cfg.get("repoId") or "").strip():
            payload["auxDatasetInfo"] = aux_dataset_info
            payload["auxDataPosition"] = aux_data_position
            payload["auxDatasetStats"] = aux_dataset_stats
        _write_json_atomic(DATASET_CACHE_FILE, payload)
    except Exception as e: log.error(f"❌ save_dataset_state: {e}")

def load_dataset_state():
    global dataset_info, data_position, dataset_stats
    global aux_dataset_info, aux_data_position, aux_dataset_stats
    try:
        if DATASET_CACHE_FILE.exists():
            with open(DATASET_CACHE_FILE, 'r', encoding='utf-8') as f: state = json.load(f)
            dataset_info.update(state.get("datasetInfo", {}))
            data_position.update(state.get("dataPosition", {}))
            dataset_stats.update(state.get("datasetStats", {}))
            log.info(f"📂 dataset state: epoch={data_position.get('epoch')} pos={data_position.get('permutationPos')} chunk={data_position.get('currentChunkIdx')}")
            _aux_repo = ((globals().get("AUX_DATASET_CONFIG") or {}).get("repoId") or "").strip()
            _saved_aux = state.get("auxDatasetInfo") or {}
            if _aux_repo and _saved_aux.get("repoId") == _aux_repo:
                aux_dataset_info.update(_saved_aux)
                aux_data_position.update(state.get("auxDataPosition", {}))
                aux_dataset_stats.update(state.get("auxDatasetStats", {}))
                log.info(f"📂 aux dataset state ({_aux_repo}): epoch={aux_data_position.get('epoch')} "
                         f"pos={aux_data_position.get('permutationPos')} chunk={aux_data_position.get('currentChunkIdx')}")
    except Exception as e: log.error(f"❌ load_dataset_state: {e}")

# ============ HF CHUNK DISCOVERY ============
def _discover_hf_chunk_indices(repo_id: Optional[str] = None) -> Optional[List[int]]:
    if not globals().get("HF_AVAILABLE", False): return None
    target_repo = (repo_id or DATASET_REPO_ID).strip()
    if not target_repo: return None
    try:
        api = HfApi(token=globals().get("HF_TOKEN") or None)
        files = api.list_repo_files(target_repo, repo_type="dataset")
        indices = set()
        for f in files:
            m = re.search(r'(?:^|/)chunk_(\d+)\.bin$', f)
            if m: indices.add(int(m.group(1)))
        if indices: return sorted(indices)
        log.warning(f"⚠️ No chunk_*.bin files in HF dataset {target_repo}")
        return None
    except Exception as e:
        log.warning(f"⚠️ Could not query HF dataset {target_repo}: {e}"); return None

def _discover_local_chunk_indices() -> Optional[List[int]]:
    chunks_dir = globals().get("STATE_DIR", BASE_DIR) / "chunks"
    if not chunks_dir.exists(): return None
    indices = []
    for f in chunks_dir.iterdir():
        m = re.match(r'^chunk_(\d+)\.bin$', f.name)
        if m: indices.append(int(m.group(1)))
    return sorted(indices) if indices else None

def _reconcile_chunk_indices(hf_indices=None, local_indices=None, *, pre_fetched: bool = False):
    if not pre_fetched:
        hf_indices = _discover_hf_chunk_indices()
        local_indices = _discover_local_chunk_indices()
    old_total = int(dataset_info.get("totalChunks", 0) or 0)
    old_indices = list(dataset_info.get("validChunkIndices") or [])
    if hf_indices is not None:
        source, indices = "HF", hf_indices
    elif local_indices is not None:
        source, indices = "local", local_indices
    elif old_indices:
        source, indices = "cached", sorted(set(int(i) for i in old_indices))
        log.warning(f"⚠️ Live chunk discovery unavailable; preserving {len(indices)} cached chunk indices")
    else:
        fallback_total = max(0, int(DATASET_CONFIG.get("totalChunks", 0) or 0))
        if fallback_total > 0:
            source = "config"
            indices = list(range(fallback_total))
            log.warning(f"⚠️ Chunk discovery failed; fallback to config range(0..{fallback_total-1})")
        else:
            source = "unavailable"
            indices = []
            log.warning("⚠️ Chunk discovery failed and no cached/local chunks are available; "
                        "refusing to fabricate chunk indices until HF discovery succeeds "
                        "(set CROWDGPT_FALLBACK_CHUNKS to override)")
    dataset_info["validChunkIndices"] = indices
    dataset_info["totalChunks"] = len(indices)
    if not indices:
        dataset_info["initialized"] = False
        dataset_info["lastChecked"] = datetime.now(timezone.utc).isoformat()
        save_dataset_state()
        return
    changed = old_total != len(indices) or (bool(old_indices) and old_indices != indices)
    if changed:
        old_perm = list(data_position.get("permutation") or [])
        pos = int(data_position.get("permutationPos", 0) or 0)
        new_set = set(indices)
        # Growing-dataset merge: if all existing chunks in the active permutation still exist,
        # keep already-consumed progress untouched and splice newly uploaded chunks into the
        # remaining unconsumed tail (shuffled when SHUFFLE_CHUNKS is enabled).
        if old_perm and 0 <= pos < len(old_perm) and all(c in new_set for c in old_perm):
            old_set = set(old_perm)
            added = [c for c in indices if c not in old_set]
            if added:
                prefix = old_perm[:pos + 1]
                tail = old_perm[pos + 1:] + added
                if FL_CONFIG.get("SHUFFLE_CHUNKS", True):
                    random.shuffle(tail)
                data_position["permutation"] = prefix + tail
                data_position["currentChunkIdx"] = data_position["permutation"][pos]
                log.info(f"📈 Growing dataset reconciled ({source}): {old_total} → {len(indices)} "
                         f"(+{len(added)} new chunks spliced into unconsumed tail; preserved pos={pos})")
        else:
            log.warning(f"🔧 Chunk indices reconciled ({source}): {old_total} → {len(indices)}")
            data_position["permutation"] = []; data_position["permutationPos"] = 0
            data_position["consumed_through_pos"] = -1
            data_position["currentChunkIdx"] = indices[0]
    else:
        log.info(f"✅ Chunk indices verified ({source}): count={len(indices)}")
    dataset_info["initialized"] = True
    dataset_info["lastChecked"] = datetime.now(timezone.utc).isoformat()
    save_dataset_state()

def _reconcile_aux_chunk_indices(hf_indices=None, *, pre_fetched: bool = False):
    """Discover and reconcile valid chunk indices for the optional auxiliary dataset.

    Never fabricates chunk indices and never blocks primary dataset training when
    the auxiliary repository is unreachable or empty.
    """
    aux_cfg = globals().get("AUX_DATASET_CONFIG") or {}
    repo_id = (aux_cfg.get("repoId") or "").strip()
    if not repo_id:
        aux_dataset_info["repoId"] = ""
        aux_dataset_info["validChunkIndices"] = []
        aux_dataset_info["totalChunks"] = 0
        aux_dataset_info["initialized"] = False
        return
    if not pre_fetched:
        hf_indices = _discover_hf_chunk_indices(repo_id)
    prev_repo = (aux_dataset_info.get("repoId") or "").strip()
    same_repo = (prev_repo == repo_id)
    old_total = int(aux_dataset_info.get("totalChunks", 0) or 0) if same_repo else 0
    old_indices = list(aux_dataset_info.get("validChunkIndices") or []) if same_repo else []
    aux_dataset_info["repoId"] = repo_id
    if hf_indices is not None:
        source, indices = "HF", sorted(set(int(i) for i in hf_indices))
    elif old_indices:
        source, indices = "cached", sorted(set(int(i) for i in old_indices))
        log.warning(f"⚠️ Live aux chunk discovery unavailable for {repo_id}; "
                    f"preserving {len(indices)} cached chunk indices")
    else:
        source, indices = "unavailable", []
        log.warning(f"⚠️ Aux dataset {repo_id} chunk discovery unavailable; "
                    f"falling back to primary dataset until HF discovery succeeds")
    aux_dataset_info["validChunkIndices"] = indices
    aux_dataset_info["totalChunks"] = len(indices)
    if not indices:
        aux_dataset_info["initialized"] = False
        aux_dataset_info["lastChecked"] = datetime.now(timezone.utc).isoformat()
        save_dataset_state()
        return
    changed = (not same_repo) or old_total != len(indices) or (bool(old_indices) and old_indices != indices)
    if changed:
        old_perm = list(aux_data_position.get("permutation") or []) if same_repo else []
        pos = int(aux_data_position.get("permutationPos", 0) or 0) if same_repo else 0
        new_set = set(indices)
        if old_perm and 0 <= pos < len(old_perm) and all(c in new_set for c in old_perm):
            old_set = set(old_perm)
            added = [c for c in indices if c not in old_set]
            if added:
                prefix = old_perm[:pos + 1]
                tail = old_perm[pos + 1:] + added
                if FL_CONFIG.get("SHUFFLE_CHUNKS", True):
                    random.shuffle(tail)
                aux_data_position["permutation"] = prefix + tail
                aux_data_position["currentChunkIdx"] = aux_data_position["permutation"][pos]
                log.info(f"📈 Aux dataset {repo_id} reconciled ({source}): {old_total} → {len(indices)} "
                         f"(+{len(added)} new chunks spliced; preserved pos={pos})")
        else:
            log.info(f"📦 Aux dataset {repo_id} reconciled ({source}): {old_total} → {len(indices)} chunks")
            aux_data_position["permutation"] = []
            aux_data_position["permutationPos"] = 0
            aux_data_position["consumed_through_pos"] = -1
            aux_data_position["currentChunkIdx"] = indices[0]
            if not same_repo:
                aux_data_position["epoch"] = 0
                if isinstance(globals().get("aux_dataset_stats"), dict):
                    aux_dataset_stats["totalTokensTrained"] = 0
                    aux_dataset_stats["epochsCompleted"] = 0
                    aux_dataset_stats["totalShardsProcessed"] = 0
    else:
        log.info(f"✅ Aux dataset {repo_id} chunks verified ({source}): count={len(indices)}")
    aux_dataset_info["initialized"] = True
    aux_dataset_info["lastChecked"] = datetime.now(timezone.utc).isoformat()
    save_dataset_state()

def initialize_dataset():
    _reconcile_chunk_indices()
    if ((globals().get("AUX_DATASET_CONFIG") or {}).get("repoId") or "").strip():
        _reconcile_aux_chunk_indices()

def _ensure_dataset_initialized() -> bool:
    """Initialize dataset chunk indices without holding ``shard_lock`` during
    HF network or disk discovery."""
    _aux_repo = ((globals().get("AUX_DATASET_CONFIG") or {}).get("repoId") or "").strip()
    _aux_info = globals().get("aux_dataset_info")
    with shard_lock:
        primary_ready = bool(dataset_info["initialized"])
        aux_needed = bool(_aux_repo and isinstance(_aux_info, dict) and not _aux_info.get("initialized"))
        if primary_ready and not aux_needed:
            return True
    hf_indices = local_indices = None
    if not primary_ready:
        hf_indices = _discover_hf_chunk_indices()
        local_indices = _discover_local_chunk_indices()
    aux_hf_indices = _discover_hf_chunk_indices(_aux_repo) if aux_needed else None
    with shard_lock:
        if not dataset_info["initialized"]:
            _reconcile_chunk_indices(
                hf_indices=hf_indices,
                local_indices=local_indices,
                pre_fetched=True,
            )
        if aux_needed and not _aux_info.get("initialized"):
            _reconcile_aux_chunk_indices(hf_indices=aux_hf_indices, pre_fetched=True)
        return bool(dataset_info["initialized"])

def dataset_refresh_loop():
    """Periodically poll HF for newly uploaded chunks on growing datasets (v1.7+)
    without restarting or resetting epoch progress.

    Network/disk discovery runs outside ``shard_lock`` so ``/fl/task`` and pool
    activation never block while waiting on Hugging Face; the lock is only held
    briefly to apply the discovered list.
    """
    if globals().get("MODEL_VERSION", "v1.6") == "v1.6":
        return
    interval = int(globals().get("DATASET_REFRESH_INTERVAL_S", 1800) or 0)
    if interval <= 0:
        return
    while True:
        time.sleep(max(60, interval))
        try:
            hf_indices = _discover_hf_chunk_indices()
            local_indices = _discover_local_chunk_indices()
            with shard_lock:
                _reconcile_chunk_indices(hf_indices=hf_indices, local_indices=local_indices, pre_fetched=True)
        except Exception as e:
            log.warning(f"⚠️ Periodic dataset refresh failed: {e}")
        _aux_repo = ((globals().get("AUX_DATASET_CONFIG") or {}).get("repoId") or "").strip()
        if _aux_repo:
            try:
                aux_hf_indices = _discover_hf_chunk_indices(_aux_repo)
                with shard_lock:
                    _reconcile_aux_chunk_indices(hf_indices=aux_hf_indices, pre_fetched=True)
            except Exception as e:
                log.warning(f"⚠️ Periodic aux dataset refresh failed ({_aux_repo}): {e}")

# ============ CHUNK SCHEDULER ============
def _generate_epoch_permutation(n: int) -> List[int]:
    valid = dataset_info.get("validChunkIndices") or []
    perm = list(valid) if valid else list(range(n))
    if FL_CONFIG.get("SHUFFLE_CHUNKS", True): random.shuffle(perm)
    return perm

def _ensure_permutation() -> bool:
    valid = dataset_info.get("validChunkIndices") or []
    expected_len = len(valid) if valid else dataset_info.get("totalChunks", 0)
    if expected_len <= 0: return False
    perm = data_position.get("permutation") or []
    needs_regen = len(perm) != expected_len
    if not needs_regen and valid:
        valid_set = set(valid)
        needs_regen = any(idx not in valid_set for idx in perm)
    if not needs_regen: return False
    data_position["permutation"] = _generate_epoch_permutation(expected_len)
    data_position["permutationPos"] = 0
    data_position["consumed_through_pos"] = -1
    data_position["currentChunkIdx"] = data_position["permutation"][0]
    log.info(f"🎲 New epoch permutation ({expected_len} chunks) → first chunk {data_position['currentChunkIdx']}")
    return True

def _advance_chunk_pointer():
    global data_position, dataset_stats
    if _ensure_permutation():
        dataset_stats["totalShardsProcessed"] += 1
        dataset_stats["lastUpdate"] = datetime.now(timezone.utc).isoformat()
        return
    total = len(data_position.get("permutation", []))
    if total <= 0: return
    data_position["permutationPos"] += 1
    if data_position["permutationPos"] >= total:
        data_position["epoch"] += 1
        dataset_stats["epochsCompleted"] += 1
        data_position["permutation"] = _generate_epoch_permutation(total)
        data_position["permutationPos"] = 0
        data_position["consumed_through_pos"] = -1
        log.info(f"🔄 epoch {data_position['epoch']} started")
    data_position["currentChunkIdx"] = data_position["permutation"][data_position["permutationPos"]]
    dataset_stats["totalShardsProcessed"] += 1
    dataset_stats["lastUpdate"] = datetime.now(timezone.utc).isoformat()

def _crash_recovery():
    perm = data_position.get("permutation", [])
    if not perm: return
    pos = data_position.get("permutationPos", 0)
    consumed = data_position.get("consumed_through_pos", -1)
    if consumed < pos: return
    old_pos = pos
    data_position["permutationPos"] = pos + 1
    if data_position["permutationPos"] >= len(perm):
        data_position["epoch"] += 1
        data_position["permutation"] = _generate_epoch_permutation(len(perm))
        data_position["permutationPos"] = 0
        data_position["consumed_through_pos"] = -1
    data_position["currentChunkIdx"] = data_position["permutation"][data_position["permutationPos"]]
    log.info(f"🔄 Crash recovery: pos {old_pos} → {data_position['permutationPos']}")
    save_dataset_state()

def _ensure_aux_permutation() -> bool:
    valid = aux_dataset_info.get("validChunkIndices") or []
    expected_len = len(valid)
    if expected_len <= 0: return False
    perm = aux_data_position.get("permutation") or []
    needs_regen = len(perm) != expected_len
    if not needs_regen:
        valid_set = set(valid)
        needs_regen = any(idx not in valid_set for idx in perm)
    if not needs_regen: return False
    new_perm = list(valid)
    if FL_CONFIG.get("SHUFFLE_CHUNKS", True): random.shuffle(new_perm)
    aux_data_position["permutation"] = new_perm
    aux_data_position["permutationPos"] = 0
    aux_data_position["consumed_through_pos"] = -1
    aux_data_position["currentChunkIdx"] = new_perm[0]
    log.info(f"🎲 New aux epoch permutation ({expected_len} chunks) → first chunk {aux_data_position['currentChunkIdx']}")
    return True

def _advance_aux_chunk_pointer():
    if _ensure_aux_permutation():
        aux_dataset_stats["totalShardsProcessed"] += 1
        aux_dataset_stats["lastUpdate"] = datetime.now(timezone.utc).isoformat()
        return
    total = len(aux_data_position.get("permutation", []))
    if total <= 0: return
    aux_data_position["permutationPos"] += 1
    if aux_data_position["permutationPos"] >= total:
        aux_data_position["epoch"] += 1
        aux_dataset_stats["epochsCompleted"] += 1
        new_perm = list(aux_dataset_info.get("validChunkIndices") or range(total))
        if FL_CONFIG.get("SHUFFLE_CHUNKS", True): random.shuffle(new_perm)
        aux_data_position["permutation"] = new_perm
        aux_data_position["permutationPos"] = 0
        aux_data_position["consumed_through_pos"] = -1
        log.info(f"🔄 Aux dataset epoch {aux_data_position['epoch']} started")
    aux_data_position["currentChunkIdx"] = aux_data_position["permutation"][aux_data_position["permutationPos"]]
    aux_dataset_stats["totalShardsProcessed"] += 1
    aux_dataset_stats["lastUpdate"] = datetime.now(timezone.utc).isoformat()

def _power_solo_mathmix_max_tokens() -> int:
    aux_cfg = globals().get("AUX_DATASET_CONFIG") or {}
    raw = aux_cfg.get("powerSoloMaxTokens")
    if raw is None:
        return 10_000_000_000
    try:
        return max(0, int(raw))
    except (TypeError, ValueError):
        return 10_000_000_000

def _power_solo_mathmix_exhausted() -> bool:
    """Power-solo MathMix ends once the configured applied-token budget is reached
    (default 10B tokens; 0 disables the cap). Counting chunk-pointer wraps would stop
    after ~50 tasks (~410M tokens) because each task samples one ~8.2M sub-chunk out
    of a 200M-token chunk."""
    aux_cfg = globals().get("AUX_DATASET_CONFIG") or {}
    if not aux_cfg.get("powerSolo"):
        return False
    max_tokens = _power_solo_mathmix_max_tokens()
    if max_tokens <= 0:
        return False
    stats = globals().get("aux_dataset_stats") or {}
    return int(stats.get("totalTokensTrained", 0) or 0) >= max_tokens

def _record_aux_applied_tokens(ready_pool_list: list, validated: list) -> int:
    """Credit verified tokens applied to model weights from auxiliary dataset pools."""
    aux_cfg = globals().get("AUX_DATASET_CONFIG") or {}
    aux_repo = (aux_cfg.get("repoId") or "").strip()
    if not aux_repo or not ready_pool_list or not validated:
        return 0
    validated_paths = {v[1] for v in validated if len(v) > 1}
    if not validated_paths:
        return 0
    vtok_fn = globals().get("_pool_verified_tokens")
    added = 0
    for pr in ready_pool_list:
        if not isinstance(pr, dict):
            continue
        deltas = pr.get("deltas") or ()
        if not any(p in validated_paths for p, _w in deltas):
            continue
        if pr.get("dataset_repo_id") == aux_repo:
            tok = int(vtok_fn(pr)) if callable(vtok_fn) else int(pr.get("tokens", 0) or 0)
            if tok > 0:
                added += tok
        elif pr.get("aux_tokens"):
            tok = int(pr.get("aux_tokens", 0) or 0)
            if tok > 0:
                added += tok
    if added <= 0:
        return 0
    _sl = globals().get("shard_lock")
    _stats = globals().get("aux_dataset_stats")
    if not isinstance(_stats, dict):
        return added
    was_exhausted = _power_solo_mathmix_exhausted()
    def _apply():
        _stats["totalTokensTrained"] = int(_stats.get("totalTokensTrained", 0) or 0) + added
        _stats["lastUpdate"] = datetime.now(timezone.utc).isoformat()
        _save = globals().get("save_dataset_state")
        if callable(_save):
            _save()
    if _sl is not None:
        with _sl:
            _apply()
    else:
        _apply()
    if not was_exhausted and _power_solo_mathmix_exhausted():
        log.info(f"🏁 Power-solo aux dataset budget reached ({_stats['totalTokensTrained']:,} / "
                 f"{_power_solo_mathmix_max_tokens():,} tokens) — returning power users to primary dataset")
    return added


def _custom_dataset_for_key(client_key: str) -> Optional[dict]:
    uid = _user_id_from_key(client_key)
    if not uid:
        return None
    with CUSTOM_DATASET_LOCK:
        rec = CUSTOM_DATASET_ASSIGNMENTS.get(uid)
        return dict(rec) if rec else None


def _custom_dataset_for_pool(pool: Optional[dict]) -> Optional[dict]:
    if not isinstance(pool, dict):
        return None
    rec = pool.get("custom_dataset")
    if isinstance(rec, dict) and rec:
        return dict(rec)
    clients = pool.get("clients") or []
    if len(clients) != 1:
        return None
    _key_fn = globals().get("_custom_dataset_for_key")
    rec = _key_fn(clients[0]) if callable(_key_fn) else None
    if rec:
        pool["custom_dataset"] = dict(rec)
    return rec


_HF_DATASET_URL_RE = re.compile(
    r"^https?://huggingface\.co/datasets/([^/?#]+/[^/?#]+)(?:/viewer/([^/?#]+))?", re.I)
_HF_DATASET_REPO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*$")


def _custom_dataset_record_from_payload(payload: dict) -> dict:
    if not isinstance(payload, dict):
        raise ValueError("JSON object required")
    raw = str(payload.get("repo_id") or payload.get("dataset") or "").strip()
    if not raw:
        raise ValueError("repo_id required")
    split = str(payload.get("split") or "").strip()
    match = _HF_DATASET_URL_RE.match(raw)
    if match:
        raw = match.group(1)
        if not split and match.group(2):
            split = match.group(2)
    if not _HF_DATASET_REPO_RE.match(raw):
        raise ValueError("repo_id must be a Hugging Face dataset id like org/name")
    try:
        chunk_idx = max(0, int(payload.get("chunk_idx", 0) or 0))
        total_chunks = max(1, int(payload.get("total_chunks", 1) or 1))
        epoch = max(0, int(payload.get("epoch", 0) or 0))
    except (TypeError, ValueError):
        raise ValueError("chunk_idx, total_chunks and epoch must be integers")
    options = payload.get("options") if isinstance(payload.get("options"), dict) else {}
    try:
        if len(json.dumps(options, sort_keys=True)) > 8192:
            raise ValueError("options too large")
    except (TypeError, ValueError):
        raise ValueError("options must be a small JSON object")
    return {
        "repo_id": raw,
        "config": str(payload.get("config") or "").strip(),
        "split": split,
        "format": str(payload.get("format") or "chat").strip(),
        "chunk_idx": chunk_idx,
        "total_chunks": total_chunks,
        "epoch": epoch,
        "options": options,
        "set_at": datetime.now(timezone.utc).isoformat(),
    }


def _select_pool_dataset_assignment(pool: Optional[dict] = None) -> Tuple[str, int, int, int, bool]:
    """Choose primary vs. auxiliary dataset chunk for a newly activated pool.

    Caller must hold ``shard_lock``. Advances ONLY the chosen dataset's pointer
    so auxiliary pools never disturb primary ``data_position`` progress, and
    gracefully falls back to primary when the auxiliary dataset is disabled,
    uninitialized, or empty.
    """
    _custom_fn = globals().get("_custom_dataset_for_pool")
    custom = _custom_fn(pool) if callable(_custom_fn) else None
    if custom:
        if isinstance(pool, dict):
            pool["custom_dataset"] = dict(custom)
        return (
            str(custom.get("repo_id") or ""),
            int(custom.get("chunk_idx") or 0),
            max(1, int(custom.get("total_chunks") or 1)),
            int(custom.get("epoch") or 0),
            True,
        )
    aux_cfg = globals().get("AUX_DATASET_CONFIG") or {}
    aux_repo = (aux_cfg.get("repoId") or "").strip()
    aux_prob = float(aux_cfg.get("poolProb") or 0.0)
    force_power = bool(
        aux_cfg.get("powerSolo")
        and not _power_solo_mathmix_exhausted()
        and pool
        and pool.get("power")
        and len(pool.get("clients") or []) == 1
    )
    aux_info = globals().get("aux_dataset_info") or {}
    aux_ready = bool(
        aux_repo
        and aux_info.get("initialized")
        and aux_info.get("validChunkIndices")
    )
    if force_power and not aux_ready:
        log.warning("⚠️ Power solo mathmix requested but auxiliary dataset is not ready; using primary dataset")
    if aux_ready and (force_power or (aux_prob > 0.0 and random.random() < aux_prob)):
        _ensure_aux_permutation()
        chunk_idx = aux_data_position["currentChunkIdx"]
        epoch = aux_data_position["epoch"]
        total_chunks = aux_info["totalChunks"]
        _advance_aux_chunk_pointer()
        return aux_repo, chunk_idx, total_chunks, epoch, True
    _ensure_permutation()
    chunk_idx = data_position["currentChunkIdx"]
    epoch = data_position["epoch"]
    total_chunks = dataset_info.get("totalChunks", 0)
    _advance_chunk_pointer()
    return (globals().get("DATASET_CONFIG") or {}).get("repoId", ""), chunk_idx, total_chunks, epoch, False

def _aux_dataset_status() -> dict:
    """Optional telemetry block included in /api/stats, status.json, and /api/admin/dataset
    only when CROWDGPT_AUX_DATASET_REPO_ID is configured."""
    aux_cfg = globals().get("AUX_DATASET_CONFIG") or {}
    repo_id = (aux_cfg.get("repoId") or "").strip()
    if not repo_id:
        return {}
    pool_prob = float(aux_cfg.get("poolProb") or 0.0)
    info = globals().get("aux_dataset_info") or {}
    pos = globals().get("aux_data_position") or {}
    stats = globals().get("aux_dataset_stats") or {}
    power_solo = bool(aux_cfg.get("powerSolo"))
    power_exhausted = bool(power_solo and _power_solo_mathmix_exhausted())
    trained_tokens = int(stats.get("totalTokensTrained", 0) or 0)
    max_tokens = _power_solo_mathmix_max_tokens()
    return {"auxDataset": {
        "enabled": bool(repo_id and (pool_prob > 0.0 or (power_solo and not power_exhausted))),
        "repoId": repo_id,
        "poolProb": pool_prob,
        "powerSolo": power_solo,
        "powerSoloActive": bool(power_solo and not power_exhausted),
        "powerSoloExhausted": power_exhausted,
        "powerSoloMaxTokens": max_tokens,
        "powerSoloProgressPct": round(min(100.0, 100.0 * trained_tokens / max_tokens), 2) if max_tokens > 0 else None,
        "totalTokensTrained": trained_tokens,
        "initialized": bool(info.get("initialized")),
        "totalChunks": int(info.get("totalChunks", 0) or 0),
        "currentChunk": int(pos.get("currentChunkIdx", 0) or 0),
        "currentEpoch": int(pos.get("epoch", 0) or 0),
        "totalShardsProcessed": int(stats.get("totalShardsProcessed", 0) or 0),
        "epochsCompleted": int(stats.get("epochsCompleted", 0) or 0),
        "permutationProgress": int(pos.get("permutationPos", 0) or 0),
        "permutationSize": len(pos.get("permutation") or []),
        "lastChecked": info.get("lastChecked"),
    }}

def _active_client_count() -> int:
    now = time.time()
    return sum(1 for ts in active_clients.values() if now - ts < FL_CONFIG["IP_TIMEOUT_S"])

# ============ GPU CLASSIFICATION ============
def _gpu_arch_class(gpu_name: str) -> str:
    g = (gpu_name or "").lower().strip()
    if not g: return "unknown"
    if any(x in g for x in ("gb10","gb200","b100","b200","dgx spark","grace blackwell")): return "blackwell_dc"
    if "rtx pro" in g and "blackwell" in g: return "blackwell_rtx"   # RTX PRO 4000-6000 Blackwell, sm_120
    if any(x in g for x in ("5090","5080","5070","5060","5050","rtx 50")): return "blackwell_rtx"
    if any(x in g for x in ("h100","h200","gh200","hopper")): return "hopper"
    if any(x in g for x in ("4090","4080","4070","4060","4050","rtx 40","l4 ","l40","rtx 6000 ada")) or g.endswith(" l4"): return "ada"
    if any(x in g for x in ("3090","3080","3070","3060","3050","rtx 30","a100","a6000","a5000","a4000","a10g","a10","a30","a40")): return "ampere"
    if any(x in g for x in ("2080","2070","2060","rtx 20","t4","titan rtx","quadro rtx")): return "turing"
    if any(x in g for x in ("1080","1070","1060","1050","titan x","titan v")): return "pascal"
    if "v100" in g: return "volta"
    if "arc" in g: return "intel_arc"
    if any(x in g for x in ("radeon","mi250","mi300","mi325","mi350","mi210","mi100")): return "rocm"
    return "unknown"

def _gpu_card_class(gpu_name: str) -> str:
    g = (gpu_name or "").lower().strip()
    if not g: return "unknown"
    if any(x in g for x in ("gb10","dgx spark","grace blackwell")): return "gb10"
    if "rtx pro" in g:   # RTX PRO Blackwell: 6000, 5000, 4500, 4000, 2000
        for x in ("6000", "5000", "4500", "4000", "2000"):
            if f"rtx pro {x}" in g: return f"rtx pro {x}"
    for x in ("5090","5080","5070","5060","5050","h100","h200","gh200",
              "4090","4080","4070","4060","4050","3090","3080","3070","3060","3050",
              "2080","2070","2060","1660","1650","1080","1070","1060","1050"):
        if x in g: return x
    if "l40" in g: return "l40"
    if "l4 " in g or g.endswith(" l4"): return "l4"
    for x in ("a100","a6000","a5000","a4000","a10g","a10","a30","a40"):
        if x in g: return x
    if "t4" in g: return "t4"
    if "v100" in g: return "v100"
    return _gpu_arch_class(gpu_name)

def _gpu_display_class(gpu_name: str) -> str:
    """Public-page family bucket for an AMD card name ('' when not an AMD
    card we can place). Display only: matchmaking keeps using _gpu_arch_class,
    so this never changes who pairs with whom (DirectML clients are exempted
    from name-derived arch/cc entirely, see _hw_signature). The client already
    sends the full marketing name (torch.cuda.get_device_name on ROCm, the
    DirectML device name on Windows), so no client update is needed for these
    labels to appear. gfxNNN names are accepted too in case a runtime reports
    the ISA target instead of the marketing name."""
    g = (gpu_name or "").lower().strip()
    if not g: return ""
    if any(x in g for x in ("mi300", "mi325", "mi350")): return "cdna3"
    if any(x in g for x in ("mi250", "mi210", "mi200")): return "cdna2"
    if "mi100" in g: return "cdna1"
    if any(x in g for x in ("780m", "760m", "680m", "660m", "890m", "880m", "860m", "840m", "830m", "810m", "8060s", "8050s")):
        return "amd_igpu"
    rx = 0
    i = g.find("rx")
    if i >= 0:
        digits = ""
        for ch in g[i + 2:].lstrip(" .-"):
            if not ch.isdigit(): break
            digits += ch
        if digits: rx = int(digits)
    if 9000 <= rx <= 9999: return "rdna4"
    if 7600 <= rx <= 7999: return "rdna3"
    if 6300 <= rx <= 6999: return "rdna2"
    if 5300 <= rx <= 5799: return "rdna1"
    if 460 <= rx <= 599: return "polaris"
    if "vega" in g or "radeon vii" in g:
        return "vega" if any(x in g for x in ("64", "56", "vii", "frontier")) else "amd_igpu"
    if "gfx" in g:
        if "gfx90a" in g: return "cdna2"
        j = g.find("gfx")
        digits = ""
        for ch in g[j + 3:]:
            if not ch.isdigit(): break
            digits += ch
        gfx = int(digits) if digits else 0
        if gfx in (902, 909, 1034, 1035, 1036, 1103, 1150, 1151, 1152, 1153): return "amd_igpu"   # APU iGPU targets (Vega/RDNA2/RDNA3)
        if 1200 <= gfx <= 1299: return "rdna4"
        if 1100 <= gfx <= 1199: return "rdna3"
        if 1030 <= gfx <= 1039: return "rdna2"
        if 1010 <= gfx <= 1019: return "rdna1"
        if gfx in (942, 950): return "cdna3"
        if gfx == 908: return "cdna1"
        if gfx in (900, 901, 906): return "vega"
        if 800 <= gfx <= 899: return "polaris"
    if "radeon" in g and "graphics" in g: return "amd_igpu"
    return ""

def _pool_hardware_breakdown(pool_list) -> dict:
    """breakdown keyed 'backend-autocast-family' (the public network page and
    the client dashboard read this verbatim). The family slot is per client:
    an AMD client's own card family from its reported GPU name when it is
    still known, else the pool signature's arch class. Counting the pool
    creator's family for every member (the old behaviour) is what collapsed
    all AMD cards onto one 'rocm' row while NVIDIA split by generation.
    Clients are counted per member, but a pool's status counts once, under
    its first member's family row, so pool totals never double-count."""
    hardware = globals().get("client_hardware") or {}
    breakdown = {}
    for pool in pool_list:
        sig = pool.get("hardware_sig", ())
        if len(sig) < 5: continue
        clients = pool.get("clients", [])
        keys = []
        for c in clients:
            hw = hardware.get(c) or {}
            gpu = hw.get("gpu") or ""
            has_backend = bool(hw.get("backend"))
            backend = str(hw.get("backend")).upper() if has_backend else sig[0]
            ac = str(hw.get("autocast")).lower() if hw.get("autocast") else sig[2]
            if backend == "DIRECTML":
                family = _gpu_display_class(gpu) or ("unknown" if has_backend else sig[4])
            else:
                family = _gpu_display_class(gpu) or (_gpu_arch_class(gpu) if (gpu and has_backend) else "") or ("unknown" if has_backend else sig[4])
            key = f"{backend}-{ac}-{family}"
            keys.append(key)
            breakdown.setdefault(key, {
                "forming": 0, "training": 0, "idle": 0, "completing": 0, "clients": 0
            })["clients"] += 1
        if not keys:
            keys = [f"{sig[0]}-{sig[2]}-{sig[4]}"]
            breakdown.setdefault(keys[0], {
                "forming": 0, "training": 0, "idle": 0, "completing": 0, "clients": 0
            })
        status = pool.get("status")
        if status in ("forming", "training", "idle", "completing"):
            breakdown[keys[0]][status] += 1
    return breakdown

def _force_fp32_arch(gpu_name: str) -> bool:
    a = _gpu_arch_class(gpu_name)
    if bool(globals().get("UNIFIED_POOL", False)) and globals().get("POOL_BF16", "arch") != "off":
        return a in ("pascal", "turing", "volta")
    return a in ("pascal", "turing", "volta", "hopper", "blackwell_dc", "unknown")

def _backend_forces_fp32(backend: str) -> bool:
    """Backends whose pools always train in fp32 regardless of what the client asks for.
    WebGPU has no bf16 type; DirectML already forced fp32 via its display-only card name."""
    return (backend or "").strip().upper() in ("DIRECTML", "WEBGPU")

# ============ MATCHMAKING (STRICT, FP32-FIRST, v2.3) ============
def _hw_signature(client_key: str) -> tuple:
    hw = client_hardware.get(client_key) or {}
    backend  = (hw.get("backend")  or "?").upper()
    bs       = int(hw.get("bs") or 0)
    # Bucket on the value the client declared at startup, never on the live one:
    # a 16 GB card that halves its batch after an OOM is the same machine, and
    # re-bucketing it here is what made its deltas look like a different peer's.
    declared = int(hw.get("bs_declared") or 0) or bs
    bucket   = (1 << (declared.bit_length() - 1)) if declared > 0 else 0
    autocast = (hw.get("autocast") or "any").lower()
    if POOL_BF16 == "off": autocast = "fp32"     # pools never train in bf16; fp32 pools accept any client
    optim    = (hw.get("optim")    or "any").lower()
    gpu      = hw.get("gpu") or ""
    cc       = (hw.get("compute_cap") or "").lower()
    engram   = bool(hw.get("engram", True))
    compiled = hw.get("compiled")   # True / False from 4.23+ X-Client-Compiled, None for legacy
    # DirectML clients now report their real card name for the public page's
    # family labels, but that name must not enter matchmaking: a DirectML
    # client used to arrive as arch/card "unknown" with no cc, and it must
    # keep pooling exactly as before (see _gpu_display_class).
    if backend == "DIRECTML":
        arch = card = "unknown"
        cc = ""
    else:
        arch, card = _gpu_arch_class(gpu), _gpu_card_class(gpu)
    sig = (backend, bucket, autocast, optim, arch, card, cc, engram, compiled)
    if globals().get("MODEL_VERSION", "v1.6") != "v1.6":
        dn_kernel = (hw.get("deltanet_kernel") or "").strip().lower() or None
        sig = sig + (dn_kernel,)
    # The program from X-Client-Engine, without its version, at index 10. crowdgpt-rs trains
    # with its own kernels, so it only pools with itself. The Python client and Burn send no
    # engine and keep the signature they always had.
    engine = str(hw.get("engine") or "").split("/", 1)[0]
    if engine:
        sig = sig + (None,) * (10 - len(sig)) + (engine,)
    # A browser that declares a Crowd-v1.7+ training recipe ("desktop-v2" or legacy "desktop")
    # carries it at index 11 so pre-fix tabs, fixed tabs, and older builds never mix in one pool.
    if backend == "WEBGPU" and hw.get("train_recipe") in ("desktop", "desktop-v2") and globals().get("MODEL_VERSION", "v1.6") != "v1.6":
        sig = sig + (None,) * (11 - len(sig)) + (hw.get("train_recipe"),)
    return sig

def _pools_compatible(client_sig: tuple, pool_sig: tuple, *, allow_fallback: bool = False) -> bool:
    """v2.3 ASYMMETRIC matching — backend exact, optimizer normalize+wildcard,
    autocast asymmetric (FP32 pool accepts anyone; BF16 pool requires bf16).

    Optimizer aliases:
      adamw32 / adamw_fp32 / adamw / fp32  → adamw_fp32
      adamw8 / adamw_8bit / 8bit           → adamw8bit
    By default (allow_fallback=False) fp32-AdamW and 8bit-AdamW do not mix, and bf16 pools
    require matching generation/cc. When allow_fallback=True (after FALLBACK_WAIT_S solo wait),
    cross-gen bf16 peers may pair into a forced-fp32 pool and adamw8bit/adamw_fp32 peers may
    pair into a forced-adamw_fp32 pool; _pool_target_autocast and _pool_target_optimizer then
    align every member on the exact same numerical path for the mandatory cross-check.

    Autocast rule (asymmetric):
      * FP32 pool: accepts bf16 OR fp32 clients (joiner trains in fp32 via
        task-payload crossCheck.targetAutocast).
      * BF16 pool: accepts only bf16-native clients (or fp32 clients under fallback,
        which forces the whole pool to fp32).
      * Other / any: require exact autocast match.

    Arch is intentionally ignored (cross-arch tolerated at 5× threshold)."""
    if len(client_sig) < 4 or len(pool_sig) < 4: return False
    _unified_on = bool(globals().get("UNIFIED_POOL", False)) and globals().get("POOL_BF16", "arch") != "off"
    c_engine = client_sig[10] if len(client_sig) > 10 else None
    p_engine = pool_sig[10] if len(pool_sig) > 10 else None
    if _unified_on:
        _u_ok = globals().get("_unified_member_ok")
        if not callable(_u_ok):
            _u_ok = lambda be, eng: (not eng) and be in ("CUDA", "ROCM", "MPS", "XPU", "DIRECTML", "CPU")
        _both_unified = _u_ok(client_sig[0], c_engine) and _u_ok(pool_sig[0], p_engine)
    else:
        _both_unified = False
    # Browser builds declare their v1.7 training recipe at index 11 ("desktop-v2" for fixed
    # FP32-control + stochastic-rounding tabs, "desktop" for legacy pre-fix BF16-RNE tabs, or
    # None for older builds). Different browser recipes never mix with each other.
    def _webgpu_recipe(sig):
        return sig[11] if len(sig) > 11 and sig[11] else None
    if client_sig[0] == "WEBGPU" and pool_sig[0] == "WEBGPU":
        if _webgpu_recipe(client_sig) != _webgpu_recipe(pool_sig):
            return False
    elif client_sig[0] != pool_sig[0]:
        web_sig = client_sig if client_sig[0] == "WEBGPU" else (pool_sig if pool_sig[0] == "WEBGPU" else None)
        if web_sig is not None:
            # Browser cross-backend fallback stays gated behind desktop-v2 + explicit opt-in
            # + fp32 desktop peers (never pulling a bf16 pool down to fp32).
            if not (allow_fallback
                    and bool(globals().get("WEBGPU_DESKTOP_FALLBACK", False))
                    and _webgpu_recipe(web_sig) == "desktop-v2"
                    and str(client_sig[2]).lower() == "fp32"
                    and str(pool_sig[2]).lower() == "fp32"):
                return False
        elif not _both_unified:
            return False
    # Pools saved before the Engram flag have 7-entry signatures; treat them as Engram pools.
    c_engram = client_sig[7] if len(client_sig) > 7 else True
    p_engram = pool_sig[7] if len(pool_sig) > 7 else True
    if c_engram != p_engram: return False  # an Engram-less delta has no Engram tail to merge

    # Unified-eligible members (desktop PyTorch backends and engines explicitly allowlisted
    # in UNIFIED_ENGINES, such as crowdgpt-v2) may share a single Crowd-v1.7 pool.
    if _both_unified:
        return True

    # A different engine never pools outside the unified allowlist (UNIFIED_ENGINES):
    # unlisted engines such as crowdgpt-rs stay strictly isolated even under fallback.
    if (c_engine or None) != (p_engine or None):
        return False

    # Separate compiled vs eager peers under strict matching when both report X-Client-Compiled
    # (legacy 8-entry signatures have None and stay compatible; starvation fallback still pairs).
    c_comp = client_sig[8] if len(client_sig) > 8 else None
    p_comp = pool_sig[8] if len(pool_sig) > 8 else None
    if not allow_fallback and c_comp is not None and p_comp is not None and c_comp != p_comp:
        return False

    # Crowd-v1.7 DeltaNet kernel cohorting (10th element, present only when MODEL_VERSION == "v1.7"):
    # Keep fla-core Triton peers and pure-PyTorch peers in separate pools under strict matching;
    # under starvation fallback, allow pairing and force targetDeltaNetKernel='torch' for parity.
    c_dn = client_sig[9] if len(client_sig) > 9 else None
    p_dn = pool_sig[9] if len(pool_sig) > 9 else None
    if not allow_fallback and c_dn is not None and p_dn is not None and c_dn != p_dn:
        return False

    def _norm_opt(s):
        s = str(s or "any").lower()
        if s in ("adamw32", "adamw_fp32", "adamw", "fp32"): return "adamw_fp32"
        if s in ("adamw8", "adamw_8bit", "8bit", "adamw8bit"): return "adamw8bit"
        return s
    c_opt = _norm_opt(client_sig[3])
    p_opt = _norm_opt(pool_sig[3])
    # Optimizers must match strictly unless starvation fallback is active, in which case
    # adamw8bit and adamw_fp32 may pair and _pool_target_optimizer forces adamw_fp32 for all.
    if c_opt != "any" and p_opt != "any" and c_opt != p_opt:
        if not (allow_fallback and {c_opt, p_opt} == {"adamw_fp32", "adamw8bit"}):
            return False

    pool_ac   = str((pool_sig[2]   if len(pool_sig)   > 2 else "any") or "any").lower()
    client_ac = str((client_sig[2] if len(client_sig) > 2 else "any") or "any").lower()
    if pool_ac == "fp32": return True
    if pool_ac == "bf16":
        if client_ac == "fp32" and allow_fallback:
            return True
        if client_ac != "bf16": return False
        if not allow_fallback and POOL_BF16 in ("arch", "strict"):
            # sig = (backend, bucket, autocast, optim, arch_class, card_class, cc)
            if len(client_sig) < 7 or len(pool_sig) < 7: return False
            if not client_sig[6] or client_sig[6] != pool_sig[6] or client_sig[4] != pool_sig[4]: return False   # same generation
            if POOL_BF16 == "strict" and client_sig[5] != pool_sig[5]: return False                                 # same card model
        return True
    return pool_ac == client_ac

def _autocast_rank(pool_or_sig) -> int:
    """Rank autocast precision for matchmaking priority.
    Lower = higher priority. FP32 (0) beats BF16 (1) beats any/other (2)."""
    try:
        if isinstance(pool_or_sig, dict):
            sig = pool_or_sig.get("hardware_sig") or ()
        else:
            sig = pool_or_sig
        ac = (sig[2] if len(sig) > 2 else "any") or "any"
        ac = str(ac).lower()
    except Exception:
        ac = "any"
    if ac == "fp32": return 0
    if ac == "bf16": return 1
    return 2

def _pool_target_autocast(pool: dict) -> str:
    # Power-solo / adaptive-solo: preserve native autocast (single client, no cohort to match)
    if (pool.get("power") or pool.get("adaptive_solo")) and len(pool["clients"]) == 1:
        hw = client_hardware.get(pool["clients"][0]) or {}
        native = (hw.get("autocast") or "any").lower()
        return native if native in ("bf16", "fp32") else "fp32"

    if POOL_BF16 == "off": return "fp32"
    if bool(globals().get("UNIFIED_POOL", False)):
        _u_pool = globals().get("_pool_unified_ok")
        if callable(_u_pool):
            _pool_ok = _u_pool(pool)
        else:
            _ub = ("CUDA", "ROCM", "MPS", "XPU", "DIRECTML", "CPU")
            _sig = pool.get("hardware_sig") or ()
            _clients = pool.get("clients") or []
            _known = [client_hardware[c] for c in _clients if c in client_hardware]
            _sig_ok = (not _sig) or (_sig[0] in _ub and not (len(_sig) > 10 and _sig[10]))
            _pool_ok = (bool(_known) or bool(_sig)) and _sig_ok and all(
                hw.get("backend") in _ub and not hw.get("engine") for hw in _known
            )
        if _pool_ok:
            return "any"
    # If any member is native fp32, force fp32 for the whole pool.
    for c in pool["clients"]:
        if str((client_hardware.get(c) or {}).get("autocast") or "").lower() == "fp32":
            return "fp32"
    pccs = _pool_ccs(pool)
    if len(pccs) > 1:
        # Mixed compute capabilities → fp32 for numerical alignment.
        return "fp32"
    if POOL_BF16 in ("arch", "strict") and len(_pool_archs(pool)) > 1:
        return "fp32"
    if POOL_BF16 == "strict" and len(_pool_cards(pool)) > 1:
        return "fp32"
    # Homogeneous (or unknown) → use the pool's creation autocast.
    pool_ac = str((pool["hardware_sig"][2] if len(pool["hardware_sig"]) > 2 else "any") or "any").lower()
    if pool_ac in ("fp32", "bf16"): return pool_ac
    return "bf16"   # unknown native → safe default for homogeneous pools


def _pool_target_deltanet_kernel(pool: dict, target_autocast: Optional[str] = None) -> Optional[str]:
    """Pool-wide DeltaNet kernel for Crowd-v1.7 ('fla' or 'torch'), or None on v1.6.

    When the pool runs in fp32 (e.g. mixed GPU compute capabilities or FP32-only GPUs),
    always force deterministic 'torch' because fla-core's Triton kernel requires bf16/fp16
    and strict-fla clients reject an fp32+fla assignment. Otherwise, when every member
    natively supports 'fla' (fla-core Triton), the pool runs 'fla'; if any member only
    supports pure-PyTorch ('torch' or absent), every member is aligned on deterministic
    'torch' so mandatory cross-check compares identical math.
    """
    if globals().get("MODEL_VERSION", "v1.6") == "v1.6":
        return None
    ac = (target_autocast or pool.get("target_autocast") or "").strip().lower()
    if not ac:
        _ac_fn = globals().get("_pool_target_autocast")
        if callable(_ac_fn):
            try:
                ac = str(_ac_fn(pool) or "").strip().lower()
            except Exception:
                ac = ""
    if ac == "fp32":
        return "torch"
    if (bool(globals().get("UNIFIED_POOL", False))
            and globals().get("POOL_BF16", "arch") != "off"):
        _u_pool = globals().get("_pool_unified_ok")
        if callable(_u_pool):
            _pool_ok = _u_pool(pool)
        else:
            _ub = ("CUDA", "ROCM", "MPS", "XPU", "DIRECTML", "CPU")
            _sig = pool.get("hardware_sig") or ()
            _clients = pool.get("clients") or []
            _known = [client_hardware[c] for c in _clients if c in client_hardware]
            _sig_ok = (not _sig) or (_sig[0] in _ub and not (len(_sig) > 10 and _sig[10]))
            _pool_ok = (bool(_known) or bool(_sig)) and _sig_ok and all(
                hw.get("backend") in _ub and not hw.get("engine") for hw in _known
            )
        if _pool_ok:
            return "auto"
    kernels = []
    hw_sig = pool.get("hardware_sig") or ()
    sig_kernel = str(hw_sig[9]).strip().lower() if len(hw_sig) >= 10 else ""
    for c in pool.get("clients", []):
        hw = client_hardware.get(c)
        if hw is not None:
            k = str(hw.get("deltanet_kernel") or "").strip().lower()
        else:
            # Member restored across a restart before re-polling: recover its kernel
            # from the persisted 10-tuple pool hardware_sig rather than silently downgrading.
            k = sig_kernel
        kernels.append(k if k in ("fla", "torch") else "torch")
    if kernels and all(k == "fla" for k in kernels):
        return "fla"
    return "torch"

def _v17_match_cost(pool: dict, joiner: str) -> int:
    """Rank already eligible matches by the fast path they would give up."""
    if bool(globals().get("UNIFIED_POOL", False)) and globals().get("POOL_BF16", "arch") != "off":
        _jhw = client_hardware.get(joiner) or {}
        _u_ok = globals().get("_unified_member_ok")
        _u_pool = globals().get("_pool_unified_ok")
        if callable(_u_ok) and callable(_u_pool):
            if _u_pool(pool) and _u_ok(_jhw.get("backend"), _jhw.get("engine")):
                return 0
        else:
            _ub = ("CUDA", "ROCM", "MPS", "XPU", "DIRECTML", "CPU")
            _sig = pool.get("hardware_sig") or ()
            if ((_sig[0] in _ub and not (len(_sig) > 10 and _sig[10]) if _sig else True)
                    and _jhw.get("backend") in _ub and not _jhw.get("engine")):
                return 0
    trial = {**pool, "clients": [*pool["clients"], joiner]}
    bf16 = [client_hardware[c] for c in trial["clients"]
            if (client_hardware.get(c) or {}).get("autocast") == "bf16"]
    if not bf16:
        return 0
    ac = _pool_target_autocast(trial)
    if ac != "bf16":
        return 2
    if any(hw.get("deltanet_kernel") == "fla" for hw in bf16):
        return int(_pool_target_deltanet_kernel(trial, ac) != "fla")
    return 0


def _training_targets(pool_list) -> dict:
    """Count assignments, separately from the original hardware signatures."""
    counts = {}
    for pool in pool_list:
        if pool.get("status") != "training":
            continue
        ac = pool.get("target_autocast")
        kernel = pool.get("target_deltanet_kernel")
        key = ac if ac in ("bf16", "fp32", "any") else "unknown"
        if kernel in ("fla", "torch", "auto"):
            key += "-" + kernel
        counts[key] = counts.get(key, 0) + 1
    return counts


def _engine_counts(pool_list) -> dict:
    """Members of forming and training pools per reported engine, without its version."""
    counts = {}
    for pool in pool_list:
        if pool.get("status") not in ("forming", "training"):
            continue
        for c in pool.get("clients", []):
            name = str((client_hardware.get(c) or {}).get("engine") or "").split("/", 1)[0]
            if name:
                counts[name] = counts.get(name, 0) + 1
    return counts


def _measured_tok_s(hw, precision: Optional[str] = None) -> Optional[float]:
    """Measured training throughput for one member in `precision` ('bf16' or 'fp32'), or None.

    Reads per-precision headers (X-Client-Tokens-Per-Sec-Bf16 / -Fp32) before falling
    back to the legacy X-Client-Tokens-Per-Sec header:
    - For 'bf16': prefer tok_s_bf16; if absent, fall back to legacy tok_s (or tok_s_fp32),
      which is a conservative lower bound on bf16-native GPUs.
    - For 'fp32': prefer tok_s_fp32; if absent and tok_s_bf16 is present, return None so
      an unmeasured fp32 rate is not overestimated from a ~2x faster bf16 measurement;
      otherwise (legacy client without per-precision headers) fall back to tok_s.
    - For None / other: legacy tok_s, or min of any present per-precision rates.
    """
    hw = hw or {}
    def _valid(v):
        if v is None or isinstance(v, bool): return None
        try: r = float(v)
        except Exception: return None
        return r if math.isfinite(r) and r > 0 else None
    prec = str(precision or "").strip().lower()
    if prec == "any":
        native_ac = str(hw.get("autocast") or "").strip().lower()
        if native_ac in ("bf16", "fp32"):
            prec = native_ac
    r_bf16 = _valid(hw.get("tok_s_bf16"))
    r_fp32 = _valid(hw.get("tok_s_fp32"))
    r_legacy = _valid(hw.get("tok_s"))
    if prec == "bf16":
        if r_bf16 is not None: return r_bf16
        return r_legacy if r_legacy is not None else r_fp32
    if prec == "fp32":
        if r_fp32 is not None: return r_fp32
        if r_bf16 is not None: return None
        return r_legacy
    if r_legacy is not None: return r_legacy
    rates = [r for r in (r_bf16, r_fp32) if r is not None]
    return min(rates) if rates else None

def _effective_tok_s(hw, precision: Optional[str] = None) -> Tuple[Optional[float], bool]:
    """(tok/s, assumed) for one pool member: its measured rate for `precision` ('bf16'
    or 'fp32', or legacy tok_s when None), or the assumed UNMEASURED_* rate when it sent
    none.  An unmeasured member must still bind the step caps at a conservative rate --
    ignoring it sized the pool by its fastest measured peer and discarded the unmeasured
    member's unfinished work.  (None, False) only when no rate is measured and the
    assumed rate is configured off (0)."""
    hw = hw or {}
    rate = _measured_tok_s(hw, precision)
    if rate is not None:
        return rate, False
    defaults = {"UNMEASURED_TOK_S": 450.0, "UNMEASURED_CPU_TOK_S": 150.0}
    key = "UNMEASURED_CPU_TOK_S" if str(hw.get("backend") or "").upper() == "CPU" else "UNMEASURED_TOK_S"
    try: assumed = float(MATCHMAKING.get(key, defaults[key]))
    except Exception: return None, False
    if not math.isfinite(assumed) or assumed <= 0: return None, False
    return assumed, True

def _throughput_step_cap(pool_id: str, clients: list, steps: int, precision: Optional[str] = None) -> Tuple[int, Optional[float], bool, str]:
    """Lower a pool's micro-step count so its slowest member finishes in time.

    `steps` is the VRAM-based count.  The budget is STEP_BUDGET_FRACTION x POOL_COMPLETE_S of
    training; a member fits floor(budget_s x tok_s / tokens per micro-step) micro-steps, and
    the pool takes the smallest fit.  tok_s is the member's measured rate for the pool's
    `precision` ('bf16' or 'fp32'), or the assumed UNMEASURED_TOK_S when it sent none (see
    _effective_tok_s).  A capped count is rounded down to whole accumulation windows (the
    client scales every micro-step by 1/accum, so a partial last window would be an
    under-weighted optimizer step) and never drops below two optimizer steps.  The result is
    never above `steps`.
    Returns (steps, tok/s of the binding member or None, binding rate was assumed,
    note for the pacing log).
    """
    frac = MATCHMAKING["STEP_BUDGET_FRACTION"]
    if frac <= 0: return steps, None, False, ""
    budget_s = frac * MATCHMAKING["POOL_COMPLETE_S"]
    fit, tok_s, assumed = None, None, False
    for c in clients:
        hw = client_hardware.get(c) or {}
        rate, is_assumed = _effective_tok_s(hw, precision)
        if not rate: continue
        # Strict mode trains every member at TARGET_BATCH_SIZE; per_client_bs (0) at its own bs.
        bs = CROSS_CHECK["TARGET_BATCH_SIZE"] or max(1, int(hw.get("bs") or 1))
        n = int(budget_s * rate // (bs * MODEL_CONFIG["maxSeqLen"]))
        if fit is None or n < fit: fit, tok_s, assumed = n, rate, is_assumed
    if fit is None: return steps, None, False, ""
    budget_min = budget_s / 60
    label = f"slowest assumed {tok_s:,.0f} tok/s (unmeasured)" if assumed else f"slowest {tok_s:,.0f} tok/s"
    if fit >= steps:
        return steps, tok_s, assumed, f", {label} fits {steps} in {budget_min:.0f} min"
    accum = max(1, CROSS_CHECK["TARGET_ACCUM_STEPS"])
    capped = min(steps, max(2 * accum, fit // accum * accum))
    if capped > fit:
        log.warning(f"⚠️ Pool {pool_id}: {label} fits only {fit} "
                    f"micro-steps in {budget_min:.0f} min; using {capped} (floor: 2 optimizer steps)")
    return capped, tok_s, assumed, f", {label} caps {steps}→{capped} ({budget_min:.0f} min budget)"

def _round_time_left_s() -> float:
    """Seconds until the round the coordinator is serving closes (inf if unconfigured)."""
    try:
        end = float("inf")
        if "round_duration_hours" in round_state and "round_start_time" in round_state:
            end = round_state["round_start_time"] + round_state["round_duration_hours"] * 3600.0
        # The watchdog closes at the earlier of the normal and admin deadlines.
        forced = round_state.get("force_end_at")
        if forced is not None:
            end = min(end, forced)
        return end - time.time()
    except Exception:
        return float("inf")

def _round_step_cap(pool_id: str, clients: list, steps: int, precision: Optional[str] = None) -> Tuple[int, str]:
    """Cut a pool's micro-steps so its training ends before the round does.

    The completion deadline (75 min) and the round boundary are two different clocks, and a
    pool that respects the first can still cross the second: the watchdog force-completes it
    with one delta and the cross-check discards both.  Sizing the pool to the time left, minus
    the upload margin, is what keeps a duo alive across a round end.  Rates are effective
    rates (_effective_tok_s for the pool's precision): an unmeasured member binds at the
    assumed UNMEASURED_TOK_S instead of being ignored, so conversion to seconds always has a
    rate unless the assumption is configured off.
    """
    left_raw = _round_time_left_s()
    if not math.isfinite(left_raw):
        return steps, ""
    left = left_raw - ROUND_END_MARGIN_S
    if left <= 0: return 0, f", round closes in {left_raw / 60:.0f} min"
    rate, rate_assumed = None, False
    for c in clients:
        r, is_assumed = _effective_tok_s(client_hardware.get(c) or {}, precision)
        if r and (rate is None or r < rate): rate, rate_assumed = r, is_assumed
    if not rate: return steps, ""
    bs = CROSS_CHECK["TARGET_BATCH_SIZE"] or max(1, int((client_hardware.get(clients[0]) or {}).get("bs") or 1))
    accum = max(1, CROSS_CHECK["TARGET_ACCUM_STEPS"])
    _raw_rf = MATCHMAKING.get("ROUND_BUDGET_FRACTION", 0.75)
    r_frac = (float(_raw_rf) if (isinstance(_raw_rf, (int, float))
                                 and not isinstance(_raw_rf, bool)
                                 and 0.0 < float(_raw_rf) <= 1.0) else 0.75)
    fit = int(left * r_frac * rate // (bs * MODEL_CONFIG["maxSeqLen"])) // accum * accum
    if fit >= steps: return steps, ""
    if fit < 2 * accum:
        log.info(f"⏳ Pool {pool_id}: {left / 60:.0f} min of training left in the round — too "
                 f"short for {2 * accum} optimizer steps, not activating")
    note = f", {left / 60:.0f} min left caps {steps}→{max(0, fit)}"
    if rate_assumed: note += f" (unmeasured assumed {rate:,.0f} tok/s)"
    return fit, note

def _activate_pool(pool: dict):
    global current_data_shard
    pool_id = pool["pool_id"]
    task_id = f"round_{round_state['current_round']}_{pool_id}"
    target_seed = _cohort_seed(pool_id)
    # Bounds scale with the configured target; the default 500 gives a 100-1000 micro-step
    # range (up to 125 optimizer steps at accum=8), preventing giant 2500-step solo deltas
    # from arriving multiple outer steps stale with oversized single-step norm kicks.
    BASE_STEPS = CROSS_CHECK["TARGET_LOCAL_STEPS"]
    slowest_client = min(pool["clients"], key=lambda c: client_hardware.get(c, {}).get("vram_gb", 100.0))
    hw = client_hardware.get(slowest_client, {})
    vram_gb = hw.get("vram_gb", 8.0)
    client_bs = max(1, hw.get("bs", 1))
    hw_multiplier = max(0.25, vram_gb / 8.0)
    scaled_steps = int(BASE_STEPS * hw_multiplier)
    target_steps = max(max(1, BASE_STEPS // 5), min(BASE_STEPS * 2, scaled_steps))
    vram_steps = target_steps
    pool_autocast = _pool_target_autocast(pool)
    target_steps, slowest_tok_s, tok_s_assumed, step_note = _throughput_step_cap(pool_id, pool["clients"], target_steps, precision=pool_autocast)
    # Then the round boundary, and this must happen BEFORE a chunk is taken: a pool that
    # cannot finish inside the round must not consume a chunk or open a task.
    pre_round_steps = target_steps
    target_steps, round_note = _round_step_cap(pool_id, pool["clients"], target_steps, precision=pool_autocast)
    step_note += round_note
    accum = max(1, CROSS_CHECK["TARGET_ACCUM_STEPS"])
    if target_steps <= 0 or (target_steps < pre_round_steps and target_steps < 2 * accum):
        log.info(f"⏳ Pool {pool_id} leaves {_round_time_left_s() / 60:.0f} min in round "
                 f"{round_state['current_round']}: not activating, clients stay waiting")
        return False
    # Matchmaking and cleanup hold pool_lock here. Only get_task (before
    # matchmaking) or the background refresh may fetch missing indices.
    with shard_lock:
        if not dataset_info["initialized"]:
            log.warning(f"⚠️ Pool {pool_id}: dataset chunks unavailable (HF discovery pending); "
                        f"not activating, clients stay waiting")
            return False
        _sel_fn = globals().get("_select_pool_dataset_assignment")
        if callable(_sel_fn):
            dataset_repo_id, chunk_idx, dataset_total_chunks, dataset_epoch, _is_aux_ds = _sel_fn(pool)
        else:
            _ensure_permutation()
            chunk_idx = data_position["currentChunkIdx"]
            dataset_repo_id = (globals().get("DATASET_CONFIG") or {}).get("repoId", "")
            dataset_total_chunks = dataset_info.get("totalChunks", 0)
            dataset_epoch = data_position.get("epoch", 0)
            _is_aux_ds = False
            _advance_chunk_pointer()
        save_dataset_state()
    pool["target_steps"] = target_steps
    pool_optimizer = _pool_target_optimizer(pool)
    pool_warmup = _pool_target_warmup_steps(pool)
    pool_lr = _pool_target_lr(pool)
    _dn_fn = globals().get("_pool_target_deltanet_kernel")
    pool_dn_kernel = _dn_fn(pool, pool_autocast) if callable(_dn_fn) else None
    pool["target_autocast"] = pool_autocast
    pool["target_optimizer"] = pool_optimizer
    pool["target_lr"] = pool_lr
    pool["target_warmup_steps"] = pool_warmup
    if pool_dn_kernel is not None:
        pool["target_deltanet_kernel"] = pool_dn_kernel
    _gs = globals().get("global_step")
    if _gs is not None:
        pool["base_step"] = int(_gs)
        if int(globals().get("SNAPSHOT_RING_MAX", 1)) > 1:
            _snap_fn = globals().get("_weight_snapshot_for")
            if callable(_snap_fn):
                try: _snap_fn("bf16", target_step=int(_gs))
                except Exception: pass
    log.info(f"⚙️ Pool {pool_id} pacing: Slowest VRAM={vram_gb:.1f}GB{step_note} → "
             f"targetLocalSteps={target_steps}; targetAutocast={pool_autocast}; "
             f"targetOptimizer={pool_optimizer}; targetLr={pool_lr:g}; warmup={pool_warmup}")
    if _is_aux_ds:
        log.info(f"📚 Pool {pool_id} assigned aux dataset {dataset_repo_id} "
                 f"chunk={chunk_idx} (epoch={dataset_epoch}, totalChunks={dataset_total_chunks})")
    pool.update({"status": "training", "chunk_idx": chunk_idx, "task_id": task_id,
        "target_seed": target_seed, "activated_at": time.time(), "target_steps": target_steps,
        **({"dataset_repo_id": dataset_repo_id,
            "dataset_total_chunks": dataset_total_chunks,
            "dataset_epoch": dataset_epoch} if dataset_repo_id else {})})
    # When the 2-optimizer-step floor forces more work than a very slow peer can complete
    # inside POOL_COMPLETE_S (e.g. 16-26 tok/s needing 84-136 min for 16 micro-steps),
    # extend this pool's completion deadline (capped at POOL_TIMEOUT_S) instead of killing
    # the pool midway through its own minimum legal step count.
    if slowest_tok_s and slowest_tok_s > 0:
        _eff_bs = CROSS_CHECK["TARGET_BATCH_SIZE"] or client_bs
        _est_s = target_steps * _eff_bs * MODEL_CONFIG["maxSeqLen"] / float(slowest_tok_s)
        _raw_bf = MATCHMAKING.get("RESCUE_BUDGET_FRACTION", 0.75)
        _bf = (float(_raw_bf) if (isinstance(_raw_bf, (int, float))
                                  and not isinstance(_raw_bf, bool)
                                  and 0.0 < float(_raw_bf) <= 1.0) else 0.75)
        _base_complete = float(MATCHMAKING.get("POOL_COMPLETE_S", 75 * 60))
        if _est_s > _base_complete * _bf:
            _dl_margin = float(MATCHMAKING.get("RESCUE_DL_MARGIN_S", 300))
            _max_complete = float(MATCHMAKING.get("POOL_TIMEOUT_S", 4 * 60 * 60))
            _need_s = int(_est_s / _bf + 0.999999) + _dl_margin
            pool["complete_s"] = min(_max_complete, _need_s)
    db["tasks"][task_id] = {
        "poolId": pool_id, "shardId": pool_id, "chunkIdx": chunk_idx,
        "round": round_state["current_round"], "createdAt": int(time.time() * 1000),
        "poolClients": list(pool["clients"]), "targetSeed": target_seed,
        "targetLocalSteps": target_steps, "targetBatchSize": CROSS_CHECK["TARGET_BATCH_SIZE"],
        "targetAccumSteps": CROSS_CHECK["TARGET_ACCUM_STEPS"],
        "targetAutocast": pool_autocast,
        "targetOptimizer": pool_optimizer,
        "targetLr": pool_lr,
        "targetWarmupSteps": pool_warmup,
        **({"targetDeltaNetKernel": pool_dn_kernel} if pool_dn_kernel is not None else {}),
        **({"datasetRepoId": dataset_repo_id} if dataset_repo_id else {}),
        **({"baseStep": int(_gs)} if _gs is not None else {}),
    }
    with shard_lock:
        current_data_shard.update({"chunkIdx": chunk_idx, "shardId": pool_id,
            **({"datasetRepoId": dataset_repo_id} if dataset_repo_id else {}),
            "assignedClients": list(pool["clients"]), "createdAt": int(time.time() * 1000),
            "round": round_state["current_round"], "consumed": False})
    _persist_pool_activated(pool)
    # The last joiner can get its assignment immediately, without a second
    # poll. Training time must not count towards the next fallback timeout.
    for member in pool["clients"]:
        _clear_waiting(member)
    pace = {"tok_s": round(slowest_tok_s), "vram_steps": vram_steps} if slowest_tok_s else {}
    if tok_s_assumed: pace["tok_s_assumed"] = True
    engines = _engine_counts([{"status": "training", "clients": pool["clients"]}])
    if engines:
        pace["engines"] = engines
    if pool_dn_kernel in ("fla", "torch", "auto"):
        members = [client_hardware.get(c) or {} for c in pool["clients"]]
        pace.update(deltaNetKernel=pool_dn_kernel,
                    bf16Capable=sum(h.get("autocast") == "bf16" for h in members),
                    flaCapable=sum(h.get("deltanet_kernel") == "fla" for h in members))
        # Two separate counts cannot show whether the same peer offered both.
        pace["bf16FlaCapable"] = sum(h.get("autocast") == "bf16" and h.get("deltanet_kernel") == "fla"
                                    for h in members)
    PUB.event("pool_start", pool=pool_id, clients=len(pool["clients"]), chunk=chunk_idx,
              steps=target_steps, batchSize=CROSS_CHECK["TARGET_BATCH_SIZE"], seqLen=MODEL_CONFIG["maxSeqLen"],
              autocast=pool_autocast, target_lr=pool_lr, target_warmup_steps=pool_warmup,
              power_solo=bool(pool.get("power")), adaptive_solo=bool(pool.get("adaptive_solo")), **pace)
    log.info(f"🎯 Pool {pool_id} activated → chunk {chunk_idx}, {len(pool['clients'])} clients, "
             f"seed {target_seed}, steps={target_steps}, "
             f"autocast={pool_autocast}, optimizer={pool_optimizer}, lr={pool_lr:g}, warmup={pool_warmup}")
    return True

# ============ POWER USERS ============
# Admin-designated accounts (see /api/admin/power_user).  They behave exactly like everybody else when a pool is
# available, but never have to wait for peers: with no suitable pool they train SOLO immediately and can submit
# back-to-back.  Solo deltas skip the cohort cross-check (there is nobody to compare with), so they are fenced:
#   * only logged-in accounts can be power users (never anonymous ip: clients),
#   * the usual submit-time checks still apply (finite, norm clamp, token clamp, ban/quota),
#   * the aggregation re-checks norms, clips, and the loss ratchet can still roll everything back,
#   * every solo delta is scaled by POWER_SOLO_WEIGHT (default 1.0, the same as a cross-checked pool).
#     In round mode all solo power deltas of a round are merged into one pseudo-pool that counts once.
#     In online mode (the default CROWDGPT_AGG_MODE) each solo delta is applied on its own.
POWER = {
    "SOLO_WEIGHT": min(1.0, max(0.05, _env_float("CROWDGPT_POWER_SOLO_WEIGHT", 1.0))),
    # Solo has no cross-check partner, so it is accepted after the finite/norm sanity check.
    # On by default; set CROWDGPT_POWER_SOLO_ENABLED=0 to require a peer.
    "SOLO_ENABLED": _env_bool("CROWDGPT_POWER_SOLO_ENABLED", "1"),
    # Off by default, so a power user only joins a pool that their arrival completes and
    # otherwise trains solo right away without waiting. Set CROWDGPT_POWER_JOIN_ANY_POOL=1 to
    # let them join ANY compatible forming pool that already has someone in it.
    "JOIN_ANY_POOL": _env_bool("CROWDGPT_POWER_JOIN_ANY_POOL", "0"),
}
POWER_POOL_ID = "power_solo"

# In an ordinary cross-check pool a delta with no partner has no second opinion, so it is discarded.
# Power solo and adaptive solo deltas are the exceptions and have their own checks.

def _is_power_client(client_key: str) -> bool:
    uid = _user_id_from_key(client_key)
    if not uid: return False
    with users_lock:
        u = users_db["users"].get(uid)
        return bool(u and u.get("power"))

def _power_solo_start(client_key: str, pool: dict) -> dict:
    """Called under pool_lock. A power user alone in a forming pool starts training right now."""
    if (POWER["SOLO_ENABLED"] and pool["status"] == "forming"
            and pool["clients"] == [client_key] and pools.get(pool["pool_id"]) is pool):
        pool["power"] = True
        log.info(f"⚡ {client_key}: power user, no pool available → training solo in {pool['pool_id']}")
        _activate_pool(pool)
    return pool

def _run_power_solo_check(pool: dict) -> Optional[list]:
    """Solo pool of a power user: no cohort to compare with, so only sanity checks."""
    pool_id = pool["pool_id"]
    items = list(pool["deltas"].items())
    survivors = []
    for ck, path in items:
        if _compute_norm_server(path, MODEL_SIZE) <= 0:      # 0.0 == unreadable / NaN / Inf
            log.warning(f"🚫 Power solo {ck}: delta unreadable or non-finite — discarded")
            try: os.remove(path)
            except Exception: pass
            continue
        survivors.append((ck, path))
        uid = _user_id_from_key(ck)
        if uid:
            with users_lock:
                u = users_db["users"].get(uid)
                if u:
                    u["stats"]["contributions"] = u["stats"].get("contributions", 0) + 1
                    # Power solo work is not a paired pass. Pin the streak so effective_streak
                    # never seeds it from these contributions once the power flag is gone.
                    u["stats"].setdefault("consecutive_valid", 0)
                    save_users_db()
    if not survivors: return None
    log.info(f"⚡ Pool {pool_id}: power solo delta accepted (no cohort cross-check)")
    return [(p, 1.0) for _, p in survivors]

# ============ ADAPTIVE REPLICATION (BOINC-STYLE) ============
ADAPTIVE_CONFIG_FILE = CHECKPOINT_DIR / "adaptive_config.json"
_adaptive_cfg_lock = threading.Lock()
ADAPTIVE_CFG, _ADAPTIVE_OVERRIDES = ADAPTIVE_POLICY.load_config(ADAPTIVE_CONFIG_FILE)
ADAPTIVE_REF_FILE = CHECKPOINT_DIR / "adaptive_ref_stats.json"
_adaptive_ref_lock = threading.Lock()
_ADAPTIVE_REF = ADAPTIVE_POLICY.PairedRefStats.load(
    ADAPTIVE_REF_FILE, model_size=MODEL_SIZE,
    max_entries=ADAPTIVE_CFG.ref_window, profile_bands=ADAPTIVE_CFG.profile_bands,
)


def _get_adaptive_cfg():
    _lock = globals().get("_adaptive_cfg_lock")
    if _lock is not None:
        with _lock:
            return globals().get("ADAPTIVE_CFG")
    return globals().get("ADAPTIVE_CFG")


def _get_adaptive_ref_count() -> int:
    _ref = globals().get("_ADAPTIVE_REF")
    if _ref is None:
        return 0
    _lock = globals().get("_adaptive_ref_lock")
    if _lock is not None:
        with _lock:
            return int(getattr(_ref, "count", 0))
    return int(getattr(_ref, "count", 0))


def _reset_adaptive_ref() -> None:
    _ref = globals().get("_ADAPTIVE_REF")
    _lock = globals().get("_adaptive_ref_lock")
    _afile = globals().get("ADAPTIVE_REF_FILE")

    def _do_reset():
        if _ref is not None:
            _ref.reset(MODEL_SIZE)
        if _afile is not None:
            try:
                if Path(_afile).exists():
                    Path(_afile).unlink()
            except OSError:
                pass

    if _lock is not None:
        with _lock:
            _do_reset()
    else:
        _do_reset()


def _verified_orch_submissions(uid: str) -> int:
    _orch = globals().get("ORCH")
    if _orch is None or not uid:
        return 0
    try:
        return int(_orch.verification.verified_count_for_user(uid))
    except Exception:
        return 0


def _adaptive_decide_for_client(client_key: str) -> tuple[str, dict]:
    """Decide ``"pair"`` or ``"solo"`` for ``client_key``. Never hold pool_lock."""
    _gcfg = globals().get("_get_adaptive_cfg")
    cfg = _gcfg() if callable(_gcfg) else globals().get("ADAPTIVE_CFG")
    if cfg is None or not cfg.enabled:
        return "pair", {"streak": 0, "pairingRate": 1.0, "reason": "disabled", "changed": False}
    uid = _user_id_from_key(client_key)
    if not uid:
        return "pair", {"streak": 0, "pairingRate": 1.0, "reason": "anonymous", "changed": False}
    orch_verified = _verified_orch_submissions(uid)
    # Read before users_lock so the two locks are never nested
    _grefc = globals().get("_get_adaptive_ref_count")
    ref_count = _grefc() if callable(_grefc) else 0
    with users_lock:
        if _is_user_banned(uid):
            return "pair", {"streak": 0, "pairingRate": 1.0, "reason": "banned", "changed": False}
        u = users_db["users"].get(uid)
        if not u:
            return "pair", {"streak": 0, "pairingRate": 1.0, "reason": "unknown_user", "changed": False}
        mode, info = ADAPTIVE_POLICY.decide_assignment(
            u["stats"], cfg, verified_submissions=orch_verified, ref_count=ref_count,
        )
        if info.get("changed"):
            save_users_db()
    if info.get("changed"):
        log.info(f"🎲 Adaptive replication {client_key}: {mode} "
                 f"(reason={info['reason']}, streak={info['streak']}, rate={info['pairingRate']:.2%})")
    return mode, info


def _adaptive_consume_solo_grant(client_key: str) -> None:
    """Clear sticky solo grant after activation. Never hold pool_lock."""
    uid = _user_id_from_key(client_key)
    if not uid:
        return
    with users_lock:
        u = users_db["users"].get(uid)
        if u and ADAPTIVE_POLICY.consume_solo_grant(u["stats"]):
            save_users_db()


def _client_locked_in_pool(client_key: str) -> bool:
    """True when ``client_key`` already belongs to a live training pool or multi-peer forming pool.

    Caller holds ``pool_lock``.
    """
    pid = client_pool_map.get(client_key)
    if not pid:
        return False
    pool = pools.get(pid)
    if pool is None:
        return False
    if pool.get("round", round_state["current_round"]) != round_state["current_round"]:
        return False
    if pool["status"] == "training":
        tm = db["tasks"].get(pool.get("task_id") or "")
        return bool(tm and tm.get("round") == round_state["current_round"])
    return pool["status"] == "forming" and len(pool["clients"]) > 1


def _adaptive_solo_start(client_key: str) -> dict:
    """Create or reuse a single-client forming pool and activate it as adaptive-solo.

    Checks compatible open rescue seats first so a half-done paired pool does not lose
    its partner's delivered delta; returning a rescued paired pool leaves
    ``adaptive_solo`` unset so the caller preserves the client's pending solo grant.

    Caller holds ``pool_lock``.
    """
    hw_sig = _hw_signature(client_key)
    pid = client_pool_map.get(client_key)
    pool = pools.get(pid) if pid else None
    if pool is not None:
        same_round = pool.get("round", round_state["current_round"]) == round_state["current_round"]
        if same_round and pool["status"] == "training":
            tm = db["tasks"].get(pool.get("task_id") or "")
            if tm and tm.get("round") == round_state["current_round"]:
                _clear_waiting(client_key)
                return pool
            pools.pop(pool["pool_id"], None)
            client_pool_map.pop(client_key, None)
            _persist_pool_removed(pool["pool_id"])
            pool = None
        elif same_round and pool["status"] == "forming" and pool["clients"] == [client_key]:
            pass
        else:
            pool = None
    # A half-done paired pool's open rescue seat takes priority over starting a solo pool
    # only when it fits without downgrading precision, DeltaNet kernel, or optimizer:
    # returning it leaves adaptive_solo unset so this client preserves its solo grant.
    _rescue = globals().get("_take_rescue_seat")
    if callable(_rescue):
        try:
            rescued = _rescue(client_key, hw_sig, pool, no_downgrade=True)
        except TypeError:
            rescued = _rescue(client_key, hw_sig, pool)
        if rescued is not None:
            return rescued
    created = False
    if pool is None:
        pool_id = f"p{int(time.time()*1000)}_{secrets.token_hex(3)}"
        pool = {"pool_id": pool_id, "clients": [client_key], "hardware_sig": hw_sig,
                "status": "forming", "created_at": time.time(), "last_activity": time.time(),
                "chunk_idx": None, "task_id": None, "target_seed": None, "target_autocast": None,
                "round": round_state["current_round"], "deltas": {}, "adaptive_solo": True}
        pools[pool_id] = pool
        client_pool_map[client_key] = pool_id
        _persist_pool_created(pool)
        created = True
    else:
        pool["adaptive_solo"] = True
        pool["hardware_sig"] = hw_sig
    if _activate_pool(pool) is False:
        if created:
            pools.pop(pool["pool_id"], None)
            if client_pool_map.get(client_key) == pool["pool_id"]:
                client_pool_map.pop(client_key, None)
            _persist_pool_removed(pool["pool_id"])
        else:
            pool["adaptive_solo"] = False
        return {"pool_id": pool["pool_id"], "clients": [], "status": "forming",
                "round": round_state["current_round"]}
    log.info(f"🎯 {client_key}: adaptive replication solo → {pool['pool_id']}")
    return pool


def _adaptive_fleet_ref():
    """Return ``(ref_vec, ref_start, mmap_to_close)`` for outer-momentum direction checks."""
    mom = outer_momentum()
    wte_end = _wte_param_slice_end()
    wte_mom = wte_outer_momentum() if wte_end > 0 else mom
    if mom <= 0.0 and wte_mom <= 0.0:
        return None, 0, None
    ref_start = wte_end if (wte_end > 0 and wte_mom <= 0.0 and mom > 0.0) else 0
    g = _OUTER.get("grad")
    if g is not None and g.numel() == MODEL_SIZE:
        return g, ref_start, None
    size_bytes = MODEL_SIZE * 4
    try:
        import os as _os
        with open(OUTER_MOMENTUM_FILE, "rb") as f:
            if _os.fstat(f.fileno()).st_size == size_bytes:
                mm = np.memmap(f, dtype=np.float32, mode="r", shape=(MODEL_SIZE,))
                return mm, ref_start, mm
    except Exception:
        pass
    return None, 0, None


def _adaptive_pool_schedule(pool: dict, md: Optional[dict]) -> tuple[int, int, float]:
    """Return ``(opt_steps, warmup_steps, target_lr)`` for adaptive-solo norm scaling."""
    opt_steps = (_delta_opt_steps(md)
                 or _round_ref_steps(pool.get("target_steps") or CROSS_CHECK["TARGET_LOCAL_STEPS"])
                 or 1)
    raw_wu = pool.get("target_warmup_steps")
    try:
        warmup_steps = max(0, int(raw_wu)) if raw_wu is not None else 0
    except (TypeError, ValueError):
        warmup_steps = 0
    raw_lr = pool.get("target_lr")
    try:
        target_lr = float(raw_lr) if raw_lr is not None else float(LEGACY_CLIENT_LR)
        if not math.isfinite(target_lr) or target_lr <= 0.0:
            target_lr = float(LEGACY_CLIENT_LR)
    except (TypeError, ValueError):
        target_lr = float(LEGACY_CLIENT_LR)
    return opt_steps, warmup_steps, target_lr


def _adaptive_record_paired_reference(pool: dict, kept_paths: list[str]) -> None:
    """Update the rolling paired-pool reference baseline from a passed paired cross-check."""
    if not kept_paths or _delta_fingerprint is None:
        return
    path = kept_paths[0]
    try:
        _gcfg = globals().get("_get_adaptive_cfg")
        cfg = _gcfg() if callable(_gcfg) else globals().get("ADAPTIVE_CFG")
        n_bands = cfg.profile_bands if cfg is not None else ADAPTIVE_CFG.profile_bands
        df = open_delta(path, MODEL_SIZE)
        fp = _delta_fingerprint(df, n_bands=n_bands)
        if not fp.get("finite") or fp["norm"] <= 0.0:
            return
        md = _delta_metadata(path) or {}
        opt_steps, warmup_steps, target_lr = _adaptive_pool_schedule(pool, md)
        with _adaptive_ref_lock:
            if _ADAPTIVE_REF.record(norm=fp["norm"], opt_steps=opt_steps,
                                    band_norms=fp["band_norms"],
                                    warmup_steps=warmup_steps, target_lr=target_lr,
                                    model_size=MODEL_SIZE):
                try:
                    _ADAPTIVE_REF.save(ADAPTIVE_REF_FILE)
                except Exception as exc:
                    log.warning(f"⚠️ Could not save {ADAPTIVE_REF_FILE.name}: {exc}")
    except Exception as exc:
        log.warning(f"⚠️ Adaptive reference update skipped for {pool.get('pool_id')}: {exc}")


def _run_adaptive_solo_check(pool: dict) -> Optional[list]:
    """CPU statistical gate for an adaptive-replication solo pool."""
    pool_id = pool["pool_id"]
    items = list(pool["deltas"].items())
    if len(items) != 1:
        pool["discard_reason"] = "missing_peer"
        for _, p in items:
            try: os.remove(p)
            except Exception: pass
        return None
    ck, path = items[0]
    _gcfg = globals().get("_get_adaptive_cfg")
    cfg = _gcfg() if callable(_gcfg) else ADAPTIVE_CFG

    with _cross_check_lock:
        try:
            df = open_delta(path, MODEL_SIZE)
        except Exception as exc:
            log.warning(f"🚫 Adaptive solo {ck} ({pool_id}): unreadable delta ({exc}) — discarded")
            pool["discard_reason"] = "adaptive_solo:unreadable"
            try: os.remove(path)
            except Exception: pass
            uid = _user_id_from_key(ck)
            if uid:
                with users_lock:
                    u = users_db["users"].get(uid)
                    if u:
                        ADAPTIVE_POLICY.record_violation(u["stats"], "adaptive_solo:unreadable")
                        save_users_db()
            return None

        _is_sparse = getattr(df, "base_codec", "dense") == "sparse"
        if not _mem_guard(0.4 if _is_sparse else 0.8, f"pool {pool_id} adaptive-solo check"):
            pool["discard_reason"] = "memory"
            log.error(f"❌ Pool {pool_id}: memory pressure during adaptive-solo check, DISCARDING")
            try: os.remove(path)
            except Exception: pass
            return None

        _al = globals().get("_apply_lock")
        if _al is not None: _al.acquire()
        mm_close = None
        try:
            ref_vec, ref_start, mm_close = _adaptive_fleet_ref()
            if _delta_fingerprint is not None:
                fp = _delta_fingerprint(df, n_bands=cfg.profile_bands,
                                        ref_vec=ref_vec, ref_start=ref_start, ref_sign=-1.0)
            else:
                norm_val = _compute_norm_server(path, MODEL_SIZE)
                fp = {"finite": norm_val > 0.0, "norm": norm_val, "band_norms": None, "fleet_cos": None}
        finally:
            if mm_close is not None:
                try: mm_close._mmap.close()
                except Exception: pass
            if _al is not None: _al.release()

    md = _delta_metadata(path) or {}
    opt_steps, warmup_steps, target_lr = _adaptive_pool_schedule(pool, md)
    with _adaptive_ref_lock:
        verdict = ADAPTIVE_POLICY.evaluate_solo_stats(
            norm=fp["norm"] if fp.get("finite") else 0.0,
            opt_steps=opt_steps,
            band_norms=fp.get("band_norms"),
            fleet_cos=fp.get("fleet_cos"),
            ref_stats=_ADAPTIVE_REF,
            cfg=cfg,
            warmup_steps=warmup_steps,
            target_lr=target_lr,
        )

    uid = _user_id_from_key(ck)
    if not verdict["accepted"]:
        reason = verdict["reason"]
        pool["discard_reason"] = f"adaptive_solo:{reason}"
        log.warning(f"🚫 Pool {pool_id}: adaptive solo {ck} REJECTED ({reason}, metrics={verdict['metrics']})")
        PUB.event("adaptive_solo_rejected", pool=pool_id, user=PUB.who(ck), reason=reason,
                  **{k: round(v, 4) for k, v in verdict["metrics"].items() if isinstance(v, float)})
        try: os.remove(path)
        except Exception: pass
        if uid and verdict.get("penalize", True):
            with users_lock:
                u = users_db["users"].get(uid)
                if u:
                    ADAPTIVE_POLICY.record_violation(u["stats"], f"adaptive_solo:{reason}")
                    save_users_db()
        return None

    if uid:
        orch_verified = _verified_orch_submissions(uid)
        with users_lock:
            u = users_db["users"].get(uid)
            if u:
                ADAPTIVE_POLICY.record_solo_pass(u["stats"], verified_submissions=orch_verified)
                u["stats"]["contributions"] = u["stats"].get("contributions", 0) + 1
                save_users_db()
    m = verdict["metrics"]
    log.info(f"✅ Pool {pool_id}: adaptive solo {ck} accepted ({verdict['reason']}, "
             f"norm={m.get('norm')}, ratio={m.get('normRatio')}, "
             f"pcos={m.get('profileCos')}, fcos={m.get('fleetCos')}, refs={m.get('refPools')})")
    return [(path, cfg.solo_weight)]

_merge_lock = threading.Lock()      # one merge at a time: the extra disk needed is bounded to ONE merged delta
_MERGE_META_PAD = 512               # fixed-size header, rewritten in place at the end (no second copy of the file)

def _merge_meta_bytes(meta: dict) -> bytes:
    b = json.dumps(meta).encode("utf-8")
    return b + b" " * (_MERGE_META_PAD - len(b))     # JSON tolerates trailing spaces

def _any_sparse(survivors) -> bool:
    """True if any survivor is a SPK1 delta.

    Checked before merging because `_merge_pool_deltas_locked` reads every delta densely:
    one fp32 delta is 2.6 GB, so merging four sparse peers would need ~10 GB of RAM to
    produce a file that is *larger* than the blocks it replaces. Skipping the merge is not
    an approximation — the caller keeps each delta with its token weight, and the
    aggregation's `eff = pool_w * weight` sums to exactly the merged result.
    """
    for path, _w in survivors:
        try:
            if getattr(open_delta(path, MODEL_SIZE), "base_codec", "dense") == "sparse":
                return True
        except Exception:
            return True      # unreadable: never assume it is dense
    return False


def _merge_pool_deltas(pool_id: str, survivors: list, chunk_size: int = 10_000_000) -> Optional[str]:
    """Merge multiple delta files into one weighted-average delta to save disk space."""
    if len(survivors) <= 1:
        return survivors[0][0] if survivors else None
    if _any_sparse(survivors):
        log.info(f"📦 Pool {pool_id}: {len(survivors)} sparse blocks kept separate "
                 f"(a dense merge would need {len(survivors) * MODEL_SIZE * 4 / 2**30:.1f} GB RAM)")
        return None
    with _merge_lock:
        return _merge_pool_deltas_locked(pool_id, survivors, chunk_size)

def _merge_pool_deltas_locked(pool_id: str, survivors: list, chunk_size: int) -> Optional[str]:
    merged_path = str(DELTA_TEMP_DIR / f"merged_{pool_id}_{int(time.time()*1000)}.bin")
    fds = []
    try:
        dfs = []
        for path, _ in survivors:
            try:
                f = open(path, 'rb')
                df = open_delta(path, MODEL_SIZE)
                fds.append(f)
                dfs.append(df)
            except Exception as e:
                log.error(f"Merge: cannot open {path}: {e}")
                return None
        total_tokens = sum(df.tokens for df in dfs)
        merged_steps = None
        for path, _w in survivors:
            merged_steps = _delta_opt_steps(_delta_metadata(path))
            if merged_steps is not None: break
        meta_common = {"tokensProcessed": total_tokens, "tokens": total_tokens}
        if merged_steps is not None: meta_common["optimizerSteps"] = int(merged_steps)
        weights = [w for _, w in survivors]
        wsum = sum(weights)
        if wsum <= 0: wsum = 1.0
        weights = [w / wsum for w in weights]
        norm_sq = 0.0
        with open(merged_path, 'wb') as out_f:
            out_f.write(struct.pack('<I', _MERGE_META_PAD))
            out_f.write(_merge_meta_bytes({"delta_norm": 0.0, **meta_common}))
            for offset in range(0, MODEL_SIZE, chunk_size):
                read_size = min(chunk_size, MODEL_SIZE - offset)
                sum_chunk = torch.zeros(read_size, dtype=torch.float32)
                for f, df, w in zip(fds, dfs, weights):
                    f.seek(df.base_offset + offset * 2)
                    raw = f.read(read_size * 2)
                    if len(raw) < read_size * 2:
                        raise RuntimeError(f"Short read from {df.path}")
                    arr = torch.from_numpy(np.frombuffer(raw, dtype=np.int16).copy()).view(torch.bfloat16).to(torch.float32)
                    sum_chunk += arr * w
                out_f.write(sum_chunk.to(torch.bfloat16).view(torch.uint16).numpy().tobytes())
                norm_sq += float((sum_chunk * sum_chunk).sum().item())
            _merge_engram_tails_streaming(fds, dfs, weights, int(MODEL_CONFIG.get("engramDim", MODEL_CONFIG["dim"])), ENG_NUM_BUCKETS, out_f)
            out_f.seek(0)       # real header (same fixed length) now that the norm is known
            out_f.write(struct.pack('<I', _MERGE_META_PAD))
            out_f.write(_merge_meta_bytes({"delta_norm": math.sqrt(norm_sq), **meta_common}))
        _drop_page_cache(merged_path)
        for path, _ in survivors:
            try: os.remove(path)
            except Exception: pass
        return merged_path
    except Exception as e:
        log.error(f"Merge failed for pool {pool_id}: {e}")
        try:
            if os.path.exists(merged_path): os.remove(merged_path)
        except Exception: pass
        return None
    finally:
        for f in fds:
            try: f.close()
            except Exception: pass

def _merge_power_solo(pool: dict, survivors: list):
    entry = next((e for e in ready_pools if e.get("pool_id") == POWER_POOL_ID), None)
    if entry is None:
        entry = {"pool_id": POWER_POOL_ID, "chunk_idx": pool.get("chunk_idx"), "deltas": [],
                 "_tokens": {}, "tokens": 0, "optimizerSteps": None}
        ready_pools.append(entry)
    _aux_repo = ((globals().get("AUX_DATASET_CONFIG") or {}).get("repoId") or "").strip()
    _is_aux_pool = bool(_aux_repo and pool.get("dataset_repo_id") == _aux_repo)
    _added_tok = 0
    for path, _w in survivors:
        try: tok = max(1, int(open_delta(path, MODEL_SIZE).tokens))
        except Exception: tok = 1
        entry["_tokens"][path] = tok
        entry["soloCount"] = entry.get("soloCount", 0) + 1
        _added_tok += tok
    if _is_aux_pool and _added_tok > 0:
        _t_steps = int(pool.get("target_steps") or 0)
        _t_bs = int(CROSS_CHECK.get("TARGET_BATCH_SIZE") or 0)
        _seq = int(MODEL_CONFIG.get("maxSeqLen") or 0)
        if _t_steps > 0 and _t_bs > 0 and _seq > 0:
            _added_tok = min(_added_tok, _t_steps * _t_bs * _seq)
        entry["aux_tokens"] = int(entry.get("aux_tokens", 0) or 0) + _added_tok
    total = sum(entry["_tokens"].values()) or 1
    entry["tokens"] = total
    _stats = _pool_delta_stats(survivors)
    if _stats.get("optimizerSteps") is not None:
        entry["optimizerSteps"] = _stats["optimizerSteps"]
    paths_weights = [(p, POWER["SOLO_WEIGHT"] * t / total) for p, t in entry["_tokens"].items()]
    total_w = sum(w for _, w in paths_weights)
    if len(paths_weights) > 1:
        merged = _merge_pool_deltas(POWER_POOL_ID, paths_weights)
        if merged:
            entry["deltas"] = [(merged, total_w)]
            entry["_tokens"] = {merged: total}
            log.info(f"📦 Power solo: merged {len(paths_weights)} deltas into 1")
        else:
            entry["deltas"] = paths_weights
    else:
        entry["deltas"] = paths_weights
        
def _matchmake(client_key: str, power: bool = False) -> dict:
    """Strict matching, FP32-first, with solo-pool re-matching (v2.3).

    Locked states:
      * pool is 'training'                           → return pool, never touched
      * pool is 'forming' and has 2+ clients         → return pool, never touched
    Solo forming pools:
      * kept as a fallback (no churn, no log)
      * but the client also scans every other forming pool on each poll;
        if a better-compatible pool is found, the solo pool is released
        (or popped if empty) and the client migrates.

    If no candidates and no solo pool → create a new pool from hw_sig."""
    hw_sig = _hw_signature(client_key)
    _mark_waiting(client_key, hw_sig)
    my_cc = _compute_cap_for(client_key)
    with pool_lock:
        pid = client_pool_map.get(client_key)
        existing_solo = None
        if pid:
            pool = pools.get(pid)
            if pool is None:
                # Pool was popped (cleanup, admin dissolve, etc.) — stale mapping
                client_pool_map.pop(client_key, None)
            else:
                same_round = pool.get("round", round_state["current_round"]) == round_state["current_round"]
                if not same_round:
                    client_pool_map.pop(client_key, None)
                elif pool["status"] == "training":
                    # A training pool can outlive its task (round watchdog, restart, task GC).
                    # Returning it re-issued a taskId missing from db["tasks"], so the client's
                    # heartbeat said "gone" ~25 s in, it aborted the 2 GB download, polled again,
                    # got the same dead task, and looped forever. Only hand out a live task.
                    _tm = db["tasks"].get(pool.get("task_id") or "")
                    if _tm and _tm.get("round") == round_state["current_round"]:
                        _clear_waiting(client_key)
                        return pool
                    log.warning(f"🧹 Stale training pool {pool['pool_id']}: task "
                                f"{pool.get('task_id')} is gone — dropping it and re-matching")
                    pools.pop(pool["pool_id"], None)
                    client_pool_map.pop(client_key, None)
                    _persist_pool_removed(pool["pool_id"])
                elif pool["status"] == "forming" and len(pool["clients"]) > 1:
                    return pool
                elif pool["status"] == "forming" and len(pool["clients"]) == 1:
                    existing_solo = pool
                else:
                    # Unexpected status; treat as stale
                    client_pool_map.pop(client_key, None)

        # A half-done pool's empty seat first: its partner's work is already paid for.
        _rescue = globals().get("_take_rescue_seat")
        if callable(_rescue) and not power:
            rescued = _rescue(client_key, hw_sig, existing_solo)
            if rescued is not None:
                return rescued

        _force_power_solo = bool(
            (globals().get("_custom_dataset_for_key") and _custom_dataset_for_key(client_key))
            or (
                power
                and (globals().get("AUX_DATASET_CONFIG") or {}).get("powerSolo")
                and not _power_solo_mathmix_exhausted()
            )
        )
        # Scan candidates, EXCLUDING our own solo pool
        candidates = []
        now_mm = time.time()
        fallback_s = float(MATCHMAKING.get("FALLBACK_WAIT_S", 90))
        client_waited = _waited_s(client_key)
        _u_ok = globals().get("_unified_member_ok")
        if not callable(_u_ok):
            _u_ok = lambda be, eng: (not eng) and be in ("CUDA", "ROCM", "MPS", "XPU", "DIRECTML", "CPU")
        _unified = (
            bool(globals().get("UNIFIED_POOL", False))
            and globals().get("POOL_BF16", "arch") != "off"
            and _u_ok(hw_sig[0], hw_sig[10] if len(hw_sig) > 10 else "")
        )
        prefer_fast = (not _unified and globals().get("MODEL_VERSION", "v1.6") != "v1.6" and not power
                       and hw_sig[0] in ("CUDA", "ROCM") and POOL_BF16 != "off")
        fast_wait = min(MATCHMAKING.get("V17_FAST_WAIT_S", 0), MATCHMAKING["STARVED_ADMIT_S"])
        _rtl_fn = globals().get("_round_time_left_s")
        _round_left = _rtl_fn() if callable(_rtl_fn) else float("inf")
        _end_margin = float(globals().get("ROUND_END_MARGIN_S", 0)) + float(globals().get("ROUND_END_MIN_TRAIN_S", 0))
        if prefer_fast and fast_wait and _round_left <= _end_margin + fast_wait:
            fast_wait = 0
        grace = min(fast_wait, MATCHMAKING.get("V17_PEER_GRACE_S", 0)) if prefer_fast else 0
        max_speed_ratio = float(MATCHMAKING.get("SPEED_MATCH_MAX_RATIO", 4.0) or 0.0) if _unified else 0.0
        speed_hold_ok = (
            _unified and not power and max_speed_ratio > 0 and fallback_s > 0
            and _round_left > _end_margin + fallback_s
        )
        _eff_fn = globals().get("_effective_tok_s")
        my_rate, my_assumed = (
            _eff_fn(client_hardware.get(client_key) or {}, "any")
            if (_unified and callable(_eff_fn)) else (None, True)
        )

        def loses_fast_path(key, cost):
            # Cost 2 loses BF16, cost 1 keeps BF16 but loses FLA.
            hw = client_hardware.get(key) or {}
            return hw.get("autocast") == "bf16" and (cost == 2 or hw.get("deltanet_kernel") == "fla")

        # A client can poll again from either side of the match. Use the same
        # clock for both directions, including after a solo pool was restored.
        own_age = client_waited
        if existing_solo is not None and (grace or _unified):
            own_age = max(own_age, now_mm - float(existing_solo.get("created_at", now_mm)))
        my_can_fp32, my_8bit = _client_opt_caps(client_key)
        for pool in pools.values():
            if pool is existing_solo: continue
            if _force_power_solo: continue
            if pool["status"] != "forming": continue
            n_pool = len(pool["clients"])
            if not POOL_POLICY.admits(n_pool, client_waited,
                                      pool_size=MATCHMAKING["POOL_SIZE"],
                                      overflow_max=MATCHMAKING["POOL_OVERFLOW_MAX"],
                                      starved_s=MATCHMAKING["STARVED_ADMIT_S"]):
                continue
            # Keep WebGPU browsers and non-fp32 desktop peers strictly separated in both join
            # directions even when CROWDGPT_WEBGPU_DESKTOP_FALLBACK=1 and POOL_SIZE >= 3.
            _pool_be = (pool.get("hardware_sig") or ("",))[0]
            if hw_sig[0] == "WEBGPU" and _pool_be != "WEBGPU":
                if any(str((client_hardware.get(c) or {}).get("autocast") or "").lower() != "fp32"
                       for c in pool["clients"]):
                    continue
            elif hw_sig[0] != "WEBGPU" and str(hw_sig[2]).lower() != "fp32":
                if any((client_hardware.get(c) or {}).get("backend") == "WEBGPU"
                       for c in pool["clients"]):
                    continue
            strict_ok = _pools_compatible(hw_sig, pool["hardware_sig"])
            used_fallback = False
            pool_age = max(0.0, now_mm - float(pool.get("created_at", now_mm)))
            pool_waited = max(pool_age, max((_waited_s(c) for c in pool["clients"]), default=0.0))
            if not strict_ok:
                if fallback_s <= 0 or (own_age < fallback_s and pool_waited < fallback_s):
                    continue
                # Safe starvation fallback: only if both sides can run fp32-AdamW when
                # downgrading optimizer, and _pool_target_autocast/_pool_target_optimizer
                # will force a single shared precision + optimizer for all pool members.
                if not _unified and (not my_can_fp32 or not all(_client_opt_caps(c)[0] for c in pool["clients"])):
                    continue
                if not _pools_compatible(hw_sig, pool["hardware_sig"], allow_fallback=True):
                    continue
                used_fallback = True
            # NEW: never let one actor occupy two slots in the same pool.
            # Closes:
            #   - one account + multiple X-Client-Device headers
            #   - N accounts registered from one IP joining the same pool
            #   - one anonymous host on the same IP joining twice
            if _pool_contains_same_actor(pool, client_key):
                log.info(f"🚫 {client_key}: skipping pool {pool['pool_id']} (same actor already present)")
                continue
            _fp32_blk = globals().get("_fp32_fallback_blocked")
            if callable(_fp32_blk):
                # Never coerce a BF16 client that recently aborted an FP32 task back into
                # another FP32 pool (checking both the joiner and waiting pool members).
                _trial_members = [*pool["clients"], client_key]
                if any(str((client_hardware.get(c) or {}).get("autocast") or "").strip().lower() == "bf16"
                       and _fp32_blk(c, now_mm) for c in _trial_members):
                    _ac_fn = globals().get("_pool_target_autocast")
                    if callable(_ac_fn) and _ac_fn({**pool, "clients": _trial_members}) == "fp32":
                        continue
            # Never match into a forming pool whose slowest member cannot fit the
            # 2-optimizer-step minimum in the remaining round time: otherwise every
            # faster GPU picks a starved slow peer first, fails _activate_pool(),
            # and deadlocks on "Matching pool (0/2)" until the round ends.
            if _round_left != float("inf") and _round_left == _round_left and callable(_eff_fn):
                _trial_left = _round_left - float(globals().get("ROUND_END_MARGIN_S", 0))
                _cc_cfg = globals().get("CROSS_CHECK") or {}
                _mc_cfg = globals().get("MODEL_CONFIG") or {}
                _seq_len = int(_mc_cfg.get("maxSeqLen") or 0)
                if _seq_len > 0:
                    if _trial_left <= 0:
                        continue
                    _accum = max(1, int(_cc_cfg.get("TARGET_ACCUM_STEPS") or 1))
                    _min_steps = min(
                        2 * _accum,
                        max(1, int(_cc_cfg.get("TARGET_LOCAL_STEPS") or 2 * _accum)),
                    )
                    _ac_fn = globals().get("_pool_target_autocast")
                    _trial_members = [*pool["clients"], client_key]
                    _trial_ac = _ac_fn({**pool, "clients": _trial_members}) if callable(_ac_fn) else None
                    _slow_rate = None
                    for _m in _trial_members:
                        _r, _ = _eff_fn(client_hardware.get(_m) or {}, _trial_ac)
                        if _r and (_slow_rate is None or _r < _slow_rate):
                            _slow_rate = _r
                    if _slow_rate:
                        _bs = int(_cc_cfg.get("TARGET_BATCH_SIZE") or 0) or max(
                            1, int((client_hardware.get(_trial_members[0]) or {}).get("bs") or 1)
                        )
                        _raw_rf = MATCHMAKING.get("ROUND_BUDGET_FRACTION", 0.75)
                        _r_frac = (
                            float(_raw_rf)
                            if (isinstance(_raw_rf, (int, float))
                                and not isinstance(_raw_rf, bool)
                                and 0.0 < float(_raw_rf) <= 1.0)
                            else 0.75
                        )
                        _fit = int(_trial_left * _r_frac * _slow_rate // (_bs * _seq_len)) // _accum * _accum
                        if _fit < _min_steps:
                            continue
            if power and not POWER["JOIN_ANY_POOL"] and n_pool + 1 < MATCHMAKING["POOL_SIZE"]: continue
            speed_ratio = 1.0
            cpu_mismatch = False
            unmeasured_pair = False
            if _unified and callable(_eff_fn) and my_rate:
                pool_rate, pool_assumed = None, False
                for member in pool["clients"]:
                    mr, ma = _eff_fn(client_hardware.get(member) or {}, "any")
                    if mr and (pool_rate is None or mr < pool_rate):
                        pool_rate, pool_assumed = mr, ma
                if pool_rate:
                    speed_ratio = max(my_rate, pool_rate) / min(my_rate, pool_rate)
                    cpu_mismatch = (hw_sig[0] == "CPU") != any(
                        (client_hardware.get(c) or {}).get("backend") == "CPU" for c in pool["clients"]
                    )
                    unmeasured_pair = bool(my_assumed or pool_assumed)
                    need_speed_hold = cpu_mismatch or (not unmeasured_pair and speed_ratio > max_speed_ratio)
                    if (speed_hold_ok and need_speed_hold
                            and own_age < fallback_s and pool_waited < fallback_s
                            and own_age < MATCHMAKING["STARVED_ADMIT_S"]
                            and pool_waited < MATCHMAKING["STARVED_ADMIT_S"]):
                        continue
            cost = 0
            if prefer_fast and n_pool == 1:
                if pool_age < MATCHMAKING["STARVED_ADMIT_S"]:
                    cost = _v17_match_cost(pool, client_key)
                    if cost and max(pool_age, client_waited) < fast_wait:
                        continue
                    if cost and grace:
                        peer = pool["clients"][0]
                        peer_waited = max(pool_age, _waited_s(peer))
                        if (max(own_age, peer_waited) < MATCHMAKING["STARVED_ADMIT_S"]
                                and ((own_age < grace and loses_fast_path(client_key, cost))
                                     or (peer_waited < grace and loses_fast_path(peer, cost)))):
                            continue
            candidates.append((pool, used_fallback, cost, speed_ratio, pool_waited, cpu_mismatch, unmeasured_pair))

        best = None
        best_fallback = False
        if candidates:
            def _peer_tok_s(key):
                hw = client_hardware.get(key) or {}
                ac = str(hw.get("autocast") or "").lower()
                fields = ((f"tok_s_{ac}", "tok_s", "tok_s_bf16", "tok_s_fp32")
                          if ac in ("bf16", "fp32") else ("tok_s", "tok_s_bf16", "tok_s_fp32"))
                for field in fields:
                    try:
                        val = float(hw.get(field) or 0.0)
                    except (TypeError, ValueError):
                        val = 0.0
                    if val > 0.0:
                        return val
                return 0.0

            my_tok_s = _peer_tok_s(client_key)

            def _priority(item):
                p, is_fb, cost, s_ratio, p_waited, p_cpu_mm, p_unmeas = item
                if _unified:
                    starved = p_waited >= MATCHMAKING["STARVED_ADMIT_S"]
                    if starved:
                        s_tier = 0
                    elif p_cpu_mm:
                        s_tier = 2
                    elif p_unmeas:
                        s_tier = 1
                    elif s_ratio <= 2.0:
                        s_tier = 0
                    elif max_speed_ratio <= 0 or s_ratio <= max_speed_ratio:
                        s_tier = 1
                    else:
                        s_tier = 2
                    return (s_tier, 1 if is_fb else 0, -len(p["clients"]), float(p.get("created_at", 0.0)))
                pccs = _pool_ccs(p)
                # 0 = same-cc (all pool members share my cc) → bf16 fast path
                # 1 = anything else (mixed or unknown) → will be forced to fp32 at activation
                same_cc = 0 if (pccs and my_cc and pccs == {my_cc}) else 1

                # NEW v2.7: prefer pools that stay on 8bit if we can do 8bit,
                # so 8bit-capable clients cluster and fp32-only clients don't
                # force a whole pool of 8bit-native GPUs down to fp32.
                pool_all_8bit = all(
                    _client_opt_caps(c)[1] for c in p["clients"]
                )
                joins_as_8bit = pool_all_8bit and my_8bit
                if my_8bit:
                    opt_pref = 0 if joins_as_8bit else 1
                else:
                    # We can only do fp32; any pool we join becomes fp32 anyway.
                    opt_pref = 0

                # Prefer a peer in a similar throughput tier so a fast GPU is not
                # unnecessarily capped down to a slow peer's step budget when a comparable
                # peer is waiting. Starved pools keep speed_gap=0 so slow peers never starve.
                speed_gap = 0
                pool_age = max(0.0, now_mm - float(p.get("created_at", now_mm)))
                if my_tok_s > 0.0 and pool_age < MATCHMAKING["STARVED_ADMIT_S"]:
                    peer_rates = [r for r in (_peer_tok_s(c) for c in p["clients"]) if r > 0.0]
                    if peer_rates:
                        pool_rate = min(peer_rates)
                        ratio = max(my_tok_s, pool_rate) / min(my_tok_s, pool_rate)
                        if ratio > 3.0:
                            speed_gap = 2
                        elif ratio > 1.5:
                            speed_gap = 1

                # Strict FP32 pools can admit BF16 peers. Prefer a legal match
                # retaining their precision, then use the existing tie breakers.
                return (cost, 1 if is_fb else 0, same_cc, opt_pref, _autocast_rank(p),
                        -len(p["clients"]), speed_gap, float(p.get("created_at", 0.0)))
            ordered = sorted(candidates, key=_priority)
            best, best_fallback, _, _, _, _, _ = ordered[0]
            # A starved Torch pool has cost zero. If another *already
            # eligible* fallback keeps FLA, allow it to go first just once.
            # On the next such opportunity the long-waiting pool wins again.
            # Never change rescue, strict or overflow admission.
            yielded = None
            if (grace and best_fallback and len(best["clients"]) == 1
                    and loses_fast_path(client_key, 1)
                    and not best.get("fla_yielded")
                    and now_mm - float(best.get("created_at", now_mm)) >= MATCHMAKING["STARVED_ADMIT_S"]
                    and _v17_match_cost(best, client_key)):
                alternatives = [item for item in ordered if item[1]
                                and len(item[0]["clients"]) == 1
                                and not _v17_match_cost(item[0], client_key)]
                if alternatives:
                    yielded = best
                    alt = alternatives[0]
                    ordered = [alt] + [item for item in ordered if item[0] is not alt[0]]

            last_rejected = None
            for cand, cand_fallback, _, _, _, _, _ in ordered:
                cand["clients"].append(client_key)
                cand["last_activity"] = time.time()
                client_pool_map[client_key] = cand["pool_id"]
                _persist_pool_join(cand, client_key)
                n = len(cand["clients"])
                target = POOL_POLICY.activation_target(
                    pool_size=MATCHMAKING["POOL_SIZE"],
                    overflow_max=MATCHMAKING["POOL_OVERFLOW_MAX"],
                    starved_waiting=_starved_peer_waiting(cand),
                    forming_age_s=time.time() - float(cand.get("created_at", time.time())),
                    forming_timeout_s=MATCHMAKING["FORMING_TIMEOUT_S"])
                if n >= target and _activate_pool(cand) is False:
                    # Round boundary is too close for this pair to finish even 2 optimizer steps:
                    # undo the join and try the next compatible candidate instead of deadlocking.
                    try: cand["clients"].remove(client_key)
                    except ValueError: pass
                    if client_pool_map.get(client_key) == cand["pool_id"]:
                        client_pool_map.pop(client_key, None)
                    if ORCH is not None:
                        try: ORCH.scheduling.leave_pool(cand["pool_id"], client_key)
                        except Exception: pass
                    last_rejected = cand
                    _ds_info = globals().get("dataset_info")
                    if isinstance(_ds_info, dict) and not _ds_info.get("initialized", True):
                        break
                    continue

                if existing_solo is not None:
                    try: existing_solo["clients"].remove(client_key)
                    except ValueError: pass
                    if not existing_solo["clients"]:
                        pools.pop(existing_solo["pool_id"], None)
                        _persist_pool_removed(existing_solo["pool_id"])
                    else:
                        _persist_pool_join(existing_solo, existing_solo["clients"][0])
                        ORCH and ORCH.scheduling.leave_pool(existing_solo["pool_id"], client_key)
                    log.info(f"🧹 {client_key}: releasing solo pool {existing_solo['pool_id']} → joining {cand['pool_id']}")
                if n > MATCHMAKING["POOL_SIZE"]:
                    cand["overflow"] = int(cand.get("overflow", 0)) + 1
                    log.info(f"🪑 {client_key}: rescue seat in pool {cand['pool_id']} "
                             f"({n} > {MATCHMAKING['POOL_SIZE']}, waited {_waited_s(client_key):.0f}s)")
                pool_ac = (cand["hardware_sig"][2] if len(cand["hardware_sig"]) > 2 else "any")
                log.info(f"👥 {client_key} → pool {cand['pool_id']} ({n}/{MATCHMAKING['POOL_SIZE']}, "
                         f"backend={hw_sig[0]}, client_ac={hw_sig[2]}, optim={hw_sig[3]}, "
                         f"pool_ac={pool_ac}, priority={'fallback' if cand_fallback else 'strict'})")
                if yielded is not None and cand is ordered[0][0]:
                    yielded["fla_yielded"] = True
                return cand

            if last_rejected is not None:
                if existing_solo is not None:
                    if client_key not in existing_solo["clients"]:
                        existing_solo["clients"].append(client_key)
                    existing_solo["last_activity"] = time.time()
                    pools[existing_solo["pool_id"]] = existing_solo
                    client_pool_map[client_key] = existing_solo["pool_id"]
                    return existing_solo
                return {"pool_id": last_rejected["pool_id"], "clients": [], "status": "forming",
                        "round": round_state["current_round"]}

        if existing_solo is not None:
            existing_solo["last_activity"] = time.time()
            return existing_solo

        pool_id = f"p{int(time.time()*1000)}_{secrets.token_hex(3)}"
        new_pool = {"pool_id": pool_id, "clients": [client_key], "hardware_sig": hw_sig,
            "status": "forming", "created_at": time.time(), "last_activity": time.time(),
            "chunk_idx": None, "task_id": None, "target_seed": None, "target_autocast": None,
            "round": round_state["current_round"], "deltas": {}}
        pools[pool_id] = new_pool
        client_pool_map[client_key] = pool_id
        _persist_pool_created(new_pool)
        log.info(f"🆕 {client_key} → NEW pool {pool_id} "
                 f"(backend={hw_sig[0]}, autocast={hw_sig[2]}, optim={hw_sig[3]})")
        return new_pool

def _build_task_payload(pool: dict, client_key: str) -> dict:
    _task_meta = db["tasks"].get(pool["task_id"]) or {}
    # Server-side pool creation time. Every member of the pool gets the same value, which is
    # what the client's embedding-projection grace period keys on; a local clock would let two
    # members of one pool straddle the switch.
    _created_ms = int(_task_meta.get("createdAt") or int(pool.get("activated_at", time.time()) * 1000))
    _base_step = pool.get("base_step")
    if _base_step is None:
        _base_step = _task_meta.get("baseStep")
    # A newer upload can otherwise change the base for a late peer or a
    # replacement after restart. Only pin immutable, server-generated HF metadata.
    hf = pool.get("pinned_hf")
    if hf is None or not HF_ENABLED or hf.get("repo") != HF_REPO_ID:
        hf = _build_hf_weights_metadata("bf16", target_step=_base_step)
    if hf and hf.get("revision") and pool.get("weight_step") is None:
        hf = pool.setdefault("pinned_hf", hf)
    if hf is not None and hf.get("step") is not None:
        _reported_step = int(hf["step"])
    elif _base_step is not None and int(_base_step) in _WEIGHT_SNAPSHOTS:
        _reported_step = int(_base_step)
    else:
        _reported_step = int(global_step)
    # Record the actual weight step handed to pool members (may be older than pool['base_step']
    # when served from HF) so online staleness damping sees the true gradient delay.
    _prev_ws = pool.get("weight_step")
    pool["weight_step"] = min(int(_prev_ws), _reported_step) if _prev_ws is not None else _reported_step
    if pool["weight_step"] != _prev_ws: _persist_pool_weight_step(pool)
    _dn_kernel = pool.get("target_deltanet_kernel") or _task_meta.get("targetDeltaNetKernel")
    _eff_ac = str(pool.get("target_autocast") or CROSS_CHECK["TARGET_AUTOCAST"] or "").strip().lower()
    if _dn_kernel is None and globals().get("MODEL_VERSION", "v1.6") != "v1.6":
        _dn_fn = globals().get("_pool_target_deltanet_kernel")
        _dn_kernel = _dn_fn(pool, _eff_ac) if callable(_dn_fn) else None
    elif _dn_kernel == "fla" and _eff_ac == "fp32":
        _dn_kernel = "torch"
    # For unified pools ("any" / "auto"), resolve per-client native targets in the task payload:
    # - Keeps MPS on "any" so rounds.py retains allow_bf16_saved_acts=True.
    # - Keeps heterogeneous --gpus and older Pascal/Turing CUDA clients safely in "fp32".
    # - Sends each client's own advertised DeltaNet kernel ("fla" or "torch") so R9700 fast
    #   profiles (which require model.deltanet_kernel == "fla") and client kernel logs stay active.
    _cli_hw = (globals().get("client_hardware") or {}).get(client_key) or {}
    _cli_backend = str(_cli_hw.get("backend") or "").upper()
    _cli_ac = _eff_ac or CROSS_CHECK["TARGET_AUTOCAST"]
    if _cli_ac == "any" and _cli_backend != "MPS":
        _native_ac = str(_cli_hw.get("autocast") or "").strip().lower()
        if _native_ac in ("bf16", "fp32"):
            _cli_ac = _native_ac
    _cli_dn = _dn_kernel
    if _cli_dn == "auto":
        if _cli_ac == "fp32":
            _cli_dn = "torch"
        elif _cli_backend != "MPS":
            _native_dn = str(_cli_hw.get("deltanet_kernel") or "").strip().lower()
            if _native_dn in ("fla", "torch"):
                _cli_dn = _native_dn
    _ds_repo = pool.get("dataset_repo_id") or _task_meta.get("datasetRepoId") or DATASET_CONFIG["repoId"]
    _ds_total = pool.get("dataset_total_chunks")
    if _ds_total is None:
        _ds_total = dataset_info["totalChunks"]
    _ds_epoch = pool.get("dataset_epoch")
    if _ds_epoch is None:
        _ds_epoch = data_position["epoch"]
    metadata = {
        "taskId": pool["task_id"], "globalStep": _reported_step,
        "currentRound": round_state["current_round"],
        "createdAt": _created_ms,
        "modelVersion": globals().get("MODEL_VERSION", "v1.6"),
        "modelSize": MODEL_SIZE, "engramParams": ENG_PARAMS, "modelConfig": MODEL_CONFIG,
        "weightFormat": "bf16",
        "datasetConfig": {"repoId": _ds_repo, "chunkIdx": pool["chunk_idx"],
            "totalChunks": _ds_total, "subChunkSize": DATASET_CONFIG["subChunkMB"] * 1024 * 1024,
            "epoch": _ds_epoch, "tokensPerSample": DATASET_CONFIG["tokensPerSample"],
            "tokenBytes": DATASET_CONFIG["tokenBytes"],
            **({"custom": pool["custom_dataset"]} if pool.get("custom_dataset") else {})},
        "shardConfig": {"shardId": pool["pool_id"], "slot": pool["clients"].index(client_key),
            "total": len(pool["clients"])},
        "roundConfig": {"maxHours": round_state["round_duration_hours"],
            "targetDurationHours": round_state["round_duration_hours"]},
        "crossCheck": {"enabled": True, "cohortSize": len(pool["clients"]),
            "cohortPosition": pool["clients"].index(client_key),
            "targetSeed": pool["target_seed"],
            "targetLocalSteps": pool.get("target_steps", CROSS_CHECK["TARGET_LOCAL_STEPS"]),
            "targetBatchSize": CROSS_CHECK["TARGET_BATCH_SIZE"],
            "targetAccumSteps": CROSS_CHECK["TARGET_ACCUM_STEPS"],
            "targetAutocast": _cli_ac,
            "targetOptimizer": pool.get("target_optimizer") or CROSS_CHECK["TARGET_OPTIMIZER"],
            "targetLr": pool.get("target_lr") if pool.get("target_lr") is not None else LEGACY_CLIENT_LR,
            "targetWarmupSteps": int(pool.get("target_warmup_steps")) if pool.get("target_warmup_steps") is not None else 0,
            **({"targetDeltaNetKernel": _cli_dn} if _cli_dn is not None else {}),
            # Seconds left until the coordinator stops waiting for this pool (relative, so the
            # client's clock does not matter).  A client that can't make it can hand the task
            # back with POST /fl/task/release.
            "deadlineInS": int(max(0.0, _pool_deadline(pool, time.time()) - time.time())),
            # The transfer cut, decided by the coordinator: every client gets the same codec
            # without a per-machine env var. The server accepts both encodings either way.
            "targetDeltaCodec": CLIENT_CODEC,
            "targetSparseFrac": CLIENT_SPARSE_FRAC,
            **({"controlCodec": spk3.TAG} if USE_SPK3 else {}),
            "targetEngramCodec": CLIENT_ENGRAM_CODEC,
            "harmonizeMode": "strict" if CROSS_CHECK["TARGET_BATCH_SIZE"] > 0 else "per_client_bs",
            "instruction": ("Train on the assigned shard with EXACTLY: "
                "seed=targetSeed, micro_steps=targetLocalSteps, "
                "batch_size=min(your_max_bs, targetBatchSize), autocast=targetAutocast, "
                "lr=targetLr. "
                "Use accum_steps=targetAccumSteps; report the actual optimizerSteps and accum in "
                "the submit body. "
                "If targetOptimizer is set (adamw_fp32/adamw8bit), use that optimizer. "
                "Report actualOptimizer in submit body. "
                + ("Send SPK3 with all v1.7 control deltas as FP32 and apply targetSparseFrac "
                   "to the remaining coordinates." if USE_SPK3 else
                   "If targetDeltaCodec is 'sparse', send a supported sparse block "
                   "at targetSparseFrac of the coordinates."))},
    }
    ticket = _ticket_info(client_key, pool["task_id"])
    if ticket: metadata["ticket"] = ticket
    metadata["weights"] = hf or {"source": "coordinator", "reason": "hf_unavailable_or_step_mismatch"}
    return metadata

def _snapshot_unlink(snap: Optional[dict]) -> None:
    """Mark a disk-backed snapshot evicted and unlink its files once no streams hold it."""
    if not snap:
        return
    snap["evicted"] = True
    if int(snap.get("refs", 0) or 0) > 0:
        return
    for key in ("model_path", "engram_path"):
        p = snap.get(key)
        if p:
            try:
                os.unlink(p)
            except FileNotFoundError:
                pass
            except Exception:
                pass
            snap[key] = None


def _snapshot_acquire(snap: Optional[dict]) -> bool:
    """Pin a disk-backed snapshot for the duration of a streaming response."""
    if not snap or not snap.get("model_path"):
        return False
    with shard_lock:
        if snap.get("evicted") or not snap.get("model_path"):
            return False
        snap["refs"] = int(snap.get("refs", 0) or 0) + 1
        return True


def _snapshot_release(snap: Optional[dict]) -> None:
    if not snap:
        return
    with shard_lock:
        snap["refs"] = max(0, int(snap.get("refs", 0) or 0) - 1)
        if snap["refs"] == 0 and snap.get("evicted"):
            _snapshot_unlink(snap)


def _write_bf16_tensor_to_file(path: Path, tensor: torch.Tensor, chunk_elems: int = 4_000_000) -> None:
    tmp = Path(str(path) + ".tmp")
    flat = tensor.detach().reshape(-1)
    n = int(flat.numel())
    fdatasync = getattr(os, "fdatasync", None) or getattr(os, "fsync", None)
    fadvise = getattr(os, "posix_fadvise", None)
    dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
    dirty = 0
    try:
        with open(tmp, "wb") as f:
            fd = f.fileno()
            for i in range(0, n, chunk_elems):
                c = flat[i:i + chunk_elems].to(dtype=torch.bfloat16).contiguous()
                raw = c.view(torch.uint16).numpy().tobytes()
                f.write(raw)
                dirty += len(raw)
                del c, raw
                if dirty >= 128 * 1024 * 1024:
                    f.flush()
                    if fdatasync is not None:
                        try: fdatasync(fd)
                        except Exception: pass
                    if fadvise is not None and dontneed is not None:
                        try: fadvise(fd, 0, f.tell(), dontneed)
                        except Exception: pass
                    dirty = 0
            f.flush()
            if fdatasync is not None:
                try: fdatasync(fd)
                except Exception: pass
            _drop_page_cache(fd)
        os.replace(tmp, path)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except Exception:
            pass
        raise


def _write_disk_snapshot(step: int, model_t: torch.Tensor, engram_t: Optional[torch.Tensor]) -> Optional[dict]:
    """Stream immutable bf16 weights to disk (~24 MB transient RAM, 0 GB pinned RAM per stream)."""
    need_bytes = int(model_t.numel()) * 2 + (int(engram_t.numel()) * 2 if engram_t is not None else 0)
    min_free = max(need_bytes * 2, 4 * 1024**3)
    if _free_disk_bytes() < min_free:
        log.warning(f"⚠️ Low disk for bf16 weight snapshot ({_free_disk_bytes() / 1024**3:.1f} GB free)")
        return None
    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    nonce = secrets.token_hex(6)
    mp = SNAPSHOT_DIR / f"snap_s{step}_{nonce}_model.bf16"
    ep = (SNAPSHOT_DIR / f"snap_s{step}_{nonce}_engram.bf16") if engram_t is not None else None
    try:
        _write_bf16_tensor_to_file(mp, model_t)
        if ep is not None:
            _write_bf16_tensor_to_file(ep, engram_t)
    except Exception as e:
        for p in (mp, ep):
            if p is not None:
                try: p.unlink(missing_ok=True)
                except Exception: pass
        log.warning(f"⚠️ Disk bf16 weight snapshot failed: {e}")
        return None
    return {"model": None, "engram": None, "model_path": str(mp),
            "engram_path": str(ep) if ep is not None else None,
            "step": step, "refs": 0, "evicted": False}


def _restore_tensor_from_bf16_file(path: str, target: torch.Tensor, chunk_elems: int = 4_000_000) -> bool:
    """Restore a resident fp32 weight tensor from a disk bf16 snapshot in bounded 16 MB chunks."""
    flat = target.view(-1)
    n = int(flat.numel())
    with open(path, "rb") as f:
        off = 0
        while off < n:
            take = min(chunk_elems, n - off)
            raw = f.read(take * 2)
            if len(raw) < take * 2:
                return False
            c = torch.frombuffer(bytearray(raw), dtype=torch.uint16).view(torch.bfloat16).to(dtype=flat.dtype)
            flat[off:off + take].copy_(c)
            del c, raw
            off += take
        _drop_page_cache(f.fileno())
    return True


def _publish_weight_snapshot() -> bool:
    """Freeze the live weights into an immutable bf16 snapshot (disk-backed in production so
    in-flight /fl/task downloads never pin 2.0 GB tensors in RAM across online aggregations)."""
    global _WEIGHT_SNAPSHOT
    if global_weights is None: return False
    step = int(global_step)
    _unlink_fn = globals().get("_snapshot_unlink")
    _disk_fn = globals().get("_write_disk_snapshot")
    use_disk = callable(_disk_fn) and hasattr(global_weights, "numel")
    # On reset/rollback, discard snapshots from invalidated future or same steps.
    for old_step in [s for s in list(_WEIGHT_SNAPSHOTS.keys()) if s >= step]:
        old = _WEIGHT_SNAPSHOTS.pop(old_step, None)
        if callable(_unlink_fn): _unlink_fn(old)
    if SNAPSHOT_RING_MAX <= 1 and (_WEIGHT_SNAPSHOT.get("model") is not None or _WEIGHT_SNAPSHOT.get("engram") is not None
                                   or _WEIGHT_SNAPSHOT.get("model_path") is not None or _WEIGHT_SNAPSHOTS):
        prev = _WEIGHT_SNAPSHOT
        _WEIGHT_SNAPSHOT = {"model": None, "engram": None, "model_path": None, "engram_path": None, "step": None, "refs": 0, "evicted": False}
        if callable(_unlink_fn):
            _unlink_fn(prev)
            for old in list(_WEIGHT_SNAPSHOTS.values()):
                _unlink_fn(old)
        _WEIGHT_SNAPSHOTS.clear()
        gc.collect()
        if callable(globals().get("_trim_heap")): _trim_heap()
    if use_disk:
        snap = _disk_fn(step, global_weights, global_engram_weights)
        if snap is None:
            return False
    else:
        need = 1.9 if global_engram_weights is not None else 1.3
        try:
            # Evict oldest buffered snapshots if RAM is tight before allocating a new one.
            while _WEIGHT_SNAPSHOTS and _avail_mem_gb() < need + 0.4:
                oldest = min(_WEIGHT_SNAPSHOTS.keys())
                old = _WEIGHT_SNAPSHOTS.pop(oldest, None)
                if callable(_unlink_fn): _unlink_fn(old)
                gc.collect()
                if callable(globals().get("_trim_heap")): _trim_heap()
            if _avail_mem_gb() < need + 0.4:
                log.warning(f"⚠️ Not enough RAM for a bf16 weight snapshot ({_avail_mem_gb():.1f} GB free)")
                return False
            model = global_weights.to(dtype=torch.bfloat16)
            engram = global_engram_weights.to(dtype=torch.bfloat16) if global_engram_weights is not None else None
        except Exception as e:
            log.warning(f"⚠️ bf16 weight snapshot failed: {e}")
            return False
        snap = {"model": model, "engram": engram, "model_path": None, "engram_path": None, "step": step, "refs": 0, "evicted": False}
    _WEIGHT_SNAPSHOT = snap
    _WEIGHT_SNAPSHOTS[step] = snap
    while len(_WEIGHT_SNAPSHOTS) > SNAPSHOT_RING_MAX:
        oldest = min(_WEIGHT_SNAPSHOTS.keys())
        if oldest == step:
            break
        old = _WEIGHT_SNAPSHOTS.pop(oldest, None)
        if callable(_unlink_fn): _unlink_fn(old)
    return True

def _release_weight_snapshot(purge_ring: bool = False) -> None:
    """Drop stale snapshots (and unlink disk snapshot files once active downloads finish).

    Pass ``purge_ring=True`` after out-of-band admin weight swaps so cached ring entries
    keyed by step number cannot keep serving pre-swap weights at the same step.
    """
    global _WEIGHT_SNAPSHOT
    clear_ring = purge_ring or SNAPSHOT_RING_MAX <= 1
    had_any = (_WEIGHT_SNAPSHOT.get("model") is not None or _WEIGHT_SNAPSHOT.get("engram") is not None
               or _WEIGHT_SNAPSHOT.get("model_path") is not None
               or (clear_ring and bool(_WEIGHT_SNAPSHOTS)))
    if not had_any: return
    prev = _WEIGHT_SNAPSHOT
    _WEIGHT_SNAPSHOT = {"model": None, "engram": None, "model_path": None, "engram_path": None, "step": None, "refs": 0, "evicted": False}
    _unlink_fn = globals().get("_snapshot_unlink")
    if clear_ring:
        if callable(_unlink_fn):
            _unlink_fn(prev)
            for old in list(_WEIGHT_SNAPSHOTS.values()):
                _unlink_fn(old)
        _WEIGHT_SNAPSHOTS.clear()
    gc.collect()
    if callable(globals().get("_trim_heap")): _trim_heap()

def _weight_snapshot_for(fmt: str, target_step: Optional[int] = None):
    """Return a checkpoint that cannot change under the reader, or None to use the live path.
    When `target_step` is given (e.g. pool['base_step']), prefer that pinned snapshot from the
    ring buffer so all members of a duo train from the exact same base weights."""
    if fmt != "bf16": return None
    def _ready(s):
        return s is not None and (s.get("model") is not None or s.get("model_path") is not None)
    with shard_lock:
        if target_step is not None:
            pinned = _WEIGHT_SNAPSHOTS.get(int(target_step))
            if _ready(pinned):
                return pinned
        if not _ready(_WEIGHT_SNAPSHOT) or _WEIGHT_SNAPSHOT.get("step") != global_step:
            if not _publish_weight_snapshot(): return None
        if target_step is not None:
            pinned = _WEIGHT_SNAPSHOTS.get(int(target_step))
            if _ready(pinned):
                return pinned
        return _WEIGHT_SNAPSHOT

def _snapshot_bytes(src, start: int, count: int) -> bytes:
    # No lock: the snapshot is never mutated, only replaced by a new tensor.
    return src[start:start + count].view(torch.uint16).numpy().tobytes()

def _read_snapshot_file_chunk(f, nbytes: int) -> bytes:
    return f.read(nbytes)

def _stream_task_weights(metadata: dict, fmt: str = "bf16", client_key: Optional[str] = None,
                         target_step: Optional[int] = None):
    snapshot = _weight_snapshot_for(fmt, target_step=target_step)
    if snapshot is not None:
        metadata["globalStep"] = int(snapshot["step"])
        if client_key:
            _STREAM_STEP[client_key] = snapshot["step"]
    metadata_json = json.dumps(metadata).encode('utf-8')
    metadata_length = struct.pack('<I', len(metadata_json))

    def _encode_chunk(src, start, count, fmt):
        # global_weights is a CPU tensor, so a slice is a view: clone it under weights_lock,
        # otherwise an online update tears the chunk being serialised.
        with weights_lock:
            chunk = src[start:start + count].clone()
        try:
            if fmt == "bf16": return chunk.to(torch.bfloat16).view(torch.uint16).numpy().tobytes()
            return chunk.float().numpy().astype(np.float16).tobytes()
        finally:
            del chunk

    async def gen():
        """Async on purpose.  A sync generator handed to StreamingResponse is driven by
        `iterate_in_threadpool`, which pins one request-pool thread for the whole 1.3 GB —
        so 24 concurrent downloads starve every heartbeat.  Yielding through the bulk lane
        releases the thread between chunks instead."""
        _SERVING["n"] += 1
        pinned_disk = False
        try:
            yield metadata_length + metadata_json
            cs = 4_000_000        # 8 MB of bf16: the per-stream buffer 100 peers hold at once
            if snapshot is not None and snapshot.get("model_path"):
                if _snapshot_acquire(snapshot):
                    pinned_disk = True
                    paths = [snapshot.get("model_path")]
                    if snapshot.get("engram_path"):
                        paths.append(snapshot.get("engram_path"))
                    chunk_bytes = cs * 2
                    for p in paths:
                        if not p: continue
                        with open(p, "rb") as sf:
                            while True:
                                buf = await _run_bulk(_read_snapshot_file_chunk, sf, chunk_bytes)
                                if not buf:
                                    break
                                yield buf
                            _drop_page_cache(sf.fileno())
                    return
            if snapshot is not None and snapshot.get("model") is not None:
                for src, n in ((snapshot["model"], MODEL_SIZE), (snapshot["engram"], ENG_PARAMS)):
                    if src is None: continue
                    for i in range(0, n, cs):
                        yield await _run_bulk(_snapshot_bytes, src, i, min(cs, n - i))
                return
            for src, n in ((global_weights, MODEL_SIZE), (global_engram_weights, ENG_PARAMS)):
                if src is None: continue
                for i in range(0, n, cs):
                    yield await _run_bulk(_encode_chunk, src, i, min(cs, n - i), fmt)
        finally:
            if pinned_disk:
                _snapshot_release(snapshot)
            _SERVING["n"] -= 1
    return gen()

def _maybe_complete_pool(pool: dict) -> bool:
    if pool["status"] != "training": return False
    n = len(pool["deltas"])
    rescue = pool.get("rescue")
    if rescue:
        # The member list no longer says how many deltas to wait for: it can be one short
        # (seat still open) or one long (the slow member races the rescuer).
        if n >= MATCHMAKING["POOL_SIZE"] or (n >= 1 and time.time() > rescue["deadline"]):
            if n < MATCHMAKING["POOL_SIZE"]: pool["closed_by"] = "rescue_deadline"
            pool["status"] = "completing"; return True
        return False
    age = time.time() - pool.get("activated_at", time.time())
    timed_out = age > float(pool.get("complete_s") or MATCHMAKING["POOL_COMPLETE_S"])
    if n >= len(pool["clients"]):
        if pool.get("left_why") and n < MATCHMAKING["POOL_SIZE"]:
            pool["closed_by"] = next(reversed(pool["left_why"].values()))
        pool["status"] = "completing"; return True
    if timed_out and n >= 1:
        # A first upload can race the minute cleanup tick at the deadline.
        if n == 1 and _open_rescue_seat(pool, "deadline", time.time()):
            return False
        pool["closed_by"] = "deadline"
        pool["status"] = "completing"; return True
    return False

def _rescue_deadline(pool: dict, now: float) -> Optional[float]:
    """When a rescue seat opened now would have to be done, or None if this pool can't have one."""
    if not MATCHMAKING.get("RESCUE_ENABLED", False): return None
    if pool.get("power") or pool.get("adaptive_solo") or "rescue" in pool: return None
    # Pre-migration rows cannot prove that their one replacement is unused.
    if pool.get("restored"):
        if not pool.get("recovery_known"): return None
        # The local snapshot ring is empty on boot. A matching step number
        # alone does not establish that a durable copy of the base exists.
        pin = pool.get("pinned_hf")
        if not pin or not HF_ENABLED or pin.get("repo") != HF_REPO_ID: return None
    base = pool.get("base_step")
    if base is None or global_step - int(base) > CROWDGPT_MAX_STALE_STEPS // 2: return None
    left = _round_time_left_s() - ROUND_END_MARGIN_S
    if left < MATCHMAKING.get("RESCUE_MIN_LEFT_S", 15 * 60): return None
    return min(now + MATCHMAKING["POOL_COMPLETE_S"], now + left)

def _open_rescue_seat(pool: dict, reason: str, now: float) -> bool:
    """Offer the pool's empty seat, with the same task, to another client (once per pool)."""
    deadline = _rescue_deadline(pool, now)
    if deadline is None: return False
    pool["rescue"] = {"reason": reason, "opened_at": now, "deadline": deadline,
                      "open": True, "by": None, "taken_at": None}
    if not _persist_rescue(pool):
        del pool["rescue"]
        return False
    PUB.event("pool_rescue", pool=pool["pool_id"], state="opened", reason=reason)
    log.info(f"🛟 Pool {pool['pool_id']}: rescue seat open ({reason}), "
             f"{(deadline - now) / 60:.0f} min to deliver, {len(pool['deltas'])} delta(s) in")
    return True

def _after_member_left(pool: dict, reason: str, now: float) -> bool:
    """A training pool just lost members (they are already out of pool["clients"]).
    Opens the rescue seat when it can; True when the pool should be completed right away."""
    if (pool["clients"] and len(pool["clients"]) < MATCHMAKING["POOL_SIZE"]
            and _open_rescue_seat(pool, reason, now)):
        return False
    _persist_rescue(pool)
    if (pool.get("rescue") or {}).get("open"):
        return False   # a taker can still come before the rescue deadline
    n = len(pool["deltas"])
    if n >= 1 and n >= len(pool["clients"]):
        pool["closed_by"] = reason
        pool["status"] = "completing"; return True
    return False

def _pool_deadline(pool: dict, now: float) -> float:
    """When the coordinator stops waiting for this pool's deltas (epoch seconds)."""
    rescue = pool.get("rescue")
    if rescue: return min(float(rescue["deadline"]), now + _round_time_left_s())
    complete_s = float(pool.get("complete_s") or MATCHMAKING["POOL_COMPLETE_S"])
    return min(float(pool.get("activated_at", now)) + complete_s,
               now + _round_time_left_s())

# BF16-capable clients that rapidly release an FP32 pool (e.g. OOM / CohortAbort under
# FP32 fallback) skip FP32 fallback pairing and FP32 rescue seats until the cooldown expires.
_FP32_RELEASE_COOLDOWN: Dict[str, float] = {}


def _fp32_fallback_blocked(client_key: str, now: Optional[float] = None) -> bool:
    """True while client_key is cooling down from a rapid FP32 fallback release."""
    cd = globals().get("_FP32_RELEASE_COOLDOWN")
    if not cd:
        return False
    t = time.time() if now is None else float(now)
    until = cd.get(client_key)
    if until is None:
        return False
    if t >= until:
        cd.pop(client_key, None)
        return False
    return True


def _note_fp32_release(pool: dict, client_key: str, now: float) -> bool:
    """Start an FP32-fallback cooldown when a BF16-capable client rapidly releases an FP32 pool."""
    if globals().get("POOL_BF16") == "off":
        return False
    mm = globals().get("MATCHMAKING") or {}
    cooldown_s = float(mm.get("FP32_RELEASE_COOLDOWN_S", 30 * 60) or 0)
    if cooldown_s <= 0.0:
        return False
    pool_ac = str(pool.get("target_autocast") or "").strip().lower()
    if pool_ac != "fp32":
        return False
    hw = (globals().get("client_hardware") or {}).get(client_key) or {}
    if str(hw.get("autocast") or "").strip().lower() != "bf16":
        return False
    rescue = pool.get("rescue") or {}
    start_ts = (float(rescue.get("taken_at") or 0)
                if rescue.get("by") == client_key
                else float(pool.get("activated_at") or 0))
    if start_ts <= 0.0:
        return False
    fast_s = float(mm.get("FP32_RELEASE_FAST_S", 5 * 60) or 0)
    age_s = max(0.0, float(now) - start_ts)
    if fast_s > 0.0 and age_s > fast_s:
        return False
    cd = globals().get("_FP32_RELEASE_COOLDOWN")
    if isinstance(cd, dict):
        cd[client_key] = float(now) + cooldown_s
    log.info(f"🧊 {client_key}: released fp32 pool {pool['pool_id']} after {age_s:.0f}s "
             f"— skipping fp32 fallback for {cooldown_s / 60:.0f} min")
    return True


def _release_task(task_id: str, client_key: str, now: float) -> Tuple[str, Optional[dict]]:
    """A member gives its task back.  Returns ("released" | "not_member" | "already_submitted",
    the pool to complete now or None)."""
    meta = db["tasks"].get(task_id)
    if not meta or meta.get("round") != round_state["current_round"]: return "not_member", None
    with pool_lock:
        pool = pools.get(meta.get("poolId"))
        if not pool or pool["status"] != "training" or client_key not in pool["clients"]:
            return "not_member", None
        if client_key in pool["deltas"]: return "already_submitted", None
        _note_fp32 = globals().get("_note_fp32_release")
        if callable(_note_fp32):
            _note_fp32(pool, client_key, now)
        pid = pool["pool_id"]
        pool["clients"].remove(client_key)
        pool.setdefault("left", []).append(client_key)
        pool.setdefault("left_why", {})[client_key] = "released"
        if client_pool_map.get(client_key) == pid: client_pool_map.pop(client_key, None)
        # New pools save departures and seat state together in _after_member_left.
        if ORCH is not None and pool.get("restored") and not pool.get("recovery_known"):
            try: ORCH.scheduling.leave_pool(pid, client_key)
            except Exception as e: log.warning(f"⚠️ pool leave persist failed: {e}")
        log.info(f"↩️ {client_key}: handed task {task_id} back, leaving pool {pid} "
                 f"({len(pool['deltas'])} delta(s) in, {len(pool['clients'])} member(s) left)")
        if not pool["clients"] and not pool["deltas"]:
            _note_pool_end(pool, "abandoned", now)
            pools.pop(pid, None)
            _persist_pool_removed(pid)
            return "released", None
        return "released", (pool if _after_member_left(pool, "released", now) else None)

def _rescue_seat_fits(pool: dict, client_key: str, hw_sig: tuple, now: float,
                      *, no_downgrade: bool = False) -> bool:
    """True if client_key can take this pool's open rescue seat and still deliver in time."""
    rescue = pool.get("rescue") or {}
    if pool.get("status") != "training" or not rescue.get("open"): return False
    if pool.get("round") != round_state["current_round"]: return False
    if not pool["clients"]: return False
    if client_key in pool.get("left", ()) or client_key in pool["clients"]: return False
    if now >= rescue["deadline"]: return False
    if pool.get("restored"):
        if (((pool.get("pinned_hf") or {}).get("checkpointDiff") or {}).get("patchOnly")
                and not client_hardware.get(client_key, {}).get("checkpoint_diff")):
            return False
        if not pool.get("recovery_known") or not MATCHMAKING.get("RESCUE_ENABLED"): return False
        pin = pool.get("pinned_hf")
        if not pin or not HF_ENABLED or pin.get("repo") != HF_REPO_ID: return False
        tags = pool.get("network_tags") or []
        tag = _pool_network_tag(pool["pool_id"], _client_ip_for(client_key))
        if not tag or not tags or not all(tags) or tag in tags: return False
    # The joiner gets the pool's own base, but the live weights move on while the seat waits and
    # _stale_pool_scale damps the result for every step of that.
    base = pool.get("base_step")
    if base is None or global_step - int(base) > CROWDGPT_MAX_STALE_STEPS // 2: return False
    hw = client_hardware.get(client_key) or {}
    target_ac = str(pool.get("target_autocast") or "").strip().lower()
    client_ac = str((hw_sig[2] if len(hw_sig) > 2 else "") or hw.get("autocast") or "").strip().lower()
    # Adaptive-solo rescue must never downgrade a BF16 client into an FP32 fallback seat.
    # Unified pools ("any") resolve each member to its own native precision, so they do not
    # downgrade a BF16 veteran.
    if no_downgrade and client_ac == "bf16" and target_ac not in ("bf16", "any"):
        return False
    _fp32_blk = globals().get("_fp32_fallback_blocked")
    if target_ac == "fp32" and client_ac == "bf16" and callable(_fp32_blk) and _fp32_blk(client_key, now):
        return False
    # The task is already fixed: the joiner has to train it exactly as the members did.
    # Unified ("any") pools accept unified-eligible peers (never WebGPU); an fp32 pool accepts
    # any precision unless no_downgrade is set; a restored bf16 pool still requires bf16.
    if target_ac == "any" and hw_sig and hw_sig[0] == "WEBGPU":
        return False
    if not _pools_compatible(hw_sig, pool["hardware_sig"],
                             allow_fallback=(target_ac == "any" or (target_ac == "fp32" and not no_downgrade))):
        return False
    can_fp32, can_8bit = _client_opt_caps(client_key)
    target_opt = _norm_opt(pool.get("target_optimizer"))
    if (target_opt == "adamw8bit" and not can_8bit) or (target_opt == "adamw_fp32" and not can_fp32):
        return False
    if _pool_contains_same_actor(pool, client_key): return False
    _hw_ac = str(hw.get("autocast") or "").strip().lower()
    if target_ac == "bf16" and _hw_ac and _hw_ac != "bf16":
        return False
    client_dn = (hw.get("deltanet_kernel") or "").strip().lower()
    target_dn = pool.get("target_deltanet_kernel")
    if target_dn == "fla" and client_dn != "fla":
        return False
    if (no_downgrade and globals().get("MODEL_VERSION", "v1.6") != "v1.6"
            and client_ac == "bf16" and client_dn == "fla"
            and target_dn not in ("fla", "auto")):
        return False
    # The pool's LR schedule was negotiated with its members (_pool_target_lr/_warmup_steps): an
    # older client that can't follow it would train a different schedule than its partner.
    if int(pool.get("target_warmup_steps") or 0) > 0 and not hw.get("supports_target_warmup"):
        return False
    _lr = pool.get("target_lr")
    if _lr is not None and abs(float(_lr) - LEGACY_CLIENT_LR) > 1e-12 and not hw.get("supports_target_lr"):
        return False
    tok_s = _measured_tok_s(hw, pool.get("target_autocast"))
    if not tok_s: return False   # unmeasured: no way to tell whether it makes the deadline
    bs = CROSS_CHECK["TARGET_BATCH_SIZE"] or max(1, int(hw.get("bs") or 1))
    _raw_rf = MATCHMAKING.get("RESCUE_BUDGET_FRACTION", 0.75)
    r_frac = (float(_raw_rf) if (isinstance(_raw_rf, (int, float))
                                 and not isinstance(_raw_rf, bool)
                                 and 0.0 < float(_raw_rf) <= 1.0) else 0.75)
    need_s = (int(pool.get("target_steps") or 0) * bs * MODEL_CONFIG["maxSeqLen"] / (tok_s * r_frac)
              + MATCHMAKING.get("RESCUE_DL_MARGIN_S", 300))
    return need_s <= min(rescue["deadline"] - now, _round_time_left_s() - ROUND_END_MARGIN_S)

def _take_rescue_seat(client_key: str, hw_sig: tuple, existing_solo: Optional[dict],
                      *, no_downgrade: bool = False) -> Optional[dict]:
    """Give client_key the oldest open rescue seat it fits, or None.  Caller holds pool_lock."""
    now = time.time()
    seats = sorted((p for p in pools.values() if (p.get("rescue") or {}).get("open")),
                   key=lambda p: p["rescue"]["opened_at"])
    def _fits(p):
        try:
            return _rescue_seat_fits(p, client_key, hw_sig, now, no_downgrade=no_downgrade)
        except TypeError:
            return _rescue_seat_fits(p, client_key, hw_sig, now)
    pool = next((p for p in seats if _fits(p)), None)
    if pool is None: return None
    # Reserve durably before moving the volunteer out of their waiting pool.
    claim = {**pool["rescue"], "open": False, "by": client_key, "taken_at": now}
    if not _persist_rescue({**pool, "clients": [*pool["clients"], client_key], "rescue": claim}):
        return None
    if existing_solo is not None and existing_solo is not pool:
        try: existing_solo["clients"].remove(client_key)
        except ValueError: pass
        if not existing_solo["clients"]:
            pools.pop(existing_solo["pool_id"], None)
            _persist_pool_removed(existing_solo["pool_id"])
    pool["clients"].append(client_key)
    pool["last_activity"] = now
    client_pool_map[client_key] = pool["pool_id"]
    pool["rescue"] = claim
    _clear_waiting(client_key)
    PUB.event("pool_rescue", pool=pool["pool_id"], state="taken", reason=pool["rescue"]["reason"])
    log.info(f"🛟 {client_key}: takes the rescue seat in pool {pool['pool_id']} "
             f"({(pool['rescue']['deadline'] - now) / 60:.0f} min left, "
             f"{len(pool['deltas'])} delta(s) in)")
    return pool

def _run_pool_cross_check(pool: dict) -> Optional[list]:
    """MANDATORY cross-check. Pools that can't be verified are DISCARDED."""
    pool_id = pool["pool_id"]
    client_paths = list(pool["deltas"].items())

    if pool.get("power") and len(pool["clients"]) == 1:
        return _run_power_solo_check(pool)
    if pool.get("adaptive_solo") and len(pool["clients"]) == 1:
        _asolo = globals().get("_run_adaptive_solo_check")
        if callable(_asolo):
            return _asolo(pool)
    # ── Mandatory: a single delta has no second opinion and is never merged ──
    if len(client_paths) < 2:
        pool["discard_reason"] = "missing_peer"
        log.error(f"🚫 Pool {pool_id}: {len(client_paths)} delta(s) — a single delta is never "
                  f"merged, DISCARDING")
        for _, p in client_paths:
            try: os.remove(p)
            except Exception: pass
        return None

    paths = [p for _, p in client_paths]

    decls = [_SOLO_DECL[k] for k, _ in client_paths if k in _SOLO_DECL]
    if decls:
        modules = check_round_modules(decls)
        _LAST_OBJECTIVE_CHECK["modules"] = modules
        if modules["problems"]:
            log.warning("🧩 Pool %s: SOLO module declarations inconsistent — %s",
                        pool_id, "; ".join(modules["problems"]))
        if modules["missing"]:
            log.info("🧩 Pool %s: modules nobody trained: %s", pool_id, modules["missing"])

    pdecls = [_PARADIGM_DECL[k] for k, _ in client_paths if k in _PARADIGM_DECL]
    if pdecls:
        paradigms = check_round_paradigms(pdecls)
        _LAST_OBJECTIVE_CHECK["paradigms"] = paradigms
        if paradigms["problems"]:
            log.warning("🧠 Pool %s: training declarations inconsistent — %s",
                        pool_id, "; ".join(paradigms["problems"]))
        elif len(paradigms["paradigms"]) == 1:
            name = next(iter(paradigms["paradigms"]))
            log.info("🧠 Pool %s: %d peer(s) declared paradigm %s "
                     "(declaration, not verified: the wire is one flat vector)", pool_id, len(pdecls), name)

    with _cross_check_lock:
        # A sparse cohort is compared through its index arrays (~150 MB per 13 M entries),
        # not through a 2.6 GB fp32 vector per peer, so it does not need the dense budget.
        # Demanding it anyway makes a small VPS discard every pool it could have measured.
        try:
            _cc_all_sparse = all(
                getattr(open_delta(p, MODEL_SIZE), "base_codec", "dense") == "sparse" for p in paths)
        except Exception:
            _cc_all_sparse = False
        if not _mem_guard(0.4 if _cc_all_sparse else 0.8, f"pool {pool_id} cross-check"):
            pool["discard_reason"] = "memory"
            log.error(f"❌ Pool {pool_id}: memory pressure — cross-check MANDATORY, DISCARDING all")
            for p in paths:
                try: os.remove(p)
                except Exception: pass
            return None
        kept, weights, flagged, discarded = _cross_check_cohort(paths, MODEL_SIZE)

    for fp in flagged:
        _flag_byzantine_from_delta(fp, f"cross-check outlier in pool {pool_id}")
        try: os.remove(fp)
        except Exception: pass
    for dp in discarded:
        try: os.remove(dp)
        except Exception: pass

    # ── Mandatory: need 2+ survivors ──
    if len(kept) < 2:
        pool["discard_reason"] = "cross_check"
        log.error(f"❌ Pool {pool_id}: {len(paths)}→{len(kept)} survivors — cross-check FAILED, DISCARDING")
        if len(paths) == 2 and not flagged:
            _ap = globals().get("ADAPTIVE_POLICY")
            _vo = globals().get("_verified_orch_submissions")
            if _ap is not None:
                for ck, _p in client_paths:
                    uid = _user_id_from_key(ck)
                    if not uid:
                        continue
                    orch_v = _vo(uid) if callable(_vo) else 0
                    with users_lock:
                        u = users_db["users"].get(uid)
                        if u:
                            res = _ap.record_paired_n2_mismatch(u["stats"], verified_submissions=orch_v)
                            save_users_db()
                            log.info(f"🔍 Adaptive n=2 mismatch for {ck}: "
                                     f"{'streak reset' if res['reset'] else 'paired re-check required'} "
                                     f"(streak={res['streak']})")
        for kp in kept:
            try: os.remove(kp)
            except Exception: pass
        return None

    _ap = globals().get("ADAPTIVE_POLICY")
    _vo = globals().get("_verified_orch_submissions")
    for kp in kept:
        try:
            with open(kp, 'rb') as f:
                ml = struct.unpack('<I', f.read(4))[0]
                md = json.loads(f.read(ml).decode('utf-8'))
            nk = md.get("nodeKey", "")
            uid = _user_id_from_key(nk)
            if uid:
                orch_v = _vo(uid) if callable(_vo) else 0
                with users_lock:
                    u = users_db["users"].get(uid)
                    if u:
                        if _ap is not None:
                            _ap.record_paired_pass(u["stats"], verified_submissions=orch_v)
                        u["stats"]["contributions"] = u["stats"].get("contributions", 0) + 1
                        save_users_db()
                log.info(f"✅ trust credited to {nk} (pool {pool_id})")
        except Exception as e: log.error(f"credit failed for {kp}: {e}")

    _rec_ref = globals().get("_adaptive_record_paired_reference")
    if callable(_rec_ref):
        _rec_ref(pool, kept)

    log.info(f"✅ Pool {pool_id}: {len(paths)}→{len(kept)} survivor(s), cross-check PASSED")
    return list(zip(kept, weights))

# ============ PUBLIC LOG HELPERS ============
def _persist_pool_verdicts(pool: dict, survivors) -> None:
    """Attach the cross-check outcome to each persisted submission."""
    if ORCH is None: return
    try:
        kept_paths = {item[0] for item in (survivors or [])}
        known = {s.delta_path: s for s in ORCH.submission.load_submissions(pool_id=pool["pool_id"])}
        is_asolo = bool(pool.get("adaptive_solo")) and len(pool.get("clients", [])) == 1
        is_psolo = bool(pool.get("power")) and len(pool.get("clients", [])) == 1
        pass_reason = ("adaptive_solo_passed" if is_asolo
                       else "power_solo_passed" if is_psolo else "cross_check_passed")
        fail_reason = ("adaptive_solo_rejected" if is_asolo else "cross_check_outlier")
        for client_key, path in pool.get("deltas", {}).items():
            sub = known.get(path)
            if sub is None:
                continue
            if path in kept_paths:
                ORCH.verification.record(sub.submission_id, "accepted", reason=pass_reason,
                                         evidence={"pool": pool["pool_id"], "survivors": len(kept_paths)})
            else:
                ORCH.verification.record(sub.submission_id, "rejected", reason=fail_reason,
                                         evidence={"pool": pool["pool_id"], "survivors": len(kept_paths)})
    except Exception as e:
        log.warning(f"⚠️ verification persist failed: {e}")

def _pub_pool_result(pool: dict, survivors) -> None:
    """Called right after the cross-check, BEFORE the early merge (merged files lose per-client loss)."""
    try:
        _persist_pool_verdicts(pool, survivors)
        pid = pool["pool_id"]; n_cl = len(pool["clients"]); n_sub = len(pool.get("deltas", {}))
        if not survivors:
            PUB.event("pool_discarded", pool=pid, clients=n_cl, submitted=n_sub, power_solo=bool(pool.get("power")),
                      adaptive_solo=bool(pool.get("adaptive_solo")),
                      rescued=bool(pool.get("rescue")), restored=bool(pool.get("restored")),
                      reason=pool.get("discard_reason", "unverified"), closed_by=pool.get("closed_by"),
                      rescue_reason=(pool.get("rescue") or {}).get("reason"))
            return
        samples = []
        for item in survivors:
            md = _delta_metadata(item[0]) or {}
            samples.append((md.get("loss"), md.get("tokensProcessed") or md.get("tokens") or 0))
        PUB.note_pool_losses(round_state["current_round"], pid, samples, global_step)
        # Include every surviving delta, even when a client omitted its loss.
        work = sum(n for _, n in samples) if all(type(n) is int and n > 0 for _, n in samples) else None
        PUB.event("pool_passed", pool=pid, clients=n_cl, submitted=n_sub, survivors=len(survivors), workIds=work,
                  power_solo=bool(pool.get("power")), adaptive_solo=bool(pool.get("adaptive_solo")),
                  rescued=bool(pool.get("rescue")))
        _msd = globals().get("_mark_status_dirty")
        if callable(_msd):
            _msd()
    except Exception: pass

# Pre-mutation base_weights digest for the active round, carried forward from the
# previous round's aggregate_weights or captured lazily before the first weight update
# of the round so base_weights reflects pre-round weights without hashing 4 GB twice.
_ROUND_BASE_STATE: Dict[str, Optional[str]] = {"digest": None}

def _reset_round_base_digest() -> None:
    state = globals().get("_ROUND_BASE_STATE")
    if isinstance(state, dict):
        state["digest"] = None

def _capture_round_base_digest() -> Optional[str]:
    """Snapshot pre-mutation base_weights once per round when ORCH is active.

    Mid-round restarts lose in-memory _ROUND_BASE_STATE, so a round that already
    applied online steps before a restart starts its next capture from live weights.
    """
    state = globals().get("_ROUND_BASE_STATE")
    if not isinstance(state, dict):
        return None
    if state.get("digest") is not None:
        return state["digest"]
    if globals().get("ORCH") is None or globals().get("global_weights") is None:
        return None
    try:
        lock = globals().get("weights_lock")
        if lock is not None:
            with lock:
                h = _model_digest()
                step = int(globals().get("global_step", 0))
        else:
            h = _model_digest()
            step = int(globals().get("global_step", 0))
        state["digest"] = digest_of({"model": h, "step": step})
    except Exception as e:
        log.warning(f"⚠️ round base digest capture failed: {e}")
    return state.get("digest")

def _snapshot_round_digests_locked(step: int, success: bool) -> tuple[Optional[str], str, str]:
    """Hash live weights and roll _ROUND_BASE_STATE forward to the next round.

    Caller must hold _apply_lock so neither online aggregation nor admin weight
    mutations can interleave with the digest snapshot and state rollover.
    """
    state = globals().get("_ROUND_BASE_STATE")
    lock = globals().get("weights_lock")
    if lock is not None:
        with lock:
            weights_hash = _model_digest()
    else:
        weights_hash = _model_digest()
    agg_weights = digest_of({"model": weights_hash, "step": int(step)})
    base_weights = state.get("digest") if isinstance(state, dict) else None
    if not base_weights and not success:
        base_weights = agg_weights
    if isinstance(state, dict):
        state["digest"] = agg_weights
    return base_weights, agg_weights, weights_hash

def _model_digest() -> str:
    h = hashlib.sha256()
    for t in (global_weights, global_engram_weights):
        if t is None: continue
        view = t.detach().cpu().contiguous().view(torch.uint8).numpy()
        h.update(memoryview(view))
    return h.hexdigest()

def _round_roots(rnd: int) -> tuple[str, str, str]:
    tickets = ORCH.admission.load_all(rnd) if ORCH is not None else {}
    t_leaves = [digest_of({"ticket": t.ticket_id, "client": t.client_key,
                           "task": t.task_id, "round": t.round})
                for t in tickets.values()]
    subs = ORCH.submission.load_submissions(round_no=rnd) if ORCH is not None else []
    s_leaves = [digest_of({"id": s.submission_id, "client": s.client_key,
                           "content": s.content_sha256, "tokens": s.tokens})
                for s in subs]
    d_leaves = [digest_of({"content": s.content_sha256, "path": s.delta_path or ""})
                for s in subs]
    return merkle_root(t_leaves), merkle_root(s_leaves), merkle_root(d_leaves)

def _round_eval(held) -> Optional[dict]:
    """Held-out evaluation for a round, or None when nothing was evaluated.

    A configured loss-check service is the first source. Otherwise an
    ``CROWDGPT_EVAL_URL`` sidecar may return ``{loss, ciLow, ciHigh, windows,
    manifestSha256, modelSha256, source}``. A round without either stays
    explicitly unevaluated; it is never filled with a reported training loss.
    """
    if held is not None:
        try:
            return {"mode": HARDEN["LOSS_CHECK_MODE"], "loss": f"{float(held):.6f}",
                    "ciLow": None, "ciHigh": None, "windows": None, "source": "loss_check",
                    "manifestSha256": None, "evaluatedAt": datetime.now(timezone.utc).isoformat()}
        except (TypeError, ValueError):
            return None
    url = os.getenv("CROWDGPT_EVAL_URL", "").strip()
    if not url:
        return None
    try:
        r = requests.post(url.rstrip("/") + "/eval", json={
            "round": round_state["current_round"], "globalStep": global_step,
            "checkpoint": str(LATEST_CHECKPOINT_FILE),
        }, timeout=float(os.getenv("CROWDGPT_EVAL_TIMEOUT_S", "1800")))
        if not r.ok:
            log.warning(f"⚠️ evaluator HTTP {r.status_code}: {r.text[:200]}")
            return None
        body = r.json()
        loss = body.get("loss")
        if loss is None:
            return None
        return {"mode": "heldout", "loss": f"{float(loss):.6f}",
                "ciLow": body.get("ciLow"), "ciHigh": body.get("ciHigh"),
                "windows": body.get("windows"),
                "manifestSha256": body.get("manifestSha256"),
                "modelSha256": body.get("modelSha256"), "source": "eval_service",
                "evaluatedAt": datetime.now(timezone.utc).isoformat()}
    except Exception as exc:
        log.warning(f"⚠️ evaluator unavailable: {exc}")
        return None

def _write_nutrition(rec: dict, rnd: int, eval_result: Optional[dict]) -> None:
    try:
        subs = ORCH.submission.load_submissions(round_no=rnd) if ORCH is not None else []
        receipts = ORCH.receipts.all(rnd) if ORCH is not None else []
        contributors = len({r.get("client_key") for r in receipts if r.get("client_key")})
        nutrition = {
            "schema": "ng-nutrition-1",
            "model": {"repo": HF_REPO_ID, "revision": current_hf_revision,
                      "globalStep": int(global_step), "baseWeights": rec.get("base_weights"),
                      "aggregateWeights": rec.get("aggregate_weights")},
            "round": int(rnd), "leader": rec.get("leader"),
            "codeVersions": list(rec.get("code_versions") or []),
            "tokens": {"verified": sum(int(s.tokens) for s in subs),
                       "reported": int(global_stats.get("totalTokens", 0))},
            "contributors": contributors,
            "trainedParameters": sorted({p for t in db["tasks"].values()
                                         for p in (t.get("trainedParams") or [])}),
            "evaluation": eval_result or {"status": "unevaluated"},
            "limitations": [
                "Reported training loss is not a held-out evaluation.",
                "A leader signature is not a witness quorum until P6.6 is operated.",
                "Bulk weights and deltas live outside the signed record.",
            ],
            "writtenAt": datetime.now(timezone.utc).isoformat(),
        }
        tmp = DATA_DIR / "nutrition.json.tmp"
        tmp.write_text(json.dumps(nutrition, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp, DATA_DIR / "nutrition.json")
    except Exception as exc:
        log.warning(f"⚠️ nutrition write failed: {exc}")

def _publish_round_record(rnd: int, success: bool, loss_rejected: bool, n_pools: int,
                          held=None, weight_digests=None) -> None:
    if ORCH is None: return
    try:
        base_state = globals().get("_ROUND_BASE_STATE")
        view = ORCH.scheduling.load_round(rnd)
        if view is None:
            if weight_digests is None and isinstance(base_state, dict):
                _al = globals().get("_apply_lock")
                if _al is not None: _al.acquire()
                try:
                    base_state["digest"] = None
                finally:
                    if _al is not None: _al.release()
            return
        opened = datetime.fromtimestamp(view.started_at, tz=timezone.utc).isoformat()
        closed = datetime.now(timezone.utc).isoformat()
        tickets_root, submissions_root, deltas_root = _round_roots(rnd)
        prev = None
        prior = ORCH.publication.all_rounds()
        if prior: prev = record_hash(prior[-1]["record"])
        if weight_digests is not None:
            base_weights, agg_weights, weights_hash = weight_digests
        else:
            _al = globals().get("_apply_lock")
            if _al is not None: _al.acquire()
            try:
                base_weights, agg_weights, weights_hash = _snapshot_round_digests_locked(
                    view.global_step, success
                )
            finally:
                if _al is not None: _al.release()
        if not base_weights:
            if not success:
                base_weights = agg_weights
            elif prior:
                base_weights = prior[-1]["record"].get("aggregate_weights")
            if not base_weights:
                base_weights = digest_of({"model": weights_hash,
                                          "step": view.global_step - (1 if success else 0)})
        rec = build_round_record(
            round_no=rnd, opened_at=opened, closed_at=closed,
            base_weights=base_weights,
            aggregate_weights=agg_weights,
            leader=NODE_ID or "node-unknown", witnesses=(),
            tickets_root=tickets_root, submissions_root=submissions_root,
            deltas_root=deltas_root, prev_record_hash=prev, eval=_round_eval(held),
            bytes_down=max(0, CONTROL_PLANE["bytesOut"] - ROUND_BYTES_START["bytesOut"]),
            bytes_up=max(0, CONTROL_PLANE["bytesIn"] - ROUND_BYTES_START["bytesIn"]),
            code_versions=(globals().get("SERVER_VERSION", "unknown"),))
        rec = sign_record(rec, ORCH.identity, NODE_ID or "node-unknown")
        ORCH.publication.publish_round(rnd, rec)
        _write_nutrition(rec, rnd, rec.get("eval"))
        mirror = os.getenv("CROWDGPT_AUDIT_MIRROR", "").strip()
        if mirror:
            try:
                Path(mirror).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(DATA_DIR / "public_rounds.jsonl", mirror)
            except Exception as e:
                log.warning(f"⚠️ audit mirror failed: {e}")
        ROUND_BYTES_START.update({k: CONTROL_PLANE[k] for k in ROUND_BYTES_START})
        log.info(f"🧾 Signed round record {rnd} ({record_hash(rec)[:12]}…)")
    except Exception as e:
        log.warning(f"⚠️ signed round record failed: {e}")

def _pub_round_end(rnd: int, success: bool, loss_rejected: bool, n_pools: int,
                   weight_digests=None) -> None:
    try:
        held = loss_ratchet_state.get("lastAcceptedLoss") if HARDEN["LOSS_CHECK_MODE"] != "off" else None
        row = PUB.end_round(rnd, global_step, bool(success), heldout=held)
        PUB.event("round_end", round=rnd, step=global_step, pools=n_pools or row.get("pools", 0),
                  applied=bool(success), rolled_back=bool(loss_rejected), loss=row.get("loss"), heldout=held)
        PUB.event("round_start", round=rnd + 1, step=global_step)
        _publish_round_record(rnd, success, loss_rejected, n_pools, held=held,
                              weight_digests=weight_digests)
        PUB.export_static()
    except Exception: pass


def _drain_online_agg_queue(force: bool = False) -> None:
    """Apply the queued online pools in bounded batches (<= ONLINE_AGG_MAX_BATCH).

    Pools that finished while _apply_lock was busy are coalesced instead of running N serial
    single-pool aggregations back-to-back. While round_watchdog is closing/evaluating a round
    (round_state["is_aggregating"]), background callers leave entries queued until the round
    rolls over unless ``force=True``.
    """
    with _apply_lock:
        while True:
            _rs = globals().get("round_state")
            if not force and isinstance(_rs, dict) and _rs.get("is_aggregating"):
                break
            with pool_lock:
                if not _online_agg_queue:
                    break
                batch = _online_agg_queue[:ONLINE_AGG_MAX_BATCH]
                del _online_agg_queue[:ONLINE_AGG_MAX_BATCH]
            _persist_agg_started(batch)
            try:
                _h = globals().get("HARDEN")
                if isinstance(_h, dict) and _h.get("LOSS_CHECK_MODE") == "enforce":
                    _erb = globals().get("_ensure_rollback_point")
                    if callable(_erb): _erb()
                _wait_no_serving()
                apply_round_aggregation(batch)
            finally:
                _persist_agg_finished(batch)
                with pool_lock:
                    _release_agg_deltas(batch)

def _drain_restored_agg_queue() -> None:
    try: _drain_online_agg_queue()
    except Exception as e: log.exception(f"❌ Aggregation of restored pools failed: {e}")

def _complete_pool_sync(pool: dict):
    pool_id = pool["pool_id"]
    out_entry = None
    pool["completing_at"] = time.time()
    survivors = None; failed = False
    try:
        _persist_pool_status(pool, "completing")
        survivors = _run_pool_cross_check(pool)
        _pub_pool_result(pool, survivors)
        # read the A3 metadata before taking the pool lock (it touches the delta headers on disk)
        stats = _pool_delta_stats(survivors) if survivors else {"tokens": 0, "optimizerSteps": None}
        power_solo = bool(survivors) and pool.get("power") and len(pool["clients"]) == 1
        online = (CROWDGPT_AGG_MODE == "online")
        # The merge reads and writes several GB; do it before taking pool_lock so
        # matchmaking, heartbeats and round status are not stalled behind it.
        # Online mode never merges: apply_round_aggregation already applies each delta with its
        # own weight, so averaging first is the same arithmetic for a third of the I/O.
        merged = None
        # Sparse pools are never merged: `_merge_pool_deltas_locked` reads each delta densely
        # and would produce a file larger than the blocks it consumes. Keeping them separate
        # is the same arithmetic — `eff = pool_w * weight` over deltas whose weights sum to 1.
        sparse_pool = (bool(survivors) and not online and len(survivors) > 1
                       and _any_sparse(survivors))
        if survivors and not power_solo and len(survivors) > 1 and not online and not sparse_pool:
            merged = _merge_pool_deltas(pool_id, survivors)
        with pool_lock:
            _sig = pool.get("hardware_sig")
            _target_bs = int(CROSS_CHECK.get("TARGET_BATCH_SIZE") or 0)
            # Strict mode (TARGET_BATCH_SIZE > 0) trains every member at TARGET_BATCH_SIZE;
            # only per_client_bs mode (TARGET_BATCH_SIZE == 0) uses the pool's hardware batch bucket.
            if _target_bs > 0:
                _pool_bs = _target_bs
            elif isinstance(_sig, (tuple, list)) and len(_sig) > 1 and _sig[1]:
                _pool_bs = int(_sig[1])
            else:
                _pool_bs = 0
            _pool_weight_step = pool.get("weight_step") if pool.get("weight_step") is not None else pool.get("base_step")
            if power_solo:
                if online:
                    out_entry = {"pool_id": POWER_POOL_ID, "chunk_idx": pool.get("chunk_idx"),
                                 "deltas": [(p, POWER["SOLO_WEIGHT"]) for p, _w in survivors],
                                 "target_steps": pool.get("target_steps"),
                                 "target_bs": _pool_bs, "weight_step": _pool_weight_step, **stats}
                else:
                    _merge_power_solo(pool, survivors)
            elif survivors:
                if online:
                    out_entry = {"pool_id": pool_id, "chunk_idx": pool["chunk_idx"],
                                 "deltas": survivors,
                                 "target_steps": pool.get("target_steps"),
                                 "target_bs": _pool_bs, "weight_step": _pool_weight_step, **stats}
                elif len(survivors) > 1:
                    if merged:
                        out_entry = {"pool_id": pool_id, "chunk_idx": pool["chunk_idx"],
                                     "deltas": [(merged, 1.0)],
                                     "mergedPeers": len(survivors),
                                     "target_steps": pool.get("target_steps"),
                                     "target_bs": _pool_bs, **stats}
                        log.info(f"📦 Pool {pool_id}: merged {len(survivors)} deltas into 1 "
                                 f"(tokens={stats['tokens']:,}, optSteps={stats['optimizerSteps'] or 'legacy'})")
                    else:
                        if sparse_pool:
                            log.info(f"📦 Pool {pool_id}: {len(survivors)} sparse blocks kept separate "
                                     f"— same weighted mean as a merge, at "
                                     f"{sum(os.path.getsize(p) for p, _w in survivors) / 2**20:.0f} MB of disk")
                        else:
                            log.warning(f"⚠️ Pool {pool_id}: merge failed, keeping {len(survivors)} deltas")
                        out_entry = {"pool_id": pool_id, "chunk_idx": pool["chunk_idx"],
                                     "deltas": survivors,
                                     "target_steps": pool.get("target_steps"),
                                     "target_bs": _pool_bs, **stats}
                else:
                    out_entry = {"pool_id": pool_id, "chunk_idx": pool["chunk_idx"],
                                 "deltas": survivors,
                                 "target_steps": pool.get("target_steps"),
                                 "target_bs": _pool_bs, **stats}
            if out_entry is not None:
                # For the pool lag apply_round_aggregation records. Set before queueing: another
                # pool's thread may apply the entry as soon as pool_lock is released.
                out_entry["base_step"] = _pool_weight_step
                out_entry["activated_at"] = pool.get("activated_at")
                if pool.get("dataset_repo_id"):
                    out_entry["dataset_repo_id"] = pool["dataset_repo_id"]
            if out_entry is not None and online:
                _protect_agg_deltas([out_entry])
                _persist_agg_queued(out_entry)
                _online_agg_queue.append(out_entry)
            pools.pop(pool_id, None)
            _persist_pool_removed(pool_id)
        if out_entry is not None:
            if online:
                _drain_online_agg_queue()
            else:
                with pool_lock:
                    ready_pools.append(out_entry)
    except Exception as e:
        failed = True
        PUB.event("pool_completion_failed", pool=pool_id, error=str(e)[:180], kind=type(e).__name__)
        log.error(f"❌ Pool {pool_id} completion failed: {e}")
        import traceback; traceback.print_exc()
        with pool_lock: pools.pop(pool_id, None)
        _persist_pool_removed(pool_id)
    pool["outcome"] = ("failed" if failed else "discarded" if not survivors
                       else "complete" if len(pool.get("deltas", {})) >= len(pool.get("clients", [])) else "partial")

def _complete_pool_async(pool: dict):
    _complete_pool_sync(pool)
    _note_pool_end(pool, pool.get("outcome") or "failed")
def _spawn_pool_completion(pool: dict):
    threading.Thread(target=_complete_pool_async, args=(pool,), daemon=True).start()

def _pool_cleanup_tick():
    """Forming-pool lifecycle.

    Solo-dissolve branches are independent of FORMING_TIMEOUT_S (v2.2 fix).
    With v2.3 solo-pool re-matching, a client that finds no better pool
    stays in its solo pool unchanged (no churn). The pool still dissolves
    at its solo timeout so the client retries with a fresh pool."""
    now = time.time(); to_spawn = []
    with pool_lock:
        for pid, pool in list(pools.items()):
            if pool["status"] == "forming":
                age = now - pool.get("created_at", now)
                alive = [c for c in pool["clients"] if now - active_clients.get(c, 0) < FL_CONFIG["IP_TIMEOUT_S"]]
                if len(alive) != len(pool["clients"]):
                    evicted = [c for c in pool["clients"] if c not in alive]
                    for c in evicted:
                        if client_pool_map.get(c) == pid:
                            client_pool_map.pop(c, None)
                    pool["clients"] = alive
                    if alive:
                        _orch = globals().get("ORCH")
                        if _orch is not None:
                            for c in evicted:
                                try:
                                    _orch.scheduling.leave_pool(pid, c)
                                except Exception as e:
                                    log.warning(f"⚠️ pool leave persist failed: {e}")
                pool_ac = str((pool["hardware_sig"][2]
                               if len(pool["hardware_sig"]) > 2 else "any") or "any").lower()

                if not alive:
                    log.info(f"🧹 Dissolving empty forming pool {pid} (ac={pool_ac})")
                    pools.pop(pid, None)
                    _persist_pool_removed(pid)
                    continue

                if len(alive) >= 2:
                    # NEW: refuse to activate a pool with duplicate actors
                    # (defence in depth — _matchmake should already prevent this).
                    seen_ids = set()
                    has_dup = False
                    for c in alive:
                        uid = _user_id_from_key(c)
                        ip  = _client_ip_for(c)
                        if uid and ("u", uid) in seen_ids: has_dup = True; break
                        if ip  and ("i", ip)  in seen_ids: has_dup = True; break
                        if uid: seen_ids.add(("u", uid))
                        if ip:  seen_ids.add(("i", ip))
                    if has_dup:
                        log.warning(f"🚫 Pool {pid}: duplicate actor among members — dissolving")
                        for c in alive:
                            if client_pool_map.get(c) == pid: client_pool_map.pop(c, None)
                        pools.pop(pid, None)
                        _persist_pool_removed(pid)
                        continue
                    if age > MATCHMAKING["FORMING_TIMEOUT_S"]:
                        log.info(f"⏱️ Activating {len(alive)}-client pool {pid} (ac={pool_ac})")
                        _activate_pool(pool)
                    continue

                # len(alive) == 1 → solo path (independent of FORMING_TIMEOUT_S)
                solo_timeout = (MATCHMAKING["BF16_SOLO_DISSOLVE_S"]
                                if pool_ac == "bf16"
                                else MATCHMAKING["FP32_SOLO_DISSOLVE_S"])
                if age > solo_timeout:
                    log.info(f"🧹 Dissolving solo forming pool {pid} "
                             f"(ac={pool_ac}, age={age:.0f}s > {solo_timeout}s)")
                    _note_pool_end(pool, "dissolved", now)
                    for c in pool["clients"]:
                        if client_pool_map.get(c) == pid: client_pool_map.pop(c, None)
                    pools.pop(pid, None)
                    _persist_pool_removed(pid)

            elif pool["status"] == "training":
                # Both submissions can be durable before the completion worker starts.
                if (pool.get("restored") and len(pool["deltas"]) >= MATCHMAKING["POOL_SIZE"]
                        and _maybe_complete_pool(pool)):
                    to_spawn.append(pool)
                    continue
                # A member that stopped polling will never deliver, so counting it in the
                # completion target makes that target unreachable.  Until now the target was
                # then only resolved by POOL_TIMEOUT_S (4h) — longer than a round — so the
                # round watchdog force-completed the pool with one delta and the cross-check
                # discarded it.  Evicting the ghost lets the duo complete on what it has.
                alive = [c for c in pool["clients"]
                         if now - active_clients.get(c, 0) < FL_CONFIG["IP_TIMEOUT_S"]]
                silent = [c for c in pool["clients"]
                          if c not in alive and c not in pool["deltas"]]
                if silent:
                    log.info(f"👻 Pool {pid}: evicting {len(silent)} member(s) that stopped "
                             f"polling: {[c[:32] for c in silent]}")
                    pool["clients"] = [c for c in pool["clients"] if c not in silent]
                    pool.setdefault("left", []).extend(silent)
                    pool.setdefault("left_why", {}).update(dict.fromkeys(silent, "silent"))
                    for c in silent:
                        if client_pool_map.get(c) == pid: client_pool_map.pop(c, None)
                    if not pool["clients"] and not pool["deltas"]:
                        log.info(f"🧹 Pool {pid}: every member gone and no delta — dropping empty training pool")
                        _note_pool_end(pool, "abandoned", now)
                        pools.pop(pid, None)
                        _persist_pool_removed(pid)
                        continue
                    if _after_member_left(pool, "silent", now):
                        to_spawn.append(pool); continue
                age = now - pool.get("activated_at", now)
                complete_s = float(pool.get("complete_s") or MATCHMAKING["POOL_COMPLETE_S"])
                n_deltas = len(pool["deltas"])
                rescue = pool.get("rescue")
                if (rescue is None and age > complete_s and n_deltas == 1
                        and _open_rescue_seat(pool, "deadline", now)):
                    continue   # the slow member keeps going: whoever delivers second first wins
                if rescue is not None:
                    if now > rescue["deadline"]:
                        if n_deltas < MATCHMAKING["POOL_SIZE"] and not rescue.get("expired"):
                            rescue["expired"] = True
                            PUB.event("pool_rescue", pool=pid, state="expired", reason=rescue["reason"])
                        if _maybe_complete_pool(pool): to_spawn.append(pool)
                        else:
                            log.warning(f"🧹 Rescue of pool {pid} expired with no delta — "
                                        f"releasing {len(pool['clients'])} client(s)")
                            _note_pool_end(pool, "released", now)
                            for c in pool["clients"]:
                                if client_pool_map.get(c) == pid: client_pool_map.pop(c, None)
                            pools.pop(pid, None)
                            _persist_pool_removed(pid)
                    continue
                if age > complete_s:
                    if n_deltas >= 1 and _maybe_complete_pool(pool): to_spawn.append(pool)
                    else:
                        log.warning(f"🧹 Timed-out training pool {pid} (age={age:.0f}s, deltas={n_deltas}) — releasing {len(pool['clients'])} client(s)")
                        _note_pool_end(pool, "released", now)
                        for c in pool["clients"]:
                            if client_pool_map.get(c) == pid: client_pool_map.pop(c, None)
                        pools.pop(pid, None)
                        _persist_pool_removed(pid)
    for p in to_spawn: _spawn_pool_completion(p)

# ============ MODEL WEIGHTS ============
def initialize_model():
    global global_weights, global_engram_weights
    global_weights = build_init_weights()
    # Deterministic: a fresh run must reproduce the published engram checksum.
    # Without this the table was a different draw on every cold start, so the
    # "verify against the SHA-256" promise in the README could never hold, and two
    # servers booted from the same empty state disagreed on the engram base its
    # clients compute their sparse deltas against.
    # NOTE: this only affects a cold start. load_engram_weights() replaces it from
    # the checkpoint right after, so a live run is untouched.
    # Distinct seed from build_init_weights() (seed 42) so the first 151,669 engram
    # rows do not start bit-for-bit identical to wte.weight.
    torch.manual_seed(43)
    _is_v17_fam = globals().get("_is_v17_family_config") or globals().get("_is_v17_config")
    engram_init_std = 0.01 if (callable(_is_v17_fam) and _is_v17_fam(MODEL_CONFIG)) else 0.02
    global_engram_weights = (torch.randn(ENG_PARAMS) * engram_init_std).float()
    wn = flat_norm(global_weights)
    exp = expected_init_norm(MODEL_CONFIG)
    log.info(f"🎲 initialized {MODEL_SIZE:,} base + {ENG_PARAMS:,} engram weights (FP32 master), "
             f"mode={INIT_MODE}, ‖W‖={wn:.2f} (expected ≈{exp:.2f})")
    if abs(wn - exp) > 0.5:
        log.warning(f"⚠️ G0 init check failed: ‖W‖={wn:.2f}, expected ≈{exp:.2f} for mode={INIT_MODE}")

def load_global_state():
    global global_step, global_stats, lora_stats
    if not GLOBAL_STATE_FILE.exists():
        log.warning("⚠️ global_state.json not found. Starting fresh."); return
    try:
        with open(GLOBAL_STATE_FILE, 'r', encoding='utf-8') as f: state = json.load(f)
        global_step = state.get("globalStep", 0)
        if "globalStats" in state:
            global_stats.clear(); global_stats.update(state["globalStats"])
            global_stats["lossHistory"] = global_stats.get("lossHistory", [])[-100:]
        if "loraStats" in state:
            lora_stats.clear(); lora_stats.update(state["loraStats"])
        log.info(f"✅ Loaded state → step {global_step}, tokens {global_stats.get('totalTokens', 0):,}")
    except Exception as e: log.error(f"❌ Failed to parse global_state.json: {e}")

def save_global_state():
    try:
        state_data = {"globalStep": global_step, "savedAt": datetime.now(timezone.utc).isoformat(),
            "modelSize": MODEL_SIZE, "engramParams": ENG_PARAMS, "modelConfig": MODEL_CONFIG,
            "globalStats": global_stats, "loraStats": lora_stats}
        temp_file = GLOBAL_STATE_FILE.with_suffix('.tmp')
        with open(temp_file, 'w', encoding='utf-8') as f: json.dump(state_data, f, indent=2)
        os.replace(temp_file, GLOBAL_STATE_FILE)
    except Exception as e: log.error(f"❌ Failed to save global_state.json: {e}")

def load_model_weights() -> bool:
    global global_weights
    if not LATEST_CHECKPOINT_FILE.exists():
        log.warning("⚠️ model_latest.bin not found. Weights will be random."); return False
    try:
        file_bytes = LATEST_CHECKPOINT_FILE.stat().st_size
        if file_bytes != MODEL_SIZE * 4:
            log.error(f"❌ model_latest.bin corrupted: expected {MODEL_SIZE}, got {file_bytes // 4}")
            return False
        if global_weights is not None:
            global_weights = None
            _gt = globals().get("_gc_trim")
            if callable(_gt): _gt()
        # np.fromfile already returns a fresh owned writable ndarray — no .copy() (saves 2.63 GB peak!)
        buf = np.fromfile(LATEST_CHECKPOINT_FILE, dtype=np.float32)
        if len(buf) == MODEL_SIZE:
            global_weights = torch.from_numpy(buf)
            del buf
            _dpc = globals().get("_drop_page_cache")
            if callable(_dpc): _dpc(LATEST_CHECKPOINT_FILE)
            log.info("✅ Loaded base model weights"); return True
        log.error(f"❌ model_latest.bin corrupted: expected {MODEL_SIZE}, got {len(buf)}")
    except Exception as e: log.error(f"❌ Failed to load base model weights: {e}")
    return False

def load_engram_weights() -> bool:
    global global_engram_weights
    if int(ENG_PARAMS) <= 0:
        global_engram_weights = torch.zeros(0, dtype=torch.float32)
        return True
    if not ENGRAM_CHECKPOINT_FILE.exists():
        log.warning("⚠️ engram_latest.bin not found. Engram will be random."); return False
    try:
        file_bytes = ENGRAM_CHECKPOINT_FILE.stat().st_size
        if file_bytes != ENG_PARAMS * 4:
            log.error(f"❌ engram_latest.bin corrupted: expected {ENG_PARAMS}, got {file_bytes // 4}")
            return False
        if global_engram_weights is not None:
            global_engram_weights = None
            _gt = globals().get("_gc_trim")
            if callable(_gt): _gt()
        buf = np.fromfile(ENGRAM_CHECKPOINT_FILE, dtype=np.float32)
        if len(buf) == ENG_PARAMS:
            global_engram_weights = torch.from_numpy(buf)
            del buf
            _dpc = globals().get("_drop_page_cache")
            if callable(_dpc): _dpc(ENGRAM_CHECKPOINT_FILE)
            log.info("✅ Loaded engram weights"); return True
        log.error(f"❌ engram_latest.bin corrupted: expected {ENG_PARAMS}, got {len(buf)}")
    except Exception as e: log.error(f"❌ Failed to load engram weights: {e}")
    return False

def save_model_weights():
    try:
        temp_file = LATEST_CHECKPOINT_FILE.with_suffix('.tmp')
        fdatasync = getattr(os, "fdatasync", None) or getattr(os, "fsync", None)
        fadvise = getattr(os, "posix_fadvise", None)
        dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
        with open(temp_file, 'wb') as f:
            fd = f.fileno()
            for idx, i in enumerate(range(0, MODEL_SIZE, 10_000_000), 1):
                global_weights[i:i+10_000_000].cpu().float().numpy().tofile(f)
                if idx % 3 == 0:
                    f.flush()
                    if fdatasync is not None:
                        try: fdatasync(fd)
                        except Exception: pass
                    if fadvise is not None and dontneed is not None:
                        try: fadvise(fd, 0, f.tell(), dontneed)
                        except Exception: pass
            f.flush()
            if fdatasync is not None:
                try: fdatasync(fd)
                except Exception: pass
            _dpc = globals().get("_drop_page_cache")
            if callable(_dpc): _dpc(fd)
        gc.collect(); _trim_heap(); os.replace(temp_file, LATEST_CHECKPOINT_FILE)
        return True
    except Exception as e: log.error(f"❌ Failed to save base model weights: {e}")

def save_engram_weights():
    try:
        temp_file = ENGRAM_CHECKPOINT_FILE.with_suffix('.tmp')
        fdatasync = getattr(os, "fdatasync", None) or getattr(os, "fsync", None)
        fadvise = getattr(os, "posix_fadvise", None)
        dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
        with open(temp_file, 'wb') as f:
            fd = f.fileno()
            for idx, i in enumerate(range(0, ENG_PARAMS, 10_000_000), 1):
                global_engram_weights[i:i+10_000_000].cpu().float().numpy().tofile(f)
                if idx % 3 == 0:
                    f.flush()
                    if fdatasync is not None:
                        try: fdatasync(fd)
                        except Exception: pass
                    if fadvise is not None and dontneed is not None:
                        try: fadvise(fd, 0, f.tell(), dontneed)
                        except Exception: pass
            f.flush()
            if fdatasync is not None:
                try: fdatasync(fd)
                except Exception: pass
            _dpc = globals().get("_drop_page_cache")
            if callable(_dpc): _dpc(fd)
        gc.collect(); _trim_heap(); os.replace(temp_file, ENGRAM_CHECKPOINT_FILE)
        return True
    except Exception as e: log.error(f"❌ Failed to save engram weights: {e}")

def save_latest_checkpoint():
    global _LAST_SAVED_STEP
    save_global_state()
    base_ok = bool(save_model_weights())
    engram_ok = True if int(ENG_PARAMS) == 0 else bool(save_engram_weights())
    if not (base_ok and engram_ok):
        return False
    if globals().get("WSD"):
        _record_wsd_checkpoint()
    _LAST_SAVED_STEP = int(global_step)
    return True

# ============ HUGGINGFACE UPLOAD ============
last_hf_upload_time = 0
hf_upload_lock = threading.Lock()
hf_info_lock = threading.Lock()
status_upload_lock = threading.Lock()
current_hf_revision: Optional[str] = None
hf_revision_global_step: int = -1
hf_files_info: Dict[str, Dict] = {}

def _hf_resolve_url(revision: str, filename: str) -> str:
    return f"https://huggingface.co/{HF_REPO_ID}/resolve/{revision}/{filename}"
def _extract_commit_sha(commit_info) -> Optional[str]:
    if commit_info is None: return None
    for attr in ("commit_oid", "oid", "commit_id", "sha"):
        v = getattr(commit_info, attr, None)
        if v: return str(v)
    url = getattr(commit_info, "commit_url", None)
    if url: return str(url).rstrip("/").split("/")[-1]
    return None
def _latest_hf_revision() -> Optional[str]:
    if not HF_ENABLED: return None
    try:
        r = requests.head(f"https://huggingface.co/{HF_REPO_ID}/resolve/main/training_state.json", allow_redirects=False, timeout=15)
        sha = r.headers.get("x-repo-commit")
        if sha and len(sha) >= 12: return sha
        loc = r.headers.get("location", "")
        for part in loc.split("/"):
            if len(part) == 40 and all(c in "0123456789abcdef" for c in part): return part
    except Exception as e: log.warning(f"Could not determine latest HF revision: {e}")
    return None
def _get_hf_config_step(revision: Optional[str]) -> Optional[int]:
    if not revision: return None
    try:
        r = requests.get(_hf_resolve_url(revision, "training_state.json"), timeout=20, allow_redirects=True)
        if r.ok:
            j = r.json(); gs = j.get("globalStep")
            if _HF_PUBLISHED_EMA.get("step", 0) == 0 and (j.get("weightEmaStep") or j.get("weightEmaUpdates")):
                _HF_PUBLISHED_EMA.update({
                    "step": int(j.get("weightEmaStep") or 0),
                    "updates": int(j.get("weightEmaUpdates") or 0),
                    "mode": j.get("weightEmaMode"),
                })
            if gs is not None: return int(gs)
    except Exception as e: log.warning(f"Could not read HF training_state.json: {e}")
    return None
def _required_hf_weight_files() -> List[str]:
    if int(globals().get("ENG_PARAMS", 0) or 0) > 0:
        return list(HF_WEIGHT_FILES)
    return ["model_bf16.safetensors"]


def _refresh_hf_file_info(revision: Optional[str], diff=None) -> Dict[str, Dict]:
    info = {}
    if not revision: return info
    remote_sha = {}
    _req_fn = globals().get("_required_hf_weight_files")
    req_files = _req_fn() if callable(_req_fn) else list(HF_WEIGHT_FILES)
    wanted = set(req_files)
    if diff:
        wanted.update(checkpoint_diff.patch(role) for role in checkpoint_diff.ROLES)
    try:
        r = requests.get(f"https://huggingface.co/api/models/{HF_REPO_ID}/tree/{revision}",
                         params={"recursive": "true"}, timeout=30)
        if r.ok:
            for entry in r.json():
                if entry.get("path") in wanted:
                    oid = (entry.get("lfs") or {}).get("oid") or entry.get("oid")
                    if oid and len(oid) == 64: remote_sha[entry["path"]] = oid.lower()
    except Exception as e:
        log.warning(f"Could not read HF LFS hashes: {e}")
    for fn in req_files:
        try:
            r = requests.head(_hf_resolve_url(revision, fn), timeout=30, allow_redirects=True)
            if r.ok:
                size = int(r.headers.get("content-length", 0) or 0)
                if size > 0:
                    info[fn] = {"size": size, "etag": r.headers.get("etag"),
                                "sha256": remote_sha.get(fn)}
        except Exception as e: log.warning(f"Could not HEAD HF file {fn}: {e}")
    if diff:
        return checkpoint_diff.verified_files(info, remote_sha, diff)
    return info
_HF_REVISIONS: List[dict] = []   # newest-first ring of recent HF commits so in-flight pools never miss on lag < 0
HF_REVISION_RING_MAX = 8


def _set_hf_revision(revision: Optional[str], step: int, diff=None) -> bool:
    global current_hf_revision, hf_revision_global_step, hf_files_info
    if not revision: return False
    info = _refresh_hf_file_info(revision, diff) if diff else _refresh_hf_file_info(revision)
    _req_fn = globals().get("_required_hf_weight_files")
    _req_files = _req_fn() if callable(_req_fn) else list(HF_WEIGHT_FILES)
    if len(info) < len(_req_files):
        log.warning("HF file info incomplete; HF direct downloads disabled"); return False
    entry = {"revision": revision, "step": int(step), "files": dict(info)}
    if diff:
        entry["checkpointDiff"] = diff
    with hf_info_lock:
        hf_files_info = info
        _HF_REVISIONS[:] = [entry] + [r for r in _HF_REVISIONS if r.get("revision") != revision][:HF_REVISION_RING_MAX - 1]
    current_hf_revision = revision; hf_revision_global_step = int(step)
    log.info(f"🤗 HF direct weights enabled: revision={revision[:12]} step={hf_revision_global_step} (ring={len(_HF_REVISIONS)})")
    return True

# Allow serving HF weights across multi-step online intervals and while uploads run.
HF_STALE_STEPS = max(0, _env_int("CROWDGPT_HF_STALE_STEPS", 128))
# Routine HF uploads push only bf16 (2 GB, 3x faster & smaller); fp32 (4 GB) archives every 24h
# by default (0 = every upload, <0 = never).
HF_FP32_UPLOAD_HOURS = _env_float("CROWDGPT_HF_FP32_UPLOAD_HOURS", 24.0)
WEIGHT_EMA_UPLOAD_HOURS = _env_float("CROWDGPT_WEIGHT_EMA_UPLOAD_HOURS", 6.0)
# Periodic lightweight bf16 HF sync in online mode so clients never train 60-107 steps behind
# live weights between 3h round boundaries. Cooldown (default 25 min) caps commit rate.
HF_UPLOAD_MAX_STEPS = max(0, _env_int("CROWDGPT_HF_UPLOAD_STEPS", 20))
HF_UPLOAD_MIN_INTERVAL_S = max(60.0, _env_float("CROWDGPT_HF_UPLOAD_MIN_MINUTES", 25.0) * 60.0)
HF_RETRY_BASE_S = max(60.0, _env_float("CROWDGPT_HF_RETRY_BASE_SECONDS", 300.0))
HF_RETRY_MAX_S = max(HF_RETRY_BASE_S, _env_float("CROWDGPT_HF_RETRY_MAX_SECONDS", 1800.0))
_last_periodic_hf_attempt = 0.0
BLOCK_COORDINATOR_WEIGHT_STREAMS = _env_bool("CROWDGPT_BLOCK_COORDINATOR_WEIGHT_STREAMS", "0")
_HF_UPLOAD_TIMESTAMPS = {"fp32": 0.0, "ema": 0.0}
_HF_PUBLISHED_EMA = {"step": 0, "updates": 0, "mode": None}
_HF_UPLOAD_STATE = {
    "consecutive_failures": 0,
    "last_error": None,
    "last_error_at": None,
    "last_ok_at": None,
    "last_attempt_at": None,
    "last_step": None,
}
_TASK_FLOW = {"streams": 0, "metadata_only": 0}


def _sanitize_hf_error(err: object, max_len: int = 240) -> str:
    """Format an HF upload failure for logs, /fl/round_status, and admin APIs without leaking secrets."""
    if isinstance(err, BaseException):
        msg = f"{type(err).__name__}: {err}"
    else:
        msg = str(err or "unknown error")
    for secret_name in ("HF_TOKEN", "ADMIN_SECRET"):
        sec = globals().get(secret_name)
        if isinstance(sec, str) and len(sec) >= 4:
            msg = msg.replace(sec, "[redacted]")
    msg = re.sub(r"\bhf_[A-Za-z0-9]{8,}\b", "hf_[redacted]", msg)
    msg = re.sub(r"(?i)\b(bearer|basic)\s+[^\s,;'\"]+", r"\1 [redacted]", msg)
    msg = re.sub(r"(?i)([?&](?:token|secret|key|auth|sig|signature|x-amz-[a-z0-9-]+)=)[^&\s]+", r"\1[redacted]", msg)
    msg = re.sub(r"\b(?:\d{1,3}\.){3}\d{1,3}\b", "[ip]", msg)
    msg = re.sub(r"(?i)\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", "[id]", msg)
    msg = " ".join(msg.split())
    if len(msg) > max_len:
        msg = msg[: max_len - 1].rstrip() + "…"
    return msg or "unknown error"


def _hf_retry_backoff_s(failures: int) -> float:
    """Exponential retry cooldown after failed HF uploads: 5m -> 10m -> 20m -> 30m cap."""
    base = float(globals().get("HF_RETRY_BASE_S", 300.0))
    cap = max(base, float(globals().get("HF_RETRY_MAX_S", 1800.0)))
    if failures <= 1:
        return base
    return min(cap, base * (2 ** min(failures - 1, 6)))


def _record_hf_upload_success(step: int, ts: Optional[float] = None) -> None:
    now = time.time() if ts is None else float(ts)
    _HF_UPLOAD_STATE.update({
        "consecutive_failures": 0,
        "last_error": None,
        "last_error_at": None,
        "last_ok_at": round(now, 1),
        "last_attempt_at": round(now, 1),
        "last_step": int(step),
    })


def _record_hf_upload_failure(err: object, step: Optional[int] = None, ts: Optional[float] = None) -> str:
    now = time.time() if ts is None else float(ts)
    clean = _sanitize_hf_error(err)
    fails = int(_HF_UPLOAD_STATE.get("consecutive_failures") or 0) + 1
    _HF_UPLOAD_STATE.update({
        "consecutive_failures": fails,
        "last_error": clean,
        "last_error_at": round(now, 1),
        "last_attempt_at": round(now, 1),
        "last_step": int(global_step if step is None else step),
    })
    return clean


def _hf_upload_status(now_ts: Optional[float] = None) -> dict:
    """Compact, secret-free summary of HF checkpoint upload health."""
    now = time.time() if now_ts is None else float(now_ts)
    st = globals().get("_HF_UPLOAD_STATE") or {}
    fails = int(st.get("consecutive_failures") or 0)
    backoff = int(_hf_retry_backoff_s(fails))
    last_attempt = max(
        float(globals().get("_last_periodic_hf_attempt") or 0.0),
        float(st.get("last_attempt_at") or 0.0),
    )
    next_in = max(0, int(round(backoff - (now - last_attempt)))) if fails > 0 and last_attempt > 0.0 else 0
    return {
        "consecutiveFailures": fails,
        "lastError": st.get("last_error"),
        "lastErrorAt": st.get("last_error_at"),
        "lastOkAt": st.get("last_ok_at"),
        "backoffSeconds": backoff,
        "nextAttemptInSeconds": next_in,
    }


def _hf_upload_steps(published_step: int) -> int:
    """Choose the cadence from the last published weights, even across a restart."""
    if MODEL_VERSION != "v1.6" and 0 <= published_step < 1000:
        return min(HF_UPLOAD_MAX_STEPS, 1 if published_step < 20 else 5)
    return HF_UPLOAD_MAX_STEPS


def _should_periodic_hf_upload(now_ts: Optional[float] = None) -> bool:
    """Return True when online steps have drifted far enough behind HF to push a bf16 update."""
    if not HF_ENABLED or round_state.get("is_aggregating") or hf_upload_lock.locked():
        return False
    _h = globals().get("HARDEN")
    if (globals().get("CROWDGPT_AGG_MODE") == "online"
            and isinstance(_h, dict) and _h.get("LOSS_CHECK_MODE") == "enforce"):
        return False
    if int(global_step) <= 0:
        return False
    published_step = int(hf_revision_global_step)
    steps_behind = int(global_step) - published_step
    if steps_behind <= 0:
        return False
    now = time.time() if now_ts is None else float(now_ts)
    _st = globals().get("_HF_UPLOAD_STATE")
    _fails = int(_st.get("consecutive_failures") or 0) if isinstance(_st, dict) else 0
    _bfn = globals().get("_hf_retry_backoff_s")
    _cooldown = float(_bfn(_fails)) if callable(_bfn) else 300.0
    _last_attempt = max(
        float(_last_periodic_hf_attempt),
        float(_st.get("last_attempt_at") or 0.0) if isinstance(_st, dict) else 0.0,
    )
    if _last_attempt > 0.0 and (now - _last_attempt) < _cooldown:
        return False
    since_s = max(0.0, now - float(last_hf_upload_time))
    threshold = _hf_upload_steps(published_step)
    if 0 < threshold <= steps_behind and since_s >= HF_UPLOAD_MIN_INTERVAL_S:
        return True
    if HF_UPLOAD_INTERVAL_HOURS > 0 and since_s >= float(HF_UPLOAD_INTERVAL_HOURS) * 3600.0:
        return True
    return False


def _hf_metadata_from_entry(entry: dict) -> Optional[dict]:
    rev = entry.get("revision")
    info = entry.get("files") or {}
    if not rev:
        return None
    files = {}
    roles = [("model", "model_bf16.safetensors")]
    if int(globals().get("ENG_PARAMS", 0) or 0) > 0:
        roles.append(("engram", "engram_bf16.safetensors"))
    for role, fn in roles:
        fi = info.get(fn)
        if not fi or not fi.get("size"):
            return None
        files[role] = {"path": fn,
                       "size": int(fi["size"]), "dtype": "bf16", "layout": "flat",
                       "tensorKey": "weights", "sha256": fi.get("sha256")}
        if not (entry.get("checkpointDiff") or {}).get("patchOnly"):
            files[role]["url"] = _hf_resolve_url(rev, fn)
    return {"source": "huggingface", "repo": HF_REPO_ID, "revision": rev,
            **({"checkpointDiff": entry["checkpointDiff"]} if entry.get("checkpointDiff") else {}),
            "step": int(entry["step"]), "format": "bf16", "files": files}


def _build_hf_weights_metadata(fmt: str, target_step: Optional[int] = None) -> Optional[dict]:
    if fmt != "bf16" or not HF_ENABLED: return None
    ref_step = int(global_step if target_step is None else target_step)
    with hf_info_lock:
        candidates = list(_HF_REVISIONS)
        if not candidates and current_hf_revision:
            candidates = [{"revision": current_hf_revision, "step": int(hf_revision_global_step), "files": dict(hf_files_info)}]
    if not candidates:
        return None
    # Pass 1: newest cached immutable HF commit at or before ref_step within HF_STALE_STEPS.
    # Fixes the lag < 0 miss where a new HF commit landing invalidated all pools opened right
    # before it and forced Peer 2 to stream 2.0 GB straight from the coordinator.
    for entry in candidates:
        lag = ref_step - int(entry["step"])
        if 0 <= lag <= HF_STALE_STEPS:
            md = _hf_metadata_from_entry(entry)
            if md is not None:
                return md
    # Pass 2: post-restart fallback when a restored pool's base_step slightly predates the only
    # known HF commit and no local snapshot exists for target_step (streaming would serve live
    # weights anyway, so serving the closest HF revision avoids a pointless 2.0 GB stream).
    if target_step is not None and int(target_step) not in _WEIGHT_SNAPSHOTS:
        oldest = min(candidates, key=lambda e: abs(ref_step - int(e["step"])))
        if abs(ref_step - int(oldest["step"])) <= HF_STALE_STEPS:
            md = _hf_metadata_from_entry(oldest)
            if md is not None:
                return md
    return None

_ST_DTYPES = {"bf16": ("BF16", 2), "fp32": ("F32", 4), "fp16": ("F16", 2)}

def _write_flat_safetensors(path, n, st_dtype, chunk_bytes, piece=8_000_000, key="weights"):
    """Write ONE flat 1-D tensor as a safetensors file, `piece` elements at a time.

    `safetensors.torch.save_file` serialises the whole tensor into a bytes object first, so saving
    the 2.6 GB fp32 model (or a 1.3 GB bf16 copy of it) costs another 1.3-2.6 GB of RAM on top of
    the resident weights. The format is a u64 header length, a JSON header padded to 8 bytes, then
    the raw little-endian data, so a single tensor can be streamed with a ~16 MB working set.
    `chunk_bytes(start, count)` returns the raw bytes of elements [start, start+count).
    """
    tag, bpe = _ST_DTYPES[st_dtype]
    nbytes = int(n) * bpe
    header = json.dumps({key: {"dtype": tag, "shape": [int(n)], "data_offsets": [0, nbytes]}},
                        separators=(",", ":")).encode("utf-8")
    header += b" " * ((8 - len(header) % 8) % 8)
    written = 0
    dirty = 0
    fdatasync = getattr(os, "fdatasync", None) or getattr(os, "fsync", None)
    fadvise = getattr(os, "posix_fadvise", None)
    dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
    with open(path, "wb") as f:
        fd = f.fileno()
        f.write(struct.pack("<Q", len(header))); f.write(header)
        for i in range(0, int(n), piece):
            b = chunk_bytes(i, min(piece, int(n) - i))
            f.write(b); written += len(b); dirty += len(b)
            if dirty >= 128 * 1024 * 1024:
                f.flush()
                if fdatasync is not None:
                    try: fdatasync(fd)
                    except Exception: pass
                if fadvise is not None and dontneed is not None:
                    try: fadvise(fd, 0, f.tell(), dontneed)
                    except Exception: pass
                dirty = 0
        f.flush()
        if fdatasync is not None:
            try: fdatasync(fd)
            except Exception: pass
        if fadvise is not None and dontneed is not None:
            try: fadvise(fd, 0, 0, dontneed)
            except Exception: pass
    if written != nbytes or os.path.getsize(path) != 8 + len(header) + nbytes:
        raise RuntimeError(f"streamed safetensors size mismatch for {path}: wrote {written} of {nbytes} bytes")
    return os.path.getsize(path)

def _save_flat_safetensors_torch(path, src, dtype):
    """Stream a CPU torch tensor (any shape, flattened) into `path` without a full-size copy."""
    flat = src.detach().reshape(-1)
    if dtype == torch.bfloat16:
        name = "bf16"; conv = lambda c: c.to(torch.bfloat16).contiguous().view(torch.int16).numpy().tobytes()
    elif dtype == torch.float32:
        name = "fp32"; conv = lambda c: c.to(torch.float32).contiguous().numpy().tobytes()
    else:
        raise ValueError(f"unsupported dtype {dtype}")
    return _write_flat_safetensors(path, flat.numel(), name, lambda i, k: conv(flat[i:i + k]))


def _save_flat_safetensors_from_f32_file(out_path, f32_path, n, dtype, piece=4_000_000):
    """Stream a flat little-endian float32 disk file directly into safetensors (~16 MB peak RAM)."""
    if dtype == torch.bfloat16:
        name = "bf16"
    elif dtype == torch.float32:
        name = "fp32"
    else:
        raise ValueError(f"unsupported dtype {dtype}")
    fadvise = getattr(os, "posix_fadvise", None)
    dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
    with open(f32_path, "rb") as src_f:
        src_fd = src_f.fileno()
        def _read_chunk(i, k):
            src_f.seek(i * 4)
            raw = src_f.read(k * 4)
            if len(raw) < k * 4:
                raise RuntimeError(f"short read from {f32_path}: got {len(raw)} of {k * 4} bytes")
            if fadvise is not None and dontneed is not None:
                try: fadvise(src_fd, i * 4, k * 4, dontneed)
                except Exception: pass
            if dtype == torch.float32:
                return raw
            t = torch.from_numpy(np.frombuffer(raw, dtype="<f4").copy())
            return t.to(torch.bfloat16).contiguous().view(torch.int16).numpy().tobytes()
        sz = _write_flat_safetensors(out_path, int(n), name, _read_chunk, piece=piece)
    _drop_page_cache(f32_path)
    return sz

def upload_to_huggingface(retries: int = 3, *, intermediate: bool = False) -> bool:
    global last_hf_upload_time
    if not HF_ENABLED: return False
    with hf_upload_lock:
        step_snap = int(global_step)
        last_err_reason: Optional[object] = None
        for attempt in range(1, retries + 1):
            temp_dir = None
            try:
                log.info(f"🤗 Uploading to HF (attempt {attempt}/{retries})")
                api = HfApi(token=HF_TOKEN)
                temp_dir = Path(tempfile.mkdtemp(prefix="hf_upload_", dir=str(CHECKPOINT_DIR)))
                now_ts = time.time()
                _want_fp32 = (HF_FP32_UPLOAD_HOURS >= 0.0) and (
                    HF_FP32_UPLOAD_HOURS == 0.0
                    or _HF_UPLOAD_TIMESTAMPS["fp32"] == 0.0
                    or (now_ts - _HF_UPLOAD_TIMESTAMPS["fp32"]) >= HF_FP32_UPLOAD_HOURS * 3600.0
                )
                _save_fp32 = _want_fp32 and _avail_mem_gb() > 4.5 and _free_disk_bytes() > 25 * 1024**3
                _ema_due = (
                    weight_ema_enabled()
                    and WEIGHT_EMA_UPLOAD_HOURS >= 0.0
                    and (
                        (not intermediate)
                        or WEIGHT_EMA_UPLOAD_HOURS == 0.0
                        or _HF_UPLOAD_TIMESTAMPS["ema"] == 0.0
                        or (now_ts - _HF_UPLOAD_TIMESTAMPS["ema"]) >= WEIGHT_EMA_UPLOAD_HOURS * 3600.0
                    )
                    and _free_disk_bytes() > 15 * 1024**3
                )
                formats = [("model_bf16.safetensors", torch.bfloat16, "model")]
                if int(ENG_PARAMS) > 0:
                    formats.append(("engram_bf16.safetensors", torch.bfloat16, "engram"))
                if _save_fp32:
                    formats.append(("model_fp32.safetensors", torch.float32, "model"))
                    if int(ENG_PARAMS) > 0:
                        formats.append(("engram_fp32.safetensors", torch.float32, "engram"))
                elif _want_fp32:
                    log.info("⚠️ Skipping FP32 HF uploads to preserve RAM/disk")
                # Snapshot under _apply_lock so online updates cannot tear the checkpoint
                # mid-serialization or desync model_bf16, engram_bf16, EMA files, and globalStep.
                _want_ema = False
                with _apply_lock:
                    step_snap = int(global_step)
                    round_snap = int(round_state["current_round"])
                    wsd_snap = _wsd_metadata()
                    hf_repo_snap = HF_REPO_ID
                    mv_snap = MODEL_VERSION
                    mc_snap = dict(MODEL_CONFIG)
                    data_dir_snap = DATA_DIR
                    model_size_snap = int(MODEL_SIZE)
                    eng_buckets_snap = int(ENG_NUM_BUCKETS)
                    eng_dim_snap = int(ENG_DIM)
                    eng_params_snap = int(ENG_PARAMS)
                    _cur_ema_mode = weight_ema_mode()
                    _flush_ok = True
                    if _ema_due and EMA_WEIGHTS_FILE.exists() and _EMA.get("mode") == _cur_ema_mode:
                        _clk_now, _clk_unit = _weight_ema_clock(step_snap)
                        _need_flush = float(_EMA.get("pending_dt", 0.0)) > 0.0 or (
                            _cur_ema_mode == "power"
                            and _EMA.get("clock_unit") == _clk_unit
                            and _clk_now > float(_EMA.get("clock", 0.0))
                        )
                        if _need_flush:
                            _flush_ok = _update_weight_ema(0.0, step_snap, force=True) is not None
                    _ema_model_ok = (
                        EMA_WEIGHTS_FILE.exists()
                        and EMA_WEIGHTS_FILE.stat().st_size == MODEL_SIZE * 4
                    )
                    _want_ema = (
                        _ema_due
                        and _flush_ok
                        and int(_EMA.get("updates", 0)) > 0
                        and _EMA.get("mode") == _cur_ema_mode
                        and _ema_model_ok
                    )
                    if _want_ema:
                        formats.append(("model_ema_bf16.safetensors", torch.bfloat16, "ema_model"))
                        if (
                            global_engram_weights is not None
                            and EMA_ENGRAM_FILE.exists()
                            and EMA_ENGRAM_FILE.stat().st_size == int(global_engram_weights.numel()) * 4
                        ):
                            formats.append(("engram_ema_bf16.safetensors", torch.bfloat16, "ema_engram"))
                    ema_updates_snap = int(_EMA.get("updates", 0))
                    ema_step_snap = int(_EMA.get("step", 0))
                    ema_mode_snap = _EMA.get("mode") if weight_ema_enabled() else "off"
                    for fn, dtype, kind in formats:
                        if kind == "model":
                            _save_flat_safetensors_torch(temp_dir / fn, global_weights.cpu(), dtype)
                        elif kind == "engram":
                            if global_engram_weights is None: continue
                            _save_flat_safetensors_torch(temp_dir / fn, global_engram_weights.cpu(), dtype)
                        elif kind == "ema_model":
                            _save_flat_safetensors_from_f32_file(temp_dir / fn, EMA_WEIGHTS_FILE, MODEL_SIZE, dtype)
                        else:
                            if global_engram_weights is None: continue
                            _save_flat_safetensors_from_f32_file(temp_dir / fn, EMA_ENGRAM_FILE, int(global_engram_weights.numel()), dtype)
                        _drop_page_cache(temp_dir / fn, sync=True)
                        gc.collect(); _trim_heap()
                if _want_ema:
                    pub_ema_updates, pub_ema_step, pub_ema_mode = ema_updates_snap, ema_step_snap, ema_mode_snap
                else:
                    pub_ema_updates = int(_HF_PUBLISHED_EMA.get("updates", 0))
                    pub_ema_step = int(_HF_PUBLISHED_EMA.get("step", 0))
                    pub_ema_mode = _HF_PUBLISHED_EMA.get("mode") or ("off" if not weight_ema_enabled() else None)
                config_data = {
                    **mc_snap,
                    "modelVersion": mv_snap,
                    "architecture": mc_snap.get("architecture"),
                    "vocabSize": mc_snap.get("vocabSize"),
                    "dim": mc_snap.get("dim"),
                    "nLayers": mc_snap.get("nLayers"),
                    "nHeads": mc_snap.get("nHeads"),
                    "nKvHeads": mc_snap.get("nKvHeads"),
                    "headDim": mc_snap.get("headDim"),
                    "maxSeqLen": mc_snap.get("maxSeqLen"),
                    "mlpHidden": mc_snap.get("mlpHidden"),
                    "weightTying": mc_snap.get("weightTying"),
                    "engramBuckets": eng_buckets_snap,
                    "engramDim": eng_dim_snap,
                    **({
                        k: mc_snap[k]
                        for k in (
                            "numEntryLayers", "numCoreLayers", "numExitLayers",
                            "numLoops", "maxLoops", "effectiveLayers",
                            "engramLayer", "mtpWeight", "zLossWeight", "embShared",
                        )
                        if k in mc_snap
                    } if _is_v17_family_config(mc_snap) else {}),
                    **({"outerMlaAlpha": outer_mla_alpha()} if _is_v18_config(mc_snap) else {}),
                    "globalStep": step_snap, "modelSize": model_size_snap, "engramParams": eng_params_snap,
                    **wsd_snap,
                    "weightEmaUploaded": bool(_want_ema),
                    "weightEmaUpdates": pub_ema_updates,
                    "weightEmaStep": pub_ema_step,
                    "weightEmaMode": pub_ema_mode,
                    "uploadedAt": datetime.now(timezone.utc).isoformat()}
                with open(temp_dir / "training_state.json", 'w', encoding='utf-8') as f: json.dump(config_data, f, indent=2)
                _audit_jsonl = data_dir_snap / "public_rounds.jsonl"
                if _audit_jsonl.exists(): shutil.copy2(_audit_jsonl, temp_dir / "rounds.jsonl")
                _nutrition = data_dir_snap / "nutrition.json"
                if _nutrition.exists(): shutil.copy2(_nutrition, temp_dir / "nutrition.json")
                # Patch generation never holds _apply_lock. A retry or an archive always ships full weights.
                diff = _HF_DIFF.prepare(temp_dir, step_snap, intermediate and not (_save_fp32 or _want_ema),
                                        retry=attempt > 1)
                message = f"Update step {step_snap} round {round_snap}"
                if diff and diff["patchOnly"]:
                    message = f"Checkpoint diff step {step_snap} from {diff['baseStep']}"
                commit = checkpoint_diff.publish(api, CommitOperationAdd, hf_repo_snap, temp_dir, message, diff)
                rev = _extract_commit_sha(commit)
                if not diff and not rev and _HF_DIFF.mode == "off":
                    rev = _latest_hf_revision()
                if rev and _set_hf_revision(rev, step_snap, diff):
                    _HF_DIFF.remember(temp_dir, rev, step_snap, hf_files_info, diff)
                    last_hf_upload_time = time.time()
                    if _save_fp32: _HF_UPLOAD_TIMESTAMPS["fp32"] = last_hf_upload_time
                    if _want_ema:
                        _HF_UPLOAD_TIMESTAMPS["ema"] = last_hf_upload_time
                        _HF_PUBLISHED_EMA.update({"step": ema_step_snap, "updates": ema_updates_snap, "mode": ema_mode_snap})
                    _record_hf_upload_success(step_snap, last_hf_upload_time)
                    PUB.event("hf_upload", step=step_snap, fp32=bool(_save_fp32), ema=bool(_want_ema))
                    log.info(f"✅ Uploaded to HF at step {step_snap} (fp32={_save_fp32}, ema={_want_ema})")
                    return True
                last_err_reason = (
                    "HF commit returned no revision SHA"
                    if not rev
                    else f"HF file verification failed for revision {str(rev)[:12]}"
                )
                log.error(f"❌ HF upload incomplete (attempt {attempt}): {last_err_reason}")
                if attempt < retries: time.sleep(5 * attempt)
            except Exception as e:
                last_err_reason = e
                log.error(f"❌ HF upload failed (attempt {attempt}): {e}")
                if attempt < retries: time.sleep(5 * attempt)
            finally:
                if temp_dir is not None and temp_dir.exists():
                    shutil.rmtree(temp_dir, ignore_errors=True)
        err_msg = _record_hf_upload_failure(last_err_reason or "HF upload returned False", step=step_snap)
        PUB.event(
            "hf_upload_failed",
            step=step_snap,
            failures=int(_HF_UPLOAD_STATE.get("consecutive_failures") or 0),
            error=err_msg,
        )
        return False

def sync_huggingface_state():
    global last_hf_upload_time
    if not HF_ENABLED: return
    try:
        api = HfApi(token=HF_TOKEN)
        files = set(api.list_repo_files(HF_REPO_ID, repo_type="model"))
        _req_fn = globals().get("_required_hf_weight_files")
        required = (_req_fn() if callable(_req_fn) else list(HF_WEIGHT_FILES)) + ["training_state.json"]
        missing = [f for f in required if f not in files]
        if missing:
            log.warning(f"⚠️ Missing HF files: {missing}"); upload_to_huggingface(); return
        rev = _latest_hf_revision()
        if not rev: return
        cfg_step = _get_hf_config_step(rev)
        if cfg_step is None: return
        if cfg_step == global_step:
            if _set_hf_revision(rev, global_step) and last_hf_upload_time == 0:
                last_hf_upload_time = time.time()
        elif cfg_step < global_step and LATEST_CHECKPOINT_FILE.exists(): upload_to_huggingface()
    except Exception as e: log.error(f"❌ HF sync failed: {e}")

# ============ STATUS ============
def update_and_save_status(push_hf: bool = True):
    loss_history = global_stats["lossHistory"]
    training_loss_change = (round(((loss_history[-1] - loss_history[0]) / loss_history[0]) * 100, 1)
        if len(loss_history) >= 2 and loss_history[0] > 0 else 0.0)
    active_gpus = _active_client_count()
    total_tokens = global_stats["totalTokens"]
    with users_lock:
        total_participants = len(users_db["users"])
        users_list = [{"uuid": u["uuid"], "username": u["username"],
            "contributions": u["stats"].get("contributions", 0),
            "totalTokens": u["stats"].get("totalTokens", 0),
            "totalSteps": u["stats"].get("totalSteps", 0),
            "trustScore": compute_trust_score(u["stats"]),
            "byzantineFlags": u["stats"].get("byzantine_flags", 0),
            "power": bool(u.get("power", False))} for u in users_db["users"].values()]
    leaderboard_sorted = sorted(users_list, key=lambda x: x["totalTokens"], reverse=True)
    with pool_lock:
        mm_snapshot = {"poolSize": MATCHMAKING["POOL_SIZE"], "activePools": len(pools),
            "formingPools": sum(1 for p in pools.values() if p["status"] == "forming"),
            "trainingPools": sum(1 for p in pools.values() if p["status"] == "training"),
            "readyPools": len(ready_pools)}
        mm_snapshot["poolBreakdown"] = _pool_hardware_breakdown(pools.values())
        mm_snapshot["trainingTargets"] = _training_targets(pools.values())
        mm_snapshot["engines"] = _engine_counts(pools.values())
    status_data = {"totalParticipants": total_participants,
                   **_wsd_status(),
                   **(_aux_dataset_status() if "_aux_dataset_status" in globals() else {}),
        "totalContributions": lora_stats.get("total_submissions", 0),
        "activeGpus": active_gpus, "totalTokens": total_tokens,
        "trainingLossChange": training_loss_change, "globalStep": global_step,
        "lastLoss": global_stats["lastLoss"],
        "updatedAt": datetime.now(timezone.utc).isoformat(),
        "currentRound": round_state["current_round"],
        "hfRevision": current_hf_revision, "hfRevisionStep": hf_revision_global_step,
        "hfDirectDownloads": bool(_build_hf_weights_metadata("bf16")),
        "crossCheck": {"enabled": CROSS_CHECK["ENABLED"], "cohortSize": CROSS_CHECK["COHORT_SIZE"],
            "maxOverflow": CROSS_CHECK["MAX_OVERFLOW"], "threshold": CROSS_CHECK["DISTANCE_THRESHOLD_RATIO"],
            "targetBatchSize": CROSS_CHECK["TARGET_BATCH_SIZE"], "targetLocalSteps": CROSS_CHECK["TARGET_LOCAL_STEPS"],
            "targetOptimizer": CROSS_CHECK["TARGET_OPTIMIZER"], "targetLr": CROSS_CHECK["TARGET_LR"],
            "targetWarmupSteps": CROSS_CHECK["TARGET_WARMUP_STEPS"]},
        "matchmaking": mm_snapshot,
        "byzantineFlagCounts": _snapshot_byzantine_flag_counts() if "_snapshot_byzantine_flag_counts" in globals() else dict(byzantine_flag_counts)}
    try:
        _wja = globals().get("_write_json_atomic")
        if callable(_wja):
            _wja(BASE_DIR / "status.json", status_data)
            _wja(BASE_DIR / "leaderboard.json", leaderboard_sorted)
        else:
            for _name, _payload in (("status.json", status_data), ("leaderboard.json", leaderboard_sorted)):
                _p = BASE_DIR / _name
                _tmp = _p.with_suffix(".json.tmp")
                with open(_tmp, 'w', encoding='utf-8') as f:
                    json.dump(_payload, f, indent=2); f.flush(); os.fsync(f.fileno())
                os.replace(_tmp, _p)
    except Exception as e: log.error(f"❌ Failed to save json files: {e}")
    PUB.export_static()
    if not (push_hf and HF_ENABLED): return
    if not status_upload_lock.acquire(blocking=False): return
    temp_dir = None
    try:
        api = HfApi(token=HF_TOKEN)
        temp_dir = Path(tempfile.mkdtemp(prefix="hf_status_", dir=str(BASE_DIR)))
        with open(temp_dir / "status.json", 'w', encoding='utf-8') as f: json.dump(status_data, f, indent=2)
        with open(temp_dir / "leaderboard.json", 'w', encoding='utf-8') as f: json.dump(leaderboard_sorted, f, indent=2)
        def fmt(n):
            if n >= 1e12: return f"{n/1e12:.1f}T"
            if n >= 1e9: return f"{n/1e9:.1f}B"
            if n >= 1e6: return f"{n/1e6:.1f}M"
            if n >= 1e3: return f"{n/1e3:.1f}K"
            return str(n)
        badge_data = {"schemaVersion": 1, "label": "Tokens Processed", "message": fmt(total_tokens), "color": "blue"}
        with open(temp_dir / "badge_tokens.json", 'w', encoding='utf-8') as f: json.dump(badge_data, f, indent=2)
        operations = [
            CommitOperationAdd(path_in_repo="status.json", path_or_fileobj=str(temp_dir / "status.json")),
            CommitOperationAdd(path_in_repo="leaderboard.json", path_or_fileobj=str(temp_dir / "leaderboard.json")),
            CommitOperationAdd(path_in_repo="badge_tokens.json", path_or_fileobj=str(temp_dir / "badge_tokens.json")),
        ]
        operations += PUB.hf_operations(temp_dir, CommitOperationAdd)
        api.create_commit(repo_id=HF_REPO_ID, repo_type="model", operations=operations,
            commit_message=f"chore: update stats ({badge_data['message']} tokens)")
        log.info("✅ Uploaded status/leaderboard/badge to HF")
    except Exception as e: log.error(f"❌ HF status upload failed: {e}")
    finally:
        if temp_dir is not None and temp_dir.exists(): shutil.rmtree(temp_dir, ignore_errors=True)
        status_upload_lock.release()

def hf_status_loop():
    if not HF_ENABLED: return
    time.sleep(60)
    while True:
        try: update_and_save_status(push_hf=True)
        except Exception as e: log.error(f"❌ hf_status_loop error: {e}")
        time.sleep(300)

# ---- debounced status writer -------------------------------------------------------
# `update_and_save_status` serialises users.json, leaderboard.json, status.json and the
# public log.  It used to run on every submission under a global lock: with 100 peers that
# is 100 full rewrites of a users.json that keeps growing, on the submit path, and every
# status/admin read waited behind it.  A submission now only marks the state dirty; one
# thread writes at most once per interval, so the cost is constant in the fleet size.
STATUS_MIN_INTERVAL_S = 2.0
_STATUS = {"dirty": False, "last_write": 0.0}


def _mark_status_dirty() -> None:
    _STATUS["dirty"] = True


def status_writer_loop():
    while True:
        time.sleep(1.0)
        try:
            if not _STATUS["dirty"]: continue
            now = time.time()
            if now - _STATUS["last_write"] < STATUS_MIN_INTERVAL_S: continue
            _STATUS["dirty"] = False
            _STATUS["last_write"] = now
            update_and_save_status(push_hf=False)
        except Exception as e:
            log.error(f"❌ status writer: {e}")
            time.sleep(5)

def emergency_save():
    # Registered from startup() only: an import (tests, tools) must never overwrite real state with defaults.
    log.info("🛑 Shutting down, saving final state...")
    try:
        _g = _OUTER.get("grad")
        _mm = getattr(_g, "_outer_mm", _g) if _g is not None else None
        if _mm is not None and hasattr(_mm, "flush"):
            try: _mm.flush()
            except Exception: pass
        save_latest_checkpoint()
        with users_lock:
            save_users_db()
        save_dataset_state()
    except Exception as e: log.error(f"emergency_save: {e}")
    try: update_and_save_status(push_hf=False)
    except Exception: pass

def _server_lr(step: int) -> float:
    base = FL_CONFIG["SERVER_LR"]
    floor = FL_CONFIG.get("MIN_LR_MULT", 0.05)
    total = FL_CONFIG.get("LR_DECAY_STEPS", 50_000)
    if total <= 0: return base
    progress = min(1.0, max(0.0, step / total))
    mult = floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * progress))
    return base * mult

def compute_max_allowed_norm(local_steps, rank=None, full_rank=None):
    steps = max(1, int(local_steps or 1))
    base = FL_CONFIG["DELTA_NORM_BASE"] * math.sqrt(steps / 100.0)
    ref_full = int(full_rank) if (full_rank and int(full_rank) > 0) else LORA_CONFIG["FULL_RANK"]
    rank_factor = np.sqrt(rank / ref_full) if rank and rank < ref_full else 1.0
    return base * rank_factor

def _step_file(prefix: str, step) -> Path:
    """The weights file of one step, always inside CHECKPOINT_DIR."""
    root = os.path.normpath(os.path.abspath(str(CHECKPOINT_DIR)))
    full = os.path.normpath(os.path.join(root, f"{prefix}_step_{int(step)}.bin"))
    if not full.startswith(root + os.sep):
        raise ValueError(f"checkpoint path outside {root}")
    return Path(full)

def _link_latest(src, dst) -> bool:
    """dst becomes a hard link to src (atomic replace). Saves one full copy (4 GB) per step."""
    tmp = Path(str(dst) + ".lnk")
    try:
        try: tmp.unlink()
        except FileNotFoundError: pass
        os.link(src, tmp); os.replace(tmp, dst)
        return True
    except Exception:
        try: tmp.unlink()
        except Exception: pass
        return False

def handle_checkpoints():
    try:
        # Step files may be hard links of *_latest.bin; writing them in place would truncate the
        # only good checkpoint, so write a new file and rename it over the old name.
        fp = _step_file("model", global_step)
        fdatasync = getattr(os, "fdatasync", None) or getattr(os, "fsync", None)
        fadvise = getattr(os, "posix_fadvise", None)
        dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
        _dpc = globals().get("_drop_page_cache")
        with open(fp.with_suffix('.bin.tmp'), 'wb') as f:
            fd = f.fileno()
            for idx, i in enumerate(range(0, MODEL_SIZE, 10_000_000), 1):
                global_weights[i:i+10_000_000].cpu().float().numpy().tofile(f)
                if idx % 3 == 0:
                    f.flush()
                    if fdatasync is not None:
                        try: fdatasync(fd)
                        except Exception: pass
                    if fadvise is not None and dontneed is not None:
                        try: fadvise(fd, 0, f.tell(), dontneed)
                        except Exception: pass
            f.flush()
            if fdatasync is not None:
                try: fdatasync(fd)
                except Exception: pass
            if callable(_dpc): _dpc(fd)
        os.replace(fp.with_suffix('.bin.tmp'), fp)
        fp_eng = _step_file("engram", global_step)
        with open(fp_eng.with_suffix('.bin.tmp'), 'wb') as f:
            fd = f.fileno()
            for idx, i in enumerate(range(0, ENG_PARAMS, 10_000_000), 1):
                global_engram_weights[i:i+10_000_000].cpu().float().numpy().tofile(f)
                if idx % 3 == 0:
                    f.flush()
                    if fdatasync is not None:
                        try: fdatasync(fd)
                        except Exception: pass
                    if fadvise is not None and dontneed is not None:
                        try: fadvise(fd, 0, f.tell(), dontneed)
                        except Exception: pass
            f.flush()
            if fdatasync is not None:
                try: fdatasync(fd)
                except Exception: pass
            if callable(_dpc): _dpc(fd)
        os.replace(fp_eng.with_suffix('.bin.tmp'), fp_eng)
        gc.collect(); _trim_heap()
        if not (_link_latest(fp, LATEST_CHECKPOINT_FILE) and _link_latest(fp_eng, ENGRAM_CHECKPOINT_FILE)):
            base_ok = save_model_weights()
            engram_ok = save_engram_weights()
            if not (base_ok and engram_ok):
                raise OSError("Could not save both latest weight files")
        globals()["_LAST_SAVED_STEP"] = int(global_step)
        if globals().get("WSD"):
            _record_wsd_checkpoint()
        _ckpt_root = os.path.normpath(os.path.abspath(str(CHECKPOINT_DIR)))
        _ckpt_prefix = _ckpt_root if _ckpt_root.endswith(os.sep) else _ckpt_root + os.sep
        def _ckpt_file(name: str) -> Path:
            full = os.path.normpath(os.path.join(_ckpt_root, name))
            if not full.startswith(_ckpt_prefix):
                raise ValueError("Invalid checkpoint path")
            return Path(full)
        _meta_path = _ckpt_file(f"model_step_{global_step}.json")
        _meta_obj = {"globalStep": global_step, "savedAt": datetime.now(timezone.utc).isoformat(),
                     "modelSize": MODEL_SIZE, "engramParams": ENG_PARAMS,
                     **(_wsd_metadata() if globals().get("WSD") else {})}
        _wja = globals().get("_write_json_atomic")
        if callable(_wja):
            _wja(_meta_path, _meta_obj)
        else:
            _tmp_meta = _ckpt_file(f"model_step_{global_step}.json.tmp")
            with open(_tmp_meta, 'w', encoding='utf-8') as f:
                json.dump(_meta_obj, f, indent=2); f.flush(); os.fsync(f.fileno())
            os.replace(_tmp_meta, _meta_path)
        files = sorted([f for f in CHECKPOINT_DIR.iterdir() if f.name.startswith("model_step_") and f.suffix == ".bin"],
                       key=lambda f: int(f.stem.split("_")[2]))
        while len(files) > FL_CONFIG["MAX_CHECKPOINTS"]:
            old = files.pop(0); old.unlink()
            old_eng = CHECKPOINT_DIR / old.name.replace("model_", "engram_")
            if old_eng.exists(): old_eng.unlink()
            meta = CHECKPOINT_DIR / f"{old.stem}.json"
            if meta.exists(): meta.unlink()
    except Exception as e: log.error(f"❌ checkpoint: {e}")

# ============ LOSS RATCHET ============
LOSS_STATE_FILE = CHECKPOINT_DIR / "loss_ratchet.json"
CANDIDATE_MODEL_FILE = CHECKPOINT_DIR / "candidate_model_bf16.bin"
CANDIDATE_ENGRAM_FILE = CHECKPOINT_DIR / "candidate_engram_bf16.bin"
loss_ratchet_state = {"lastAcceptedLoss": None, "lastAcceptedStep": None, "history": []}
_candidate_token: Optional[str] = None

def _load_loss_state():
    try:
        if LOSS_STATE_FILE.exists():
            with open(LOSS_STATE_FILE, "r", encoding="utf-8") as f: loss_ratchet_state.update(json.load(f))
    except Exception as e: log.error(f"❌ loss_ratchet.json unreadable: {e}")
def _save_loss_state():
    try:
        loss_ratchet_state["history"] = loss_ratchet_state["history"][-200:]
        tmp = LOSS_STATE_FILE.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f: json.dump(loss_ratchet_state, f, indent=2)
        os.replace(tmp, LOSS_STATE_FILE)
    except Exception as e: log.error(f"❌ loss_ratchet save failed: {e}")
def _write_bf16(path, src, n, piece=10_000_000) -> str:
    h = hashlib.sha256()
    with open(path, "wb") as f:
        for i in range(0, n, piece):
            b = src[i:i + piece].cpu().float().to(torch.bfloat16).view(torch.uint16).numpy().tobytes()
            f.write(b); h.update(b)
    return h.hexdigest()
def _stage_candidate() -> dict:
    global _candidate_token
    _al = globals().get("_apply_lock")
    if _al is not None: _al.acquire()
    try:
        with shard_lock:
            _wl = globals().get("weights_lock")
            if _wl is not None: _wl.acquire()
            try:
                m_sha = _write_bf16(CANDIDATE_MODEL_FILE, global_weights, MODEL_SIZE)
                e_sha = _write_bf16(CANDIDATE_ENGRAM_FILE, global_engram_weights, ENG_PARAMS)
            finally:
                if _wl is not None: _wl.release()
    finally:
        if _al is not None: _al.release()
    _candidate_token = secrets.token_urlsafe(24)
    base = HARDEN["PUBLIC_URL"]
    return {"modelUrl": f"{base}/api/admin/candidate/model?token={_candidate_token}",
            "engramUrl": f"{base}/api/admin/candidate/engram?token={_candidate_token}",
            "format": "bf16", "modelSize": MODEL_SIZE, "engramParams": ENG_PARAMS,
            "modelSha256": m_sha, "engramSha256": e_sha}
def _clear_candidate():
    global _candidate_token
    _candidate_token = None
    for p in (CANDIDATE_MODEL_FILE, CANDIDATE_ENGRAM_FILE):
        try: p.unlink(missing_ok=True)
        except Exception: pass
def _query_evaluator(step: int, cand: dict) -> Optional[float]:
    if not HARDEN["LOSS_CHECK_URL"]:
        log.warning("⚠️ LOSS_CHECK_MODE on but URL empty"); return None
    headers = {"Content-Type": "application/json"}
    if HARDEN["LOSS_CHECK_TOKEN"]: headers["Authorization"] = f"Bearer {HARDEN['LOSS_CHECK_TOKEN']}"
    payload = {"step": step, "round": round_state["current_round"],
               "previousAcceptedLoss": loss_ratchet_state.get("lastAcceptedLoss"), "candidate": cand}
    try:
        r = requests.post(HARDEN["LOSS_CHECK_URL"], json=payload, headers=headers, timeout=HARDEN["LOSS_TIMEOUT_S"])
        r.raise_for_status()
        loss = float(r.json()["loss"])
        return loss if math.isfinite(loss) else float("nan")
    except Exception as e: log.error(f"❌ Evaluator failed: {e}"); return None
def _ensure_rollback_point():
    ok = (LATEST_CHECKPOINT_FILE.exists() and ENGRAM_CHECKPOINT_FILE.exists()
          and LATEST_CHECKPOINT_FILE.stat().st_size == MODEL_SIZE * 4
          and ENGRAM_CHECKPOINT_FILE.stat().st_size == ENG_PARAMS * 4)
    if not ok:
        log.info("💾 Writing pre-round rollback point")
        save_latest_checkpoint()
def _finish_with_loss_check(step_before: int) -> bool:
    global global_step
    mode = HARDEN["LOSS_CHECK_MODE"]; step = global_step
    verdict, reason, loss = "accept", "", None
    try:
        cand = _stage_candidate()
        loss = _query_evaluator(step, cand)
    except Exception as e: log.error(f"❌ Staging failed: {e}"); loss = None
    finally: _clear_candidate()
    last = loss_ratchet_state.get("lastAcceptedLoss")
    if loss is None:
        if HARDEN["LOSS_FAIL_OPEN"]: reason = "evaluator unavailable (fail-open)"
        else: verdict, reason = "reject", "evaluator unavailable (fail-closed)"
    elif not math.isfinite(loss): verdict, reason = "reject", "non-finite held-out loss"
    elif last is None: reason = f"first measurement, loss={loss:.5f}"
    else:
        d = loss - float(last)
        if d <= HARDEN["LOSS_TOLERANCE"]: reason = f"delta={d:+.5f} <= tol={HARDEN['LOSS_TOLERANCE']:.5f}"
        else: verdict, reason = "reject", f"delta={d:+.5f} > tol={HARDEN['LOSS_TOLERANCE']:.5f}"
    loss_ratchet_state["history"].append({"step": step, "loss": loss, "verdict": verdict, "mode": mode,
                                          "reason": reason, "at": datetime.now(timezone.utc).isoformat()})
    if verdict == "reject" and mode == "enforce":
        PUB.event("loss_ratchet_reject", step=step, loss=loss, reason=reason)
        log.warning(f"🛑 LOSS RATCHET: step {step} REJECTED; rolling back to {step_before}")
        _al = globals().get("_apply_lock")
        if _al is not None: _al.acquire()
        try:
            with shard_lock:
                _wl = globals().get("weights_lock")
                if _wl is not None: _wl.acquire()
                try:
                    reloaded = load_model_weights() and load_engram_weights()
                    if not reloaded:
                        log.error("🚨 LOSS RATCHET: rollback reload FAILED; in-memory weights still contain the rejected round")
                    else:
                        with stats_lock: global_step = step_before
                        if globals().get("WSD"):
                            _load_wsd_checkpoint()
                        _outer = globals().get("_OUTER")
                        if isinstance(_outer, dict):
                            _outer.update(grad=None, rounds=0)
                            _outer["wte_zeroed"] = False
                        _omf = globals().get("OUTER_MOMENTUM_FILE")
                        if _omf is not None:
                            try:
                                if _omf.exists(): _omf.unlink()
                                _om_meta = _omf.with_suffix(".meta.json")
                                if _om_meta.exists(): _om_meta.unlink()
                            except Exception as e:
                                log.warning(f"could not remove {_omf.name} on rollback: {e}")
                        _rst_mla = globals().get("_reset_outer_mla")
                        if callable(_rst_mla):
                            _rst_mla("rollback")
                        else:
                            _mlaf = globals().get("OUTER_MLA_PREV_FILE")
                            if _mlaf is not None:
                                try:
                                    if _mlaf.exists(): _mlaf.unlink()
                                    _mla_meta = _mlaf.with_suffix(".meta.json")
                                    if _mla_meta.exists(): _mla_meta.unlink()
                                except Exception as e:
                                    log.warning(f"could not remove {_mlaf.name} on rollback: {e}")
                            if isinstance(_outer, dict):
                                _outer.pop("mla_prev", None)
                                _outer.pop("mla_has_prev", None)
                        _rst_ema = globals().get("_reset_weight_ema")
                        if callable(_rst_ema): _rst_ema()
                        _rst_dig = globals().get("_reset_round_base_digest")
                        if callable(_rst_dig): _rst_dig()
                        _rst_aref = globals().get("_reset_adaptive_ref")
                        if callable(_rst_aref): _rst_aref()
                finally:
                    if _wl is not None: _wl.release()
                if reloaded:
                    _rel = globals().get("_release_weight_snapshot")
                    if callable(_rel):
                        try: _rel(purge_ring=True)
                        except TypeError: _rel()
                    _ring = globals().get("_WEIGHT_SNAPSHOTS")
                    if isinstance(_ring, dict) and _ring:
                        _unlink_fn = globals().get("_snapshot_unlink")
                        for _k in [k for k in list(_ring.keys()) if isinstance(k, int) and k >= step_before]:
                            _old = _ring.pop(_k, None)
                            if callable(_unlink_fn): _unlink_fn(_old)
            if reloaded:
                _sgs = globals().get("save_global_state")
                if callable(_sgs): _sgs()
        finally:
            if _al is not None: _al.release()
        _save_loss_state(); return False
    if verdict == "reject": log.warning(f"🟡 LOSS RATCHET: would reject ({reason})")
    else: log.info(f"🟢 LOSS RATCHET: accepted ({reason})")
    if loss is not None and math.isfinite(loss) and verdict == "accept":
        loss_ratchet_state["lastAcceptedLoss"] = loss; loss_ratchet_state["lastAcceptedStep"] = step
    _save_loss_state()
    _al = globals().get("_apply_lock")
    if _al is not None: _al.acquire()
    try:
        handle_checkpoints()
    finally:
        if _al is not None: _al.release()
    return True

# ============ CHUNKED UPLOAD STATE ============
_active_uploads: Dict[str, dict] = {}
uploads_lock = threading.RLock()

def _valid_upload_id(uid) -> bool:
    if not isinstance(uid, str) or len(uid) != 32: return False
    return all(c in "0123456789abcdef" for c in uid.lower())
def _cleanup_expired_uploads():
    now = time.time()
    with uploads_lock:
        for uid, up in list(_active_uploads.items()):
            if up.get("status") == "finalizing": continue
            if now - up.get("last_activity", up.get("created", 0)) > UPLOAD_TTL_SECONDS:
                try: shutil.rmtree(up["dir"], ignore_errors=True)
                except Exception: pass
                del _active_uploads[uid]
    try:
        for p in UPLOAD_DIR.iterdir():
            if p.is_dir():
                if now - p.stat().st_mtime > UPLOAD_TTL_SECONDS: shutil.rmtree(p, ignore_errors=True)
            else:
                if now - p.stat().st_mtime > UPLOAD_TTL_SECONDS: p.unlink(missing_ok=True)
    except Exception: pass

# ============ BACKGROUND THREADS ============
def _dir_size(p) -> int:
    total = 0; seen = set()
    try:
        for root, _d, files in os.walk(str(p)):
            for fn in files:
                try:
                    st = os.lstat(os.path.join(root, fn))
                    if (st.st_dev, st.st_ino) in seen: continue      # hard links counted once
                    seen.add((st.st_dev, st.st_ino)); total += st.st_size
                except OSError: pass
    except Exception: pass
    return total

def _mount_usage(path: Path) -> Optional[dict]:
    """Return disk free/total GiB for `path` (falling back to nearest existing parent)."""
    probe = path
    try:
        while not probe.exists() and probe.parent != probe:
            probe = probe.parent
        if not probe.exists():
            return None
        du = shutil.disk_usage(str(probe))
        return {
            "path": str(path),
            "freeGB": round(du.free / 1024**3, 2),
            "totalGB": round(du.total / 1024**3, 2),
        }
    except Exception:
        return None


def _hf_system_cache_dir() -> Path:
    raw = os.getenv("HF_XET_CACHE") or os.getenv("HF_HUB_CACHE") or os.getenv("HF_HOME")
    if raw:
        return Path(raw)
    return Path.home() / ".cache" / "huggingface"


def _disk_report() -> dict:
    gb = lambda n: round(n / 1024**3, 2)
    try: du = shutil.disk_usage(str(CHECKPOINT_DIR)); free, tot = du.free, du.total
    except Exception: free = tot = 0
    _canary_root = globals().get("CANARY_ROOT")
    parts = {"pending_deltas": _dir_size(DELTA_TEMP_DIR), "pending_uploads": _dir_size(UPLOAD_DIR),
             "work_tmp": _dir_size(WORK_TMP), "checkpoints": _dir_size(CHECKPOINT_DIR) - _dir_size(DELTA_TEMP_DIR),
             "hf_cache": _dir_size(CHECKPOINT_DIR / "hf_cache"),
             "canary": _dir_size(_canary_root) if (_canary_root is not None and Path(_canary_root).exists()) else 0}
    hf_sys_dir = _hf_system_cache_dir()
    try:
        same_hf_dir = hf_sys_dir.resolve() == (CHECKPOINT_DIR / "hf_cache").resolve()
    except Exception:
        same_hf_dir = False
    hf_sys_bytes = 0 if same_hf_dir or not hf_sys_dir.exists() else _dir_size(hf_sys_dir)
    mounts = {}
    root_anchor = Path(Path(CHECKPOINT_DIR).anchor or "/")
    for label, target in (
        ("checkpoints", Path(CHECKPOINT_DIR)),
        ("tmp", Path(tempfile.gettempdir())),
        ("hf_system_cache", hf_sys_dir),
        ("root", root_anchor),
    ):
        u = _mount_usage(target)
        if u is not None:
            mounts[label] = u
    with uploads_lock: n_up = len(_active_uploads)
    with pool_lock:
        n_pd = sum(len(p.get("deltas", {})) for p in pools.values()); n_rp = sum(len(e.get("deltas", [])) for e in ready_pools)
    return {"freeGB": gb(free), "totalGB": gb(tot), **{k + "GB": gb(v) for k, v in parts.items()},
            "hfSystemCacheGB": gb(hf_sys_bytes), "mounts": mounts, "hfUpload": _hf_upload_status(),
            "baseDirTotalGB": gb(_dir_size(BASE_DIR)), "openUploads": n_up, "deltasInPools": n_pd, "deltasReady": n_rp,
            "limits": {"maxOpenUploads": HARDEN["MAX_OPEN_UPLOADS"], "maxCheckpoints": FL_CONFIG["MAX_CHECKPOINTS"],
                       "minFreeUploadGB": gb(HARDEN["MIN_FREE_DISK_UPLOAD_BYTES"]), "minFreeTaskGB": gb(HARDEN["MIN_FREE_DISK_TASK_BYTES"])}}

_last_disk_warn = {"t": 0.0}
def _sweep_orphans():
    # Never sweep while an aggregation is in flight. The watchdog captures
    # ready_pools into a local `ready` list and immediately clears
    # ready_pools; between that moment and the aggregator's last os.remove(),
    # the only reference to those merged_*.bin files is the aggregator's
    # local list — which this sweep cannot see. Skipping one 60s tick is
    # harmless; the next sweep catches real orphans.
    if round_state.get("is_aggregating", False):
        return
    now = time.time()
    with pool_lock:
        live = set()
        for p in pools.values():
            live.update(str(x) for x in p.get("deltas", {}).values())
        for e in ready_pools:
            for item in e.get("deltas", []):
                live.add(str(item[0]))
        live.update(_inflight_agg_deltas.keys())
    n = 0
    for pat in ("merged_*.bin", "tmp_*.bin"):
        for f in DELTA_TEMP_DIR.glob(pat):
            try:
                # 1h → 24h. A legit round can run 4h; a merged file from
                # 2 hours ago is not orphaned, it's a pending round result.
                if str(f) not in live and now - f.stat().st_mtime > 24 * 3600:
                    f.unlink(); n += 1
            except Exception:
                pass
    try:
        for f in WORK_TMP.iterdir():
            try:
                if f.is_file() and now - f.stat().st_mtime > 3 * 3600:
                    f.unlink(); n += 1
            except Exception:
                pass
    except Exception:
        pass
    try:
        _snap_dir = globals().get("SNAPSHOT_DIR")
        if _snap_dir is not None and _snap_dir.exists():
            live_snaps = set()
            with shard_lock:
                for _s in [_WEIGHT_SNAPSHOT] + list(_WEIGHT_SNAPSHOTS.values()):
                    if not _s: continue
                    for _k in ("model_path", "engram_path"):
                        if _s.get(_k): live_snaps.add(str(_s[_k]))
            for f in _snap_dir.iterdir():
                try:
                    if f.is_file() and str(f) not in live_snaps and now - f.stat().st_mtime > 1800:
                        f.unlink(); n += 1
                except Exception:
                    pass
    except Exception:
        pass
    if n:
        log.info(f"🧹 swept {n} orphaned temp/merge file(s)")
    if _free_disk_bytes() < 1.5 * HARDEN["MIN_FREE_DISK_TASK_BYTES"] and now - _last_disk_warn["t"] > 600:
        _last_disk_warn["t"] = now
        log.warning(f"💾 LOW DISK: {_disk_report()}")

def cleanup_loop():
    while True:
        time.sleep(FL_CONFIG["CLEANUP_INTERVAL_S"])
        try:
            _cleanup_tick()
        except Exception:
            # One bad pass (a file or dict entry vanishing mid-scan) must not stop
            # cleanup for the life of the process.
            log.exception("cleanup loop error; retrying next interval")

def _cleanup_tick():
    now = time.time(); now_ms = int(now * 1000)
    # prune auth rate-limit buckets so memory stays bounded
    with _auth_rate_lock:
        for bucket in (_register_attempts, _login_attempts, _reset_requests, _reset_attempts,
                       _proposal_create_attempts, _proposal_vote_attempts):
            for k in list(bucket.keys()):
                bucket[k] = [t for t in bucket[k] if now - t < 3600]
                if not bucket[k]:
                    del bucket[k]
    for key in list(active_clients.keys()):
        if now - active_clients[key] > FL_CONFIG["IP_TIMEOUT_S"]: del active_clients[key]
    for key in list(_WAITERS.keys()):
        if key not in active_clients: _WAITERS.pop(key, None)
    for k in list(client_hardware.keys()):
        hw_ls = client_hardware[k].get("last_seen", 0) if isinstance(client_hardware[k], dict) else 0
        if now - hw_ls > 24 * 3600: del client_hardware[k]
    for k in list(client_last_submit.keys()):
        if now - client_last_submit[k] > 24 * 3600: del client_last_submit[k]
    _sbl = globals().get("_subnet_ban_lock")
    if _sbl is not None: _sbl.acquire()
    try:
        for sn in list(blacklisted_subnets.keys()):
            if now > blacklisted_subnets[sn]: del blacklisted_subnets[sn]
    finally:
        if _sbl is not None: _sbl.release()
    for k in list(banned_client_keys.keys()):
        if banned_client_keys[k] and banned_client_keys[k] < now: del banned_client_keys[k]
    for k, ban in list(banned_users.items()):
        if ban.get("until") and ban["until"] < now: banned_users.pop(k, None)
    task_timeout_ms = 72 * 60 * 60 * 1000
    expired_tasks = [tid for tid, meta in list(db["tasks"].items()) if now_ms - meta.get("createdAt", now_ms) > task_timeout_ms]
    expired_set = set(expired_tasks)
    for tid in expired_tasks:
        db["tasks"].pop(tid, None)
    _tbt = globals().get("tickets_by_task")
    if isinstance(_tbt, dict) and _tbt:
        _sl = globals().get("shard_lock")
        if _sl is not None: _sl.acquire()
        try:
            for k, v in list(_tbt.items()):
                exp = getattr(v, "expires_at", None)
                if (
                    (isinstance(exp, (int, float)) and not isinstance(exp, bool) and exp < now)
                    or (
                        expired_set
                        and (
                            k in expired_set
                            or getattr(v, "task_id", None) in expired_set
                            or (isinstance(k, str) and "|" in k and k.rsplit("|", 1)[1] in expired_set)
                        )
                    )
                ):
                    _tbt.pop(k, None)
        finally:
            if _sl is not None: _sl.release()
    _tt = globals().get("task_tickets")
    if isinstance(_tt, dict):
        for k in list(_tt.keys()):
            if now - (_tt[k].get("createdAt", now) if isinstance(_tt[k], dict) else now) > 72 * 3600:
                _tt.pop(k, None)
    _ss = globals().get("_STREAM_STEP")
    if isinstance(_ss, dict):
        for k in list(_ss.keys()):
            if k not in active_clients: _ss.pop(k, None)
    _cpm = globals().get("client_pool_map")
    for _decl_name in ("_SOLO_DECL", "_PARADIGM_DECL"):
        _dm = globals().get(_decl_name)
        if isinstance(_dm, dict):
            for k in list(_dm.keys()):
                if k not in active_clients and (not isinstance(_cpm, dict) or k not in _cpm):
                    _dm.pop(k, None)
    _dl = globals().get("_DENSE_LIARS")
    if isinstance(_dl, dict):
        _dll = globals().get("_DENSE_LIARS_LOCK")
        if _dll is not None: _dll.acquire()
        try:
            for k in list(_dl.keys()):
                if now - _dl[k] > 24 * 3600: _dl.pop(k, None)
        finally:
            if _dll is not None: _dll.release()
    _el = globals().get("_ENGRAM_LIARS")
    if isinstance(_el, dict):
        _ell = globals().get("_ENGRAM_LIARS_LOCK")
        if _ell is not None: _ell.acquire()
        try:
            for k in list(_el.keys()):
                if now - _el[k] > 24 * 3600: _el.pop(k, None)
        finally:
            if _ell is not None: _ell.release()
    _cur_round = (globals().get("round_state") or {}).get("current_round")
    if isinstance(_cur_round, int):
        for _sc in (globals().get("submit_counts_client"), globals().get("submit_counts_subnet")):
            if isinstance(_sc, dict):
                for k in list(_sc.keys()):
                    if isinstance(k, tuple) and len(k) >= 2 and isinstance(k[1], int) and k[1] < _cur_round - 2:
                        _sc.pop(k, None)
    stale_shards = [sid for sid, meta in list(db["shardMeta"].items()) if now_ms - meta.get("createdAt", 0) > FL_CONFIG["SHARD_TIMEOUT_S"] * 1000]
    for sid in stale_shards:
        db["shardMeta"].pop(sid, None); db["pendingSubmissions"].pop(sid, None)
    # A stored delta whose pool died is never referenced again: an exception between the apply
    # and its `finally`, an admin dissolve, a crash. Those were kept for 5 h regardless, which is
    # how `pending_deltas` reached 27 GB. Anything no live pool references goes after 30 min.
    with pool_lock:
        _live = set()
        for _p in pools.values():
            _live.update(str(x) for x in _p.get("deltas", {}).values())
        for _e in ready_pools:
            for _it in _e.get("deltas", []):
                _live.add(str(_it[0]))
        _queued = set(_inflight_agg_deltas)      # can wait longer than 5 h behind a backlog
    _tn = time.time()
    for f in DELTA_TEMP_DIR.glob("delta_*.bin"):
        try:
            _age = _tn - f.stat().st_mtime
            if str(f) in _queued or str(f) in _live: continue
            if _age > 1800: f.unlink()
        except FileNotFoundError:
            pass  # removed by aggregation between glob and stat
    _cleanup_expired_uploads()
    try: _sweep_orphans()
    except Exception as e: log.error(f"orphan sweep error: {e}")
    try: _pool_cleanup_tick()
    except Exception as e: log.error(f"pool cleanup error: {e}")
    if expired_tasks or stale_shards:
        log.info(f"🧹 GC: cleaned {len(expired_tasks)} tasks + {len(stale_shards)} shards")
    gc.collect(); _trim_heap()

def _bg_hf_upload_and_status(intermediate=False):
    if not _mem_guard(2.0, "HF weights upload"):
        log.warning("⚠️ Skipping HF weights upload — memory pressure.")
        _record_hf_upload_failure(
            f"memory guard skipped HF upload ({_avail_mem_gb():.1f} GB free < 2.0 GB)",
            step=global_step,
        )
        return
    uploaded = False
    try:
        uploaded = bool(upload_to_huggingface(retries=3, intermediate=intermediate))
        if uploaded: log.info("✅ HF weights synced (bg)")
        else: log.warning("❌ HF sync failed (bg)")
    except Exception as e:
        _record_hf_upload_failure(e, step=global_step)
        log.error(f"❌ BG HF upload error: {e}")
    # Avoid piling extra HF status commits onto a failing periodic weight sync (status_writer_loop
    # already pushes status.json every 5 min); always push after round-end or successful syncs.
    try: update_and_save_status(push_hf=(uploaded or not intermediate))
    except Exception as e: log.error(f"❌ BG status update error: {e}")

def round_watchdog():
    while True:
        try:
            time.sleep(30)
            should_end_round = False
            current_round_ending = round_state["current_round"]
            with shard_lock:
                round_elapsed_hours = (time.time() - round_state["round_start_time"]) / 3600
                force_end_at = round_state.get("force_end_at")
                force_due = force_end_at is not None and time.time() >= force_end_at
                if round_elapsed_hours >= round_state["round_duration_hours"] * ROUND_CONFIG["ULTIMATUM_THRESHOLD"]:
                    for client_key, client_data in list(round_state["participating_clients"].items()):
                        if not client_data["submitted"] and not client_data.get("ultimatum_sent"):
                            last_seen = active_clients.get(client_key, 0)
                            if time.time() - last_seen < FL_CONFIG["IP_TIMEOUT_S"]: continue
                            client_data["ultimatum_sent"] = True
                            client_data["ultimatum_time"] = time.time()
                for client_key in list(round_state["participating_clients"].keys()):
                    client_data = round_state["participating_clients"][client_key]
                    if client_data["submitted"] and client_data.get("ultimatum_sent"):
                        client_data["ultimatum_sent"] = False; continue
                    if client_data.get("ultimatum_sent"):
                        if (time.time() - client_data.get("ultimatum_time", 0)) / 60 > ROUND_CONFIG["ULTIMATUM_TIMEOUT_MIN"]:
                            del round_state["participating_clients"][client_key]
                if not round_state["is_aggregating"]:
                    if (round_elapsed_hours >= round_state["round_duration_hours"] or force_due):
                        should_end_round = True
                        round_state["is_aggregating"] = True
                        if force_due:
                            round_state["force_end_at"] = None
                            log.warning(f"⏱️ Admin-forced end of round {current_round_ending}")
                        log.info(f"⏰ Round {current_round_ending} ended ({round_elapsed_hours:.2f}h)")
            if should_end_round:
                try:
                    to_force = []
                    with pool_lock:
                        for pool in pools.values():
                            if pool["status"] == "training" and len(pool["deltas"]) >= 1:
                                pool["closed_by"] = "round_end"
                                pool["status"] = "completing"; to_force.append(pool)
                        for pid in list(pools.keys()):
                            pool = pools[pid]
                            should_drop = (pool["status"] == "forming" or (pool["status"] == "training" and len(pool["deltas"]) == 0))
                            if should_drop:
                                if pool["status"] == "training": _note_pool_end(pool, "dropped", missing="roundEnded")
                                for p in pool.get("deltas", {}).values():
                                    try: os.remove(p)
                                    except Exception: pass
                                for c in pool["clients"]:
                                    if client_pool_map.get(c) == pid: client_pool_map.pop(c, None)
                                pools.pop(pid, None)
                                _persist_pool_removed(pid)
                    for p in to_force:
                        log.info(f"⏱️ Force-completing pool {p['pool_id']} ({len(p['deltas'])}/{len(p['clients'])} deltas)")
                        _complete_pool_sync(p)
                        _note_pool_end(p, p.get("outcome") or "failed", missing="roundEnded")
                    with pool_lock:
                        ready = list(ready_pools); ready_pools.clear()
                        if ready:
                            _protect_agg_deltas(ready)
                    success = False; loss_rejected = False
                    if ready:
                        step_before = global_step
                        if HARDEN["LOSS_CHECK_MODE"] == "enforce": _ensure_rollback_point()
                        try:
                            with _apply_lock:
                                apply_round_aggregation(ready)
                        finally:
                            with pool_lock:
                                _release_agg_deltas(ready)
                        success = global_step > step_before
                        if not success: log.warning("⚠️ Aggregation was a no-op; chunk will NOT advance")
                        elif HARDEN["LOSS_CHECK_MODE"] != "off":
                            if not _finish_with_loss_check(step_before):
                                loss_rejected = True; success = False
                    elif CROWDGPT_AGG_MODE == "online":
                        # Every pool already applied itself when it completed; this round still
                        # did work, so the chunk is consumed and must not be replayed on restart.
                        _drain = globals().get("_drain_online_agg_queue")
                        if callable(_drain):
                            try: _drain(force=True)
                            except TypeError: _drain()
                        success = _ROUND_TOKENS["seen"] > 0
                        _h = globals().get("HARDEN")
                        _lc_mode = _h.get("LOSS_CHECK_MODE", "off") if isinstance(_h, dict) else "off"
                        if not success: log.warning("⚠️ Round ended with no completed pools")
                        elif _lc_mode != "off":
                            step_before = None
                            if _lc_mode == "enforce":
                                _lss = globals().get("_LAST_SAVED_STEP")
                                if type(_lss) is int and 0 <= _lss <= global_step:
                                    step_before = _lss
                            if step_before is None:
                                _rss = round_state.get("round_start_step")
                                if type(_rss) is int and 0 <= _rss <= global_step:
                                    step_before = _rss
                            if step_before is None:
                                _lrs = globals().get("loss_ratchet_state")
                                _las = _lrs.get("lastAcceptedStep") if isinstance(_lrs, dict) else None
                                if type(_las) is int and 0 <= _las <= global_step:
                                    step_before = _las
                            if step_before is None:
                                step_before = global_step
                            if not _finish_with_loss_check(step_before):
                                loss_rejected = True; success = False
                    else: log.warning("⚠️ Round ended with no completed pools")
                    ended_round_started_at = round_state["round_start_time"]
                    ended_step = global_step
                    round_digests = None
                    _al = globals().get("_apply_lock")
                    if _al is not None: _al.acquire()
                    try:
                        with shard_lock:
                            if not ready and CROWDGPT_AGG_MODE == "online" and not loss_rejected:
                                success = _ROUND_TOKENS["seen"] > 0
                            ended_step = global_step
                            # Smooth next round's per-pool token denominator with a 50/50 EMA
                            # floored at 10% of TARGET_TOKENS_PER_ROUND so one quiet round cannot
                            # collapse `est` and zero out most of the next round's pools.
                            _spent = _ROUND_WEIGHT["applied"]
                            _seen_tokens = _ROUND_TOKENS["seen"]
                            if _seen_tokens > 0:
                                _floor = max(1.0, 0.1 * float(TARGET_TOKENS_PER_ROUND))
                                _ema = 0.5 * float(_ROUND_TOKENS["est"]) + 0.5 * float(_seen_tokens)
                                _ROUND_TOKENS["est"] = max(_floor, _ema)
                                _save_round_tokens()
                            _ROUND_TOKENS["seen"] = 0
                            _ROUND_WEIGHT["applied"] = 0.0
                            if ONLINE_STEP_TOKENS > 0:
                                log.info(f"🔢 Round outer steps: {_spent:.2f} DiLoCo step(s) applied "
                                         f"(unit={ONLINE_STEP_TOKENS:,} tokens, round={_seen_tokens:,} tokens)")
                            else:
                                log.info(f"🔢 Round budget: {_spent:.3f} weight applied of "
                                         f"{ROUND_WEIGHT_BUDGET:.2f}; next round est="
                                         f"{_ROUND_TOKENS['est']:,.0f} tokens")
                            if success or loss_rejected:
                                current_data_shard["consumed"] = True
                                if data_position.get("permutation"):
                                    data_position["consumed_through_pos"] = data_position["permutationPos"] - 1
                                    log.info(f"✅ Pools consumed through pos {data_position['consumed_through_pos']}")
                            ended_participating = dict(round_state["participating_clients"])
                            round_state["current_round"] += 1
                            round_state["round_start_step"] = ended_step
                            round_state["round_start_time"] = time.time()
                            round_state["participating_clients"] = {}
                            round_state["aggregations_this_round"] = 0
                            round_state["last_aggregation_time"] = time.time()
                            round_state["is_aggregating"] = False
                            round_state["force_end_at"] = None
                        if ORCH is not None and globals().get("global_weights") is not None:
                            _snap = globals().get("_snapshot_round_digests_locked")
                            if callable(_snap):
                                try:
                                    round_digests = _snap(ended_step, success)
                                except Exception as e:
                                    log.warning(f"⚠️ round digest snapshot failed: {e}")
                                    _rst = globals().get("_reset_round_base_digest")
                                    if callable(_rst): _rst()
                    finally:
                        if _al is not None: _al.release()
                    if ORCH is not None:
                        try: ORCH.scheduling.save_round(current_round_ending, state="closed",
                                                        started_at=ended_round_started_at,
                                                        duration_hours=round_state["round_duration_hours"],
                                                        last_aggregation_at=round_state["last_aggregation_time"],
                                                        force_end_at=None, global_step=ended_step,
                                                        participating=ended_participating)
                        except Exception as e: log.warning(f"⚠️ close-round persist failed: {e}")
                    _persist_round_state()
                    if success or loss_rejected: save_dataset_state()
                    _pub_round_end(current_round_ending, success, loss_rejected, len(ready),
                                   weight_digests=round_digests)
                    log.info(f"🚀 Round {round_state['current_round']} started (step {ended_step})")
                    try: update_and_save_status(push_hf=False)
                    except Exception as e: log.error(f"❌ Status write error: {e}")
                    if HF_ENABLED and not loss_rejected:
                        threading.Thread(target=_bg_hf_upload_and_status, daemon=True).start()
                    if CROWDGPT_AGG_MODE == "online" and globals().get("_online_agg_queue"):
                        _drain = globals().get("_drain_online_agg_queue")
                        if callable(_drain):
                            try: _drain()
                            except Exception as e: log.warning(f"⚠️ post-round online queue drain failed: {e}")
                except Exception as agg_err:
                    log.error(f"❌ Aggregation Failed: {agg_err}")
                    import traceback; traceback.print_exc()
                    _al = globals().get("_apply_lock")
                    if _al is not None: _al.acquire()
                    try:
                        with shard_lock:
                            round_state["is_aggregating"] = False
                            round_state["force_end_at"] = None
                            round_state["current_round"] += 1
                            round_state["round_start_step"] = global_step
                            round_state["round_start_time"] = time.time()
                            round_state["participating_clients"] = {}
                            _persist_round_state()
                        _rst = globals().get("_reset_round_base_digest")
                        if callable(_rst): _rst()
                    finally:
                        if _al is not None: _al.release()
            elif _should_periodic_hf_upload(time.time()):
                globals()["_last_periodic_hf_attempt"] = time.time()
                log.info(f"🤗 Triggering periodic HF bf16 sync (step={global_step}, hfStep={hf_revision_global_step}, lag={global_step - hf_revision_global_step})")
                threading.Thread(target=_bg_hf_upload_and_status, args=(True,), daemon=True).start()
            _crt = globals().get("CANARY_RT")
            if _crt is not None:
                try:
                    _crt.maintenance_tick()
                except Exception as _ce:
                    log.warning(f"⚠️ Canary maintenance tick error: {_ce}")
        except Exception as e:
            log.error(f"❌ round_watchdog error: {e}")
            import traceback; traceback.print_exc()
            time.sleep(10)

threading.Thread(target=cleanup_loop, daemon=True).start()
threading.Thread(target=round_watchdog, daemon=True).start()
threading.Thread(target=hf_status_loop, daemon=True).start()
threading.Thread(target=status_writer_loop, daemon=True).start()
if MODEL_VERSION != "v1.6" and DATASET_REFRESH_INTERVAL_S > 0:
    threading.Thread(target=dataset_refresh_loop, daemon=True).start()

# ============ SUBMISSION PROCESSING ============
def _read_submit_header_task_id(dec_path: str) -> Optional[str]:
    """taskId from a payload header, or None when it cannot be read safely.

    The 4-byte length is client-controlled: a forged one would make the server read a whole
    delta into memory just to look for a taskId, so anything above MAX_SUBMIT_HEADER_BYTES is
    refused without reading.
    """
    try:
        with open(dec_path, 'rb') as f:
            raw = f.read(4)
            if len(raw) < 4: return None
            n = int.from_bytes(raw, "little")
            if n == 0 or n > MAX_SUBMIT_HEADER_BYTES:
                log.warning(f"⚠️ submit header length {n:,} refused (cap {MAX_SUBMIT_HEADER_BYTES:,} B)")
                return None
            body = json.loads(f.read(n).decode("utf-8"))
        tid = body.get("taskId") if isinstance(body, dict) else None
        return str(tid) if tid else None
    except Exception:
        return None

def process_decompressed_payload(dec_path: str, client_ip: str, client_key: str, request: Request, init_meta: Optional[dict] = None):
    _crt = globals().get("CANARY_RT")
    if _crt is not None:
        _tid_hint = (init_meta or {}).get("taskId") or _read_submit_header_task_id(dec_path)
        if _tid_hint and CANARY_POLICY.is_canary_task_id(_tid_hint):
            return _crt.process_decompressed_payload(dec_path, client_ip, client_key, request, init_meta, str(_tid_hint))
    _ticket_reason = _ticket_rejection(client_key,
        task_id=((init_meta or {}).get("taskId")),
        ticket_id=((init_meta or {}).get("ticketId")))
    if _ticket_reason in ("ticket_expired", "ticket_mismatch", "ticket_task_mismatch",
                          "ticket_consumed", "base_weights_changed"):
        _fb_tid = (init_meta or {}).get("taskId") or _read_submit_header_task_id(dec_path)
        # base_weights_changed is checked before `consumed` in _ticket_rejection, so a
        # landed delta retried late (online mode advances global_step per pool) must
        # still replay when _already_submitted proves the delta landed.
        if _ticket_reason in ("ticket_consumed", "ticket_expired", "base_weights_changed") and _already_submitted(client_key, _fb_tid):
            log.info(f"♻️ {client_key}: retry after a lost response; delta already stored, replaying success")
            return _duplicate_response("already_submitted", client_key)
        log.warning(f"🚫 {client_key}: ticket rejected ({_ticket_reason})")
        raise HTTPException(status_code=403, detail={"reason": _ticket_reason})
    _receipt_reason = _check_receipt(client_key, init_meta)
    if _receipt_reason:
        log.warning(f"🚫 {client_key}: receipt rejected ({_receipt_reason})")
        raise HTTPException(status_code=403, detail={"reason": _receipt_reason})
    temp_delta_path = None; temp_engram_path = None; final_delta_path = None
    try:
        with open(dec_path, 'rb') as dec_f:
            payload_len_bytes = dec_f.read(4)
            if len(payload_len_bytes) < 4: raise HTTPException(status_code=400, detail="Invalid payload")
            payload_len = struct.unpack('<I', payload_len_bytes)[0]
            if payload_len > MAX_SUBMIT_HEADER_BYTES:
                raise HTTPException(status_code=400, detail="Header too large")
            payload_bytes = dec_f.read(payload_len)
            if len(payload_bytes) < payload_len: raise HTTPException(status_code=400, detail="Incomplete JSON")
            body = json.loads(payload_bytes.decode('utf-8'))
            if init_meta:
                for k in ("taskId", "weightFormat", "hasEngram", "engramSparseCount"):
                    if k in init_meta and body.get(k) != init_meta.get(k):
                        raise HTTPException(status_code=400, detail=f"Init mismatch: {k}")
                if "engramCodec" in init_meta:
                    _init_ec = str(init_meta.get("engramCodec") or "bf16").strip().lower()
                    _body_ec = str(body.get("engramCodec") or "bf16").strip().lower()
                    if _body_ec != _init_ec:
                        raise HTTPException(status_code=400, detail="Init mismatch: engramCodec")
            _q = _check_submission_quota(client_key, client_ip)
            if _q:
                log.warning(f"🚫 {client_key} over quota ({_q}); delta discarded")
                return _duplicate_response(_q, client_key)
            fmt = body.get("weightFormat", "bf16")
            if fmt not in ("bf16", "fp16", "fp8", "fp32"):
                raise HTTPException(status_code=400, detail=f"Unsupported format: {fmt}")
            has_engram = bool(body.get("hasEngram", False))
            try: engram_sparse_count = int(body.get("engramSparseCount", 0) or 0)
            except Exception: engram_sparse_count = 0
            if engram_sparse_count < 0 or engram_sparse_count > ENG_NUM_BUCKETS:
                raise HTTPException(status_code=400, detail="Invalid engramSparseCount")
            engram_codec = str(body.get("engramCodec") or "bf16").strip().lower()
            if engram_codec not in ("bf16", "q4"):
                raise HTTPException(status_code=400, detail=f"Unsupported engram codec: {engram_codec}")
            if (has_engram and engram_sparse_count > 0
                    and CLIENT_ENGRAM_CODEC == "q4" and engram_codec != "q4"
                    and ENGRAM_CODEC_POLICY == "reject"):
                log.warning(f"🚫 {client_key}: bf16 engram delta refused (this deployment requires q4)")
                if _mark_engram_liar(client_key):
                    PUB.event("engram_bf16_refused", user=PUB.who(client_key),
                              note="uploaded bf16 engram under ENGRAM_CODEC_POLICY=reject")
                raise HTTPException(status_code=426, detail={
                    "status": "update_required",
                    "reason": "engram_q4_required",
                    "detail": "bf16 engram deltas are refused: update client.py (engramCodec=q4)",
                    "requires": {"engramCodec": "q4"}})
            bpp = _bytes_per_param(fmt)
            delta_codec = str(body.get("deltaCodec") or "off")
            base_codec = str(body.get("baseCodec") or "dense")
            if delta_codec not in ("off", "sparse") or base_codec not in ("dense", "sparse"):
                # Rejected before any norm check so an unreadable codec is never mistaken for a huge delta.
                raise HTTPException(status_code=400, detail=f"Unsupported delta codec: {delta_codec}/{base_codec}")
            dense_deprecated = False
            if USE_SPK3 and (base_codec != "sparse" or body.get("controlCodec") != spk3.TAG):
                raise HTTPException(status_code=400, detail="SPK3 required")
            if CLIENT_CODEC == "sparse" and base_codec != "sparse":
                if DENSE_DELTA_POLICY == "reject":
                    # Authoritative refusal: /fl/task already tells an un-updated client this is
                    # coming, so a dense delta arriving here means a client whose header lies (it
                    # advertises sparse, crowd_sparse fell back to dense) or a script that ignored
                    # it. Refusing after the upload wastes only this one; accepting it silently
                    # means 2.5 GB of disk per submission and no way to fit 100 clients.
                    log.warning(f"🚫 {client_key}: dense delta refused (this deployment requires sparse)")
                    if _mark_dense_liar(client_key):
                        PUB.event("dense_refused", user=PUB.who(client_key),
                                  note="advertises sparse, uploaded dense — now refused at /fl/task")
                    raise HTTPException(status_code=426, detail={
                        "reason": "sparse_delta_required",
                        "detail": "dense deltas are refused: update client.py (deltaCodec=sparse, baseCodec=sparse)",
                        "requires": {"deltaCodec": "sparse", "sparseFrac": CLIENT_SPARSE_FRAC}})
                # DEPRECATED, ACCEPTED.  The delta goes through the plain dense path — decode,
                # norm, clamp, store, scatter — which is the same arithmetic a sparse block
                # reaches through `index_add_`, so the aggregate is not approximated.
                dense_deprecated = True
                if _mark_dense_liar(client_key):
                    PUB.event("dense_deprecated", user=PUB.who(client_key),
                              note="accepted and aggregated; the client still ships dense")
                log.warning(f"⚠️ {client_key}: DENSE delta accepted (deprecated) — crowd_sparse.py "
                            f"next to this client.py is missing or from an older release")
            sparse_idx = sparse_vals = None
            sparse_block: Optional[bytes] = None
            temp_delta_path = None
            if base_codec == "sparse":
                # Keep the SPK1 block.  Expanding it to a dense bf16 file (the previous
                # behaviour) is what cost 2.5 GB of disk per submission and 2.6 GB of RAM
                # per peer during the cross-check; every reader downstream understands the
                # sparse layout, so nothing has to be materialised at all.
                if fmt != "bf16":
                    raise HTTPException(status_code=400, detail="Sparse deltas must be bf16")
                try: base_bytes = int(body.get("baseBytes") or 0)
                except (TypeError, ValueError): base_bytes = 0
                if base_bytes < SPARSE_HEADER_BYTES or base_bytes > SPARSE_HEADER_BYTES + MODEL_SIZE * SPARSE_ENTRY_BYTES:
                    raise HTTPException(status_code=400, detail="Invalid baseBytes")
                try:
                    if USE_SPK3 and base_bytes != spk3.block_bytes():
                        raise ValueError("wrong SPK3 block size")
                    sparse_block = bytes(read_exact(dec_f, base_bytes))
                    if len(sparse_block) != base_bytes:
                        raise ValueError("truncated sparse block")
                    if (sparse_block[:4] == spk3.MAGIC) != USE_SPK3:
                        raise ValueError("wrong sparse container for this server")
                    if USE_SPK3 and spk3.META.unpack_from(sparse_block)[1] != 1.0:
                        raise ValueError("client-side SPK3 scale must be one")
                    sparse_idx, sparse_vals = _parse_sparse_block(sparse_block, MODEL_SIZE)
                except ValueError as e: raise HTTPException(status_code=400, detail=f"Invalid sparse delta: {e}")
                if sparse_idx.numel() and (int(sparse_idx.min()) < 0 or int(sparse_idx.max()) >= MODEL_SIZE):
                    raise HTTPException(status_code=400, detail="Sparse index out of range")
                if not bool(torch.isfinite(sparse_vals).all()):
                    ban_subnet(client_ip, "submitted NaN/Inf delta")
                    raise HTTPException(status_code=400, detail="Invalid delta (NaN/Inf)")
                if sparse_vals.numel() == 0:
                    raise HTTPException(status_code=400, detail="Empty sparse delta")
                # No dense scatter on the hot path: `index_add_` does not care about order.
                # Canonicalising (sort + sum repeats) is done once here, so the block on disk
                # is what every later reader wants and its entry-list norm is already the norm
                # of the vector that will be applied.
                sparse_idx, sparse_vals, _canon = _canonical_sparse(sparse_idx, sparse_vals)
                if not _canon:
                    log.info(f"🔀 {client_key}: sparse block canonicalised "
                             f"({base_bytes}B → {SPARSE_HEADER_BYTES + sparse_idx.numel() * SPARSE_ENTRY_BYTES}B)")
                    sparse_block = _encode_sparse_block(sparse_idx, sparse_vals, MODEL_SIZE)
                delta_norm = float(sparse_vals.norm().item())
            else:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".delta") as tdf:
                    temp_delta_path = tdf.name
                norm_sq = 0.0; offset = 0; has_nan_inf = False
                with open(temp_delta_path, 'wb') as td:
                    while offset < MODEL_SIZE:
                        read_params = min(10_000_000, MODEL_SIZE - offset)
                        chunk_bytes = dec_f.read(read_params * bpp)
                        if not chunk_bytes or len(chunk_bytes) < read_params * bpp:
                            raise HTTPException(status_code=400, detail="Incomplete base delta payload")
                        td.write(chunk_bytes)
                        chunk_t = _decode_delta_chunk(bytearray(chunk_bytes), fmt)
                        if torch.isnan(chunk_t).any() or torch.isinf(chunk_t).any():
                            has_nan_inf = True; break
                        norm_sq += torch.sum(chunk_t * chunk_t).item()
                        offset += read_params; del chunk_t
                if has_nan_inf:
                    ban_subnet(client_ip, "submitted NaN/Inf delta")
                    raise HTTPException(status_code=400, detail="Invalid delta (NaN/Inf)")
                delta_norm = math.sqrt(norm_sq)
            # Norm of what the client actually sent. Stripping below lowers `delta_norm`, and the
            # anti-abuse tripwire must still see the untruncated magnitude it was written against.
            submitted_norm = delta_norm
            if dense_deprecated and CLIENT_SPARSE_FRAC > 0:
                # Strip the dense delta to the sparse path's density before storing it, so every
                # delta in a pool carries the same scale (a full bf16 vector's norm is ~5.7x a
                # top-1/32 one, which would weight a dense peer 5.7x in the pool mean). It also
                # keeps 1.26 GB off the disk. Only bf16 can be stripped here: the temp file is
                # in the client's own format, and every real dense upload is bf16.
                stripped = (None if fmt != "bf16"
                            else _dense_delta_to_spk1(temp_delta_path, MODEL_SIZE, CLIENT_SPARSE_FRAC))
                if stripped is not None:
                    sparse_idx, sparse_vals = stripped
                    sparse_block = _encode_sparse_block(sparse_idx, sparse_vals, MODEL_SIZE)
                    delta_norm = float(sparse_vals.norm().item())
                    try: os.unlink(temp_delta_path)
                    except Exception: pass
                    temp_delta_path = None
                    log.info(f"📉 {client_key}: dense delta stripped to top-"
                             f"{CLIENT_SPARSE_FRAC:.5f} → {sparse_idx.numel():,} entries, "
                             f"‖δ‖={delta_norm:.2f}, {len(sparse_block) / 2**20:.1f} MB")
                else:
                    log.warning(f"⚠️ {client_key}: dense delta kept dense (fmt={fmt}, "
                                f"strip unavailable) — the pool mean will mix scales")
            engram_indices = None; engram_values = None
            if has_engram and engram_sparse_count > 0:
                idx_bytes_len = engram_sparse_count * 4
                idx_bytes = read_exact(dec_f, idx_bytes_len)
                if len(idx_bytes) < idx_bytes_len:
                    raise HTTPException(status_code=400, detail="Incomplete engram payload")
                engram_indices = np.frombuffer(bytearray(idx_bytes), dtype=np.uint32)
                del idx_bytes
                if np.any(engram_indices >= ENG_NUM_BUCKETS):
                    raise HTTPException(status_code=400, detail="Invalid engram index")
                if len(np.unique(engram_indices)) != len(engram_indices):
                    raise HTTPException(status_code=400, detail="Duplicate engram indices")
                # Stream & validate/clip engram rows to a temp file in bounded chunks (~25 MB fp32)
                # instead of holding raw bytes + bytearray + bf16 + fp32 (~2.8 GB per upload!).
                with tempfile.NamedTemporaryFile(delete=False, suffix=".engram", dir=str(WORK_TMP)) as tef:
                    temp_engram_path = tef.name
                dim = int(MODEL_CONFIG.get("engramDim", MODEL_CONFIG["dim"]))
                _lim = HARDEN["ENGRAM_ROW_NORM_MAX"]
                clipped_rows = 0
                done_rows = 0
                with open(temp_engram_path, "wb") as eng_out:
                    q4_row_bytes = _engram_q4_row_bytes(dim) if engram_codec == "q4" else 0
                    while done_rows < engram_sparse_count:
                        take = min(_ENGRAM_IO_ROWS, engram_sparse_count - done_rows)
                        if engram_codec == "q4":
                            chunk_len = take * q4_row_bytes
                            val_bytes = read_exact(dec_f, chunk_len)
                            if len(val_bytes) < chunk_len:
                                raise HTTPException(status_code=400, detail="Incomplete engram payload")
                            try:
                                ev32 = _decode_engram_q4_rows(val_bytes, take, dim)
                            except ValueError as e:
                                raise HTTPException(status_code=400, detail=f"Invalid engram q4 payload: {e}")
                            del val_bytes
                        else:
                            chunk_len = take * dim * bpp
                            val_bytes = read_exact(dec_f, chunk_len)
                            if len(val_bytes) < chunk_len:
                                raise HTTPException(status_code=400, detail="Incomplete engram payload")
                            val_buf = bytearray(val_bytes)
                            del val_bytes
                            if fmt == "fp16":
                                ev32 = torch.frombuffer(val_buf, dtype=torch.uint16).view(torch.float16).reshape(take, dim).float()
                            elif fmt == "fp32":
                                ev32 = torch.frombuffer(val_buf, dtype=torch.float32).reshape(take, dim).clone()
                            elif fmt == "fp8":
                                ev32 = torch.frombuffer(val_buf, dtype=torch.uint8).view(torch.float8_e4m3fn).reshape(take, dim).float()
                            else:
                                ev32 = torch.frombuffer(val_buf, dtype=torch.uint16).view(torch.bfloat16).reshape(take, dim).float()
                            del val_buf
                        if not bool(torch.isfinite(ev32).all()):
                            ban_subnet(client_ip, "NaN/Inf engram delta")
                            raise HTTPException(status_code=400, detail="Invalid engram delta (NaN/Inf)")
                        rn = ev32.norm(dim=1)
                        over = rn > _lim
                        if bool(over.any()):
                            clipped_rows += int(over.sum().item())
                            ev32.mul_(torch.clamp(_lim / rn.clamp_min(1e-12), max=1.0).unsqueeze(1))
                        eng_out.write(ev32.to(torch.bfloat16).contiguous().view(torch.uint16).numpy().tobytes())
                        del ev32, rn, over
                        done_rows += take
                if clipped_rows > 0:
                    log.warning(f"⚠️ {client_key}: clipping {clipped_rows} engram rows")
            task_id = body.get("taskId")
            task_meta = db["tasks"].get(task_id)
            if task_meta is None: raise HTTPException(status_code=404, detail="Task expired")
            if task_meta.get("round") != round_state["current_round"]:
                log.info(f"🚫 {client_key}: stale submission — task round {task_meta.get('round')}, current round {round_state['current_round']}")
                return _duplicate_response("stale_round", client_key)
            delta_schema = str(body.get("deltaSchema") or "").strip()
            if _projection_required() and delta_schema != "embproj1":
                log.warning(f"🚫 {client_key}: delta schema '{delta_schema or 'missing'}' after the "
                            f"projection anchor {_EMB_SHARED_AT} — refusing; the client must run 4.13+")
                raise HTTPException(status_code=426, detail={
                    "status": "update_required", "minVersion": "4.13",
                    "reason": "projection_required",
                    "message": "This delta has no embedding projection; update the client to 4.13+."})
            cc_used = bool(body.get("crossCheckUsed", False))
            cc_actual_seed = body.get("actualSeed")
            cc_actual_steps = body.get("actualSteps")
            cc_actual_bs = body.get("actualBatchSize")
            cc_actual_opt = (body.get("actualOptimizer") or "").lower()
            cc_solo_module = body.get("soloModule")
            cc_solo_modules = body.get("soloModules")
            cc_solo_split = body.get("soloSplit")
            # Which training rule produced this delta, and how many local steps
            # it took between synchronisations. Both are advisory: a delta is one
            # flat vector, so the server cannot prove them, only check the round
            # agrees (see solo_check.check_round_paradigms).
            cc_paradigm = (body.get("paradigm") or "backprop")
            try: cc_diloco_inner = int(body.get("dilocoInner") or 0)
            except (TypeError, ValueError): cc_diloco_inner = 0
            _PARADIGM_DECL[client_key] = {"submissionId": client_key,
                                         "paradigm": cc_paradigm,
                                         "dilocoInner": cc_diloco_inner}
            if str(cc_paradigm).strip().lower() != "backprop":
                log.info("🧠 %s: submitted a %s update (inner=%d); the merge path is "
                         "still the whole-model layout, so this is recorded not verified",
                         client_key, cc_paradigm, cc_diloco_inner)
            if cc_solo_module is not None:
                _SOLO_DECL[client_key] = {"submissionId": client_key,
                                          "soloModule": cc_solo_module,
                                          "soloModules": cc_solo_modules,
                                          "soloSplit": cc_solo_split}
            tgt_autocast = task_meta.get("targetAutocast")
            if tgt_autocast and tgt_autocast != "any" and cc_used:
                hw = client_hardware.get(client_key) or {}
                native_ac = (hw.get("autocast") or "any").lower()
                if native_ac in ("bf16", "fp32") and native_ac != tgt_autocast:
                    log.info(f"ℹ️ {client_key}: pool forced {tgt_autocast}, client native {native_ac}")
            # Pre-v2.7 clients don't report actualOptimizer, so an arriving
            # delta implies the client either honored targetOptimizer or the
            # v2.0+ client logic would have aborted the round. Record the
            # expected optimizer in the delta metadata for post-hoc analysis.
            tgt_opt_n = _norm_opt(task_meta.get("targetOptimizer"))
            if cc_actual_opt and tgt_opt_n not in ("any", "") and _norm_opt(cc_actual_opt) != tgt_opt_n:
                log.warning(f"⚠️ {client_key}: optimizer mismatch actual={_norm_opt(cc_actual_opt)} target={tgt_opt_n}")
            cc_matches_ticket = False
            if cc_used and CROSS_CHECK["ENABLED"]:
                tgt_steps = task_meta.get("targetLocalSteps")
                tgt_bs = task_meta.get("targetBatchSize")
                tgt_seed = task_meta.get("targetSeed")
                try:
                    cc_matches_ticket = (
                        tgt_steps is not None and cc_actual_steps is not None and int(cc_actual_steps) == int(tgt_steps)
                        and tgt_bs is not None and cc_actual_bs is not None and int(cc_actual_bs) == int(tgt_bs)
                        and tgt_seed is not None and cc_actual_seed is not None and int(cc_actual_seed) == int(tgt_seed)
                    )
                except (TypeError, ValueError): cc_matches_ticket = False
            if HARDEN["MIN_TRAIN_TIME_S"] > 0 and not cc_matches_ticket:
                t = task_tickets.get(client_key)
                if t and t.get("taskId") == task_id:
                    elapsed = time.time() - t["createdAt"]
                    if elapsed < HARDEN["MIN_TRAIN_TIME_S"]:
                        retry_after = int(HARDEN["MIN_TRAIN_TIME_S"] - elapsed) + 1
                        log.warning(f"🚫 {client_key}: submit after {elapsed:.0f}s < {HARDEN['MIN_TRAIN_TIME_S']}s")
                        raise HTTPException(status_code=429, detail=f"Minimum training time not met: {elapsed:.0f}s",
                            headers={"Retry-After": str(retry_after), "X-Status": "wait"})
            if HARDEN["MIN_SUBMIT_INTERVAL_S"] > 0 and not cc_matches_ticket:
                last = client_last_submit.get(client_key, 0)
                if last > 0:
                    since = time.time() - last
                    if since < HARDEN["MIN_SUBMIT_INTERVAL_S"]:
                        retry_after = int(HARDEN["MIN_SUBMIT_INTERVAL_S"] - since) + 1
                        raise HTTPException(status_code=429, detail=f"Minimum submit interval not met: {since:.0f}s",
                            headers={"Retry-After": str(retry_after), "X-Status": "wait"})
            shard_id_for_meta = task_meta.get("shardId")
            try: rank = int(body.get("loraRank", LORA_CONFIG["FULL_RANK"]) or LORA_CONFIG["FULL_RANK"])
            except Exception: rank = LORA_CONFIG["FULL_RANK"]
            if rank <= 0: rank = LORA_CONFIG["FULL_RANK"]
            try: local_steps = int(body.get("localSteps", 1) or 1)
            except Exception: local_steps = 1
            if local_steps <= 0: local_steps = 1
            local_steps = min(local_steps, HARDEN["MAX_LOCAL_STEPS"])
            # The token cap, merge weight and norm limit all grow with localSteps,
            # so never credit more steps than the task assigned.
            try: assigned_steps = int(task_meta.get("targetLocalSteps") or 0)
            except (TypeError, ValueError): assigned_steps = 0
            if 0 < assigned_steps < local_steps:
                log.warning(f"⚠️ {client_key}: localSteps {local_steps} clamped to assigned {assigned_steps}")
                local_steps = assigned_steps
            # A3: the client reports the optimizer steps it actually took (and its accum), so the
            # aggregate can be normalised by steps instead of by an assumed trajectory length.
            # Absent fields mean a legacy client; they are stored as absent, never guessed.
            try: opt_steps = int(body.get("optimizerSteps") or 0)
            except Exception: opt_steps = 0
            if opt_steps < 0: opt_steps = 0
            if opt_steps > local_steps: opt_steps = local_steps
            try: accum_steps = int(body.get("accum") or 0)
            except Exception: accum_steps = 0
            if accum_steps < 0: accum_steps = 0
            if accum_steps > HARDEN["MAX_LOCAL_STEPS"]: accum_steps = HARDEN["MAX_LOCAL_STEPS"]
            loss_raw = body.get("loss", (init_meta or {}).get("loss")); loss_float = None
            try:
                if loss_raw is not None:
                    loss_float = float(loss_raw)
                    if math.isnan(loss_float) or math.isinf(loss_float): loss_float = None
            except Exception: loss_float = None
            if loss_float is not None and not plausible_loss(loss_float):
                log.warning(f"🚫 {client_key}: implausible reported loss {loss_float}")
                PUB.event("implausible_loss", user=PUB.who(client_key), loss=loss_float)
                raise HTTPException(status_code=400, detail={"reason": "implausible_loss"})
            max_allowed = compute_max_allowed_norm(local_steps, rank)
            abs_max = max(FL_CONFIG["DELTA_NORM_ABSOLUTE_MAX"], max_allowed * 3)
            if submitted_norm > abs_max:
                ban_subnet(client_ip, f"delta norm {submitted_norm:.0f} > {abs_max:.0f}")
                raise HTTPException(status_code=400, detail=f"Delta too large ({submitted_norm:.2f})")
            ts = int(time.time() * 1000)
            safe_key = _safe_delta_key(client_key)
            final_delta_path = str(DELTA_TEMP_DIR / f"delta_{safe_key}_{ts}.bin")
            delta_metadata = {"nodeKey": client_key, "nodeIp": client_ip,
                "ticketId": ((init_meta or {}).get("ticketId") or body.get("ticketId")),
                "checksum": ((init_meta or {}).get("checksum") or body.get("checksum")),
                "deltaSchema": delta_schema,
                "delta_norm": delta_norm, "rank": rank, "loss": loss_float,
                "localSteps": local_steps, "tokensProcessed": _bounded_tokens(body, client_key, local_steps),
                **({"optimizerSteps": opt_steps, "accum": accum_steps} if opt_steps > 0 else {}),
                "normalized": False, "submittedAt": int(time.time() * 1000), "weightFormat": "bf16",
                "shardId": shard_id_for_meta, "taskId": task_id, "crossCheckUsed": cc_used,
                "actualSeed": cc_actual_seed, "actualSteps": cc_actual_steps,
                "actualBatchSize": cc_actual_bs, "actualOptimizer": cc_actual_opt,
                **({"soloModule": cc_solo_module, "soloModules": cc_solo_modules,
                    "soloSplit": cc_solo_split} if cc_solo_module is not None else {}),
                "paradigm": cc_paradigm, "dilocoInner": cc_diloco_inner,
                "expected_optimizer": _norm_opt(task_meta.get("targetOptimizer")),   # ← add this
                # A dense delta is aggregated like any other; this only records that it came in
                # on the deprecated transport, and how much of it survived the strip, so the log
                # and the round record can show it without re-reading the whole file.
                # `baseCodec` is set below by the sparse writer when the strip succeeded.
                **({"deprecated": "dense", "submittedNorm": round(submitted_norm, 4)}
                   if dense_deprecated else {}),
                **({"engramCodec": engram_codec} if (has_engram and engram_sparse_count > 0) else {}),
            }
            if sparse_block is not None:
                # The header is fully known at this point (norm, tokens, steps), so a sparse
                # delta is written exactly once: no temp expansion, no second copy.
                _scale = 1.0
                if delta_norm > max_allowed:
                    _scale = max_allowed / delta_norm
                    delta_metadata["normalized"] = True
                    delta_metadata["unclipped_norm"] = float(delta_norm)
                    delta_metadata["delta_norm"] = float(max_allowed)
                    log.warning(f"⚠️ {client_key}: sparse delta ‖δ‖={delta_norm:.1f} > "
                                f"{max_allowed:.1f}; rescaling entry values by {_scale:.4f}")
                    sparse_vals = sparse_vals.mul(_scale)
                    sparse_block = (spk3.clip(sparse_block, _scale) if USE_SPK3 else
                                    _encode_sparse_block(sparse_idx, sparse_vals, MODEL_SIZE))
                delta_metadata.update({"baseCodec": "sparse", "baseBytes": len(sparse_block),
                                       "baseCount": int(sparse_idx.numel())})
                with open(final_delta_path, 'wb') as out_f:
                    mb = json.dumps(delta_metadata).encode('utf-8')
                    out_f.write(struct.pack('<I', len(mb))); out_f.write(mb)
                    out_f.write(sparse_block)
                    _write_engram_tail_from_file(out_f, engram_indices, temp_engram_path, int(MODEL_CONFIG.get("engramDim", MODEL_CONFIG["dim"])), _scale)
                del sparse_block, sparse_idx, sparse_vals
            elif delta_norm > max_allowed:
                scale_factor = max_allowed / delta_norm
                delta_metadata["normalized"] = True
                delta_metadata["unclipped_norm"] = float(delta_norm)
                delta_metadata["delta_norm"] = float(max_allowed)
                with open(temp_delta_path, 'rb') as in_f, open(final_delta_path, 'wb') as out_f:
                    mb = json.dumps(delta_metadata).encode('utf-8')
                    out_f.write(struct.pack('<I', len(mb))); out_f.write(mb)
                    offset = 0
                    while offset < MODEL_SIZE:
                        rp = min(10_000_000, MODEL_SIZE - offset)
                        cb = in_f.read(rp * bpp)
                        if not cb or len(cb) < rp * bpp: raise HTTPException(status_code=400, detail="Incomplete delta during normalization")
                        ct = _decode_delta_chunk(bytearray(cb), fmt); ct.mul_(scale_factor)
                        out_f.write(_encode_float32_to_bf16_bytes(ct)); offset += rp; del ct
                    _write_engram_tail_from_file(out_f, engram_indices, temp_engram_path, int(MODEL_CONFIG.get("engramDim", MODEL_CONFIG["dim"])), scale_factor)
            else:
                with open(temp_delta_path, 'rb') as in_f, open(final_delta_path, 'wb') as out_f:
                    mb = json.dumps(delta_metadata).encode('utf-8')
                    out_f.write(struct.pack('<I', len(mb))); out_f.write(mb)
                    offset = 0
                    while offset < MODEL_SIZE:
                        rp = min(10_000_000, MODEL_SIZE - offset)
                        cb = in_f.read(rp * bpp)
                        if not cb or len(cb) < rp * bpp: raise HTTPException(status_code=400, detail="Incomplete delta during copy")
                        if fmt == "bf16": out_f.write(cb)
                        else:
                            ct = _decode_delta_chunk(bytearray(cb), fmt)
                            out_f.write(_encode_float32_to_bf16_bytes(ct)); del ct
                        offset += rp
                    _write_engram_tail_from_file(out_f, engram_indices, temp_engram_path, int(MODEL_CONFIG.get("engramDim", MODEL_CONFIG["dim"])))
            if temp_engram_path and os.path.exists(temp_engram_path):
                try: os.unlink(temp_engram_path)
                except Exception: pass
            temp_engram_path = None
            if temp_delta_path and os.path.exists(temp_delta_path): os.unlink(temp_delta_path)
            temp_delta_path = None
            submitted_path = None
            pool_for_completion = None
            with pool_lock:
                if round_state.get("is_aggregating", False):
                    log.warning(f"🚫 {client_key}: round ended during upload; discarding")
                    return _duplicate_response("round_ended_during_upload", client_key)
                _q = _check_submission_quota(client_key, client_ip)
                if _q:
                    log.warning(f"🚫 {client_key} over quota ({_q}); discarded")
                    return _duplicate_response(_q, client_key)
                pool_id = task_meta.get("poolId")
                pool = pools.get(pool_id) if pool_id else None
                if not pool or pool["status"] != "training":
                    log.warning(f"🚫 {client_key}: pool {pool_id} missing/not training")
                    return _duplicate_response("pool_gone", client_key)

                # NEW: the submitter must be one of the clients the server
                # itself placed in this pool. Closes the "fill remaining
                # delta slots from outside" attack even if an attacker gets
                # past submit_init via a stale uploadId or direct /fl/submit.
                if client_key not in pool["clients"]:
                    log.warning(f"🚫 {client_key}: not a member of pool {pool_id} — rejecting submission")
                    return _duplicate_response("not_pool_member", client_key)

                if client_key in pool["deltas"]:
                    log.warning(f"🚫 {client_key}: already submitted to {pool_id}")
                    return _duplicate_response("already_submitted", client_key)
                _count_submission(client_key, client_ip, task_id)
                pool["deltas"][client_key] = final_delta_path
                pool.setdefault("submitted_at", {})[client_key] = time.time()
                _persist_submission(pool, client_key, final_delta_path, delta_metadata,
                                    user_uuid=((get_current_user(request) or {}).get("uuid")))
                submitted_path = final_delta_path
                final_delta_path = None
                client_pool_map.pop(client_key, None)
                entry = round_state["participating_clients"].get(client_key)
                if entry is None:
                    round_state["participating_clients"][client_key] = {
                        "joined": time.time(), "submitted": True, "ultimatum_sent": False, "poolId": pool_id}
                else:
                    entry["submitted"] = True; entry["ultimatum_sent"] = False; entry["poolId"] = pool_id
                n_sub = len(pool["deltas"]); n_need = len(pool["clients"])
                log.info(f"📥 {client_key} → pool {pool_id} ({n_sub}/{n_need}, chunk={pool['chunk_idx']}, "
                         f"norm={delta_norm:.2f}, cc={cc_used}, "
                         f"tgt_opt={_norm_opt(task_meta.get('targetOptimizer'))}, "
                         f"tokens={delta_metadata['tokensProcessed']:,})")
                PUB.event("submission", user=PUB.who(client_key), workIds=delta_metadata["tokensProcessed"],
                          pool=pool_id, filled=f"{n_sub}/{n_need}", cross_check=bool(cc_used))
                if _maybe_complete_pool(pool): pool_for_completion = pool
                client_last_submit[client_key] = time.time()
            _crt_done = globals().get("CANARY_RT")
            if _crt_done is not None:
                _crt_done.registry.clear_canonical_hold(client_key)
            if pool_for_completion is not None: _spawn_pool_completion(pool_for_completion)
            with stats_lock:
                global_stats["totalTokens"] += delta_metadata["tokensProcessed"]
                global_stats["totalSteps"] += local_steps
                if loss_float is not None and loss_float > 0:
                    global_stats["lastLoss"] = loss_float
                    global_stats["lossHistory"].append(loss_float)
                    global_stats["lossHistory"] = global_stats["lossHistory"][-100:]
                lora_stats["total_submissions"] += 1
                lora_stats["rank_distribution"][str(rank)] = lora_stats["rank_distribution"].get(str(rank), 0) + 1
                lora_stats["last_update"] = datetime.now(timezone.utc).isoformat()
            auth_user = get_current_user(request)
            if auth_user:
                with users_lock:
                    ur = users_db["users"].get(auth_user["uuid"])
                    if ur:
                        ur["stats"]["totalTokens"] = ur["stats"].get("totalTokens", 0) + delta_metadata["tokensProcessed"]
                        ur["stats"]["totalSteps"] = ur["stats"].get("totalSteps", 0) + local_steps
                        _credit_daily(ur["stats"], delta_metadata["tokensProcessed"], local_steps)
                        save_users_db()
            with _commit_lock:
                # The crash-recovery record only; the display files (status.json,
                # leaderboard.json, public log) are debounced by the status writer, so a
                # submission's latency no longer scales with the size of users.json.
                save_global_state()
            _mark_status_dirty()
            return {"status": "success", "globalStep": global_step, "normalized": delta_metadata["normalized"],
                "round": round_state["current_round"], "loss": loss_float, "savedPath": submitted_path}
    finally:
        for p in (temp_delta_path, temp_engram_path, final_delta_path):
            if p and os.path.exists(p):
                try: os.unlink(p)
                except Exception: pass

# ============ HARDENING HELPERS ============
def _free_disk_bytes() -> int:
    try: return shutil.disk_usage(str(CHECKPOINT_DIR)).free
    except Exception: return 1 << 60
# Direct uploads in flight per sender (account id, or address for anonymous peers). Only touched
# from submit_delta on the event loop, so it needs no lock.
_DIRECT_UPLOADS: Dict[str, int] = {}

def _take_direct_upload_slot(sender: str) -> bool:
    cap = HARDEN["DIRECT_UPLOADS_PER_SENDER"]
    n = _DIRECT_UPLOADS.get(sender, 0)
    if cap > 0 and n >= cap: return False
    _DIRECT_UPLOADS[sender] = n + 1
    return True

def _give_direct_upload_slot(sender: str) -> None:
    n = _DIRECT_UPLOADS.get(sender, 0) - 1
    if n > 0: _DIRECT_UPLOADS[sender] = n
    else: _DIRECT_UPLOADS.pop(sender, None)

def _check_upload_capacity():
    if _free_disk_bytes() < HARDEN["MIN_FREE_DISK_UPLOAD_BYTES"]:
        raise HTTPException(status_code=503, detail="Storage full, try later", headers={"Retry-After": "600"})
def _check_upload_admission(total_bytes: int = 0):
    """Called before an upload is accepted. With 20 clients finishing together, unbounded uploads each hold
    ~3x their size on disk (chunks + assembled file + decompressed copy) and filled the disk."""
    now = time.time()
    with uploads_lock:
        n_open = sum(1 for u in _active_uploads.values()
                     if u.get("status") == "finalizing" or (u.get("status") == "open" and now - u.get("last_activity", 0) < 600))
    cap = HARDEN["MAX_OPEN_UPLOADS"]
    if cap > 0 and n_open >= cap:
        raise HTTPException(status_code=503, detail="Upload queue full, retry shortly",
                            headers={"Retry-After": "90", "X-Status": "wait"})
    need = HARDEN["MIN_FREE_DISK_UPLOAD_BYTES"] + 2 * max(0, int(total_bytes or 0))   # floor + room for this one upload only
    if _free_disk_bytes() < need:
        raise HTTPException(status_code=503, detail="Storage low, try later", headers={"Retry-After": "300", "X-Status": "wait"})

def _pending_cap_reached() -> bool:
    cap = HARDEN["MAX_PENDING_DELTAS"]
    return cap > 0 and len(round_state["pending_deltas"]) >= cap
def _check_submission_quota(client_key: str, client_ip: str) -> Optional[str]:
    rnd = round_state["current_round"]
    lc, ls = HARDEN["MAX_SUBMISSIONS_PER_CLIENT_ROUND"], HARDEN["MAX_SUBMISSIONS_PER_SUBNET_ROUND"]
    if lc > 0 and submit_counts_client.get((rnd, client_key), 0) >= lc: return "client_round_limit"
    if ls > 0 and submit_counts_subnet.get((rnd, get_subnet(client_ip)), 0) >= ls: return "subnet_round_limit"
    return None
def _count_submission(client_key: str, client_ip: str, task_id: Optional[str]):
    rnd = round_state["current_round"]
    submit_counts_client[(rnd, client_key)] = submit_counts_client.get((rnd, client_key), 0) + 1
    sn = (rnd, get_subnet(client_ip)); submit_counts_subnet[sn] = submit_counts_subnet.get(sn, 0) + 1
    if len(submit_counts_client) > 5000:
        for d in (submit_counts_client, submit_counts_subnet):
            for k in [k for k in d if k[0] < rnd]: del d[k]
    t = task_tickets.get(client_key)
    if t and t.get("taskId") == task_id:
        task_tickets.pop(client_key, None)
        _persist_ticket_consumed(client_key, task_id)
def _duplicate_response(reason: str, client_key: str = "") -> dict:
    """A refusal that answers HTTP 200 {"status": "success"} — the peer believes it worked.

    That is deliberate (the client must not retry a delta the coordinator will never take),
    but it made these drops invisible: `not_pool_member`, `pool_gone`, `stale_round` and the
    quota limits left no trace anywhere.  They are counted in the same ledger as the HTTP
    refusals, so /fl/round_status shows work that was silently thrown away.
    """
    if client_key:
        try:
            with _REFUSED_LOCK:
                key = f"duplicate|{reason}"
                n = _REFUSED.get(key, 0) + 1
                _REFUSED[key] = n
            if n == 1 or n % 25 == 0:
                PUB.event("duplicate", reason=reason, n=n, user=PUB.who(client_key))
        except Exception:
            pass
    return {"status": "success", "duplicate": True, "reason": reason, "globalStep": global_step,
            "normalized": False, "round": round_state["current_round"], "loss": None, "savedPath": None}
def _already_submitted(client_key: str, task_id: Optional[str]) -> bool:
    """True when this client's delta for the task is already stored in its pool.

    A submit whose response was lost (proxy 524/502 after the coordinator had
    accepted the delta) is retried with the same, now-consumed ticket. Answering
    from the pool turns that retry into a replay of the landed outcome instead
    of a ticket_consumed 403 the client reports as a lost round.
    """
    if not client_key or not task_id: return False
    _crt = globals().get("CANARY_RT")
    if _crt is not None and CANARY_POLICY.is_canary_task_id(task_id):
        return _crt.is_task_completed(client_key, str(task_id))
    _tm = db["tasks"].get(task_id) if isinstance(db, dict) else None
    _pool_id = _tm.get("poolId") if _tm else None
    _pool = pools.get(_pool_id) if _pool_id else None
    if _pool and client_key in _pool.get("deltas", {}): return True
    # The pool row is popped as soon as the pool completes — often before a
    # lost-response retry arrives (and the retrying client is usually the last
    # member, whose submit completed the pool). The participating-clients
    # record and the ORCH submission log survive the pop within the round.
    _pc = round_state.get("participating_clients") if isinstance(round_state, dict) else None
    _entry = _pc.get(client_key) if isinstance(_pc, dict) else None
    if _entry and _entry.get("submitted") and (not _pool_id or _entry.get("poolId") == _pool_id): return True
    if ORCH is not None and _pool_id:
        try:
            return any(s.client_key == client_key
                       for s in ORCH.submission.load_submissions(pool_id=_pool_id))
        except Exception:
            return False
    return False

def _issue_ticket(client_key: str, task_id: str):
    with shard_lock:
        t = task_tickets.get(client_key)
        if (t and t.get("taskId") == task_id
                and t.get("expiresAt", float("inf")) > time.time()): return
        task_tickets[client_key] = {"taskId": task_id, "createdAt": time.time(), "round": round_state["current_round"]}
        _persist_ticket(client_key, task_id, pools.get(client_pool_map.get(client_key, "")))
        if len(task_tickets) > 20000:
            for k in sorted(task_tickets, key=lambda k: task_tickets[k]["createdAt"])[:5000]:
                task_tickets.pop(k, None)
def _bounded_tokens(body: dict, client_key: str, local_steps: int) -> int:
    try: claimed = max(0, int(body.get("tokensProcessed", 0) or 0))
    except Exception: claimed = 0
    t = task_tickets.get(client_key)
    if t and t.get("taskId") == body.get("taskId"):
        age = max(1.0, time.time() - t["createdAt"])
    else:
        if HARDEN["REQUIRE_TASK_TICKET"]: raise HTTPException(status_code=403, detail="No task issued to this client")
        age = ROUND_CONFIG["MAX_ROUND_HOURS"] * 3600.0
    cap = int(min(local_steps * HARDEN["MAX_TOKENS_PER_STEP"], age * HARDEN["MAX_TOKENS_PER_SEC"]))
    if claimed > cap:
        log.warning(f"⚠️ {client_key}: tokens {claimed:,} clamped to {cap:,}")
        claimed = cap
    return claimed
def _guarded_process(path: str, client_ip: str, client_key: str, request: Request, init_meta: Optional[dict],
                     slot_wait_s: Optional[float] = None):
    # Fail fast when no slot is free instead of queueing inside the request: a
    # proxied submit is cut by the proxy timeout (~100s, HTTP 524) long before
    # the old 800s wait expired, while the queued work then ran anyway and
    # consumed the ticket the client had written off. A 503 + Retry-After lets
    # the client wait outside the request (chunked finalize is resumable).
    wait_s = HARDEN["UPLOAD_SLOT_WAIT_S"] if slot_wait_s is None else slot_wait_s
    try: wait_s = max(1.0, float(wait_s))
    except Exception: wait_s = float(HARDEN["UPLOAD_SLOT_WAIT_S"])
    if not upload_slots.acquire(timeout=wait_s):
        raise HTTPException(status_code=503, detail="Server busy", headers={"Retry-After": "120"})
    try: return process_compressed_payload(path, client_ip, client_key, request, init_meta)
    finally: upload_slots.release()
def _stream_f32_file(path, n_params: int, fmt: str, piece: int = 10_000_000):
    enc = float32_to_fp8_array if fmt == "fp8" else float32_to_fp16_array if fmt == "fp16" else float32_to_bf16_array
    with open(path, "rb") as f:
        left = n_params
        while left > 0:
            a = np.fromfile(f, dtype=np.float32, count=min(piece, left))
            if a.size == 0: break
            left -= a.size
            yield enc(a).tobytes()
def _log_hardening_summary():
    log.info("🛡️ Hardening: proxies=%s | quota client/subnet=%s/%s | krum f=%s ram=%dMB | "
             "slots=%s | loss=%s | cross-check=%s" % (
        [str(n) for n in HARDEN["TRUSTED_PROXY_NETS"]] or "NONE (headers ignored)",
        HARDEN["MAX_SUBMISSIONS_PER_CLIENT_ROUND"], HARDEN["MAX_SUBMISSIONS_PER_SUBNET_ROUND"],
        HARDEN["KRUM_F"], HARDEN["KRUM_RAM_BYTES"] // (1024 * 1024),
        HARDEN["MAX_CONCURRENT_UPLOADS"], HARDEN["LOSS_CHECK_MODE"],
        "ON" if CROSS_CHECK["ENABLED"] else "OFF"))
    if not HARDEN["TRUSTED_PROXY_NETS"]: log.warning("⚠️ CROWDGPT_TRUSTED_PROXIES is empty: forwarding headers are ignored and every client is identified by its socket address.")
def _log_cross_check_summary():
    if not CROSS_CHECK["ENABLED"]: log.info(f"🔍 Cross-check: DISABLED"); return
    log.info(f"🔍 Cross-check: ENABLED — pool={MATCHMAKING['POOL_SIZE']} (MANDATORY)")
    log.info(f"   → targetBatchSize={CROSS_CHECK['TARGET_BATCH_SIZE']} targetLocalSteps={CROSS_CHECK['TARGET_LOCAL_STEPS']}")
    log.info(f"   → accum={CROSS_CHECK['TARGET_ACCUM_STEPS']} (mainline), derived steps={_round_ref_steps(CROSS_CHECK.get('TARGET_LOCAL_STEPS')) or 'legacy'}")
    log.info(f"   → targetOptimizer={CROSS_CHECK['TARGET_OPTIMIZER']} targetLr={CROSS_CHECK['TARGET_LR']:g} targetWarmupSteps={CROSS_CHECK['TARGET_WARMUP_STEPS']}")
    log.info(f"   → distance threshold={CROSS_CHECK['DISTANCE_THRESHOLD_RATIO']}x (2% absolute floor)")
    log.info(f"   → ban at {CROSS_CHECK['BAN_THRESHOLD']} subnet strikes")
    log.info(f"   → BACKEND exact; OPTIM normalize(adamw32→adamw_fp32, adamw8bit) + wildcard; OPTIM mix fp32/8bit allowed")
    log.info(f"   → ASYMMETRIC autocast: FP32 pools accept any client (forced fp32), BF16 pools accept bf16 only")
    log.info(f"   → POOL OPTIMIZER: weakest-link (any fp32-only member → whole pool trains fp32)")
    log.info(f"   → POOL AUTOCAST: same-cc → bf16; mixed-cc → fp32")
    log.info(f"   → SOLO RE-MATCHING: solo forming pools re-scanned on every poll (v2.3)")
    log.info(f"   → solo BF16 pools dissolve after {MATCHMAKING['BF16_SOLO_DISSOLVE_S']}s")
    log.info(f"   → solo FP32 pools dissolve after {MATCHMAKING['FP32_SOLO_DISSOLVE_S']}s")

def process_compressed_payload(compressed_path: str, client_ip: str, client_key: str, request: Request, init_meta: Optional[dict] = None):
    temp_decompressed = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".dec") as dec_file:
            temp_decompressed = dec_file.name
        dec_size = 0
        with open(compressed_path, 'rb') as f:
            magic = f.read(2); f.seek(0)
            with open(temp_decompressed, 'wb') as dec:
                if len(magic) >= 2 and magic[0] == 0x1f and magic[1] == 0x8b:
                    with gzip.open(f, 'rb') as gz:
                        while True:
                            chunk = gz.read(1024 * 1024)
                            if not chunk: break
                            dec_size += len(chunk)
                            if dec_size > MAX_DECOMPRESSED_BYTES:
                                raise HTTPException(status_code=413, detail="Decompressed payload too large")
                            dec.write(chunk)
                else:
                    while True:
                        chunk = f.read(1024 * 1024)
                        if not chunk: break
                        dec_size += len(chunk)
                        if dec_size > MAX_DECOMPRESSED_BYTES:
                            raise HTTPException(status_code=413, detail="Payload too large")
                        dec.write(chunk)
        return process_decompressed_payload(temp_decompressed, client_ip, client_key, request, init_meta)
    finally:
        if temp_decompressed and os.path.exists(temp_decompressed):
            try: os.unlink(temp_decompressed)
            except Exception: pass

# ============ CROSS-CHECK COHORT ============
_REPLAY = {"evaluate": None, "base_loss": None, "margin": None,
           "base_windows": None, "bf16_band": 0.0}
# DiLoCo's carried gradient: momentum * (grad_t - grad_{t-1}) needs grad_{t-1},
# and the server never materialises a mean, so it keeps sum(eff * delta) here.
_OUTER = {"grad": None, "momentum": None, "rounds": 0}


# Aggregator anchoring: the one participant that holds the whole model can take an
# ordinary gradient step on the true terminal loss every N rounds, which is what
# a MOSAIC slice can never do (it only ever sees a local surrogate). The step
# itself is supplied by the deployment -- only it knows where the data and the
# optimizer live -- so this holds a callable, not a training loop.
_ANCHOR = {"step": None, "every": 0, "rounds": 0, "lastLoss": None}


def anchor_every() -> int:
    """Anchor cadence for this round: ``CROWDGPT_ANCHOR_EVERY`` wins over the API."""
    return _resolve_anchor_every(os.getenv("CROWDGPT_ANCHOR_EVERY"), default=_ANCHOR["every"])


def set_anchor_step(step_fn=None, *, every: int = 0):
    """Register the aggregator's full-model step, and how often to take it.

    ``step_fn()`` must take one gradient step of the *whole* model on the true
    terminal loss and return the loss it saw. It is called by
    ``apply_round_aggregation`` after the round's deltas are merged and the norm
    sanity check has passed, so the anchored weights are what the next round
    starts from. Anchoring is off by default (``every=0``), which is exactly the
    behaviour every deployment had before this existed.
    """
    _ANCHOR["step"] = step_fn
    _ANCHOR["every"] = _resolve_anchor_every(every)
    state = anchor_state_now()
    if state["level"] == "misconfigured":
        log.error("🚨 ANCHOR MISCONFIGURED — %s", state["warning"])
    elif state["level"] == "ok":
        log.info("⚓ Aggregator anchoring: one full-model step every %d round(s)", state["every"])
    else:
        log.info("Aggregator anchoring disabled (no cadence configured)")
    return state


def anchor_state_now() -> dict:
    """Machine-readable anchor state, for the round status and the pool log."""
    return _anchor_state(every=anchor_every(), has_step=_ANCHOR["step"] is not None,
                         rounds=_ANCHOR["rounds"], last_loss=_ANCHOR["lastLoss"])


def outer_momentum() -> float:
    """Configured outer momentum for the round, re-read each time.

    ``CROWDGPT_OUTER_MOMENTUM`` is the DiLoCo beta (default 0.5, overridable via the
    ``CROWDGPT_OUTER_MOMENTUM`` environment variable unless a promoted Canary override is active).
    The buffer below is a disk memmap so the carried gradient survives a restart under the same
    schedule, and auto-zeros whenever ``momentum``, ``TARGET_LR``, or ``ONLINE_STEP_TOKENS`` changes.
    """
    if globals().get("_CANONICAL_OVERRIDE_ACTIVE"):
        return _resolve_outer_momentum(CROWDGPT_OUTER_MOMENTUM)
    raw = os.getenv("CROWDGPT_OUTER_MOMENTUM")
    return _resolve_outer_momentum(raw if (raw is not None and raw != "") else CROWDGPT_OUTER_MOMENTUM)


def outer_mla_alpha() -> float:
    """Configured trunk-only Momentum Lookahead (MLA) factor ``alpha`` in ``[0.0, 2.0]``."""
    if globals().get("_CANONICAL_OVERRIDE_ACTIVE"):
        return _resolve_outer_mla_alpha(CROWDGPT_OUTER_MLA_ALPHA)
    raw = os.getenv("CROWDGPT_OUTER_MLA_ALPHA")
    return _resolve_outer_mla_alpha(raw if (raw is not None and raw != "") else CROWDGPT_OUTER_MLA_ALPHA)


def wte_outer_momentum() -> float:
    """Outer momentum for the leading ``wte`` embedding slice.

    Defaults to ``CROWDGPT_WTE_OUTER_MOMENTUM`` (0.0). Set env ``CROWDGPT_WTE_OUTER_MOMENTUM``
    to ``"inherit"`` (or ``"same"``) to match the trunk ``outer_momentum()``.
    """
    if globals().get("_CANONICAL_OVERRIDE_ACTIVE"):
        return _resolve_outer_momentum(CROWDGPT_WTE_OUTER_MOMENTUM)
    raw = os.getenv("CROWDGPT_WTE_OUTER_MOMENTUM")
    if raw is not None and raw.strip().lower() in ("inherit", "same"):
        return outer_momentum()
    return _resolve_outer_momentum(raw if (raw is not None and raw != "") else CROWDGPT_WTE_OUTER_MOMENTUM)


def _wte_param_slice_end() -> int:
    """End offset of the leading tied ``wte`` table inside the flat base parameter vector.

    Returns 0 when ``MODEL_SIZE <= vocabSize * dim`` (e.g. tiny synthetic unit-test models)
    so decoupled ``wte`` momentum only activates on real full-model layouts.
    """
    try:
        n_wte = int(MODEL_CONFIG.get("vocabSize", 0)) * int(MODEL_CONFIG.get("dim", 0))
    except Exception:
        return 0
    return n_wte if (0 < n_wte < MODEL_SIZE) else 0


def _scatter_base_delta_decoupled(weights: torch.Tensor, grad_buf: torch.Tensor, df,
                                  eff: float, oscale: dict, wte_oscale: dict,
                                  wte_end: int, wte_mom: float) -> None:
    """Stream-scatter one base delta with decoupled outer momentum on ``[:wte_end]`` vs ``[wte_end:]``."""
    w_wte = wte_oscale["weight"] * eff
    b_wte = (wte_oscale["buffer"] * eff) if wte_mom > 0.0 else 0.0
    w_tr = oscale["weight"] * eff
    b_tr = (oscale["buffer"] * eff) if oscale.get("decay", 0.0) > 0.0 else 0.0
    if getattr(df, "base_codec", "dense") == "sparse":
        with open(df.path, "rb") as f:
            f.seek(df.base_offset)
            raw = f.read(df.base_bytes)
        if len(raw) != df.base_bytes:
            raise ValueError("short base delta")
        idx, vals = _parse_sparse_block(raw, df.model_size)
        if idx.numel() == 0:
            return
        if idx.numel() == 1 or bool((idx[1:] >= idx[:-1]).all()):
            split = int(torch.searchsorted(idx, wte_end, right=False).item())
            idx_w, vals_w = idx[:split], vals[:split]
            idx_t, vals_t = idx[split:], vals[split:]
        else:
            mask = idx < wte_end
            idx_w, vals_w = idx[mask], vals[mask]
            idx_t, vals_t = idx[~mask], vals[~mask]
        if idx_w.numel():
            weights[:df.model_size].index_add_(0, idx_w, vals_w * w_wte)
            if b_wte != 0.0:
                grad_buf[:df.model_size].index_add_(0, idx_w, vals_w * b_wte)
        if idx_t.numel():
            weights[:df.model_size].index_add_(0, idx_t, vals_t * w_tr)
            if b_tr != 0.0:
                grad_buf[:df.model_size].index_add_(0, idx_t, vals_t * b_tr)
        return
    # Dense fallback: stream in bounded 4M-param chunks (~16 MB fp32)
    chunk_params = 4_000_000
    with open(df.path, "rb") as f:
        f.seek(df.base_offset)
        off = 0
        while off < df.model_size:
            cnt = min(chunk_params, df.model_size - off)
            raw = f.read(cnt * 2)
            if len(raw) < cnt * 2:
                raise ValueError("short base delta")
            arr = torch.from_numpy(np.frombuffer(raw, dtype=np.int16).copy()).view(torch.bfloat16).to(torch.float32)
            end = off + cnt
            if end <= wte_end:
                weights[off:end].add_(arr, alpha=w_wte)
                if b_wte != 0.0:
                    grad_buf[off:end].add_(arr, alpha=b_wte)
            elif off >= wte_end:
                weights[off:end].add_(arr, alpha=w_tr)
                if b_tr != 0.0:
                    grad_buf[off:end].add_(arr, alpha=b_tr)
            else:
                cut = wte_end - off
                weights[off:wte_end].add_(arr[:cut], alpha=w_wte)
                if b_wte != 0.0:
                    grad_buf[off:wte_end].add_(arr[:cut], alpha=b_wte)
                weights[wte_end:end].add_(arr[cut:], alpha=w_tr)
                if b_tr != 0.0:
                    grad_buf[wte_end:end].add_(arr[cut:], alpha=b_tr)
            off = end


_AGG_BAND_PARAMS = 4_194_304   # 16 MB fp32 band = 64 x 65536 (exact SPK2 chunk multiple)


def _apply_base_deltas_banded(weights: torch.Tensor, grad_buf: Optional[torch.Tensor],
                              validated: list, model_size: int, lr: float, wd: float,
                              applied_pw: float, mom: float, wte_mom: float, wte_end: int,
                              oscale: Optional[dict], wte_oscale: Optional[dict],
                              lock=None, band_params: int = _AGG_BAND_PARAMS,
                              mla_prev_buf: Optional[torch.Tensor] = None,
                              mla_alpha: float = 0.0,
                              mla_has_prev: bool = False,
                              mla_next_buf: Optional[torch.Tensor] = None,
                              mla_status: Optional[dict] = None):
    """Fused single-pass sequential band aggregation of all validated base deltas.

    Accumulates all deltas in a batch into one reusable 16 MB fp32 band buffer outside
    ``weights_lock``, optionally applies trunk-only Momentum Lookahead
    (``d_eff = d + alpha * (d - d_prev)`` on ``[wte_end:]``), then touches
    ``global_weights[b0:b1]`` and disk-backed ``grad_buf[b0:b1]`` once sequentially
    (fusing pre-norm, momentum carry/decay, weight decay, update, and post-norm).

    When ``mla_next_buf`` is supplied, updated normalized trunk deltas are written to
    the staging buffer rather than mutating ``mla_prev_buf`` in place, so a failed
    post-step norm sanity check never corrupts the previous step's MLA state.
    """
    decoupled_wte = (grad_buf is not None and wte_end > 0 and abs(wte_mom - mom) > 1e-9)
    mla_out_buf = mla_next_buf if mla_next_buf is not None else mla_prev_buf
    mla_requested = (mla_out_buf is not None and float(mla_alpha) > 0.0)
    wd_scale = (1.0 - lr * wd * applied_pw) if wd > 0.0 else 1.0
    if grad_buf is not None:
        if not decoupled_wte and "decay" not in oscale:
            log.error("⚠️ outer_step.streaming_scales() missing 'decay' key — deploy the matching outer_step.py! Falling back to zeroing grad_buf.")
        elif decoupled_wte:
            if mom > 0.0 and "decay" not in oscale:
                log.error("⚠️ outer_step.streaming_scales() missing 'decay' key — deploy the matching outer_step.py! Falling back to zeroing grad_buf.")
            if wte_mom > 0.0 and "decay" not in wte_oscale:
                log.error("⚠️ outer_step.streaming_scales() missing 'decay' key — deploy the matching outer_step.py! Falling back to zeroing grad_buf.")

    active_readers = []
    engram_specs = []
    total_applied = 0
    total_tokens = 0
    active_pw = 0.0
    if isinstance(mla_status, dict):
        mla_status["wrote"] = False
    try:
        for pool_id, path, weight, df, eff, pw in validated:
            try:
                if weight > 0:
                    reader = _open_base_delta_band_reader(df)
                    active_readers.append((reader, eff, pool_id, path, float(pw) * float(weight)))
                    engram_specs.append((path, df, weight, eff))
                    active_pw += float(pw) * float(weight)
                total_applied += 1
                total_tokens += df.tokens
            except Exception as e:
                log.error(f"Failed to open band reader for {path} (pool {pool_id}): {e}")
                import traceback; traceback.print_exc()

        use_mla = (mla_requested and bool(active_readers) and active_pw > 0.0)
        mla_skip_wte = (use_mla and wte_end > 0 and wte_mom <= 0.0)

        bands = []
        step = max(1, int(band_params))
        split_wte = decoupled_wte or mla_skip_wte
        for b0 in range(0, model_size, step):
            b1 = min(model_size, b0 + step)
            if split_wte and b0 < wte_end < b1:
                bands.append((b0, wte_end))
                bands.append((wte_end, b1))
            else:
                bands.append((b0, b1))

        max_band = max((b1 - b0 for b0, b1 in bands), default=0)
        acc_full = torch.empty(max_band, dtype=torch.float32) if max_band > 0 else torch.empty(0, dtype=torch.float32)
        mla_cur_full = torch.empty(max_band, dtype=torch.float32) if (use_mla and max_band > 0) else None
        pre_norm_sq = 0.0
        norm_sq = 0.0
        wte_was_zeroed = bool(_OUTER.get("wte_zeroed"))
        inv_pw = (1.0 / active_pw) if use_mla else 0.0
        a_mla = float(mla_alpha) if use_mla else 0.0
        mla_wrote_any = False
        mla_had_reader_failure = False

        for b0, b1 in bands:
            cnt = b1 - b0
            acc = acc_full[:cnt]
            acc.zero_()
            if active_readers:
                failed = None
                for i_r, (reader, eff, pool_id, path, _rpw) in enumerate(active_readers):
                    try:
                        reader.accumulate_band(b0, b1, acc, eff)
                    except Exception as e:
                        log.error(f"Failed to accumulate band [{b0}:{b1}] for {path} (pool {pool_id}): {e}")
                        try:
                            reader.close()
                        except Exception:
                            pass
                        if failed is None:
                            failed = set()
                        failed.add(i_r)
                if failed is not None:
                    active_readers = [r for i_r, r in enumerate(active_readers) if i_r not in failed]
                    active_pw = sum(r[4] for r in active_readers)
                    inv_pw = (1.0 / active_pw) if active_pw > 0.0 else 0.0
                    mla_had_reader_failure = True

            if use_mla and not (mla_skip_wte and b1 <= wte_end):
                if active_readers and active_pw > 0.0:
                    d_bar = mla_cur_full[:cnt]
                    torch.mul(acc, inv_pw, out=d_bar)
                    if mla_has_prev and mla_prev_buf is not None:
                        acc.mul_(1.0 + a_mla).add_(mla_prev_buf[b0:b1], alpha=-(a_mla * active_pw))
                    mla_out_buf[b0:b1].copy_(d_bar)
                    mla_wrote_any = True

            if grad_buf is None:
                has_mom = False; carry = 0.0; decay = 0.0; w_scale = lr; b_scale = 0.0; zero_g = False
            elif not decoupled_wte:
                has_decay = ("decay" in oscale)
                has_mom = True; carry = oscale["carry"]
                decay = oscale["decay"] if has_decay else 0.0
                w_scale = oscale["weight"]; b_scale = oscale["buffer"]; zero_g = not has_decay
            elif b1 <= wte_end:
                if wte_mom > 0.0:
                    has_decay = ("decay" in wte_oscale)
                    has_mom = True; carry = wte_oscale["carry"]
                    decay = wte_oscale["decay"] if has_decay else 0.0
                    w_scale = wte_oscale["weight"]
                    b_scale = wte_oscale["buffer"] if (has_decay and decay > 0.0) else 0.0
                    zero_g = not has_decay
                else:
                    has_mom = False; carry = 0.0; decay = 0.0
                    w_scale = wte_oscale["weight"]; b_scale = 0.0
                    zero_g = not wte_was_zeroed
            else:
                if mom > 0.0:
                    has_decay = ("decay" in oscale)
                    has_mom = True; carry = oscale["carry"]
                    decay = oscale["decay"] if has_decay else 0.0
                    w_scale = oscale["weight"]
                    b_scale = oscale["buffer"] if (has_decay and decay > 0.0) else 0.0
                    zero_g = not has_decay
                else:
                    has_mom = False; carry = 0.0; decay = 0.0
                    w_scale = oscale["weight"]; b_scale = 0.0; zero_g = True

            if lock is not None:
                lock.acquire()
            try:
                w_slice = weights[b0:b1]
                w_f = w_slice if w_slice.dtype == torch.float32 else w_slice.float()
                pre_norm_sq += float(torch.dot(w_f, w_f).item())
                if has_mom:
                    g_slice = grad_buf[b0:b1]
                    w_slice.add_(g_slice, alpha=carry)
                    if zero_g:
                        g_slice.zero_()
                    else:
                        g_slice.mul_(decay)
                elif zero_g and grad_buf is not None:
                    grad_buf[b0:b1].zero_()
                if wd_scale != 1.0:
                    w_slice.mul_(wd_scale)
                if w_scale != 0.0:
                    w_slice.add_(acc, alpha=w_scale)
                if has_mom and b_scale != 0.0:
                    grad_buf[b0:b1].add_(acc, alpha=b_scale)
                w_f2 = w_slice if w_slice.dtype == torch.float32 else w_slice.float()
                norm_sq += float(torch.dot(w_f2, w_f2).item())
            finally:
                if lock is not None:
                    lock.release()

        del acc_full
        if isinstance(mla_status, dict):
            mla_status["wrote"] = bool(use_mla and mla_wrote_any and not mla_had_reader_failure)
        if decoupled_wte:
            _OUTER["wte_zeroed"] = (wte_mom <= 0.0)
        return math.sqrt(max(0.0, pre_norm_sq)), math.sqrt(max(0.0, norm_sq)), total_applied, total_tokens, engram_specs
    finally:
        for reader, _eff, _pid, _path, _rpw in active_readers:
            try:
                reader.close()
            except Exception:
                pass


OUTER_MOMENTUM_FILE = CHECKPOINT_DIR / "outer_momentum.f32"
OUTER_MLA_PREV_FILE = CHECKPOINT_DIR / "outer_mla_prev.f32"
EMA_WEIGHTS_FILE = CHECKPOINT_DIR / "ema_weights.f32"
EMA_ENGRAM_FILE = CHECKPOINT_DIR / "ema_engram.f32"
_EMA = {
    "ready": False, "has_engram": False, "updates": 0, "step": 0,
    "pending_dt": 0.0, "mode": None, "clock": 0.0, "clock_unit": None,
}
_EMA_OFF_VALUES = frozenset({"off", "none", "disabled", "false", "0"})


def weight_ema_mode() -> str:
    """Weight EMA schedule: ``'power'`` (EDM2 PowerEMA, default), ``'fixed'``, or ``'off'``."""
    raw = os.getenv("CROWDGPT_WEIGHT_EMA_MODE")
    src = raw if (raw is not None and raw.strip() != "") else globals().get("CROWDGPT_WEIGHT_EMA_MODE", "power")
    mode = str(src).strip().lower()
    if mode in ("power", "fixed"):
        return mode
    if mode in _EMA_OFF_VALUES:
        return "off"
    log.warning(f"⚠️ Unrecognized CROWDGPT_WEIGHT_EMA_MODE={src!r}; falling back to 'power'")
    return "power"


def weight_ema_power_gamma() -> float:
    """EDM2 PowerEMA exponent ``gamma`` (mean lag = T / (gamma + 2)); <= 0 disables power EMA."""
    raw = os.getenv("CROWDGPT_WEIGHT_EMA_POWER_GAMMA")
    _is_v18_fn = globals().get("_is_v18_config")
    _mc = globals().get("MODEL_CONFIG")
    _is_v18 = (
        bool(_is_v18_fn(_mc))
        if (callable(_is_v18_fn) and isinstance(_mc, dict))
        else (globals().get("MODEL_VERSION") == "v1.8")
    )
    default_gamma = (
        globals().get("CROWDGPT_V18_WEIGHT_EMA_POWER_GAMMA", 16.97)
        if _is_v18
        else globals().get("CROWDGPT_WEIGHT_EMA_POWER_GAMMA", 64.0)
    )
    src = raw.strip() if (raw is not None and raw.strip() != "") else default_gamma
    try:
        val = float(src)
    except (TypeError, ValueError):
        log.warning(f"⚠️ Invalid CROWDGPT_WEIGHT_EMA_POWER_GAMMA={src!r}; falling back to {default_gamma}")
        return float(default_gamma)
    if not math.isfinite(val) or val <= 0.0:
        return 0.0
    return min(10000.0, val)


def weight_ema_decay() -> float:
    """Configured per-outer-step weight EMA decay in ``[0.0, 0.9999]`` (0 disables EMA in all modes)."""
    raw = os.getenv("CROWDGPT_WEIGHT_EMA_DECAY")
    src = raw.strip() if (raw is not None and raw.strip() != "") else CROWDGPT_WEIGHT_EMA_DECAY
    try:
        val = float(src)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(val) or val <= 0.0:
        return 0.0
    return min(0.9999, val)


def weight_ema_enabled() -> bool:
    """True when disk-backed weight EMA is active (mode='off' or decay=0 disables all modes)."""
    mode = weight_ema_mode()
    if mode == "off" or weight_ema_decay() <= 0.0:
        return False
    if mode == "power":
        return weight_ema_power_gamma() > 0.0
    return True


def _weight_ema_clock(step_now: int) -> Tuple[float, str]:
    """Return ``(clock_value, unit)`` for PowerEMA: cumulative WSD tokens when full history is known, else global steps."""
    wsd = globals().get("WSD")
    prog = globals().get("_wsd_progress")
    if wsd is not None and prog is not None:
        since_step = int(getattr(prog, "since_step", 0) or 0)
        tok = int(getattr(prog, "tokens", 0) or 0)
        if since_step == 0 and (tok > 0 or int(step_now) <= 0):
            return float(tok), "tokens"
    return float(max(0, int(step_now))), "steps"


def _weight_ema_step_decay(clock_prev: float, clock_now: float, pending_dt: float) -> float:
    """Compute retention factor ``d_eff`` in ``[0.0, 1.0]`` for a batched EMA disk update."""
    mode = weight_ema_mode()
    if mode == "power":
        gamma = weight_ema_power_gamma()
        if gamma <= 0.0 or clock_now <= 0.0:
            return 1.0
        if clock_prev <= 0.0:
            return 0.0
        if clock_now <= clock_prev:
            return 1.0
        return float((float(clock_prev) / float(clock_now)) ** (gamma + 1.0))
    if mode == "fixed":
        return float(weight_ema_decay()) ** float(pending_dt)
    return 1.0


def weight_ema_min_dt() -> float:
    """Minimum accumulated effective step fraction before streaming an EMA disk pass (0 = every step)."""
    raw = os.getenv("CROWDGPT_WEIGHT_EMA_MIN_DT")
    src = raw.strip() if (raw is not None and raw.strip() != "") else globals().get("CROWDGPT_WEIGHT_EMA_MIN_DT", 0.5)
    try:
        val = float(src)
    except (TypeError, ValueError):
        return 0.5
    if not math.isfinite(val) or val <= 0.0:
        return 0.0
    return min(4.0, val)


def _write_weight_ema_meta(meta_path: Path, payload: dict) -> None:
    """Atomically persist EMA metadata JSON via temp file + replace."""
    tmp = meta_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    os.replace(tmp, meta_path)


def _load_weight_ema_meta() -> bool:
    """Restore persisted EMA counters from disk at boot without touching/seeding weight files.

    If the configured schedule mode differs from the on-disk file (e.g., upgrading from legacy
    fixed-decay EMA to PowerEMA) or EMA is disabled, stale disk files are unlinked immediately
    so neither ``sync_huggingface_state()`` nor ``/api/admin/promote_ema`` can publish or promote
    weights from the previous schedule.
    """
    if not EMA_WEIGHTS_FILE.exists():
        return False
    try:
        if EMA_WEIGHTS_FILE.stat().st_size != MODEL_SIZE * 4:
            return False
        meta_path = EMA_WEIGHTS_FILE.with_suffix(".meta.json")
        if meta_path.exists():
            try:
                m = json.loads(meta_path.read_text(encoding="utf-8"))
                disk_updates = int(m.get("updates") or 0)
                disk_step = int(m.get("step") or 0)
                disk_pending = float(m.get("pending_dt") or 0.0)
                disk_mode = str(m.get("mode") or "fixed").strip().lower()
                disk_clock = float(m.get("clock") if m.get("clock") is not None else disk_step)
                disk_unit = str(m.get("clock_unit") or "steps")
            except Exception as me:
                log.warning(f"⚠️ Corrupt EMA metadata {meta_path.name} on startup ({me}); treating as stale")
                disk_updates, disk_step, disk_pending = 0, 0, 0.0
                disk_mode, disk_clock, disk_unit = "corrupt", 0.0, "steps"
        else:
            disk_updates, disk_step, disk_pending = 0, 0, 0.0
            disk_mode, disk_clock, disk_unit = "fixed", 0.0, "steps"
        mode_fn = globals().get("weight_ema_mode")
        enabled_fn = globals().get("weight_ema_enabled")
        if callable(mode_fn):
            target_mode = mode_fn()
            is_enabled = enabled_fn() if callable(enabled_fn) else (target_mode != "off")
            if (not is_enabled) or (disk_mode != target_mode):
                log.info(f"💾 Weight EMA schedule changed at boot ({disk_mode} -> {target_mode if is_enabled else 'off'}); clearing stale disk EMA files")
                rst_fn = globals().get("_reset_weight_ema")
                if callable(rst_fn):
                    rst_fn()
                else:
                    _EMA.update({"ready": False, "has_engram": False, "updates": 0, "step": 0,
                                 "pending_dt": 0.0, "mode": None, "clock": 0.0, "clock_unit": None})
                    for p in (EMA_WEIGHTS_FILE, EMA_ENGRAM_FILE, meta_path):
                        try:
                            if p.exists(): p.unlink()
                        except Exception:
                            pass
                return False
        _EMA["updates"] = disk_updates
        _EMA["step"] = disk_step
        _EMA["pending_dt"] = disk_pending
        _EMA["mode"] = disk_mode
        _EMA["clock"] = disk_clock
        _EMA["clock_unit"] = disk_unit
        eng_n = int(global_engram_weights.numel()) if global_engram_weights is not None else 0
        _EMA["has_engram"] = bool(eng_n > 0 and EMA_ENGRAM_FILE.exists() and EMA_ENGRAM_FILE.stat().st_size == eng_n * 4)
        _EMA["ready"] = True
        return True
    except Exception as e:
        log.warning(f"⚠️ Could not read EMA metadata on startup: {e}")
        return False


def _load_f32_file_into_tensor(path: Path, dst: torch.Tensor, chunk: int = 4_000_000) -> bool:
    """Stream a flat little-endian float32 file into ``dst`` in bounded ~16 MB chunks."""
    flat = dst.detach().reshape(-1)
    n = int(flat.numel())
    if not path.exists() or path.stat().st_size != n * 4:
        return False
    fadvise = getattr(os, "posix_fadvise", None)
    dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
    with open(path, "rb") as f:
        fd = f.fileno()
        for i in range(0, n, chunk):
            j = min(n, i + chunk)
            nbytes = (j - i) * 4
            raw = f.read(nbytes)
            if len(raw) < nbytes:
                return False
            arr = torch.from_numpy(np.frombuffer(raw, dtype="<f4").copy())
            flat[i:j].copy_(arr.to(dtype=flat.dtype))
            del arr, raw
            if fadvise is not None and dontneed is not None:
                try: fadvise(fd, i * 4, nbytes, dontneed)
                except Exception: pass
        _drop_page_cache(fd)
    return True


def _reset_weight_ema() -> None:
    """Reset EMA metadata and unlink disk files (used on checkpoint reload/reset)."""
    _EMA["ready"] = False
    _EMA["has_engram"] = False
    _EMA["updates"] = 0
    _EMA["step"] = 0
    _EMA["pending_dt"] = 0.0
    _EMA["mode"] = None
    _EMA["clock"] = 0.0
    _EMA["clock_unit"] = None
    _EMA.pop("_just_seeded_step", None)
    for p in (EMA_WEIGHTS_FILE, EMA_ENGRAM_FILE, EMA_WEIGHTS_FILE.with_suffix(".meta.json")):
        try:
            if p.exists():
                p.unlink()
        except Exception as e:
            log.warning(f"could not remove {p.name}: {e}")


def _seed_f32_file_from_tensor(path: Path, src: torch.Tensor, chunk: int = 4_000_000) -> None:
    """Write ``src`` as flat little-endian fp32 to ``path`` via chunked I/O (no mmap, ~16 MB peak RAM)."""
    n = int(src.numel())
    flat = src.detach().reshape(-1)
    tmp = path.with_suffix(".f32.tmp")
    fdatasync = getattr(os, "fdatasync", None) or getattr(os, "fsync", None)
    fadvise = getattr(os, "posix_fadvise", None)
    dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
    dirty = 0
    with open(tmp, "wb") as f:
        fd = f.fileno()
        for i in range(0, n, chunk):
            j = min(n, i + chunk)
            raw = flat[i:j].to(device="cpu", dtype=torch.float32).numpy().astype("<f4", copy=False).tobytes()
            f.write(raw)
            dirty += len(raw)
            if dirty >= 256 * 1024 * 1024:
                f.flush()
                if fdatasync is not None:
                    try: fdatasync(fd)
                    except Exception: pass
                if fadvise is not None and dontneed is not None:
                    try: fadvise(fd, 0, j * 4, dontneed)
                    except Exception: pass
                dirty = 0
        f.flush()
        _drop_page_cache(fd, sync=True)
    os.replace(tmp, path)


def _stream_ema_file_update(path: Path, src: torch.Tensor, d_eff: float, alpha: float, chunk: int = 4_000_000) -> None:
    """In-place chunked sequential EMA update on a disk fp32 file (zero mmap, <=256 MB page cache)."""
    flat = src.detach().reshape(-1)
    n = int(flat.numel())
    fdatasync = getattr(os, "fdatasync", None) or getattr(os, "fsync", None)
    fadvise = getattr(os, "posix_fadvise", None)
    dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
    dirty = 0
    with open(path, "r+b") as f:
        fd = f.fileno()
        for i in range(0, n, chunk):
            j = min(n, i + chunk)
            nbytes = (j - i) * 4
            off = i * 4
            f.seek(off)
            raw = f.read(nbytes)
            if len(raw) < nbytes:
                raise RuntimeError(f"short read on {path.name} at {off}: got {len(raw)} of {nbytes}")
            ema_c = torch.from_numpy(np.frombuffer(raw, dtype="<f4").copy())
            ema_c.mul_(d_eff).add_(flat[i:j].to(device="cpu", dtype=torch.float32), alpha=alpha)
            f.seek(off)
            f.write(ema_c.numpy().astype("<f4", copy=False).tobytes())
            del ema_c, raw
            dirty += nbytes
            if dirty >= 256 * 1024 * 1024:
                f.flush()
                if fdatasync is not None:
                    try: fdatasync(fd)
                    except Exception: pass
                if fadvise is not None and dontneed is not None:
                    try: fadvise(fd, 0, off + nbytes, dontneed)
                    except Exception: pass
                dirty = 0
        f.flush()
        _drop_page_cache(fd, sync=True)


def _ensure_weight_ema_files() -> bool:
    """Lazy-init disk EMA files (pure chunked file I/O, zero permanent mmap / 0 GB resident RAM).

    Automatically re-seeds both model and engram files from live weights if the on-disk EMA was
    created under a different schedule mode, writing ``meta.json`` atomically only after both
    files succeed so a partial ENOSPC cannot leave mixed-schedule model/engram files.
    """
    mode = weight_ema_mode()
    if mode == "off":
        return False
    eng_n = int(global_engram_weights.numel()) if global_engram_weights is not None else 0
    meta_path = EMA_WEIGHTS_FILE.with_suffix(".meta.json")
    need_create_m = (not EMA_WEIGHTS_FILE.exists()) or (EMA_WEIGHTS_FILE.stat().st_size != MODEL_SIZE * 4)
    need_create_e = (eng_n > 0) and ((not EMA_ENGRAM_FILE.exists()) or (EMA_ENGRAM_FILE.stat().st_size != eng_n * 4))
    prev_mode = _EMA.get("mode")
    if not need_create_m and prev_mode is None:
        if meta_path.exists():
            try:
                m = json.loads(meta_path.read_text(encoding="utf-8"))
                prev_mode = str(m.get("mode") or "fixed").strip().lower()
            except Exception:
                prev_mode = "fixed"
        else:
            prev_mode = "fixed"
    mode_changed = (not need_create_m) and (prev_mode is not None) and (prev_mode != mode)
    if mode_changed:
        need_create_m = True
        need_create_e = eng_n > 0
    if _EMA["ready"] and not need_create_m and not need_create_e:
        return True
    need_bytes = (MODEL_SIZE + eng_n) * 4
    if not _mem_guard(0.3, "weight EMA buffer (disk-backed)"):
        return False
    if (need_create_m or need_create_e) and _free_disk_bytes() < need_bytes + HARDEN["MIN_FREE_DISK_UPLOAD_BYTES"]:
        log.warning(f"⚠️ Weight EMA disabled: {need_bytes / 2**30:.2f} GB disk buffer would eat into reserve")
        return False
    try:
        if mode_changed:
            # Invalidate stale meta and engram before reseeding so a partial failure cannot
            # silently pair a newly seeded model file with a legacy-schedule engram file.
            for stale in (meta_path, EMA_ENGRAM_FILE):
                try:
                    if stale.exists(): stale.unlink()
                except Exception:
                    pass
            _EMA.update({"ready": False, "has_engram": False, "updates": 0, "step": 0,
                         "pending_dt": 0.0, "mode": None, "clock": 0.0, "clock_unit": None})
            _EMA.pop("_just_seeded_step", None)
        if need_create_m:
            _seed_f32_file_from_tensor(EMA_WEIGHTS_FILE, global_weights)
        if eng_n > 0:
            if need_create_e:
                _seed_f32_file_from_tensor(EMA_ENGRAM_FILE, global_engram_weights)
            has_engram = True
        else:
            has_engram = False
        if need_create_m:
            clk_val, clk_unit = _weight_ema_clock(int(global_step))
            _EMA["updates"] = 0
            _EMA["step"] = int(global_step)
            _EMA["pending_dt"] = 0.0
            _EMA["mode"] = mode
            _EMA["clock"] = clk_val
            _EMA["clock_unit"] = clk_unit
            _EMA["_just_seeded_step"] = int(global_step)
            try:
                _write_weight_ema_meta(meta_path, {
                    "mode": mode, "gamma": weight_ema_power_gamma(), "decay": weight_ema_decay(),
                    "step": int(global_step), "updates": 0, "pending_dt": 0.0,
                    "clock": clk_val, "clock_unit": clk_unit,
                })
            except Exception:
                pass
            reason = f"mode change {prev_mode}->{mode}" if mode_changed else "init"
            log.info(f"💾 Weight EMA seeded ({reason}, mode={mode}, clock={clk_unit}) from step {global_step}: {EMA_WEIGHTS_FILE.name} ({MODEL_SIZE * 4 / 2**30:.2f} GiB on disk, streamed I/O)")
        elif not _EMA["ready"]:
            if meta_path.exists():
                try:
                    m = json.loads(meta_path.read_text(encoding="utf-8"))
                    _EMA["updates"] = int(m.get("updates") or 0)
                    _EMA["step"] = int(m.get("step") or 0)
                    _EMA["pending_dt"] = float(m.get("pending_dt") or 0.0)
                    _EMA["mode"] = str(m.get("mode") or "fixed").strip().lower()
                    _EMA["clock"] = float(m.get("clock") if m.get("clock") is not None else _EMA["step"])
                    _EMA["clock_unit"] = str(m.get("clock_unit") or "steps")
                except Exception:
                    _EMA["mode"] = prev_mode or mode
            else:
                _EMA["mode"] = prev_mode or mode
        _EMA["has_engram"] = has_engram
        _EMA["ready"] = True
        return True
    except Exception as e:
        log.warning(f"⚠️ Weight EMA unavailable: {e}")
        _EMA["ready"] = False
        _EMA["has_engram"] = False
        if mode_changed:
            _EMA["mode"] = None
        for created, p in ((need_create_m, EMA_WEIGHTS_FILE), (need_create_e, EMA_ENGRAM_FILE)):
            if created:
                try:
                    if p.exists(): p.unlink()
                except Exception:
                    pass
        return False


def _update_weight_ema(step_fraction: float, step_now: int, chunk: int = 4_000_000, force: bool = False) -> Optional[float]:
    """Stream-update disk EMA weights in bounded chunks (~16 MB working set, zero mmap RSS).

    In online mode, accumulates small per-pool ``step_fraction`` increments and only runs the
    full disk pass once ``pending_dt >= weight_ema_min_dt()`` (default 0.5 effective steps),
    cutting SSD wear & I/O by ~10x via right-endpoint batching whose retention factor
    (``(t_prev / t_now) ** (gamma + 1)`` in PowerEMA, ``decay ** pending_dt`` in fixed mode)
    telescopes across batch boundaries.
    Must be called OUTSIDE ``shard_lock`` / ``weights_lock`` (serialized by ``_apply_lock``).
    """
    if not weight_ema_enabled():
        return None
    if not _ensure_weight_ema_files():
        return None
    step_now_i = int(step_now)
    # If _ensure_weight_ema_files() just seeded from the current step's live weights,
    # EMA already equals global_weights: do not double-count step_now's dt or fake updates=1.
    seeded_step = _EMA.pop("_just_seeded_step", None)
    if seeded_step is not None and seeded_step == step_now_i and int(_EMA.get("updates", 0)) == 0:
        _EMA["pending_dt"] = 0.0
        return 1.0
    mode = weight_ema_mode()
    clk_now, clk_unit = _weight_ema_clock(step_now_i)
    dt = max(0.0, min(1.0, float(step_fraction))) if force else max(1e-6, min(1.0, float(step_fraction)))
    pending_dt = float(_EMA.get("pending_dt", 0.0)) + dt
    if pending_dt <= 0.0:
        # Allow force-flush under PowerEMA even when pending_dt == 0 (e.g., right after reboot)
        # whenever the training clock has advanced beyond the persisted EMA clock.
        if not (force and mode == "power" and _EMA.get("clock_unit") == clk_unit and clk_now > float(_EMA.get("clock", 0.0))):
            return 1.0 if force else None
    agg_mode = globals().get("CROWDGPT_AGG_MODE", "online")
    min_dt = weight_ema_min_dt() if (agg_mode == "online" and not force) else 0.0
    if min_dt > 0.0 and pending_dt + 1e-9 < min_dt:
        _EMA["pending_dt"] = pending_dt
        return None
    step_prev = int(_EMA.get("step", 0))
    if step_now_i < step_prev:
        return 1.0
    if mode == "power":
        if _EMA.get("clock_unit") == clk_unit:
            clk_prev = float(_EMA.get("clock", 0.0))
            d_eff = _weight_ema_step_decay(clk_prev, clk_now, pending_dt)
        else:
            # Clock unit changed (e.g., WSD toggled); fall back to step ratio for this transition.
            d_eff = _weight_ema_step_decay(float(step_prev), float(step_now_i), pending_dt)
    else:
        d_eff = _weight_ema_step_decay(float(step_prev), float(step_now_i), pending_dt)
    alpha = 1.0 - d_eff
    if alpha <= 0.0:
        # No-op (e.g., step_now <= step_prev or clock did not advance): do not increment updates
        # or rewind _EMA["step"].
        if step_now_i >= step_prev:
            _EMA["pending_dt"] = 0.0
        return 1.0
    try:
        _stream_ema_file_update(EMA_WEIGHTS_FILE, global_weights, d_eff, alpha, chunk=chunk)
        if _EMA.get("has_engram") and global_engram_weights is not None:
            _stream_ema_file_update(EMA_ENGRAM_FILE, global_engram_weights, d_eff, alpha, chunk=chunk)
        _EMA["updates"] = int(_EMA.get("updates", 0)) + 1
        _EMA["step"] = step_now_i
        _EMA["clock"] = clk_now
        _EMA["clock_unit"] = clk_unit
        _EMA["pending_dt"] = 0.0
        _EMA["mode"] = mode
        try:
            _write_weight_ema_meta(EMA_WEIGHTS_FILE.with_suffix(".meta.json"), {
                "mode": mode, "gamma": weight_ema_power_gamma(), "decay": weight_ema_decay(),
                "step": step_now_i, "updates": int(_EMA["updates"]), "pending_dt": 0.0,
                "clock": clk_now, "clock_unit": clk_unit,
            })
        except Exception:
            pass
        return d_eff
    except Exception as e:
        log.warning(f"⚠️ Weight EMA update failed: {e}")
        return None


def _outer_momentum_config_sig() -> dict:
    mom = round(float(outer_momentum()), 6)
    sig = {
        "momentum": mom,
        "target_lr": float(CROSS_CHECK.get("TARGET_LR", LEGACY_CLIENT_LR)),
        "online_step_tokens": int(ONLINE_STEP_TOKENS),
    }
    _wfn = globals().get("wte_outer_momentum")
    _wend_fn = globals().get("_wte_param_slice_end")
    if callable(_wfn) and (not callable(_wend_fn) or _wend_fn() > 0):
        wm = round(float(_wfn()), 6)
        if abs(wm - mom) > 1e-9:
            sig["wte_momentum"] = wm
    return sig


def _outer_grad_buffer():
    """The carried gradient, memory-mapped to disk instead of held in RAM.

    Same vector and same algebra as before, but file-backed: the kernel keeps its
    pages in cache while memory is free and evicts them after writeback when it is
    not, so holding it costs reclaimable page cache rather than 2.45 GiB of
    anonymous resident memory. The old version allocated a full fp32 tensor that
    was never released, which could starve the per-round ``_mem_guard(1.5)`` on the
    *following* rounds and silently skip aggregation ("Round advances WITHOUT model
    update"). Because ``available`` counts file-backed pages as available, that
    failure mode disappears.

    Access is one sequential read and one sequential write per round, inside an
    aggregation that already streams tens of GB of deltas, so the I/O is noise.
    The buffer survives restarts under an unchanged schedule, and automatically
    re-zeros if ``momentum``, ``TARGET_LR``, or ``ONLINE_STEP_TOKENS`` changed so
    stale velocity from an older LR/momentum regime cannot overshoot the new one.
    """
    g = _OUTER.get("grad")
    if g is not None:
        return g
    size_bytes = MODEL_SIZE * 4
    need = size_bytes / (1024 ** 3)
    if not _mem_guard(0.3, "outer momentum buffer (disk-backed)"):
        return None
    if _free_disk_bytes() < size_bytes + HARDEN["MIN_FREE_DISK_UPLOAD_BYTES"]:
        log.warning(f"⚠️ Outer momentum disabled this round: {need:.2f} GB buffer "
                    f"would eat into the disk reserve")
        return None
    meta_path = OUTER_MOMENTUM_FILE.with_suffix(".meta.json")
    cur_sig = _outer_momentum_config_sig()
    need_zero = (not OUTER_MOMENTUM_FILE.exists()) or (OUTER_MOMENTUM_FILE.stat().st_size != size_bytes)
    if not need_zero:
        prev_sig = None
        try:
            if meta_path.exists():
                prev_sig = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            prev_sig = None
        if prev_sig != cur_sig:
            need_zero = True
            log.info(f"🔄 Outer momentum schedule changed ({prev_sig} → {cur_sig}); "
                     f"zeroing {OUTER_MOMENTUM_FILE.name} to drop stale velocity")
    import os as _os, secrets as _secrets
    if need_zero:
        tmp_om = OUTER_MOMENTUM_FILE.with_name(
            f".{OUTER_MOMENTUM_FILE.name}.{_os.getpid()}.{_secrets.token_hex(4)}.tmp"
        )
        try:
            # Create a fresh sparse file and replace atomically so any concurrent
            # read-only mmap on the old inode never receives SIGBUS from truncation.
            with open(tmp_om, "wb") as f:
                f.truncate(size_bytes)
            _os.replace(tmp_om, OUTER_MOMENTUM_FILE)
        except Exception as e:
            log.warning(f"⚠️ Outer momentum disabled this round: cannot create "
                        f"{OUTER_MOMENTUM_FILE.name}: {e}")
            return None
        finally:
            if tmp_om.exists():
                try: tmp_om.unlink()
                except OSError: pass
        log.info(f"💾 Outer momentum buffer: {OUTER_MOMENTUM_FILE.name} "
                 f"({need:.2f} GiB on disk, zeroed)")
    tmp_meta = meta_path.with_name(
        f".{meta_path.name}.{_os.getpid()}.{_secrets.token_hex(4)}.tmp"
    )
    try:
        tmp_meta.write_text(json.dumps(cur_sig, sort_keys=True), encoding="utf-8")
        _os.replace(tmp_meta, meta_path)
    except Exception as e:
        log.warning(f"⚠️ Could not write {meta_path.name}: {e}")
    finally:
        if tmp_meta.exists():
            try: tmp_meta.unlink()
            except OSError: pass
    try:
        mm = np.memmap(OUTER_MOMENTUM_FILE, dtype=np.float32, mode="r+", shape=(MODEL_SIZE,))
        g = torch.from_numpy(mm)
        if g is not mm:
            try: g._outer_mm = mm
            except Exception: pass
    except Exception as e:
        log.warning(f"⚠️ Outer momentum disabled this round: mmap failed: {e}")
        return None
    _OUTER["grad"] = g
    _OUTER["wte_zeroed"] = bool(need_zero)
    return g


def _close_outer_mla_memmap(buf, path=None, evict: bool = False) -> None:
    """Flush, optionally evict page cache, and close a numpy memmap backing an MLA tensor."""
    if buf is None:
        return
    mm_target = getattr(buf, "_outer_mm", None)
    if evict and path is not None:
        _ev_fn = globals().get("_evict_memmap")
        if callable(_ev_fn):
            try:
                _ev_fn(buf, path)
            except Exception:
                pass
    elif mm_target is not None and hasattr(mm_target, "flush"):
        try:
            mm_target.flush()
        except Exception:
            pass
    if mm_target is not None:
        backing = getattr(mm_target, "_mmap", None)
        if backing is not None and hasattr(backing, "close"):
            try:
                backing.close()
            except Exception:
                pass


def _reset_outer_mla(reason: str = "") -> None:
    """Clear disk and in-memory Momentum Lookahead state without leaving stale keys in _OUTER."""
    _outer = globals().get("_OUTER")
    _prev = _outer.pop("mla_prev", None) if isinstance(_outer, dict) else None
    if isinstance(_outer, dict):
        _outer.pop("mla_has_prev", None)
    _close_outer_mla_memmap(_prev)
    _mlaf = globals().get("OUTER_MLA_PREV_FILE")
    if _mlaf is not None:
        try:
            if _mlaf.exists():
                _mlaf.unlink()
            _mla_meta = _mlaf.with_suffix(".meta.json")
            if _mla_meta.exists():
                _mla_meta.unlink()
            if _mlaf.parent.exists():
                for _stmp in _mlaf.parent.glob(f".{_mlaf.name}.*.stage.tmp"):
                    try:
                        _stmp.unlink()
                    except OSError:
                        pass
        except Exception as e:
            _ctx = f" on {reason}" if reason else ""
            log.warning(f"could not remove {_mlaf.name}{_ctx}: {e}")


def _outer_mla_prev_buffer():
    """Open read-only previous MLA buffer (if committed) and a fresh staging buffer for this round.

    Returns ``(prev_buf, stage_buf, has_prev, stage_path, cur_sig)``.
    The previous committed buffer is never mutated in place; the caller commits ``stage_path``
    atomically over ``OUTER_MLA_PREV_FILE`` only after the post-step norm sanity check passes.
    """
    a = outer_mla_alpha()
    if a <= 0.0:
        return None, None, False, None, None
    size_bytes = MODEL_SIZE * 4
    need = size_bytes / (1024 ** 3)
    if not _mem_guard(0.3, "outer MLA prev buffer (disk-backed)"):
        return None, None, False, None, None
    if _free_disk_bytes() < size_bytes + HARDEN["MIN_FREE_DISK_UPLOAD_BYTES"]:
        log.warning(f"⚠️ Outer MLA disabled this round: {need:.2f} GB staging buffer would eat into disk reserve")
        return None, None, False, None, None
    meta_path = OUTER_MLA_PREV_FILE.with_suffix(".meta.json")
    cur_sig = {**_outer_momentum_config_sig(), "mla_alpha": round(float(a), 6)}
    has_prev = False
    prev_buf = None
    if OUTER_MLA_PREV_FILE.exists() and OUTER_MLA_PREV_FILE.stat().st_size == size_bytes:
        prev_sig = None
        try:
            if meta_path.exists():
                prev_sig = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            prev_sig = None
        if isinstance(prev_sig, dict) and prev_sig.get("populated") is True:
            sig_no_pop = {k: v for k, v in prev_sig.items() if k != "populated"}
            if sig_no_pop == cur_sig:
                try:
                    mm_prev = np.memmap(OUTER_MLA_PREV_FILE, dtype=np.float32, mode="r", shape=(MODEL_SIZE,))
                    import warnings as _warnings
                    with _warnings.catch_warnings():
                        _warnings.simplefilter("ignore", UserWarning)
                        prev_buf = torch.from_numpy(mm_prev)
                    if prev_buf is not mm_prev:
                        try: prev_buf._outer_mm = mm_prev
                        except Exception: pass
                    has_prev = True
                except Exception as e:
                    log.warning(f"⚠️ Outer MLA previous buffer unreadable, resetting to step 0: {e}")
                    prev_buf = None
                    has_prev = False
    import os as _os, secrets as _secrets
    stage_path = OUTER_MLA_PREV_FILE.with_name(
        f".{OUTER_MLA_PREV_FILE.name}.{_os.getpid()}.{_secrets.token_hex(4)}.stage.tmp"
    )
    try:
        with open(stage_path, "wb") as f:
            f.truncate(size_bytes)
        mm_next = np.memmap(stage_path, dtype=np.float32, mode="r+", shape=(MODEL_SIZE,))
        stage_buf = torch.from_numpy(mm_next)
        if stage_buf is not mm_next:
            try: stage_buf._outer_mm = mm_next
            except Exception: pass
    except Exception as e:
        log.warning(f"⚠️ Outer MLA disabled this round: cannot create staging buffer: {e}")
        _close_outer_mla_memmap(prev_buf)
        try:
            if stage_path.exists(): stage_path.unlink()
        except OSError:
            pass
        return None, None, False, None, None
    return prev_buf, stage_buf, has_prev, stage_path, cur_sig


def _commit_outer_mla_staged(prev_buf, stage_buf, stage_path: Path, cur_sig: dict) -> bool:
    """Atomically promote the staged MLA buffer and write ``populated: True`` metadata."""
    import os as _os, secrets as _secrets
    meta_path = OUTER_MLA_PREV_FILE.with_suffix(".meta.json")
    _close_outer_mla_memmap(stage_buf)
    _close_outer_mla_memmap(prev_buf)
    _outer = globals().get("_OUTER")
    if isinstance(_outer, dict):
        _old = _outer.pop("mla_prev", None)
        if _old is not None and _old is not prev_buf:
            _close_outer_mla_memmap(_old)
    try:
        _os.replace(stage_path, OUTER_MLA_PREV_FILE)
    except Exception as e:
        log.warning(f"⚠️ Failed to commit outer MLA buffer: {e}")
        return False
    tmp_meta = meta_path.with_name(f".{meta_path.name}.{_os.getpid()}.{_secrets.token_hex(4)}.tmp")
    try:
        payload = {**cur_sig, "populated": True}
        tmp_meta.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
        _os.replace(tmp_meta, meta_path)
    except Exception as e:
        log.warning(f"⚠️ Failed to write outer MLA metadata: {e}")
        return False
    finally:
        if tmp_meta.exists():
            try: tmp_meta.unlink()
            except OSError: pass
    if isinstance(_outer, dict):
        _outer["mla_has_prev"] = True
    return True
_LAST_OBJECTIVE_CHECK = {}
# SOLO module declarations per client, so a round can be checked as a whole
# ("every module covered exactly once, one shared split"). Advisory only: a delta
# is a single flat vector, so the server cannot prove which module a peer trained.
_SOLO_DECL = {}
# Advisory per-client record of the training rule and DiLoCo inner steps declared
# in submit_extra; a delta is one flat vector, so the server can only check that
# the round agrees (solo_check.check_round_paradigms), not verify the claim. That
# function returns verified=False on purpose: a peer-chosen string is not proof,
# and the round record carries the caveat so nobody reads agreement as assurance.
_PARADIGM_DECL = {}


def _cross_check_mode() -> str:
    return (os.environ.get("CROWDGPT_CROSS_CHECK", "objective") or "objective").strip().lower()


def _cross_check_path() -> str:
    """The gate ``_cross_check_cohort`` runs for the next pool: "legacy" or "objective"."""
    if _cross_check_mode() == "legacy":
        return "legacy"
    if _REPLAY.get("evaluate") is None and CROWDGPT_GATE_FALLBACK == "legacy":
        return "legacy"
    return "objective"


def objective_gate_state() -> dict:
    """What the objective gate can prove right now (see ``solo_check.gate_state``), plus
    ``crossCheck``: the gate the next pool actually goes through."""
    path = _cross_check_path()
    state = gate_state(evaluate=_REPLAY.get("evaluate"),
                       base_windows=_REPLAY.get("base_windows"),
                       bf16_band=_REPLAY.get("bf16_band", 0.0),
                       fallback="legacy" if path == "legacy" else "accept")
    state["crossCheck"] = path
    return state


def _announce_gate() -> dict:
    """Log the gate's capability loudly enough that it cannot be missed.

    A gate with no evaluator accepts every delta, so a misconfigured production
    server looks exactly like a healthy one from the outside — the round fills
    with "accepted" and nobody learns that nothing was measured. This runs at
    configuration time and again every round.
    """
    state = objective_gate_state()
    level = state["level"]
    if level == "unmeasured" and state.get("fallback") == "legacy":
        log.warning(f"⚠️ OBJECTIVE GATE UNMEASURED — {state['warning']}")
    elif level == "unmeasured":
        log.error("🚨 OBJECTIVE GATE UNMEASURED — no replay evaluator is registered, so "
                  "every delta in every round is ACCEPTED without being measured. "
                  "Call set_replay_evaluator(evaluate, base_windows=[...], bf16_band=...) "
                  "before running a production round.")
    elif level == "degraded":
        log.warning(f"⚠️ OBJECTIVE GATE DEGRADED — {state['warning']}")
    else:
        log.info(f"✅ Objective gate: paired on {state['windows']} windows, "
                 f"bf16 band {state['bf16Band']:.2e}")
    try:
        PUB.event("objective_gate", level=level, windows=state["windows"],
                  measured=state["measured"], paired=state["paired"],
                  bf16Band=state["bf16Band"])
    except Exception:
        pass
    return state


def set_replay_evaluator(evaluate=None, *, base_loss=None, margin=None,
                         base_windows=None, bf16_band=0.0):
    """Register the held-out replay used to accept or reject a round's deltas.

    ``evaluate(path)`` applies that delta to the base weights and returns the
    held-out loss; if it returns a **sequence of per-window losses** and
    ``base_windows`` holds the same number of base-weight losses, the gate judges
    with the paired rule (``solo_check.judge_paired``). That is the fix for the
    false positives the author reported from v1: a fixed 1e-4 floor has no
    notion of window noise (measured 3-sigma is exactly 1e-4 at one window,
    2.1e-3 at four, 3.9e-3 at eight), so honest peers were rejected for
    variation that is indistinguishable from a regression.

    ``bf16_band`` is the measured cost of shipping the delta as bf16
    (``solo_check.bf16_band_from_replay``); it widens the margin instead of
    silently deciding the verdict. Left unset, the gate still accepts what it
    cannot measure (``accept_unmeasured``) — a server that cannot replay must not
    reject, which is what made the old distance gate invent false positives.
    """
    _REPLAY["evaluate"] = evaluate
    _REPLAY["base_loss"] = base_loss
    _REPLAY["margin"] = margin
    _REPLAY["base_windows"] = list(base_windows) if base_windows else None
    _REPLAY["bf16_band"] = float(bf16_band)
    _announce_gate()


def objective_check_summary() -> dict:
    """The last round's per-delta verdicts, advisory for the round record."""
    return dict(_LAST_OBJECTIVE_CHECK)


def _objective_cross_check_cohort(paths: List[str], model_size: int):
    """Accept deltas unless they measurably raise held-out loss.

    The decision lives in ``solo_check.select_by_objective`` so it can be tested
    without importing this module (which binds a port). The old Krum gate judged
    the *geometry* of stochastic deltas, which differs between honest clients
    that trained on different shards or for different token counts; at n=2 it
    discarded both of them on a 10% disagreement. Accepting on the objective
    means the only way to be rejected is to be measured as harmful, and a server
    with no replay evaluator accepts what it cannot measure.
    """
    global _LAST_OBJECTIVE_CHECK
    if not paths:
        _LAST_OBJECTIVE_CHECK = {}
        return [], [], [], []
    evaluate = _REPLAY["evaluate"]; base_loss = _REPLAY["base_loss"]
    margin = _REPLAY["margin"] if _REPLAY["margin"] is not None else DEFAULT_FLOOR
    kept, weights, rejected, unreadable, verdicts = select_by_objective(
        paths, open_delta=open_delta, model_size=model_size,
        evaluate=evaluate, base_loss=base_loss, margin=margin,
        base_windows=_REPLAY.get("base_windows"),
        bf16_band=_REPLAY.get("bf16_band", 0.0))
    summary = summarise(verdicts)
    summary["gate"] = _announce_gate()
    _LAST_OBJECTIVE_CHECK = summary
    if summary["gate"]["level"] == "unmeasured" and summary["accepted"]:
        log.error(f"🚨 {summary['accepted']} delta(s) ACCEPTED WITHOUT MEASUREMENT this round "
                  f"(gate level '{summary['gate']['level']}'). Any peer can submit any delta.")
    for p in unreadable:
        log.error(f"Cannot open delta {p}")
    if rejected:
        log.warning(f"⚠️ Cross-check: {len(rejected)} delta(s) rejected on a measured "
                    f"held-out regression (max {summary['max_regression']}, margin {margin})")
    if kept:
        if evaluate is None:
            # "PASSED" used to be printed here even though nothing was measured, which made a
            # no-op gate look exactly like a healthy one in the operator's log. Say what happened.
            log.warning(f"⚠️ Cross-check: {summary['accepted']}/{summary['submissions']} kept — "
                        f"UNVERIFIED, no replay evaluator is wired, nothing was measured "
                        f"(CROWDGPT_GATE_FALLBACK={CROWDGPT_GATE_FALLBACK})")
        else:
            log.info(f"✅ Cross-check: {summary['accepted']}/{summary['submissions']} accepted by replay"
                     f", margin {margin}")
    return kept, weights, rejected, unreadable


def _cross_check_cohort(paths: List[str], model_size: int):
    """Dispatch: objective acceptance, the legacy geometry gate, or the configured fallback.

    ``CROWDGPT_GATE_FALLBACK`` decides what an *unmeasured* round does. "accept" keeps the
    historical behaviour (every delta in, nothing rejected) and only renames the log line;
    "legacy" runs the geometric Krum-style gate instead, which rejects no-op / colluding
    deltas without needing a model. It is a module constant, not an env var: this deployment
    has no shell, so the file is the configuration.
    """
    if _cross_check_path() == "legacy":
        if _cross_check_mode() != "legacy":
            log.info("🔍 Objective gate has no evaluator → using the geometric gate for this pool")
        return _legacy_cross_check_cohort(paths, model_size)
    return _objective_cross_check_cohort(paths, model_size)


def _legacy_cross_check_cohort(paths: List[str], model_size: int):
    n = len(paths)
    if n == 0: return [], [], [], []
    if n == 1: return paths, [1.0], [], []
    dfs = []
    unreadable = []
    for p in paths:
        try: dfs.append(open_delta(p, model_size))
        except Exception as e: log.error(f"Cannot open delta {p}: {e}"); unreadable.append(p)
    if len(dfs) < 2:
        if len(dfs) == 1:
            log.warning(f"📥 Cross-check: only 1 readable delta — keeping it, discarding {len(unreadable)}")
            return [dfs[0].path], [1.0], [], unreadable
        return [], [], [], paths
    if len(dfs) == 2:
        toks = [max(1, d.tokens) for d in dfs]
        total = sum(toks)
        weights = [t/total for t in toks]
        log.info(f"📥 Cross-check: 2 deltas (no 3-way possible, no trust)")
        md0 = _delta_metadata(dfs[0].path) or {}
        md1 = _delta_metadata(dfs[1].path) or {}
        sc0 = str(md0.get("deltaSchema") or "missing")
        sc1 = str(md1.get("deltaSchema") or "missing")
        if sc0 != sc1:
            log.warning(f"⚠️ Cross-check: mixed delta schema {sc0}/{sc1} — a projected and an "
                        f"unprojected delta can never be merged, DISCARDING BOTH")
            return [], [], [], [d.path for d in dfs] + unreadable
        try:
            dist_sq, bad, sq_norms = streaming_pairwise_sq_l2(dfs, max_ram_bytes=HARDEN["KRUM_RAM_BYTES"])
            if bad[0] or bad[1]:
                log.warning(f"⚠️ Cross-check: NaN/Inf in n=2 cohort — discarding both")
                return [], [], [], [d.path for d in dfs] + unreadable
            d = math.sqrt(max(0.0, float(dist_sq[0, 1].item())))
            n0 = math.sqrt(max(0.0, float(sq_norms[0].item())))
            n1 = math.sqrt(max(0.0, float(sq_norms[1].item())))
            lo = max(1e-9, min(n0, n1)); hi = max(n0, n1)
            cos = ((n0 * n0 + n1 * n1 - d * d) / (2.0 * n0 * n1)) if n0 * n1 > 0 else 0.0
            s0 = _delta_opt_steps(md0) or 0
            s1 = _delta_opt_steps(md1) or 0
            # Normalise the magnitude by the optimizer steps each client actually ran. A delta
            # from 4x the steps is legitimately ~2x larger; comparing raw norms would call that
            # divergence. With both step counts known, compare the per-step rates instead, so a
            # version mismatch (same steps, ~5x norm) still fails and a step-count difference
            # does not.
            if s0 > 0 and s1 > 0:
                r0 = n0 / math.sqrt(s0); r1 = n1 / math.sqrt(s1)
                norm_ratio = max(r0, r1) / max(1e-9, min(r0, r1))
            else:
                norm_ratio = hi / lo
            def _seed_pair(md):
                t = db["tasks"].get(md.get("taskId") or "") or {}
                return (f"{md.get('actualSeed')}/{t.get('targetSeed')} "
                        f"chunk={t.get('chunkIdx')}")
            def _hw_brief(md):
                hw = client_hardware.get(md.get("nodeKey") or "") or {}
                return f"{hw.get('backend','?')}/{hw.get('autocast','?')}/{hw.get('optim','?')}"
            log.info(f"🔍 Cross-check n=2: norms=[{n0:.2e}, {n1:.2e}], steps=[{s0},{s1}], "
                     f"norm_ratio={norm_ratio:.3f}, cos={cos:.3f}, distance={d:.3e}; "
                     f"wstep=[{_STREAM_STEP.get(md0.get('nodeKey'))},"
                     f"{_STREAM_STEP.get(md1.get('nodeKey'))}]; "
                     f"schema=[{sc0},{sc1}] hw=[{_hw_brief(md0)},{_hw_brief(md1)}]; "
                     f"a: bs={md0.get('actualBatchSize')} opt={md0.get('actualOptimizer')} "
                     f"asteps={md0.get('actualSteps')} seed={_seed_pair(md0)} "
                     f"tok={md0.get('tokensProcessed')}; "
                     f"b: bs={md1.get('actualBatchSize')} opt={md1.get('actualOptimizer')} "
                     f"asteps={md1.get('actualSteps')} seed={_seed_pair(md1)} "
                     f"tok={md1.get('tokensProcessed')}")
            # A raw L2 distance mixes two different failures: a delta with a much smaller
            # norm (a client that ran far fewer steps, or a non-projecting 4.12 next to a
            # projected 4.13) and a delta pointing elsewhere. The first is a scale problem,
            # the second a direction problem. Judge them separately: the step-normalised norm
            # ratio catches the scale mismatch, and the cosine catches divergence without
            # caring about step count or hardware.
            if norm_ratio > N2_MAX_NORM_RATIO or cos < N2_MIN_COS:
                log.warning(f"⚠️ Cross-check: 2-client mismatch (norms {n0:.2f}/{n1:.2f}, "
                            f"ratio {norm_ratio:.2f} > {N2_MAX_NORM_RATIO:.1f} or "
                            f"cos {cos:.3f} < {N2_MIN_COS:.2f}) — DISCARDING BOTH")
                return [], [], [], [d.path for d in dfs] + unreadable
        except Exception as e:
            log.error(f"n=2 distance check failed: {e}")
            return [], [], [], [d.path for d in dfs] + unreadable
        return [d.path for d in dfs], weights, [], unreadable
    try:
        dist_sq, bad, sq_norms = streaming_pairwise_sq_l2(dfs, max_ram_bytes=HARDEN["KRUM_RAM_BYTES"])
    except Exception as e:
        log.error(f"Cross-check distance computation failed: {e}, discarding all {len(dfs)}")
        return [], [], [], [d.path for d in dfs] + unreadable
    good = [i for i in range(len(dfs)) if not bad[i]]
    bad_idx = [i for i in range(len(dfs)) if bad[i]]
    for i in bad_idx: log.warning(f"🚩 Cross-check: NaN/Inf in delta {dfs[i].path}")
    if len(good) < 2:
        log.warning(f"🚩 Cross-check: only {len(good)}/{len(dfs)} good — flagging bad, discarding good")
        return [], [], [dfs[i].path for i in bad_idx] + unreadable, [dfs[i].path for i in good]
    core_i, core_j, core_dist_sq = None, None, float('inf')
    for ai in range(len(good)):
        for bi in range(ai + 1, len(good)):
            i, j = good[ai], good[bi]
            d = float(dist_sq[i, j].item())
            if d < core_dist_sq: core_dist_sq = d; core_i, core_j = i, j
    core_dist = math.sqrt(max(0.0, core_dist_sq))
    min_norm = math.sqrt(max(1.0, min(float(sq_norms[i].item()) for i in good)))
    abs_floor = 0.02 * min_norm
    ratio = CROSS_CHECK["DISTANCE_THRESHOLD_RATIO"]
    threshold = max(ratio * core_dist, abs_floor)
    kept_idx = [core_i, core_j]
    flagged_idx = list(bad_idx)
    for k in good:
        if k == core_i or k == core_j: continue
        d_ik = math.sqrt(max(0.0, float(dist_sq[core_i, k].item())))
        d_jk = math.sqrt(max(0.0, float(dist_sq[core_j, k].item())))
        min_k = min(d_ik, d_jk)
        if min_k > threshold:
            flagged_idx.append(k)
            log.warning(f"🚩 Cross-check outlier: {dfs[k].path} (min_dist_to_core={min_k:.4e} > threshold={threshold:.4e}, core_dist={core_dist:.4e}, floor={abs_floor:.4e})")
        else: kept_idx.append(k)
    if not any(f not in bad_idx for f in flagged_idx):
        log.info(f"✅ Cross-check: all {len(kept_idx)} kept (core_dist={core_dist:.4e}, threshold={threshold:.4e})")
    kept_paths = [dfs[i].path for i in kept_idx]
    flagged_paths = [dfs[i].path for i in flagged_idx]
    toks = [max(1, dfs[i].tokens) for i in kept_idx]
    total = sum(toks)
    weights = [t/total for t in toks] if total > 0 else [1.0/len(kept_idx)]*len(kept_idx)
    return kept_paths, weights, flagged_paths, unreadable

# ============ AGGREGATION (WITH ANTI-HALVING SAFEGUARDS) ============
_prev_weight_norm = {"v": 0.0}

def _compute_norm_server(path: str, model_size: int) -> float:
    """‖δ‖ of a stored delta, exactly as it will be applied.

    The old version always read `model_size * 2` bytes. For a sparse block that walks into
    the engram tail, or hits EOF and returns 0.0 — which the caller reads as "unreadable"
    and rejects. So a sparse delta could be stored and never aggregated.
    """
    try: df = open_delta(path, model_size)
    except Exception: return 0.0
    if getattr(df, "base_codec", "dense") == "sparse":
        if _sparse_norm_and_validate is not None:
            return float(_sparse_norm_and_validate(path, df, model_size))
        try:
            with open(path, 'rb') as f:
                f.seek(df.base_offset)
                raw = f.read(df.base_bytes)
            if len(raw) != df.base_bytes: return 0.0
            idx, vals = _parse_sparse_block(raw, model_size)
            if vals.numel() == 0 or not bool(torch.isfinite(vals).all()): return 0.0
            if bool((idx[1:] > idx[:-1]).all()):
                # canonical (ascending, unique) → the entry-list norm is the vector norm
                return math.sqrt(float(torch.sum(vals.double() ** 2).item()))
            _, v_u, _ = _canonical_sparse(idx, vals)
            return math.sqrt(float(torch.sum(v_u.double() ** 2).item()))
        except Exception:
            return 0.0
    try:
        with open(path, 'rb') as f:
            f.seek(df.base_offset)
            total_sq = 0.0; remaining = model_size; chunk = 4_194_304
            while remaining > 0:
                read = min(chunk, remaining)
                raw = f.read(read * 2)
                if len(raw) < read * 2: return 0.0
                arr = torch.from_numpy(np.frombuffer(raw, dtype=np.int16).copy()).view(torch.bfloat16).to(torch.float32)
                if not bool(torch.isfinite(arr).all()): return 0.0
                total_sq += float((arr * arr).sum().item())
                remaining -= read
    except Exception: return 0.0
    return math.sqrt(max(0.0, total_sq))

def _stale_pool_scale(weight_step: Optional[int], cur_step: int,
                      outer_lag: Optional[float] = None) -> float:
    """Smoothly damp online deltas trained from stale base weights.

    When ``outer_lag`` (accumulated DiLoCo outer-step movement since ``weight_step``)
    is known and ``STALE_DAMP_HALF_OUTER > 0``, damps purely by
    ``1 / (1 + outer_lag / half_outer)`` so bounded small pools are not
    double-penalized by raw update count.  Falls back to update-count damping
    ``1 / (1 + lag_updates / half_steps)`` when ``outer_lag`` is unavailable
    (e.g. across restarts) or when ``STALE_DAMP_HALF_OUTER <= 0``.
    """
    half_steps = float(globals().get("STALE_DAMP_HALF_STEPS", 32.0))
    half_outer = float(globals().get("STALE_DAMP_HALF_OUTER", 1.5))
    if half_outer > 0.0 and outer_lag is not None:
        try:
            ol = float(outer_lag)
            if ol == ol and ol != float("inf") and ol != float("-inf"):
                return 1.0 if ol <= 0.0 else 1.0 / (1.0 + ol / half_outer)
        except (TypeError, ValueError):
            pass
    if half_steps <= 0.0 or weight_step is None:
        return 1.0
    try:
        lag = max(0, int(cur_step) - int(weight_step))
    except (TypeError, ValueError):
        return 1.0
    if lag <= 0:
        return 1.0
    return 1.0 / (1.0 + lag / half_steps)


def apply_round_aggregation(ready_pool_list: List[dict]):
    global global_weights, global_step, _wsd_progress
    if not ready_pool_list:
        log.warning("⚠️ No pool results to aggregate"); return
    lr = _server_lr(global_step)
    wd = FL_CONFIG["WEIGHT_DECAY"]
    cap = FL_CONFIG["MAX_DELTA_APPLY_NORM"]
    mxn = FL_CONFIG["MAX_WEIGHT_NORM"]
    n_ref = _round_ref_steps(CROSS_CHECK.get("TARGET_LOCAL_STEPS"))
    step_before = global_step
    n_pools = len(ready_pool_list)
    # A3: weight pools by the tokens their merged delta represents instead of 1/n_pools.
    # Unknown counts count as one average pool so a pool is never silently dropped.
    raw_tokens = [_pool_token_count(pr) for pr in ready_pool_list]
    if CROWDGPT_AGG_MODE == "online":
        if ONLINE_STEP_TOKENS > 0:
            # Fixed DiLoCo token step unit (opt-in via CROWDGPT_ONLINE_STEP_TOKENS): bound
            # each pool's tokens by its server-assigned work budget (target_steps * target_bs
            # * maxSeqLen) so inflated client-reported tokensProcessed cannot inflate dt.
            _denom = float(ONLINE_STEP_TOKENS)
            verified_tokens = [_pool_verified_tokens(pr) for pr in ready_pool_list]
            pool_w = [min(1.0, (t / _denom) if t > 0 else (1.0 / _denom)) for t in verified_tokens]
        else:
            # Default adaptive round-EMA denominator + ROUND_WEIGHT_BUDGET cap (preserves
            # existing SERVER_LR scale while fractional-step momentum fixes noise/decay).
            _denom = max(1.0, _ROUND_TOKENS["est"])
            pool_w = [(t / _denom) if t > 0 else (1.0 / _denom) for t in raw_tokens]
    elif sum(raw_tokens) > 0:
        known = [t for t in raw_tokens if t > 0]
        fill = max(1, int(sum(known) / len(known)))
        w = [t if t > 0 else fill for t in raw_tokens]
        tot = float(sum(w))
        pool_w = [x / tot for x in w]
    else:
        pool_w = [1.0 / n_pools] * n_pools if n_pools else []
    if len(pool_w) != n_pools:            # never silently drop a pool
        pool_w = [1.0 / n_pools] * n_pools if n_pools else []
    stale_scales = []
    if CROWDGPT_AGG_MODE == "online":
        _sfn = globals().get("_stale_pool_scale")
        _lfn = globals().get("_pool_lag")
        if callable(_sfn):
            for idx_p, pr in enumerate(ready_pool_list):
                _ws = pr.get("weight_step")
                _ol = None
                if callable(_lfn) and _ws is not None:
                    try:
                        _, _ol = _lfn(_ws, step_before)
                    except Exception:
                        _ol = None
                try:
                    sc = float(_sfn(_ws, step_before, _ol))
                except TypeError:
                    sc = float(_sfn(_ws, step_before))
                stale_scales.append(round(sc, 4))
                if sc < 0.9999:
                    pool_w[idx_p] *= sc
    if CROWDGPT_AGG_MODE == "online" and ONLINE_STEP_TOKENS <= 0:
        # Legacy adaptive mode: cap the round's total weight against ROUND_WEIGHT_BUDGET.
        _want = float(sum(pool_w)) if pool_w else 0.0
        _left = max(0.0, ROUND_WEIGHT_BUDGET - _ROUND_WEIGHT["applied"])
        if _want > _left and _want > 0:
            _shrink = _left / _want
            pool_w = [w * _shrink for w in pool_w]
            log.warning(f"⚖️ Round weight budget: requested {_want:.4f}, "
                        f"left {_left:.4f} → pools scaled by {_shrink:.4f}")
    # The engram step below is written per *call*, not per delta, and `avg` is already
    # normalised, so it does not carry the pool weight.  Without this factor an online round
    # would move the engram once per pool instead of once per round — ~N times too fast.
    # In round mode sum(pool_w) == 1.0 exactly, so this is a no-op there.
    pw_total = float(sum(pool_w)) if pool_w else 0.0
    if pw_total <= 0.0:
        log.warning("⚖️ Round weight budget exhausted (pw_total=0); skipping update without mutating weights or step")
        for pool_result in ready_pool_list:
            for path, _weight in pool_result.get("deltas", []):
                try: os.remove(path)
                except Exception: pass
        return
    log.info(f"🧮 Merging {n_pools} pool result(s) "
             f"(lr={lr:.4f}, pool_w={[round(x, 4) for x in pool_w]}, wd={wd}, "
             f"delta_cap={cap}, max_norm={mxn}, targetOptSteps={n_ref or 'legacy'})")
    # A sparse delta is scattered straight into the resident weights, so the aggregation needs
    # a buffer for one 8 MB block, not for a 1.3 GB fp32 vector per peer.  Asking for 1.5 GB
    # anyway turns a healthy small VPS into "Round advances WITHOUT model update" — the one
    # failure this guard causes more often than it prevents.
    _dense_present = any(pr.get("deltas") and not _any_sparse(pr["deltas"]) for pr in ready_pool_list)
    if not _mem_guard(1.5 if _dense_present else 0.4, "pool aggregation"):
        PUB.event("agg_skipped", reason="memory", needGB=(1.5 if _dense_present else 0.4),
                  availGB=round(_avail_mem_gb(), 2))
        log.error("❌ Skipping aggregation — memory pressure. Round advances WITHOUT model update.")
        for pool_result in ready_pool_list:
            for path, _weight in pool_result.get("deltas", []):
                try: os.remove(path)
                except Exception: pass
        return
    mom = outer_momentum()
    wte_end = _wte_param_slice_end()
    wte_mom = wte_outer_momentum() if wte_end > 0 else mom
    grad_buf = _outer_grad_buffer() if (mom > 0 or wte_mom > 0) else None
    if (mom > 0 or wte_mom > 0) and grad_buf is None:
        mom = 0.0; wte_mom = 0.0
    engram_specs = []
    row_lim = HARDEN["ENGRAM_ROW_NORM_MAX"]
    total_applied = 0; total_tokens = 0; clipped_count = 0; rejected_count = 0
    step_scaled = 0; legacy_steps = 0; step_scales = []; pool_n_refs = []; lags = []
    # Validate deltas before mutating global_weights or outer momentum so an all-rejected
    # batch never shifts weights, decays velocity, or advances global_step.
    t_agg0 = time.monotonic()
    validated = []
    for pool_result, pw in zip(ready_pool_list, pool_w):
        pool_id = pool_result["pool_id"]
        _ptarget = pool_result.get("target_steps")
        if _ptarget:
            pool_n_ref = _round_ref_steps(_ptarget) or n_ref
        else:
            _pstats = _pool_delta_stats(pool_result.get("deltas", []))
            pool_n_ref = int(_pstats.get("optimizerSteps") or 0) or n_ref
        pool_n_refs.append(pool_n_ref)
        for path, weight in pool_result["deltas"]:
            md = _delta_metadata(path)
            if md is None:
                log.error(f"🚨 REJECTING {path}: metadata missing/corrupt")
                rejected_count += 1
                try: os.remove(path)
                except Exception: pass
                continue
            dnorm = float(md.get("delta_norm", 0.0))
            if not math.isfinite(dnorm) or dnorm <= 0:
                log.error(f"🚨 REJECTING {path}: delta_norm={dnorm}")
                rejected_count += 1
                try: os.remove(path)
                except Exception: pass
                continue
            try:
                df = open_delta(path, MODEL_SIZE)
                actual_norm = _compute_norm_server(path, MODEL_SIZE)
                if actual_norm <= 0:
                    log.error(f"🚨 REJECTING {path}: actual norm=0 or NaN/Inf")
                    rejected_count += 1
                    try: os.remove(path)
                    except Exception: pass
                    continue
                ratio_check = actual_norm / dnorm
                if ratio_check < 0.8 or ratio_check > 1.25:
                    log.error(f"🚨 REJECTING {path}: metadata={dnorm:.2f} vs actual={actual_norm:.2f}")
                    rejected_count += 1
                    try: os.remove(path)
                    except Exception: pass
                    continue
            except Exception as e:
                log.error(f"🚨 REJECTING {path}: open_delta failed: {e}")
                rejected_count += 1
                try: os.remove(path)
                except Exception: pass
                continue
            scale = (cap / dnorm) if (dnorm > cap > 0) else 1.0
            if scale < 1.0:
                clipped_count += 1
                log.warning(f"⚠️ Delta cap tripped for {path}: ‖δ‖={dnorm:.1f} > cap={cap:.1f}; scaled by {scale:.4f}")
            if _delta_opt_steps(md) is None:
                step_scale = 1.0
                legacy_steps += 1
            else:
                step_scale = _step_scale(pool_n_ref, md)
                if step_scale != 1.0: step_scaled += 1
            step_scales.append(round(step_scale, 4))
            eff = pw * weight * step_scale * scale
            validated.append((pool_id, path, weight, df, eff, pw))
    if not validated:
        PUB.event("agg_skipped", reason="all_rejected", rejected=rejected_count)
        log.warning(f"⚠️ All {rejected_count} delta(s) rejected; skipping update without mutating weights or step")
        return
    wsd_tokens = 0
    if WSD is not None:
        wsd_tokens = token_wsd.applied_tokens(
            ready_pool_list, validated, batch_size=CROSS_CHECK["TARGET_BATCH_SIZE"],
            seq_len=MODEL_CONFIG["maxSeqLen"], fallback_steps=CROSS_CHECK["TARGET_LOCAL_STEPS"],
            power_id=POWER_POOL_ID)
    # Exact fractional DiLoCo step applied by this call (1.0 in round mode; applied pool weight
    # in online mode). Scaling momentum continuously (beta ** dt, carry *= dt) preserves the
    # multi-step DiLoCo time constant and cuts online single-pool noise by ~4x.
    applied_pw = sum(pw_i * w_i for _pid, _p, w_i, _df, _eff, pw_i in validated)
    step_fraction = min(1.0, max(0.0, applied_pw)) if CROWDGPT_AGG_MODE == "online" else 1.0
    decoupled_wte = (grad_buf is not None and wte_end > 0 and abs(wte_mom - mom) > 1e-9)
    if mom > 0 or decoupled_wte:
        try:
            oscale = _outer_scales(lr=lr, momentum=mom, step_fraction=step_fraction)
        except TypeError:
            oscale = _outer_scales(lr=lr, momentum=mom)
    else:
        oscale = None
    if decoupled_wte:
        try:
            wte_oscale = _outer_scales(lr=lr, momentum=wte_mom, step_fraction=step_fraction)
        except TypeError:
            wte_oscale = _outer_scales(lr=lr, momentum=wte_mom)
    else:
        wte_oscale = None
    t_val = time.monotonic() - t_agg0
    _cap_base = globals().get("_capture_round_base_digest")
    if callable(_cap_base):
        _cap_base()
    t_base0 = time.monotonic()
    t_eng = 0.0
    _use_banded = (_open_base_delta_band_reader is not None)
    _mla_alpha = outer_mla_alpha() if _use_banded else 0.0
    _mla_prev_buf, _mla_stage_buf, _mla_has_prev, _mla_stage_path, _mla_sig = (
        _outer_mla_prev_buffer() if _mla_alpha > 0.0 else (None, None, False, None, None)
    )
    _mla_status = {"wrote": False}
    _mla_committed = False
    try:
        if _use_banded:
            pre_norm, norm, total_applied, total_tokens, engram_specs = _apply_base_deltas_banded(
                global_weights, grad_buf, validated, MODEL_SIZE, lr, wd, applied_pw,
                mom, wte_mom, wte_end, oscale, wte_oscale, lock=weights_lock,
                mla_prev_buf=_mla_prev_buf, mla_alpha=_mla_alpha, mla_has_prev=_mla_has_prev,
                mla_next_buf=_mla_stage_buf, mla_status=_mla_status,
            )
            t_base = time.monotonic() - t_base0
        else:
            with weights_lock:
                # Measure pre_norm BEFORE momentum carry and weight decay so the sanity gate
                # checks the true pre-update norm.
                pre_norm_sq = 0.0; cs = 10_000_000
                for i in range(0, MODEL_SIZE, cs):
                    chunk = global_weights[i:i + cs].float()
                    pre_norm_sq += torch.sum(chunk * chunk).item()
                    del chunk
                pre_norm = math.sqrt(pre_norm_sq)
                if grad_buf is not None:
                    # True DiLoCo Nesterov/heavy-ball velocity recurrence (outer_step.streaming_scales):
                    #   w += carry * v_{t-1}; v <- decay * v_{t-1}; then v += -sum(eff * d).
                    # Guard against a partial deploy where an older outer_step.py lacks "decay" so
                    # we log loudly instead of raising KeyError and freezing global_step.
                    if not decoupled_wte:
                        global_weights.add_(grad_buf, alpha=oscale["carry"])
                        if "decay" in oscale:
                            grad_buf.mul_(oscale["decay"])
                        else:
                            log.error("⚠️ outer_step.streaming_scales() missing 'decay' key — deploy the matching outer_step.py! Falling back to zeroing grad_buf.")
                            grad_buf.zero_()
                    else:
                        if mom > 0.0:
                            global_weights[wte_end:].add_(grad_buf[wte_end:], alpha=oscale["carry"])
                            if "decay" in oscale:
                                grad_buf[wte_end:].mul_(oscale["decay"])
                            else:
                                log.error("⚠️ outer_step.streaming_scales() missing 'decay' key — deploy the matching outer_step.py! Falling back to zeroing grad_buf.")
                                grad_buf[wte_end:].zero_()
                        else:
                            grad_buf[wte_end:].zero_()
                        if wte_mom > 0.0:
                            global_weights[:wte_end].add_(grad_buf[:wte_end], alpha=wte_oscale["carry"])
                            if "decay" in wte_oscale:
                                grad_buf[:wte_end].mul_(wte_oscale["decay"])
                            else:
                                grad_buf[:wte_end].zero_()
                            _OUTER["wte_zeroed"] = False
                        elif not _OUTER.get("wte_zeroed"):
                            # Zero stale wte velocity once; avoid dirtying 889 MiB of sparse zero pages every step.
                            grad_buf[:wte_end].zero_()
                            _OUTER["wte_zeroed"] = True
                if wd > 0.0:
                    global_weights.mul_(1.0 - lr * wd * applied_pw)
            for pool_id, path, weight, df, eff, _pw in validated:
                try:
                    if weight > 0:
                        with weights_lock:
                            if grad_buf is None:
                                stream_add_base_delta(global_weights, df, lr * eff)
                            elif decoupled_wte:
                                _scatter_base_delta_decoupled(global_weights, grad_buf, df, eff,
                                                              oscale, wte_oscale, wte_end, wte_mom)
                            else:
                                stream_add_base_delta_pair(global_weights,
                                                           oscale["weight"] * eff,
                                                           grad_buf, oscale["buffer"] * eff, df)
                        engram_specs.append((path, df, weight, eff))
                    total_applied += 1
                    total_tokens += df.tokens
                except Exception as e:
                    log.error(f"Failed to apply {path} (pool {pool_id}): {e}")
                    import traceback; traceback.print_exc()
                finally:
                    gc.collect(); _trim_heap()
            with weights_lock:
                norm_sq = 0.0; cs = 10_000_000
                for i in range(0, MODEL_SIZE, cs):
                    chunk = global_weights[i:i + cs].float()
                    norm_sq += torch.sum(chunk * chunk).item()
                    del chunk
                norm = math.sqrt(norm_sq)
            t_base = time.monotonic() - t_base0
        with weights_lock:
            if pre_norm > 0:
                ratio = (norm / pre_norm) if math.isfinite(norm) else float("nan")
                if (not math.isfinite(ratio)) or ratio < 0.70 or ratio > 1.50:
                    PUB.event("aggregation_reverted", step=step_before, norm_before=pre_norm, norm_after=norm, ratio=ratio)
                    log.error(f"🚨🚨 AGGREGATION SANITY FAIL: norm {pre_norm:.1f} → {norm:.1f} (ratio={ratio:.3f}). Reverting, NOT advancing step.")
                    reverted_step = step_before
                    _pre_snap = _WEIGHT_SNAPSHOTS.get(int(step_before))
                    _restored_snap = False
                    if CROWDGPT_AGG_MODE == "online" and _LAST_SAVED_STEP != step_before and _pre_snap is not None:
                        if _pre_snap.get("model_path") and os.path.exists(_pre_snap["model_path"]):
                            if _restore_tensor_from_bf16_file(_pre_snap["model_path"], global_weights):
                                if global_engram_weights is not None and _pre_snap.get("engram_path") and os.path.exists(_pre_snap["engram_path"]):
                                    _restore_tensor_from_bf16_file(_pre_snap["engram_path"], global_engram_weights)
                                _restored_snap = True
                                log.warning(f"↩️ Restored exact pre-step weights from disk snapshot (step {step_before})")
                        elif _pre_snap.get("model") is not None:
                            global_weights.copy_(_pre_snap["model"].to(dtype=global_weights.dtype))
                            if global_engram_weights is not None and _pre_snap.get("engram") is not None:
                                global_engram_weights.copy_(_pre_snap["engram"].to(dtype=global_engram_weights.dtype))
                            _restored_snap = True
                            log.warning(f"↩️ Restored exact pre-step weights from in-memory snapshot (step {step_before})")
                    reloaded = False
                    if not _restored_snap:
                        reloaded = load_model_weights() and load_engram_weights()
                        if reloaded:
                            if _LAST_SAVED_STEP is not None and _LAST_SAVED_STEP < step_before:
                                reverted_step = int(_LAST_SAVED_STEP)
                                log.warning(f"↩️ Disk checkpoint is from step {reverted_step}; syncing global_step {step_before} → {reverted_step}")
                        else:
                            log.error("🚨 Revert reload FAILED; in-memory weights still contain the discarded round")
                    if grad_buf is not None:
                        # The round was discarded, so its velocity is invalid: reset to zero.
                        grad_buf.zero_()
                        log.warning("Outer momentum buffer reset after revert")
                    if _mla_stage_path is not None or _mla_prev_buf is not None or _mla_alpha > 0.0:
                        _close_outer_mla_memmap(_mla_stage_buf)
                        _close_outer_mla_memmap(_mla_prev_buf)
                        _mla_stage_buf = None
                        _mla_prev_buf = None
                        _reset_outer_mla("norm_sanity_revert")
                        log.warning("Outer MLA buffer reset after revert")
                    with stats_lock: global_step = reverted_step
                    if WSD is not None and reloaded:
                        _load_wsd_checkpoint()
                    if reverted_step < step_before:
                        _rst_ema = globals().get("_reset_weight_ema")
                        if callable(_rst_ema): _rst_ema()
                    return
                else:
                    log.info(f"✅ Norm sanity: {pre_norm:.1f} → {norm:.1f} (ratio={ratio:.3f})")
            if _mla_stage_path is not None and _mla_status.get("wrote"):
                _mla_committed = _commit_outer_mla_staged(_mla_prev_buf, _mla_stage_buf, _mla_stage_path, _mla_sig)
                _mla_prev_buf = None
                _mla_stage_buf = None
            if norm > mxn:
                global_weights.mul_(mxn / norm)
                log.warning(f"⚠️ Weight norm {norm:.2f} clipped to {mxn}")
            if engram_specs and global_engram_weights is not None:
                _t_eng0 = time.monotonic()
                _apply_engram_tails_streaming(
                    engram_specs, int(MODEL_CONFIG.get("engramDim", MODEL_CONFIG["dim"])), ENG_NUM_BUCKETS,
                    row_lim, lr, HARDEN["ENGRAM_FULL_TRUST_WEIGHT"], global_engram_weights,
                )
                t_eng = time.monotonic() - _t_eng0
                gc.collect(); _trim_heap()
            every = anchor_every()
            if _ANCHOR["step"] is not None and _should_anchor(global_step + 1, every):
                # Measured at 65 M: this is the only change that closes MOSAIC's gap
                # to backprop (5.5854 vs 5.8121-5.8516 without, both at 488 rounds).
                try:
                    _ANCHOR["lastLoss"] = float(_ANCHOR["step"]())
                    _ANCHOR["rounds"] += 1
                    anchored = True
                except Exception as exc:                      # a broken deployment hook
                    log.error("❌ Anchor step failed at round %d: %s", global_step + 1, exc)
                    anchored = False
            else:
                anchored = False
            with stats_lock:
                global_step += 1
                if WSD is not None:
                    _wsd_progress = token_wsd.Progress(_wsd_progress.tokens + wsd_tokens,
                                                       _wsd_progress.since_step)
            _rec_aux = globals().get("_record_aux_applied_tokens")
            if callable(_rec_aux):
                try:
                    _rec_aux(ready_pool_list, validated)
                except Exception as e:
                    log.warning(f"⚠️ aux applied tokens not recorded: {e}")
            try:
                lags = _note_pool_lags(ready_pool_list, {v[0] for v in validated},
                                       step_before, step_fraction)
            except Exception as e:
                log.warning(f"⚠️ pool lag not recorded: {e}")
            if CROWDGPT_AGG_MODE == "online":
                # Credit round weight only once validation and the norm guard both pass.
                _ROUND_WEIGHT["applied"] += applied_pw
        # Release stale snapshot under shard_lock (<0.1 ms, strictly AFTER releasing weights_lock),
        # then persist state and run disk-streamed EMA outside BOTH locks (serialized by _apply_lock)
        # so HTTP /fl/task, _activate_pool, and /fl/submit/finalize never stall.
        with shard_lock:
            _release_weight_snapshot()      # stale by construction; rebuilt on demand
        save_global_state()
        _update_weight_ema(step_fraction, global_step)
    finally:
        for _pid, path, _w, _df, _eff, _pw in validated:
            try: os.remove(path)
            except Exception: pass
        if grad_buf is not None:
            _evict_below = float(globals().get("OUTER_MEMMAP_EVICT_BELOW_GB", 3.5))
            if CROWDGPT_AGG_MODE != "online" or _avail_mem_gb() < _evict_below:
                _evict_memmap(grad_buf, OUTER_MOMENTUM_FILE)
        _evict_below = float(globals().get("OUTER_MEMMAP_EVICT_BELOW_GB", 3.5))
        _want_evict = (CROWDGPT_AGG_MODE != "online" or _avail_mem_gb() < _evict_below)
        if _mla_stage_buf is not None:
            _close_outer_mla_memmap(_mla_stage_buf, _mla_stage_path, evict=False)
        if _mla_prev_buf is not None:
            _close_outer_mla_memmap(_mla_prev_buf, OUTER_MLA_PREV_FILE, evict=_want_evict)
        if _mla_stage_path is not None and (not _mla_committed) and _mla_stage_path.exists():
            try: _mla_stage_path.unlink()
            except OSError: pass
        if _mla_committed and _want_evict and OUTER_MLA_PREV_FILE.exists():
            _drop_page_cache(OUTER_MLA_PREV_FILE, sync=True)
        gc.collect(); _trim_heap()
    if anchored:
        PUB.event("anchor_step", step=global_step, loss=_ANCHOR["lastLoss"],
                  every=every, rounds=_ANCHOR["rounds"])
        log.info("⚓ Anchor step %d: full-model step on the true loss every %d rounds "
                 "(loss %.4f)", _ANCHOR["rounds"], every, _ANCHOR["lastLoss"])
    PUB.event("aggregation", step=global_step, pools=n_pools, applied=total_applied, rejected=rejected_count, clipped=clipped_count, tokens=total_tokens, norm=norm, lr=lr,
              poolWeights=[round(x, 4) for x in pool_w], stepScales=sorted(set(step_scales)),
              poolNRefs=pool_n_refs,
              stepScaled=step_scaled, legacySteps=legacy_steps, maxDeltaApplyNorm=cap,
              outerMomentum=mom, wteOuterMomentum=wte_mom, outerMlaAlpha=round(float(_mla_alpha), 4),
              stepFraction=round(step_fraction, 4),
              outerDecay=round(oscale.get("decay", 0.0), 5) if oscale else 0.0,
              poolLag=[l for l, _o in lags],
              poolLagOuter=[round(o, 3) if o is not None else None for _l, o in lags])
    # The single number that decides whether learning is fast or slow: how much of ||W|| the
    # update actually moved. 0.3%/round over 3h is what v1.5 was doing; the LR is the knob.
    drel = ((norm - pre_norm) / pre_norm) if pre_norm > 0 else 0.0
    _ROUND_TOKENS["seen"] += total_tokens
    log.info(f"✅ SGD step {global_step}: applied {total_applied}, rejected {rejected_count}, "
             f"tokens={total_tokens:,}, norm={norm:.2f}, moved={drel * 100:+.4f}% of ||W||, "
             f"lr={lr:.4f}, clipped={clipped_count}/{total_applied}, "
             f"step_scaled={step_scaled}, legacy_steps={legacy_steps}, "
             f"elapsed={time.monotonic() - t_agg0:.1f}s (val={t_val:.1f}s base={t_base:.1f}s eng={t_eng:.1f}s)"
             + (f", pool_lag={[l for l, _o in lags]}" if lags else "")
             + (f", outer_mla={_mla_alpha:.2f}" if _mla_alpha > 0.0 else "")
             + (f", outer_momentum={mom} (wte={wte_mom}, dt={step_fraction:.4f}, decay={oscale.get('decay', 0.0):.5f}, x{oscale.get('factor', 1.0):.3f} update)" if ((mom > 0 or decoupled_wte) and oscale) else ""))
    if CROWDGPT_AGG_MODE == "online":
        # A checkpoint is 2.6 GB of model + 1.4 GB of engram.  Writing it per update would be
        # ~4 GB every few minutes in online mode; every AGG_CHECKPOINT_EVERY updates keeps the
        # rollback point fresh without thrashing the disk.  In enforce mode, defer checkpoint
        # writes to _finish_with_loss_check() at round end so *_latest.bin remains the pre-round
        # rollback point.
        if HARDEN["LOSS_CHECK_MODE"] in ("off", "log") and global_step % AGG_CHECKPOINT_EVERY == 0:
            handle_checkpoints()
    elif HARDEN["LOSS_CHECK_MODE"] == "off":
        handle_checkpoints()
    gc.collect(); _trim_heap()

# ============ FASTAPI + /fl/* ENDPOINTS ============
limiter = Limiter(key_func=get_remote_address)
app = FastAPI(title="CrowdGPT Continuous FL Coordinator", version=SERVER_VERSION)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
@app.middleware("http")
async def _measure_control_plane(request: Request, call_next):
    """Count control-plane bytes; bulk object PUTs are deliberately excluded."""
    path = request.url.path
    counted = path.startswith("/fl/") and not path.startswith("/fl/object")
    if counted:
        try: CONTROL_PLANE["bytesIn"] += int(request.headers.get("content-length") or 0)
        except ValueError: pass
    response = await call_next(request)
    if counted:
        CONTROL_PLANE["requests"] += 1
        try: CONTROL_PLANE["bytesOut"] += int(response.headers.get("content-length") or 0)
        except ValueError: pass
        CONTROL_PLANE["round"] = round_state["current_round"]
    return response

# ---- refusal ledger ----------------------------------------------------------------
# A refused submission is the most expensive failure this system has: the peer has already
# spent its local steps and its upload, and the pool it belonged to loses a member.  Until
# now the only trace was a log.warning inside a file dominated by per-poll chatter, so a peer
# that uploaded dense deltas for twelve hours looked exactly like a peer that never tried —
# 176 lost training cycles with nothing in /api/public_log or /fl/round_status to show it.
# Everything answering >= 400 under /fl/ is now counted and published, so one GET on
# /fl/round_status is enough to diagnose the fleet.
_REFUSED: Dict[str, int] = {}
_REFUSED_LOCK = threading.Lock()


def _refusal_detail(response) -> str:
    """The machine-readable reason out of an error response body, if there is one."""
    try:
        body = getattr(response, "body", b"") or b""
        if body[:1] != b"{": return ""
        detail = json.loads(body).get("detail")
        if isinstance(detail, dict):
            detail = detail.get("reason") or detail.get("detail") or detail
        return str(detail)[:90]
    except Exception:
        return ""


_PEER_KEY_IN_TEXT = re.compile(r"\b(ip|user):[^\s)]+")
_UUID_IN_TEXT = re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.I)

def _public_refusal_detail(detail: str) -> str:
    """A refusal reason as /fl/round_status may show it. That route answers anyone, and a ban
    reason names the peer: `client banned (ip:<address>)`, `account suspended (<uuid>)`."""
    return _UUID_IN_TEXT.sub("<id>", _PEER_KEY_IN_TEXT.sub(r"\1:<hidden>", detail))


@app.middleware("http")
async def _count_refusals(request: Request, call_next):
    response = await call_next(request)
    if response.status_code < 400 or not request.url.path.startswith("/fl/"):
        return response
    def _record_refusal():
        detail = _public_refusal_detail(_refusal_detail(response))
        key = f"{request.url.path}|{response.status_code}|{detail}"
        with _REFUSED_LOCK:
            n = _REFUSED.get(key, 0) + 1
            _REFUSED[key] = n
            if len(_REFUSED) > 256:
                # `detail` can carry client-controlled text (e.g. "Unsupported delta codec: X/Y"),
                # so the key space is not bounded by us: prune the tail rather than grow forever.
                for k in sorted(_REFUSED, key=_REFUSED.get)[:64]:
                    _REFUSED.pop(k, None)
        if n == 1 or n % 25 == 0:
            PUB.event("refused", path=request.url.path, status=response.status_code,
                      detail=detail or "?", n=n, user=PUB.who(get_client_key(request)),
                      version=request.headers.get("X-Client-Version"),
                      codec=request.headers.get("X-Client-Delta-Codec"))
    try:
        _rit = globals().get("run_in_threadpool")
        if _rit is not None:
            await _rit(_record_refusal)
        else:
            _record_refusal()
    except Exception:
        pass
    return response

@app.middleware("http")
async def _stamp_country_middleware(request: Request, call_next):
    if request.url.path == "/health":
        return await call_next(request)
    response = await call_next(request)
    _rit = globals().get("run_in_threadpool")
    if _rit is not None:
        await _rit(stamp_client_country, request)
    else:
        stamp_client_country(request)
    return response

@app.get("/api/geo")
def api_geo(mode: str = "active"):
    """
    mode=active      → clients seen within IP_TIMEOUT_S  (live)
    mode=round       → clients participating in current round
    mode=registered  → all client_hardware entries with a country (in-memory)
    mode=all_time    → every client ever seen, dedup'd per user (persisted)
    """
    if mode not in ("active", "round", "registered", "all_time"):
        mode = "active"
    now = time.time()
    alpha_counts: Dict[str, int] = {}

    if mode == "all_time":
        with user_countries_lock:
            for entry in user_countries.values():
                cc = entry.get("country")
                if cc:
                    alpha_counts[cc] = alpha_counts.get(cc, 0) + 1
    else:
        if mode == "active":
            keys = [ck for ck, ts in list(active_clients.items())
                    if now - ts <= FL_CONFIG["IP_TIMEOUT_S"]]
        elif mode == "round":
            keys = list(round_state.get("participating_clients", {}).keys())
        else:  # registered
            keys = list(client_hardware.keys())
        for ck in keys:
            cc = (client_hardware.get(ck) or {}).get("country")
            if cc:
                alpha_counts[cc] = alpha_counts.get(cc, 0) + 1

    numeric_counts: Dict[str, int] = {}
    for cc, n in alpha_counts.items():
        num = _alpha2_to_numeric(cc)
        if num:
            numeric_counts[num] = numeric_counts.get(num, 0) + n

    return {
        "mode": mode,
        "window_s": FL_CONFIG["IP_TIMEOUT_S"] if mode == "active" else None,
        "total": sum(alpha_counts.values()),
        "by_alpha2":  dict(sorted(alpha_counts.items(),  key=lambda kv: (-kv[1], kv[0]))),
        "by_numeric": dict(sorted(numeric_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
        "generatedAt": datetime.now(timezone.utc).isoformat(),
    }


@app.get("/api/admin/geo_debug")
def admin_geo_debug(request: Request, secret: str = ""):
    """One-shot diagnostic: tells you exactly what the server sees."""
    if not _admin_ok(_admin_secret(request, secret)): raise HTTPException(403, "Invalid secret")
    now = time.time()
    peer = request.client.host if request.client else "?"
    return {
        "backend": _GEOIP_BACKEND or "disabled",
        "self": {
            "peer_ip":          peer,
            "is_trusted":       _peer_in_trusted(request),
            "trusted_nets":     [str(n) for n in HARDEN["TRUSTED_PROXY_NETS"]],
            "cf_ipcountry":     request.headers.get("cf-ipcountry"),
            "cf_connecting":    request.headers.get("cf-connecting-ip"),
            "resolved_ip":      get_client_ip(request),
            "resolved_country": get_client_country(request),
        },
        "counts": {
            "active_clients":           len(active_clients),
            "client_hardware":          len(client_hardware),
            "hardware_with_country":    sum(1 for hw in client_hardware.values() if hw.get("country")),
            "user_countries_persisted": len(user_countries),
        },
        "sample_hardware": [
            {"ck": ck[:40], "country": hw.get("country"),
             "age_s": int(now - hw.get("last_seen", now))}
            for ck, hw in list(client_hardware.items())[:10]
        ],
    }


@app.post("/api/admin/test_country")
def admin_test_country(request: Request = None, secret: str = "", client_key: str = "", country: str = ""):
    """Inject a fake country for a fake client — proves the map works."""
    if not _admin_ok(_admin_secret(request, secret)): raise HTTPException(403, "Invalid secret")
    cc = (country or "").upper()
    if len(cc) != 2: raise HTTPException(400, "country must be 2 letters")
    if not client_key: raise HTTPException(400, "client_key required")
    hw = client_hardware.setdefault(client_key, {})
    hw["country"] = cc
    hw["last_seen"] = time.time()
    active_clients[client_key] = time.time()
    _record_user_country(client_key, cc, "0.0.0.0")
    return {"ok": True, "client_key": client_key, "country": cc}

# Auth is a Bearer header, never a cookie, so cross-origin requests never need credentials. With
# allow_credentials=True Starlette echoed each site's origin back with Allow-Credentials: true.
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_credentials=False,
    allow_methods=["*"], allow_headers=["*"],
    expose_headers=["X-Task-Id", "X-Shard-Id", "X-Chunk-Idx", "X-Global-Step",
                    "X-Model-Size", "X-Quantized", "X-Round", "X-Status",
                    "X-Pool-Id", "X-Pool-Fill"],
)

def _task_alive_for(task_id: str, client_key: str) -> bool:
    meta = db["tasks"].get(task_id)
    if not meta or meta.get("round") != round_state["current_round"]: return False
    with pool_lock:
        pool = pools.get(meta.get("poolId"))
        return bool(pool) and pool["status"] == "training" and client_key in pool["clients"]

@app.get("/fl/heartbeat")
def heartbeat(request: Request, taskId: Optional[str] = None):
    if _banned_reason(request):
        return Response(content='{"status":"blocked"}', media_type="application/json")
    client_key = get_client_key(request)
    active_clients[client_key] = time.time()
    if client_key in client_hardware:
        client_hardware[client_key]["last_seen"] = time.time()
    if not taskId:
        return Response(content='{"status":"ok"}', media_type="application/json")
    _crt = globals().get("CANARY_RT")
    if _crt is not None and CANARY_POLICY.is_canary_task_id(taskId):
        return Response(content=json.dumps(_crt.heartbeat(taskId, client_key)), media_type="application/json")
    task = "active" if _task_alive_for(taskId, client_key) else "gone"
    return Response(content=json.dumps({"status": "ok", "task": task}), media_type="application/json")

@app.post("/fl/task/release")
def release_task(request: Request, taskId: str):
    """The client gives its pool task back because it can't finish it in time.  The member
    leaves the pool at once, so its seat can be offered while there is still time to use it,
    instead of the pool waiting POOL_COMPLETE_S for a delta that won't come."""
    if _banned_reason(request):
        return Response(content='{"status":"blocked"}', media_type="application/json")
    client_key = get_client_key(request)
    active_clients[client_key] = time.time()
    _crt = globals().get("CANARY_RT")
    if _crt is not None and CANARY_POLICY.is_canary_task_id(taskId):
        c_status, _tid = _crt.release_task(taskId, client_key)
        if c_status == "already_submitted":
            raise HTTPException(status_code=409, detail="already_submitted")
        return {"status": "ok", "released": c_status == "released", "canary": True}
    status, to_complete = _release_task(taskId, client_key, time.time())
    if to_complete is not None: _spawn_pool_completion(to_complete)
    if status == "already_submitted":
        raise HTTPException(status_code=409, detail="already_submitted")
    return {"status": "ok", "released": status == "released"}

def _client_max_round_hours(round_elapsed_hours: float, now: float) -> float:
    """The round hour by which a polling client should be done.

    An admin force_end_at pulls it in, the same way _round_time_left_s does for task refusal."""
    time_left = round_state["round_duration_hours"] - round_elapsed_hours
    if time_left < 0.25:
        client_max = round_state["round_duration_hours"]
    else:
        client_max = round_elapsed_hours + ROUND_CONFIG["TARGET_SUBMISSION_HOURS"]
    forced = round_state.get("force_end_at")
    if forced is not None:
        try:
            forced_left_h = (float(forced) - now) / 3600.0
        except (TypeError, ValueError):
            forced_left_h = float("inf")
        if math.isfinite(forced_left_h):
            # A forced end that is already past must not send a budget that lies behind now.
            client_max = min(client_max, round_elapsed_hours + max(0.0, forced_left_h))
    return client_max

@app.get("/fl/round_status")
def get_round_status(request: Request):
    _reason = _banned_reason(request)
    if _reason: raise HTTPException(status_code=403, detail=_reason)
    client_key = get_client_key(request)
    active_clients[client_key] = time.time()
    _crt = globals().get("CANARY_RT")
    if _crt is not None:
        _canary_rs = _crt.route_round_status(request, client_key)
        if _canary_rs is not None:
            return _canary_rs
    # Aggregation holds shard_lock for minutes; known clients must not queue behind it on every poll.
    if client_key not in round_state["participating_clients"]:
        with shard_lock:
            if client_key not in round_state["participating_clients"]:
                round_state["participating_clients"][client_key] = {"joined": time.time(), "submitted": False, "ultimatum_sent": False}
                _persist_round_state()
    in_cooldown = (time.time() - round_state["last_aggregation_time"]) < ROUND_CONFIG["AGGREGATION_COOLDOWN_SEC"]
    round_elapsed_hours = (time.time() - round_state["round_start_time"]) / 3600
    client_max_round = _client_max_round_hours(round_elapsed_hours, time.time())
    with pool_lock:
        mm = {"poolSize": MATCHMAKING["POOL_SIZE"], "activePools": len(pools),
            "formingPools": sum(1 for p in pools.values() if p["status"] == "forming"),
            "trainingPools": sum(1 for p in pools.values() if p["status"] == "training"),
            "readyPools": len(ready_pools)}
    # Why work is being dropped, without reading server.log.  `refusals` is every >=400 under
    # /fl/ since start (path|status|reason -> count); `denseDeltas` is the peers that submitted
    # a DENSE delta, with their age in seconds — accepted, but they are the ones to nudge.
    with _REFUSED_LOCK:
        refusals = dict(sorted(_REFUSED.items(), key=lambda kv: -kv[1])[:20])
    dense_senders = sorted(_dense_liars_snapshot(_DENSE_LIAR_TTL_S).items(),
                           key=lambda kv: kv[1])[:20]
    dense_senders = [(PUB.who(k), int(age)) for k, age in dense_senders]   # anonymous / salted name, never the key
    return {"current_round": round_state["current_round"], "round_elapsed_hours": round_elapsed_hours,
        "max_round_hours": client_max_round, "round_duration_hours": round_state["round_duration_hours"],
        "clients_in_round": len(round_state["participating_clients"]),
        "submitted_clients": sum(1 for c in round_state["participating_clients"].values() if c["submitted"]),
        "in_cooldown": in_cooldown, "global_step": global_step, "modelVersion": MODEL_VERSION,
        "next_round_ready": not in_cooldown and round_state["last_aggregation_time"] > 0,
        "is_aggregating": round_state.get("is_aggregating", False),
        "force_end_at": round_state.get("force_end_at"),
        "hfDirectDownloads": bool(_build_hf_weights_metadata("bf16")),
        "requiredDeltaCodec": CLIENT_CODEC, "sparseFrac": CLIENT_SPARSE_FRAC,
        "engramCodec": CLIENT_ENGRAM_CODEC, "engramCodecPolicy": ENGRAM_CODEC_POLICY,
        "outerMomentum": outer_momentum(), "wteOuterMomentum": wte_outer_momentum(),
        "outerMlaAlpha": round(float(outer_mla_alpha()), 4),
        "weightEma": {"enabled": weight_ema_enabled(), "mode": weight_ema_mode(),
                      "diskMode": _EMA.get("mode"), "clockUnit": _EMA.get("clock_unit"),
                      "powerGamma": weight_ema_power_gamma(), "decay": weight_ema_decay(),
                      "minDt": weight_ema_min_dt(), "pendingDt": round(float(_EMA.get("pending_dt", 0.0)), 4),
                      "updates": int(_EMA.get("updates", 0)), "step": int(_EMA.get("step", 0))},
        "hfStaleSteps": HF_STALE_STEPS, "hfRevisionsCached": len(_HF_REVISIONS),
        "hfUploadSteps": _hf_upload_steps(hf_revision_global_step), "hfUpload": _hf_upload_status(),
        "staleDampHalfSteps": STALE_DAMP_HALF_STEPS,
        "onlineQueueDepth": len(_online_agg_queue),
        "taskFlow": {"streams": _TASK_FLOW["streams"], "metadataOnly": _TASK_FLOW["metadata_only"],
                     "bytesPerStream": (MODEL_SIZE + ENG_PARAMS) * 2,
                     "taskGB": round(_TASK_FLOW["streams"] * (MODEL_SIZE + ENG_PARAMS) * 2 / 1e9, 1),
                     "hfLag": max(0, int(global_step) - int(hf_revision_global_step)) if current_hf_revision else None,
                     "hfStaleSteps": HF_STALE_STEPS},
        "minClientVersion": _min_client_version or None, "hfPatchMode": _HF_DIFF.mode,
        "cohortSize": MATCHMAKING["POOL_SIZE"],
        "maxCohortSize": POOL_POLICY.hard_cap(MATCHMAKING["POOL_SIZE"], MATCHMAKING["POOL_OVERFLOW_MAX"]),
        "matchmaking": mm, "controlPlane": dict(CONTROL_PLANE),
        "refusals": refusals, "denseDeltaPolicy": DENSE_DELTA_POLICY, "denseDeltas": dense_senders,
        "objectiveGate": objective_gate_state(), "anchor": anchor_state_now()}

def _parse_client_batch_sizes(headers, model_version: str = "v1.6") -> Tuple[int, int]:
    """Return ``(bs, bs_declared)`` from client headers.

    On v1.7 (4096-token context), prefer ``X-Client-Batch-Size-V17`` /
    ``X-Client-Batch-Size-Declared-V17`` when supplied so 2048-token v1.6 sizing
    does not over-size borderline GPUs; v1.6 always reads the standard headers.
    """
    raw_bs = headers.get("X-Client-Batch-Size")
    raw_decl = headers.get("X-Client-Batch-Size-Declared")
    if model_version != "v1.6":
        v17_bs = headers.get("X-Client-Batch-Size-V17")
        v17_decl = headers.get("X-Client-Batch-Size-Declared-V17")
        if v17_bs:
            raw_bs = v17_bs
        if v17_decl:
            raw_decl = v17_decl
    try:
        bs = max(0, int(raw_bs or 0))
    except (TypeError, ValueError):
        bs = 0
    try:
        bs_decl = max(0, int(raw_decl or 0))
    except (TypeError, ValueError):
        bs_decl = 0
    return bs, bs_decl

def _parse_nonneg_int_header(v, default: int = 0, max_val: int = 1_000_000) -> int:
    if v is None:
        return default
    try:
        n = int(str(v).strip())
    except (TypeError, ValueError):
        return default
    if n < 0:
        return default
    return min(n, max_val)

def _parse_nonneg_float_header(v, default: float = 0.0, max_val: float = 4096.0) -> float:
    if v is None:
        return default
    try:
        x = float(str(v).strip())
    except (TypeError, ValueError):
        return default
    if not math.isfinite(x) or x < 0.0:
        return default
    return min(x, max_val)

def _reconcile_training_assignment(client_key: str, reported_kernel: str) -> bool:
    """Release a task the client's current backend/optimizer can no longer run.
    A client can switch backends or lose a capability while its pool assignment is
    still alive (for example PyTorch CUDA to RS-CUDA, which only supports AdamW32).
    Without releasing it the coordinator keeps handing out the same incompatible
    task, and the client exits in a loop instead of being re-matched."""
    with pool_lock:
        pid = client_pool_map.get(client_key)
        pool = pools.get(pid) if pid else None
        current = round_state["current_round"]
        if not pool or pool["status"] != "training" or pool.get("round", current) != current:
            return False
        task_id = pool.get("task_id")
        task = db["tasks"].get(task_id)
        if not task or task.get("round") != current:
            return False

        reasons = []
        target_ac = str(pool.get("target_autocast") or task.get("targetAutocast")
                        or CROSS_CHECK["TARGET_AUTOCAST"] or "").strip().lower()
        target = pool.get("target_deltanet_kernel") or task.get("targetDeltaNetKernel")
        # A failed /fl/task/release must not pin a Torch-only client to the
        # same FLA task. Preserve submitted work and the other peers' kernel.
        if (MODEL_VERSION != "v1.6" and reported_kernel == "torch" and target == "fla"
                and target_ac != "fp32"):
            reasons.append("pool requires FLA DeltaNet, client reports torch")
        if not _pools_compatible(_hw_signature(client_key), pool.get("hardware_sig") or (),
                                 allow_fallback=True):
            reasons.append("backend/engine no longer matches the pool")
        target_opt = _norm_opt(pool.get("target_optimizer") or task.get("targetOptimizer")
                               or CROSS_CHECK["TARGET_OPTIMIZER"])
        can_fp32, can_8bit = _client_opt_caps(client_key)
        if target_opt == "adamw8bit" and not can_8bit:
            reasons.append("pool requires AdamW8bit, client reports 8-bit unavailable")
        elif target_opt == "adamw_fp32" and not can_fp32:
            reasons.append("pool requires fp32 AdamW, client cannot run it")
        hw = client_hardware.get(client_key) or {}
        if target_ac == "bf16" and str(hw.get("autocast") or "").strip().lower() != "bf16":
            reasons.append(f"pool requires bf16, client reports {hw.get('autocast') or 'unknown'}")
        if not reasons:
            return True
        log.info(f"🔀 {client_key}: releasing incompatible task {task_id} of pool {pool['pool_id']} "
                 f"({'; '.join(reasons)}); re-matching")
        # pool_lock is reentrant. Check and release the same assignment atomically.
        status, to_complete = _release_task(task_id, client_key, time.time())
    if to_complete is not None:
        _spawn_pool_completion(to_complete)
    return status != "released"

@app.get("/fl/task")
def get_task(request: Request, format: str = "bf16", skip_weights: bool = False):
    _crt = globals().get("CANARY_RT")
    _canary_leased = False
    if _crt is not None and _crt.registry.has_tracks():
        try:
            _canary_leased = _crt.has_active_canary_lease(get_client_key(request))
        except Exception:
            _canary_leased = False
    supports_patches = skip_weights and request.headers.get("X-Client-Checkpoint-Diff") == "xor-zlib-v1"
    if not _canary_leased and getattr(globals().get("_HF_DIFF"), "mode", None) == "periodic" and not supports_patches:
        raise HTTPException(status_code=426, detail="This coordinator requires verified HF checkpoint diffs")
    if not _canary_leased and USE_SPK3 and request.headers.get("X-Client-SPK3") != spk3.TAG:
        raise HTTPException(status_code=426, detail="This coordinator requires Crowd v1.7 SPK3 support")
    if not _canary_leased and round_state.get("is_aggregating", False):
        return Response(content=json.dumps({"status": "wait", "message": "Server aggregating"}).encode(),
                        media_type="application/json", headers={"X-Status": "wait"})
    _reason = _banned_reason(request)
    if _reason: raise HTTPException(status_code=403, detail=_reason)
    _gate = _version_gate(request)
    if _gate is not None: return _gate
    _codec_gate = _delta_codec_gate(request)
    if _codec_gate is not None: return _codec_gate
    _engram_gate = _engram_codec_gate(request)
    if _engram_gate is not None: return _engram_gate
    client_ip = get_client_ip(request)
    client_key = get_client_key(request)
    _canary_bypass_mv = bool(_crt is not None and _crt.has_compatible_canary_for_request(request, client_key))
    if not _canary_bypass_mv:
        _model_gate = _model_version_gate(request)
        if _model_gate is not None: return _model_gate
    _capture_client_key(client_key, request)
    active_clients[client_key] = time.time()
    _note_task_ask(client_key)
    _cli_bs, _cli_bs_decl = _parse_client_batch_sizes(request.headers, globals().get("MODEL_VERSION", "v1.6"))
    client_hardware[client_key] = {
        "backend":  (request.headers.get("X-Client-Backend")    or "").upper(),
        "bs":        _cli_bs,
        # Declared at startup; an OOM downscale lowers "bs" but not this, so a
        # volunteer that runs out of VRAM keeps one identity for its whole life.
        "bs_declared": _cli_bs_decl,
        "oom_downscales": _parse_nonneg_int_header(request.headers.get("X-Client-Oom-Downscales")),
        "vram_gb":   _parse_nonneg_float_header(request.headers.get("X-Client-Vram-Gb")),
        # Measured training throughput; None from clients that do not send it (or send junk).
        "tok_s":     _parse_tokens_per_sec(request.headers.get("X-Client-Tokens-Per-Sec")),
        "tok_s_bf16": _parse_tokens_per_sec(request.headers.get("X-Client-Tokens-Per-Sec-Bf16")),
        "tok_s_fp32": _parse_tokens_per_sec(request.headers.get("X-Client-Tokens-Per-Sec-Fp32")),
        "gpu":       request.headers.get("X-Client-Gpu-Name")      or "",
        "autocast": (request.headers.get("X-Client-Autocast")   or "any").lower(),
        "optim":    (request.headers.get("X-Client-Optim")      or "any").lower(),
        # NEW in v2.7: pool-wide optimizer is decided by weakest-link capability
        "optim_can_fp32": _parse_bool_header(request.headers.get("X-Client-Optim-Can-Fp32")),
        "optim_can_8bit": _parse_bool_header(request.headers.get("X-Client-Optim-Can-8bit")),
        # NEW (v2.6): prefer client header; infer from GPU name when absent
        "compute_cap": ((request.headers.get("X-Client-Compute-Cap") or "").lower().strip()
                        or _infer_compute_cap(
                            request.headers.get("X-Client-Gpu-Name") or "",
                            request.headers.get("X-Client-Backend") or "")),
        "client_ip": client_ip,             # ← NEW: used by same-actor pool check
        "engine": _parse_client_engine(request.headers.get("X-Client-Engine")),
        "engram": request.headers.get("X-Client-Engram", "1") != "0",
        "engram_codec": (request.headers.get("X-Client-Engram-Codec") or "bf16").strip().lower(),
        "compiled": _parse_bool_header(request.headers.get("X-Client-Compiled")),
        "spk3": request.headers.get("X-Client-SPK3") == spk3.TAG,
        "checkpoint_diff": supports_patches,
        "supports_target_lr": _parse_bool_header(request.headers.get("X-Client-Target-Lr")) is True,
        "supports_target_warmup": _parse_bool_header(request.headers.get("X-Client-Target-Warmup")) is True,
        "model_versions": sorted(_parse_client_model_versions(request.headers.get("X-Client-Model-Versions"))),
        "deltanet_kernel": ((request.headers.get("X-Client-DeltaNet-Kernel") or "").strip().lower()
                            if (request.headers.get("X-Client-DeltaNet-Kernel") or "").strip().lower() in ("fla", "torch")
                            else ""),
        # Browser training recipe:
        #   "desktop-v2" = CrowdGPT-Web with FP32 control tensors + deterministic BF16 stochastic rounding
        #   "desktop"    = legacy pre-fix CrowdGPT-Web (packed BF16 RNE AdamW; isolated from desktop FP32 & desktop-v2)
        "train_recipe": (
            (request.headers.get("X-Client-Train-Recipe") or "").strip().lower()
            if (request.headers.get("X-Client-Train-Recipe") or "").strip().lower() in ("desktop", "desktop-v2")
            else ""
        ),
        "last_seen": time.time(),
    }
    hw = client_hardware[client_key]
    # ── Force fp32 for legacy/divergent archs and WebGPU ──
    # DirectML always (its reported name is display-only and must not un-force fp32; see _hw_signature).
    # WebGPU has no bf16 type in WGSL, so browser pools are always fp32 and AdamW fp32.
    _backend = (hw.get("backend") or "").upper()
    if _backend == "WEBGPU":
        hw["optim"] = "adamw_fp32"
        hw["optim_can_fp32"] = True
        hw["optim_can_8bit"] = False
    if _backend_forces_fp32(_backend) or _force_fp32_arch(hw.get("gpu") or ""):
        native_ac = hw["autocast"]
        hw["autocast"] = "fp32"
        # Only when it actually changes something: a client that is already fp32 (MPS, CPU, a
        # pre-degraded card) re-polls every few seconds, and logging "was=fp32" each time wrote
        # 11 693 of the log's 27 207 forcing-fp32 lines, burying the refusals that matter.
        if native_ac != "fp32":
            log.info(f"⚙️ {client_key}: forcing fp32 (gpu='{hw['gpu'] or '?'}', arch={_gpu_arch_class(hw['gpu'])}, was={native_ac})")
    log.info(f"📡 /fl/task from {client_key} ({client_ip}) "
             f"backend={hw['backend']} bs={hw['bs']} vram={hw['vram_gb']:.1f}GB "
             f"autocast={hw['autocast']} optim={hw['optim']} "
             f"arch={_gpu_arch_class(hw['gpu'])} card={_gpu_card_class(hw['gpu'])}")
    if _free_disk_bytes() < HARDEN["MIN_FREE_DISK_TASK_BYTES"]:
        return Response(content=json.dumps({"status": "wait", "message": "Server storage full"}).encode(),
                        media_type="application/json", headers={"X-Status": "wait"})
    if _crt is not None:
        _canary_resp = _crt.maybe_serve_task(request, client_key, fmt=format, skip_weights=skip_weights)
        if _canary_resp is not None:
            return _canary_resp
        # Client had a canary lease that just expired/dropped before serving: re-run canonical gates!
        if _canary_leased:
            if getattr(globals().get("_HF_DIFF"), "mode", None) == "periodic" and not supports_patches:
                raise HTTPException(status_code=426, detail="This coordinator requires verified HF checkpoint diffs")
            if USE_SPK3 and request.headers.get("X-Client-SPK3") != spk3.TAG:
                raise HTTPException(status_code=426, detail="This coordinator requires Crowd v1.7 SPK3 support")
            if round_state.get("is_aggregating", False):
                return Response(content=json.dumps({"status": "wait", "message": "Server aggregating"}).encode(),
                                media_type="application/json", headers={"X-Status": "wait"})
        if _canary_bypass_mv:
            _model_gate = _model_version_gate(request)
            if _model_gate is not None:
                return _model_gate
    in_cooldown = (time.time() - round_state["last_aggregation_time"]) < ROUND_CONFIG["AGGREGATION_COOLDOWN_SEC"]
    if in_cooldown:
        wait_time = int(ROUND_CONFIG["AGGREGATION_COOLDOWN_SEC"] - (time.time() - round_state["last_aggregation_time"]))
        return Response(content=json.dumps({"status": "wait", "message": f"Aggregating, wait {wait_time}s"}).encode(),
                        media_type="application/json", headers={"X-Status": "wait"})
    # Never start a NEW task that cannot finish inside the round: the watchdog would
    # force-complete the pool at the boundary and a one-delta pool is discarded.  However, a
    # client already assigned to a live training pool MUST still be allowed to fetch its task
    # and weights so its partner is not stranded alone.
    _in_active_training = _reconcile_training_assignment(client_key, hw["deltanet_kernel"])
    _left = _round_time_left_s()
    if not _in_active_training and _left < ROUND_END_MIN_TRAIN_S + ROUND_END_MARGIN_S:
        return Response(content=json.dumps({
            "status": "wait",
            "message": f"Round {round_state['current_round']} closes in {max(0, int(_left))}s, too "
                       f"short for a task; waiting for the next round"}).encode(),
            media_type="application/json", headers={"X-Status": "wait"})
    if not _in_active_training and not dataset_info.get("initialized") and not _ensure_dataset_initialized():
        return Response(content=json.dumps({"status": "wait", "message": "Waiting for dataset chunks"}).encode(),
                        media_type="application/json", headers={"X-Status": "wait"})
    _custom_dataset = _custom_dataset_for_key(client_key)
    if _is_power_client(client_key) or _custom_dataset:
        with pool_lock:      # atomic: nobody can slip into the pool between creation and solo activation
            pool = _power_solo_start(client_key, _matchmake(client_key, power=True))
    else:
        _ad_dec = globals().get("_adaptive_decide_for_client")
        _ad_lock_check = globals().get("_client_locked_in_pool")
        _ad_mode = "pair"
        if callable(_ad_dec) and callable(_ad_lock_check):
            with pool_lock:
                _locked_in = _ad_lock_check(client_key)
            if not _locked_in:
                _ad_mode, _ = _ad_dec(client_key)
        if _ad_mode == "solo":
            with pool_lock:
                if _ad_lock_check(client_key):
                    pool = _matchmake(client_key)
                else:
                    pool = _adaptive_solo_start(client_key)
                _asolo_activated = bool(pool.get("status") == "training" and pool.get("adaptive_solo"))
            if _asolo_activated:
                _adaptive_consume_solo_grant(client_key)
        else:
            pool = _matchmake(client_key)
    with pool_lock:
        if pool["status"] == "forming":
            _fill = len(pool["clients"])
            _pool_size = MATCHMAKING["POOL_SIZE"]
            return Response(
                content=json.dumps({"status": "wait",
                    "message": f"Matching pool ({_fill}/{_pool_size})",
                    "poolId": pool["pool_id"], "poolFill": _fill,
                    "poolSize": _pool_size}).encode(),
                media_type="application/json",
                headers={"X-Status": "wait", "X-Pool-Id": pool["pool_id"],
                         "X-Pool-Fill": str(_fill), "X-Pool-Size": str(_pool_size)})
        if pool["status"] != "training" or client_key not in pool["clients"]:
            return Response(
                content=json.dumps({"status": "wait", "message": "Pool updated; retrying matchmaking"}).encode(),
                media_type="application/json",
                headers={"X-Status": "wait"})
        task_id = pool["task_id"]
        pool_id = pool["pool_id"]
        pool_size = len(pool["clients"])
        pool_base_step = pool.get("base_step")
        # A restored pool may pin a patch-only commit even after periodic mode is disabled.
        if not supports_patches and ((pool.get("pinned_hf") or {}).get("checkpointDiff") or {}).get("patchOnly"):
            raise HTTPException(status_code=426, detail="This task requires verified HF checkpoint diffs")
        _note_task_issued(client_key, pool)
        _issue_ticket(client_key, task_id)
        metadata = _build_task_payload(pool, client_key)
    with shard_lock:
        entry = round_state["participating_clients"].get(client_key)
        if entry is None:
            round_state["participating_clients"][client_key] = {"joined": time.time(), "submitted": False,
                "ultimatum_sent": False, "poolId": pool_id}
            _persist_round_state()
        else:
            entry["ultimatum_sent"] = False
            entry["poolId"] = pool_id
    if _crt is not None:
        _crt.registry.record_canonical_task(client_key)
    headers = {"X-Task-Id": task_id, "X-Round": str(round_state["current_round"]),
        "X-Global-Step": str(metadata.get("globalStep", global_step)),
        "X-Pool-Id": pool_id, "X-Pool-Size": str(pool_size)}
    if skip_weights:
        _TASK_FLOW["metadata_only"] += 1
        _STREAM_STEP.pop(client_key, None)
        return JSONResponse(metadata, headers=headers)
    if BLOCK_COORDINATOR_WEIGHT_STREAMS and HF_ENABLED:
        return Response(
            content=json.dumps({
                "status": "wait",
                "message": "Direct coordinator weight streaming disabled; waiting for Hugging Face weights",
            }).encode(),
            media_type="application/json",
            headers={"X-Status": "wait"},
        )
    _TASK_FLOW["streams"] += 1
    return StreamingResponse(_stream_task_weights(metadata, format, client_key, target_step=pool_base_step),
        media_type="application/octet-stream", headers=headers)

@app.put("/fl/object/{key:path}")
async def object_put(request: Request, key: str, exp: int, sha256: str, sig: str):
    """Local reference backend for presigned object PUTs.

    Production deployments point ``CROWDGPT_OBJECT_URL_BASE`` at S3/R2 and this
    route is never used; the orchestrator then sees only the grant metadata.
    """
    if OBJECT_STORE is None:
        raise HTTPException(404, "Object store disabled")
    if not OBJECT_STORE.verify(key, exp, sha256, sig):
        raise HTTPException(403, {"reason": "bad_or_expired_grant"})
    import threading as _threading
    tmp = WORK_TMP / f"obj_{uuid.uuid4().hex}.part"
    total = 0
    file_lock = _threading.Lock()
    state = {"fh": None, "closed": False}
    buf = bytearray()
    _flush_bytes = 1024 * 1024

    def _open_tmp():
        with file_lock:
            if state["closed"]:
                return
            state["fh"] = open(tmp, "wb")

    def _write_buf(data: bytes):
        with file_lock:
            fh = state["fh"]
            if fh is None or state["closed"]:
                return
            fh.write(data)

    def _close_only():
        with file_lock:
            state["closed"] = True
            fh = state["fh"]
            state["fh"] = None
            if fh is not None:
                fh.close()

    def _close_and_unlink():
        with file_lock:
            state["closed"] = True
            fh = state["fh"]
            state["fh"] = None
            if fh is not None:
                try: fh.close()
                except Exception: pass
            try:
                if tmp.exists(): tmp.unlink()
            except OSError: pass

    try:
        await run_in_threadpool(_open_tmp)
        try:
            async for chunk in request.stream():
                if not chunk:
                    continue
                total += len(chunk)
                if total > MAX_TOTAL_UPLOAD_BYTES:
                    raise HTTPException(413, "Object too large")
                buf.extend(chunk)
                if len(buf) >= _flush_bytes:
                    data = bytes(buf)
                    buf.clear()
                    await run_in_threadpool(_write_buf, data)
            if buf:
                data = bytes(buf)
                buf.clear()
                await run_in_threadpool(_write_buf, data)
        except ClientDisconnect:
            raise HTTPException(status_code=499, detail="Client disconnected during upload")
        await run_in_threadpool(_close_only)
        if total == 0: raise HTTPException(400, "Empty object")
        result = await run_in_threadpool(OBJECT_STORE.commit_file, key, tmp, expected_sha256=sha256)
        return {"ok": True, **result}
    except ValueError as e:
        raise HTTPException(400, {"reason": str(e)})
    finally:
        try:
            await run_in_threadpool(_close_and_unlink)
        except BaseException:
            _close_and_unlink()
            raise

@app.post("/fl/submit")
async def submit_delta(request: Request):
    _reason = _banned_reason(request)
    if _reason: raise HTTPException(status_code=403, detail=_reason)
    _gate = _version_gate(request)
    if _gate is not None: return _gate
    _crt_sd = globals().get("CANARY_RT")
    _canary_sub_ok = False
    if _crt_sd is not None:
        try:
            _canary_sub_ok = _crt_sd.has_active_canary_lease_fast(get_client_key(request))
        except Exception:
            _canary_sub_ok = False
    if not _canary_sub_ok and round_state.get("is_aggregating", False):
        raise HTTPException(status_code=503, detail="Server aggregating", headers={"Retry-After": "120"})
    client_ip = get_client_ip(request)
    client_key = get_client_key(request)
    _capture_client_key(client_key, request)
    active_clients[client_key] = time.time()
    _check_upload_capacity()
    # The ticket is inside the body, so it can only be checked once the whole body is on disk.
    # Admit before reading: refuse an oversized body from its Content-Length, and cap the direct
    # uploads one sender holds at once. The client switches to the chunked path on 413/429.
    try: declared = int(request.headers.get("content-length") or 0)
    except ValueError: declared = 0
    if declared > MAX_DIRECT_BODY_BYTES:
        raise HTTPException(status_code=413, detail="Too large; use /fl/submit/init")
    sender = _user_id_from_key(client_key) or client_ip
    if not _take_direct_upload_slot(sender):
        raise HTTPException(status_code=429, detail="Too many direct uploads at once; use /fl/submit/init",
                            headers={"Retry-After": "30"})
    import threading as _threading
    _io_lane = globals().get("_run_bulk") or _run_upload
    file_lock = _threading.Lock()
    state = {"path": None, "fh": None, "closed": False}
    buf = bytearray()
    _flush_bytes = 1024 * 1024

    def _open_temp():
        with file_lock:
            if state["closed"]:
                return None
            tmp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".bin.gz")
            state["path"] = tmp_file.name
            state["fh"] = tmp_file
            return tmp_file.name

    def _write_buf(data: bytes):
        with file_lock:
            fh = state["fh"]
            if fh is None or state["closed"]:
                return
            fh.write(data)

    def _close_only():
        with file_lock:
            state["closed"] = True
            fh = state["fh"]
            state["fh"] = None
            if fh is not None:
                fh.close()

    def _close_and_unlink():
        with file_lock:
            state["closed"] = True
            fh = state["fh"]
            state["fh"] = None
            if fh is not None:
                try: fh.close()
                except Exception: pass
            path = state["path"]
            state["path"] = None
            if path and os.path.exists(path):
                try: os.unlink(path)
                except Exception: pass

    try:
        temp_compressed = await _io_lane(_open_temp)
        size = 0
        try:
            async for chunk in request.stream():
                if not chunk:
                    continue
                size += len(chunk)
                if size > MAX_DIRECT_BODY_BYTES:
                    raise HTTPException(status_code=413, detail="Too large; use /fl/submit/init")
                buf.extend(chunk)
                if len(buf) >= _flush_bytes:
                    data = bytes(buf)
                    buf.clear()
                    await _io_lane(_write_buf, data)
            if buf:
                data = bytes(buf)
                buf.clear()
                await _io_lane(_write_buf, data)
        except ClientDisconnect:
            raise HTTPException(status_code=499, detail="Client disconnected during upload")
        await _io_lane(_close_only)
        if size == 0: raise HTTPException(status_code=400, detail="Empty upload")
        return await _run_upload(_guarded_process, temp_compressed, client_ip, client_key, request, None)
    finally:
        _give_direct_upload_slot(sender)
        try:
            await _io_lane(_close_and_unlink)
        except BaseException:
            _close_and_unlink()
            raise

@app.post("/fl/submit/init")
async def submit_init(request: Request):
    _reason = _banned_reason(request)
    if _reason: raise HTTPException(status_code=403, detail=_reason)
    _gate = _version_gate(request)
    if _gate is not None: return _gate
    client_ip = get_client_ip(request)
    client_key = get_client_key(request)
    _capture_client_key(client_key, request)
    active_clients[client_key] = time.time()
    _check_upload_capacity()
    try: data = await request.json()
    except ClientDisconnect: raise HTTPException(status_code=499, detail="Client disconnected before init body")
    except Exception: raise HTTPException(status_code=400, detail="Invalid JSON")
    _is_canary_init = isinstance(data, dict) and CANARY_POLICY.is_canary_task_id(data.get("taskId"))
    if not _is_canary_init and round_state.get("is_aggregating", False):
        raise HTTPException(status_code=503, detail="Server aggregating", headers={"Retry-After": "120"})
    # Validation takes pool_lock and uploads_lock (threading locks); keep them off the event loop.
    return await _run_upload(_init_upload, request, data, client_ip, client_key)

def _init_upload(request: Request, data: dict, client_ip: str, client_key: str):
    required = ["taskId", "totalBytes", "chunkSize", "chunks", "checksum", "weightFormat", "hasEngram", "engramSparseCount"]
    for k in required:
        if k not in data: raise HTTPException(status_code=400, detail=f"Missing field: {k}")
    task_id = str(data["taskId"])
    _crt = globals().get("CANARY_RT")
    _is_canary_upload = bool(_crt is not None and CANARY_POLICY.is_canary_task_id(task_id))
    _canary_eng_buckets = ENG_NUM_BUCKETS
    if _is_canary_upload:
        try:
            _engram_cnt_preview = int(data.get("engramSparseCount", 0) or 0)
        except Exception:
            raise HTTPException(status_code=400, detail="Invalid numeric init fields")
        _cinfo = _crt.validate_submit_init(task_id, client_key, _engram_cnt_preview)
        if _cinfo.get("track") is not None:
            _canary_eng_buckets = int(_cinfo["track"].engram_buckets)
        elif _cinfo.get("alreadySubmitted"):
            _ctid = CANARY_POLICY.parse_canary_task_id(task_id)
            _ctrk = _crt.registry.get_track(_ctid) if _ctid else None
            if _ctrk is not None:
                _canary_eng_buckets = int(_ctrk.engram_buckets)
    else:
        if task_id not in db["tasks"]: raise HTTPException(status_code=404, detail="Task expired")

        # NEW: fail fast if the submitter is not a member of the task's pool.
        # Without this, an attacker holding one slot could use submit_init to
        # start uploading deltas from other identities. Fail here (before any
        # chunks are accepted) rather than at finalize time, so the attack
        # never wastes server disk or bandwidth.
        _task_meta = db["tasks"][task_id]
        with pool_lock:
            _pool = pools.get(_task_meta.get("poolId"))
            if not _pool or _pool["status"] != "training" or client_key not in _pool["clients"]:
                log.warning(f"🚫 {client_key}: submit_init for {task_id} rejected — not a pool member")
                raise HTTPException(status_code=403, detail="Not a member of this pool")
    try:
        total_bytes = int(data["totalBytes"]); chunk_size = int(data["chunkSize"])
        chunks = int(data["chunks"]); engram_sparse_count = int(data.get("engramSparseCount", 0) or 0)
    except Exception: raise HTTPException(status_code=400, detail="Invalid numeric init fields")
    if total_bytes <= 0 or total_bytes > MAX_TOTAL_UPLOAD_BYTES: raise HTTPException(400, "Invalid totalBytes")
    if chunk_size <= 0 or chunk_size > MAX_CHUNK_BYTES: raise HTTPException(400, f"Invalid chunkSize")
    if chunks <= 0 or chunks > MAX_CHUNKS: raise HTTPException(400, f"Invalid chunks")
    if (chunks - 1) * chunk_size >= total_bytes or chunks * chunk_size < total_bytes:
        raise HTTPException(400, "Inconsistent chunks/chunkSize/totalBytes")
    checksum = str(data["checksum"]).lower()
    if len(checksum) != 64 or not all(c in "0123456789abcdef" for c in checksum):
        raise HTTPException(400, "Invalid checksum")
    fmt = str(data.get("weightFormat", "bf16"))
    if fmt not in ("bf16", "fp16", "fp8", "fp32"): raise HTTPException(400, f"Unsupported format: {fmt}")
    has_engram = bool(data.get("hasEngram", False))
    if engram_sparse_count < 0 or engram_sparse_count > _canary_eng_buckets: raise HTTPException(400, "Invalid engramSparseCount")
    engram_codec = str(data.get("engramCodec") or "bf16").strip().lower()
    if engram_codec not in ("bf16", "q4"):
        raise HTTPException(400, f"Unsupported engram codec: {engram_codec}")
    if (has_engram and engram_sparse_count > 0
            and CLIENT_ENGRAM_CODEC == "q4" and engram_codec != "q4"
            and ENGRAM_CODEC_POLICY == "reject"):
        raise HTTPException(status_code=426, detail={
            "status": "update_required",
            "reason": "engram_q4_required",
            "detail": "bf16 engram deltas are refused: update client.py (engramCodec=q4)",
            "requires": {"engramCodec": "q4"}})
    _check_upload_admission(total_bytes)
    auth_user = get_current_user(request)
    upload_id = uuid.uuid4().hex
    up_dir = UPLOAD_DIR / upload_id
    up_dir.mkdir(parents=True, exist_ok=True)
    meta = {"taskId": task_id, "totalBytes": total_bytes, "chunkSize": chunk_size, "chunks": chunks,
        "checksum": checksum, "weightFormat": fmt, "hasEngram": has_engram,
        "engramSparseCount": engram_sparse_count, "engramCodec": engram_codec, "loss": data.get("loss"),
        "localSteps": data.get("localSteps"), "tokensProcessed": data.get("tokensProcessed"),
        "optimizerSteps": data.get("optimizerSteps"), "accum": data.get("accum"),
        "loraRank": data.get("loraRank"), "isDelta": data.get("isDelta", True),
        "crossCheckUsed": data.get("crossCheckUsed", False),
        "actualSeed": data.get("actualSeed"), "actualSteps": data.get("actualSteps"),
        "actualBatchSize": data.get("actualBatchSize"),
        "actualOptimizer": data.get("actualOptimizer"),
        "paradigm": data.get("paradigm") or "backprop",
        "dilocoInner": data.get("dilocoInner") or 0,
        "ticketId": data.get("ticketId"),
        "checksum": checksum,
        "receipt": data.get("receipt"),
        "receiptSig": data.get("receiptSig"),
        "clientPubkey": data.get("clientPubkey") or request.headers.get("X-Client-Pubkey")}
    with uploads_lock:
        _active_uploads[upload_id] = {"dir": up_dir, "created": time.time(), "last_activity": time.time(),
            "status": "open", "client_key": client_key, "client_ip": client_ip,
            "user_uuid": auth_user["uuid"] if auth_user else None,
            "chunks": chunks, "chunk_size": chunk_size, "total_bytes": total_bytes,
            "checksum": checksum, "meta": meta, "received": set(),
            "chunk_sizes": {}, "bytes_received": 0}
    if ORCH is not None:
        try:
            ORCH.submission.begin_upload(client_key, upload_id=upload_id,
                expected_bytes=total_bytes, chunk_size=chunk_size, chunks=chunks,
                ticket_id=data.get("ticketId"), content_sha256=checksum,
                ttl_s=UPLOAD_TTL_SECONDS)
        except Exception as e:
            log.warning(f"⚠️ upload persist failed: {e}")
    response = {"uploadId": upload_id, "chunkSize": chunk_size, "chunks": chunks,
                "totalBytes": total_bytes}
    if OBJECT_STORE is not None:
        try:
            key = f"deltas/r{round_state['current_round']}/{client_key.replace(':', '_')}/{upload_id}.bin"
            response["object"] = OBJECT_STORE.grant_put(
                key, checksum, expires_s=UPLOAD_TTL_SECONDS).as_dict()
            with uploads_lock:
                _active_uploads[upload_id]["object_key"] = key
        except Exception as e:
            log.warning(f"⚠️ object grant failed: {e}")
    return response

@app.post("/fl/submit/chunk")
async def submit_chunk(request: Request, uploadId: str, index: int):
    _reason = _banned_reason(request)
    if _reason: raise HTTPException(status_code=403, detail=_reason)
    if not _valid_upload_id(uploadId): raise HTTPException(400, "Invalid uploadId")
    _offload = globals().get("run_in_threadpool")
    async def _io(fn, *args):
        if _offload is not None:
            return await _offload(fn, *args)
        return fn(*args)
    def _begin_chunk():
        with uploads_lock:
            up = _active_uploads.get(uploadId)
            if not up: raise HTTPException(404, "Unknown uploadId")
            if up.get("status") != "open": raise HTTPException(409, "Upload not open")
            if index < 0 or index >= up["chunks"]: raise HTTPException(400, "Chunk out of range")
            _assert_upload_owner(up, request)
            up["last_activity"] = time.time()
            return up["dir"], up["chunk_size"]
    up_dir, chunk_limit = await _io(_begin_chunk)
    up_root = os.path.normpath(str(up_dir))
    up_prefix = up_root if up_root.endswith(os.sep) else up_root + os.sep
    def _chunk_path(name: str) -> Path:
        full = os.path.normpath(os.path.join(up_root, name))
        if not full.startswith(up_prefix):
            raise HTTPException(400, "Invalid chunk path")
        return Path(full)
    import threading as _threading
    part_tmp = _chunk_path(f"part_{index:06d}.{uuid.uuid4().hex}.tmp")
    part_final = _chunk_path(f"part_{index:06d}.bin")
    h = hashlib.sha256(); size = 0
    file_lock = _threading.Lock()
    state = {"fh": None, "closed": False}
    buf = bytearray()
    _flush_bytes = 1024 * 1024

    def _open_part():
        with file_lock:
            if state["closed"]:
                return
            state["fh"] = open(part_tmp, 'wb')

    def _write_and_hash(data: bytes):
        with file_lock:
            fh = state["fh"]
            if fh is None or state["closed"]:
                return
            fh.write(data)
            h.update(data)

    def _close_only():
        with file_lock:
            state["closed"] = True
            fh = state["fh"]
            state["fh"] = None
            if fh is not None:
                fh.close()

    def _close_and_unlink():
        with file_lock:
            state["closed"] = True
            fh = state["fh"]
            state["fh"] = None
            if fh is not None:
                try: fh.close()
                except Exception: pass
            try:
                if part_tmp.exists(): part_tmp.unlink()
            except Exception: pass

    try:
        try:
            await _io(_open_part)
        except FileNotFoundError:
            raise HTTPException(404, "Unknown uploadId")
        try:
            async for chunk in request.stream():
                if not chunk:
                    continue
                size += len(chunk)
                if size > chunk_limit: raise HTTPException(413, "Chunk larger than declared chunkSize")
                buf.extend(chunk)
                if len(buf) >= _flush_bytes:
                    data = bytes(buf)
                    buf.clear()
                    await _io(_write_and_hash, data)
            if buf:
                data = bytes(buf)
                buf.clear()
                await _io(_write_and_hash, data)
        except ClientDisconnect:
            raise HTTPException(status_code=499, detail="Client disconnected during chunk upload")
        await _io(_close_only)
        if size == 0: raise HTTPException(400, "Empty chunk")
        expected_sha = request.headers.get("X-Chunk-Sha256")
        if expected_sha and expected_sha.lower() != h.hexdigest():
            raise HTTPException(400, "Checksum mismatch")
        def _commit_chunk():
            with uploads_lock:
                up = _active_uploads.get(uploadId)
                if not up: raise HTTPException(404, "Unknown uploadId")
                if up.get("status") != "open": raise HTTPException(409, "Upload not open")
                old = up["chunk_sizes"].get(index, 0)
                if up["bytes_received"] - old + size > up["total_bytes"]:
                    raise HTTPException(413, "Upload larger than declared totalBytes")
                try:
                    os.replace(part_tmp, part_final)
                except FileNotFoundError:
                    raise HTTPException(404, "Unknown uploadId")
                up["chunk_sizes"][index] = size
                up["bytes_received"] = up["bytes_received"] - old + size
                up["received"].add(index); up["last_activity"] = time.time()
                received_chunks = len(up["received"]); total_chunks = up["chunks"]
            if ORCH is not None:
                try: ORCH.submission.mark_chunk(uploadId, index, size=size)
                except Exception as e: log.warning(f"⚠️ chunk persist failed: {e}")
            return received_chunks, total_chunks
        received_chunks, total_chunks = await _io(_commit_chunk)
        return {"ok": True, "index": index, "size": size,
                "receivedChunks": received_chunks, "totalChunks": total_chunks}
    finally:
        try:
            await _io(_close_and_unlink)
        except BaseException:
            _close_and_unlink()
            raise

# Async finalize registry: uploadId -> {"done": bool, "result": dict|None,
#   "error_status": int, "error_detail": object, "finished_at": float,
#   "owner_uuid": str|None, "owner_key": str|None}
# Success stores a terminal (done) entry. Failures store NON-terminal error
# entries (done=False + error fields): the failed upload reverts to "open" with
# its chunks intact, so a later async finalize clears the entry and respawns.
# A proxied finalize is cut by the proxy timeout (~100s, HTTP 524) while the
# coordinator keeps working. Answering 202 and letting the client poll the
# stored outcome keeps the heavy processing but moves the wait off the
# proxied request; the synchronous path below is unchanged for older clients.
_FINALIZE_RESULTS: Dict[str, dict] = {}
_FINALIZE_RESULT_TTL_S = 1800
# Bounds background finalizes (one assembled multi-GB file each, held across the
# async slot wait) at the same concurrency the sync upload lane allows.
_ASYNC_FINALIZE_SLOTS = threading.BoundedSemaphore(max(1, HARDEN["MAX_CONCURRENT_UPLOADS"]))

def _purge_finalize_results():
    """Drop finished entries past TTL. Runs under uploads_lock: callers invoke it
    outside the lock while finalize threads insert under it."""
    now = time.time()
    with uploads_lock:
        for _id in [k for k, v in _FINALIZE_RESULTS.items()
                    if (v.get("done") or v.get("error_status") is not None)
                    and now - v.get("finished_at", now) > _FINALIZE_RESULT_TTL_S]:
            _FINALIZE_RESULTS.pop(_id, None)

def _finalize_entry_response(entry):
    if entry.get("result") is not None: return JSONResponse(entry["result"])
    return JSONResponse({"detail": entry.get("error_detail")}, status_code=entry.get("error_status", 500))

def _upload_owner(up: Optional[dict]):
    """(user_uuid, client_key) recorded for an upload row — the ownership _finalize_upload enforces."""
    if not up: return None, None
    return up.get("user_uuid"), up.get("client_key")

def _caller_owns_upload(request: Request, owner_uuid: Optional[str], owner_key: Optional[str]) -> bool:
    """Same precedence as _finalize_upload: user_uuid wins over client_key; no owner recorded -> open."""
    if owner_uuid is not None:
        cu = get_current_user(request)
        return bool(cu) and cu.get("uuid") == owner_uuid
    if owner_key:
        return get_client_key(request) == owner_key
    return True

def _assert_upload_owner(up: dict, request: Request) -> None:
    if up.get("user_uuid") is not None:
        cur_user = get_current_user(request)
        if not cur_user or cur_user["uuid"] != up["user_uuid"]: raise HTTPException(403, "Owner mismatch")
    elif up.get("client_key") and get_client_key(request) != up["client_key"]:
        raise HTTPException(403, "Owner mismatch")

def _run_async_finalize(request: Request, data: dict, upload_id: str):
    # Errors are stored NON-terminal (done=False + error fields): _finalize_upload's
    # finally reverts the upload to "open" with its chunks intact, so the upload is
    # retryable — a later async finalize clears the errored entry and respawns, and
    # the poll surfaces the error immediately instead of a stale terminal replay.
    try:
        try:
            result = _finalize_upload(request, data, upload_id, slot_wait_s=HARDEN["UPLOAD_SLOT_WAIT_ASYNC_S"],
                                      claimed=True)
            if isinstance(result, JSONResponse):  # ORCH replay path inside _finalize_upload
                try: payload = json.loads(bytes(result.body))
                except Exception: payload = {"status": "success"}
            else:
                payload = result
            if isinstance(payload, dict) and payload.get("duplicate") and \
                    payload.get("reason") in ("round_ended_during_upload", "stale_round"):
                # The async slot wait outlasts the round: surface a retryable
                # 503 (retry next round) instead of a success-shaped duplicate the
                # client cannot act on.
                raise HTTPException(status_code=503,
                                    detail={"reason": payload["reason"],
                                            "message": "Round ended during upload; retry next round"},
                                    headers={"Retry-After": "120"})
            entry = {"done": True, "result": payload, "finished_at": time.time()}
        except HTTPException as e:
            entry = {"done": False, "result": None, "error_status": e.status_code,
                     "error_detail": e.detail, "finished_at": time.time()}
        except Exception as e:
            log.error(f"❌ Async finalize failed for {upload_id}: {e}")
            entry = {"done": False, "result": None, "error_status": 500,
                     "error_detail": f"Finalize failed: {e}", "finished_at": time.time()}
        with uploads_lock:
            _prev = _FINALIZE_RESULTS.get(upload_id) or {}
            entry.setdefault("owner_uuid", _prev.get("owner_uuid"))
            entry.setdefault("owner_key", _prev.get("owner_key"))
            _FINALIZE_RESULTS[upload_id] = entry
    finally:
        _ASYNC_FINALIZE_SLOTS.release()

def _start_async_finalize(request: Request, data: dict, upload_id: str):
    """Register + spawn finalize processing. Returns 202 while it runs, or the
    terminal replay when this upload already finished."""
    _purge_finalize_results()
    client_key = get_client_key(request)
    with uploads_lock:
        entry = _FINALIZE_RESULTS.get(upload_id)
        up = _active_uploads.get(upload_id)
    if entry is not None:
        # The registry is not a capability: only the upload's owner may read or
        # respawn its entry (404 for anyone else — no existence oracle).
        _ou, _ok = entry.get("owner_uuid"), entry.get("owner_key")
        if _ou is None and _ok is None and up is not None:
            _ou, _ok = _upload_owner(up)
        if not _caller_owns_upload(request, _ou, _ok):
            return JSONResponse({"detail": "Unknown uploadId"}, status_code=404)
        if entry.get("done"): return _finalize_entry_response(entry)
        if entry.get("error_status") is None:
            return JSONResponse({"status": "finalizing"}, status_code=202)
        with uploads_lock:  # errored entries are non-terminal: clear and respawn below
            _FINALIZE_RESULTS.pop(upload_id, None)
    if up is None:
        # ORCH lookup outside uploads_lock: it runs SQLite I/O under the store lock.
        if ORCH is not None:
            _replay = ORCH.submission.get_upload_result(upload_id, client_key=client_key)
            if _replay is not None: return JSONResponse(_replay)
        if data.get("taskId") and _already_submitted(client_key, str(data["taskId"])):
            _crt_af = globals().get("CANARY_RT")
            if _crt_af is not None and CANARY_POLICY.is_canary_task_id(str(data["taskId"])):
                return JSONResponse(_crt_af.completed_response(client_key, str(data["taskId"])))
            return JSONResponse(_duplicate_response("already_submitted", client_key))
        raise HTTPException(404, "Unknown uploadId")
    # Ownership is validated BEFORE registering/spawning: a third party who knows
    # the uploadId must not be able to poison the victim's entry (the spawn thread
    # would store its own 403 as the upload's outcome).
    _assert_upload_owner(up, request)
    with uploads_lock:
        if _FINALIZE_RESULTS.get(upload_id) is not None:
            return JSONResponse({"status": "finalizing"}, status_code=202)
        up = _active_uploads.get(upload_id)
        if up is None: raise HTTPException(404, "Unknown uploadId")
        if up.get("status") == "finalizing":
            return JSONResponse({"status": "finalizing"}, status_code=202)
        if up.get("status") != "open": raise HTTPException(409, "Upload not open")
        # Bound background finalizes BEFORE assembly (each holds an assembled
        # multi-GB file): beyond the budget, fail fast instead of spawning.
        if not _ASYNC_FINALIZE_SLOTS.acquire(blocking=False):
            raise HTTPException(503, "Server busy", headers={"Retry-After": "30"})
        # Register pending and flip the status under the same lock so a racing
        # sync finalize or chunk upload cannot process the upload twice.
        _FINALIZE_RESULTS[upload_id] = {"done": False, "owner_uuid": up.get("user_uuid"),
                                        "owner_key": up.get("client_key")}
        up["status"] = "finalizing"; up["last_activity"] = time.time()
    try:
        threading.Thread(target=_run_async_finalize, args=(request, data, upload_id),
                         daemon=True, name=f"crowd-finalize-{upload_id[:8]}").start()
    except Exception:
        _ASYNC_FINALIZE_SLOTS.release()
        with uploads_lock:
            _FINALIZE_RESULTS.pop(upload_id, None)
            _cur = _active_uploads.get(upload_id)
            if _cur is not None and _cur.get("status") == "finalizing": _cur["status"] = "open"
        raise HTTPException(503, "Server busy", headers={"Retry-After": "30"})
    return JSONResponse({"status": "finalizing"}, status_code=202)

def _finalize_status(upload_id: str, request: Request, task_id: Optional[str] = None):
    """Poll outcome for an async finalize: stored result/error, 202 while running, else 404/replay."""
    _purge_finalize_results()
    client_key = get_client_key(request)
    with uploads_lock:
        entry = _FINALIZE_RESULTS.get(upload_id)
        up = _active_uploads.get(upload_id)
    if entry is not None:
        # Only the upload's owner may read its entry — 404 for anyone else, so the
        # poll cannot be used as a cross-client read or existence oracle.
        _ou, _ok = entry.get("owner_uuid"), entry.get("owner_key")
        if _ou is None and _ok is None and up is not None:
            _ou, _ok = _upload_owner(up)
        if not _caller_owns_upload(request, _ou, _ok):
            return JSONResponse({"detail": "Unknown uploadId"}, status_code=404)
        if entry.get("done") or entry.get("error_status") is not None:
            return _finalize_entry_response(entry)
        return JSONResponse({"status": "finalizing"}, status_code=202)
    if ORCH is not None:
        _replay = ORCH.submission.get_upload_result(upload_id, client_key=client_key)
        if _replay is not None: return JSONResponse(_replay)
    if up is not None:
        if not _caller_owns_upload(request, *_upload_owner(up)):
            return JSONResponse({"detail": "Unknown uploadId"}, status_code=404)
        return JSONResponse({"status": "finalizing"}, status_code=202)
    if task_id and _already_submitted(client_key, str(task_id)):
        _crt_fs = globals().get("CANARY_RT")
        if _crt_fs is not None and CANARY_POLICY.is_canary_task_id(task_id):
            return JSONResponse(_crt_fs.completed_response(client_key, str(task_id)))
        return JSONResponse(_duplicate_response("already_submitted", client_key))
    return JSONResponse({"detail": "Unknown uploadId"}, status_code=404)

@app.post("/fl/submit/finalize")
async def submit_finalize(request: Request):
    _reason = _banned_reason(request)
    if _reason: raise HTTPException(status_code=403, detail=_reason)
    try: data = await request.json()
    except ClientDisconnect: raise HTTPException(status_code=499, detail="Client disconnected before finalize body")
    except Exception: raise HTTPException(400, "Invalid JSON")
    _crt_sf = globals().get("CANARY_RT")
    _is_canary_fin = isinstance(data, dict) and CANARY_POLICY.is_canary_task_id(data.get("taskId"))
    if not _is_canary_fin and _crt_sf is not None:
        try:
            _is_canary_fin = _crt_sf.has_active_canary_lease_fast(get_client_key(request))
        except Exception:
            _is_canary_fin = False
    if not _is_canary_fin and round_state.get("is_aggregating", False):
        raise HTTPException(status_code=503, detail="Round ended; retry next round", headers={"Retry-After": "120"})
    upload_id = data.get("uploadId")
    if not _valid_upload_id(upload_id): raise HTTPException(400, "Invalid uploadId")
    if data.get("async"):
        # Registering/spawning is a dict write + thread start — keep it off the bounded
        # upload executor so a burst of heavy submits cannot delay the 202.
        return await run_in_threadpool(_start_async_finalize, request, data, upload_id)
    # Assembling and hashing the upload reads up to several GB; do it in a worker thread.
    return await _run_upload(_finalize_upload, request, data, upload_id)

@app.get("/fl/submit/status")
async def submit_status(request: Request, uploadId: str, taskId: Optional[str] = None):
    _reason = _banned_reason(request)
    if _reason: raise HTTPException(status_code=403, detail=_reason)
    if not _valid_upload_id(uploadId): raise HTTPException(400, "Invalid uploadId")
    # The poll must answer while the coordinator is busy: never queue it behind
    # whole-delta processing on the bounded upload executor.
    return await run_in_threadpool(_finalize_status, uploadId, request, taskId)

def _finalize_upload(request: Request, data: dict, upload_id: str, slot_wait_s: Optional[float] = None,
                     claimed: bool = False):
    # claimed=True: the async starter already flipped the upload to "finalizing"
    # under uploads_lock when it registered the pending entry, so the open-check
    # below must not re-refuse the starter's own thread.
    if ORCH is not None:
        _replay = ORCH.submission.get_upload_result(upload_id, client_key=get_client_key(request))
        if _replay is not None:
            log.info(f"♻️ replaying finalized upload {upload_id}")
            return JSONResponse(_replay)
    if data.get("objectKey") and OBJECT_STORE is not None:
        with uploads_lock:
            up = _active_uploads.get(upload_id)
        if not up: raise HTTPException(404, "Unknown uploadId")
        if up.get("status") != "open" and not claimed: raise HTTPException(409, "Upload not open")
        _assert_upload_owner(up, request)
        object_key = up.get("object_key")
        if not object_key or data["objectKey"] != object_key:
            raise HTTPException(400, {"reason": "object_key_mismatch"})
        expected = str(up.get("checksum") or "").lower()
        if len(expected) != 64:
            raise HTTPException(400, {"reason": "object_hash_missing"})
        if not OBJECT_STORE.verify_file(str(object_key), expected):
            raise HTTPException(400, {"reason": "object_hash_mismatch"})
        client_ip = get_client_ip(request)
        client_key = up.get("client_key") or get_client_key(request)
        up["status"] = "finalizing"; up["last_activity"] = time.time()
        try:
            result = _guarded_process(str(OBJECT_STORE.path_for(str(object_key))),
                                             client_ip, client_key, request, up["meta"], slot_wait_s=slot_wait_s)
            if ORCH is not None:
                try: ORCH.submission.complete_upload(upload_id, result)
                except Exception as e: log.warning(f"⚠️ finalize result persist failed: {e}")
            OBJECT_STORE.delete(str(object_key))
            with uploads_lock:
                _active_uploads.pop(upload_id, None)
            try: shutil.rmtree(up["dir"], ignore_errors=True)
            except Exception: pass
            return result
        finally:
            with uploads_lock:
                current = _active_uploads.get(upload_id)
                if current and current.get("status") == "finalizing":
                    current["status"] = "open"
    with uploads_lock:
        up = _active_uploads.get(upload_id)
        if not up:
            # A retried finalize after a lost response: the upload is gone once
            # completed, so replay from the pool when the client names its task.
            _fb_task = data.get("taskId")
            if _fb_task and _already_submitted(get_client_key(request), str(_fb_task)):
                log.info(f"♻️ finalize retry for completed upload {upload_id}; replaying already_submitted")
                _crt_fu = globals().get("CANARY_RT")
                if _crt_fu is not None and CANARY_POLICY.is_canary_task_id(_fb_task):
                    return _crt_fu.completed_response(get_client_key(request), str(_fb_task))
                return _duplicate_response("already_submitted", get_client_key(request))
            raise HTTPException(404, "Unknown uploadId")
        if up.get("status") != "open" and not claimed: raise HTTPException(409, "Upload not open")
        _assert_upload_owner(up, request)
        if len(up["received"]) != up["chunks"]: raise HTTPException(400, "Missing chunks")
        up["status"] = "finalizing"; up["last_activity"] = time.time()
    client_ip = get_client_ip(request)
    client_key = up.get("client_key") or get_client_key(request)
    compressed_path = UPLOAD_DIR / f"{upload_id}_compressed.bin.gz"
    completed = False
    try:
        h = hashlib.sha256(); total = 0
        with open(compressed_path, 'wb') as out:
            for i in range(up["chunks"]):
                part = up["dir"] / f"part_{i:06d}.bin"
                if not part.exists(): raise HTTPException(400, f"Missing chunk {i}")
                with open(part, 'rb') as inp:
                    while True:
                        b = inp.read(4 * 1024 * 1024)
                        if not b: break
                        total += len(b)
                        if total > up["total_bytes"]: raise HTTPException(400, "Too large")
                        out.write(b); h.update(b)
        if total != up["total_bytes"]: raise HTTPException(400, "Size mismatch")
        if h.hexdigest() != up["checksum"]: raise HTTPException(400, "Checksum mismatch")
        result = _guarded_process(str(compressed_path), client_ip, client_key, request, up["meta"], slot_wait_s=slot_wait_s)
        completed = True
        if ORCH is not None:
            try: ORCH.submission.complete_upload(upload_id, result)
            except Exception as e: log.warning(f"⚠️ finalize result persist failed: {e}")
        return result
    except HTTPException: raise
    except Exception as e:
        log.error(f"❌ Finalize failed: {e}")
        import traceback; traceback.print_exc()
        raise HTTPException(400, f"Finalize failed: {e}")
    finally:
        try:
            if os.path.exists(compressed_path): os.unlink(compressed_path)
        except Exception: pass
        with uploads_lock:
            up2 = _active_uploads.get(upload_id)
            if up2:
                if completed:
                    try: shutil.rmtree(up2["dir"], ignore_errors=True)
                    except Exception: pass
                    del _active_uploads[upload_id]
                else:
                    up2["status"] = "open"; up2["last_activity"] = time.time()

# ============ AUTH ROUTES ============
@app.post("/auth/register")
async def register(request: Request):
    client_ip = get_client_ip(request)
    if not _rate_limit_auth(client_ip, _register_attempts, 3, 3600):
        log.warning(f"🚫 Rate-limited registration from {client_ip}")
        raise HTTPException(429, "Too many registrations from this IP; try again later")
    try: data = await request.json()
    except ClientDisconnect: raise HTTPException(499, "Client disconnected")
    except Exception: raise HTTPException(400, "Invalid JSON")
    # Password hashing and the users.json rewrite are slow; keep them off the event loop.
    return await run_in_threadpool(_register_user, data)

def _register_user(data: dict):
    username = data.get("username", "").strip(); email = data.get("email", "").strip()
    password = data.get("password", "")
    if not username or not (3 <= len(username) <= 20): raise HTTPException(400, "Username 3-20 chars")
    if not username.replace("_", "").replace("-", "").isalnum(): raise HTTPException(400, "Invalid chars")
    if contains_bad_word(username): raise HTTPException(400, "Prohibited words")
    if not email or "@" not in email: raise HTTPException(400, "Invalid email")
    if not password or len(password) < PASSWORD_MIN_LEN: raise HTTPException(400, "Password too short")
    salt = secrets.token_hex(16); password_hash = hash_password(password, salt, PBKDF2_ITERATIONS)
    with users_lock:
        for u in users_db["users"].values():
            if u["username_lower"] == username.lower():
                if _is_user_banned(u["uuid"]): raise HTTPException(403, "Username belongs to a suspended account")
                raise HTTPException(400, "Username taken")
            if u.get("email", "").lower() == email.lower(): raise HTTPException(400, "Email registered")
        user_uuid = str(uuid.uuid4()); token = generate_token()
        users_db["users"][user_uuid] = {
            "uuid": user_uuid, "username": username, "username_lower": username.lower(),
            "email": email, "password_hash": password_hash, "salt": salt,
            "pbkdf2_iterations": PBKDF2_ITERATIONS,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "stats": {"contributions": 0, "totalTokens": 0, "totalSteps": 0, "byzantine_flags": 0}}
        _add_session(token, user_uuid)
        save_users_db()
        log.info(f"✅ Registered {username}")
    return {"token": token, "uuid": user_uuid, "username": username}

@app.post("/auth/login")
async def auth_login(request: Request):
    client_ip = get_client_ip(request)
    if not _rate_limit_auth(client_ip, _login_attempts, 20, 600):
        log.warning(f"🚫 Rate-limited login from {client_ip}")
        raise HTTPException(429, "Too many login attempts; try again later")
    try: data = await request.json()
    except ClientDisconnect: raise HTTPException(499, "Client disconnected")
    except Exception: raise HTTPException(400, "Invalid JSON")
    return await run_in_threadpool(_login_user, data)

def _login_user(data: dict):
    username = data.get("username", "").strip(); password = data.get("password", "")
    with users_lock:
        user = next((u for u in users_db["users"].values() if u["username_lower"] == username.lower()), None)
        if user:
            user_uuid = user["uuid"]
            salt, password_hash = user["salt"], user["password_hash"]
            iterations = user.get("pbkdf2_iterations", LEGACY_PBKDF2_ITERATIONS)
    if not user:
        # Same work as a real check, so the reply time doesn't tell which names exist.
        hash_password(password, _UNKNOWN_USER_SALT, PBKDF2_ITERATIONS)
        raise HTTPException(401, "Invalid credentials")
    if not secrets.compare_digest(hash_password(password, salt, iterations), password_hash):
        raise HTTPException(401, "Invalid credentials")
    upgraded = hash_password(password, salt, PBKDF2_ITERATIONS) if iterations < PBKDF2_ITERATIONS else None
    with users_lock:
        # A reset may have changed the credentials while PBKDF2 ran outside the lock.
        user = users_db["users"].get(user_uuid)
        if not user or (user["salt"], user["password_hash"]) != (salt, password_hash):
            raise HTTPException(401, "Invalid credentials")
        # Checked after the password, so only the owner learns the account is suspended.
        if _is_user_banned(user_uuid): raise HTTPException(403, "Account suspended")
        if upgraded:
            user["password_hash"], user["pbkdf2_iterations"] = upgraded, PBKDF2_ITERATIONS
        token = generate_token(); _add_session(token, user_uuid); save_users_db()
        log.info(f"✅ Login {username}")
    return {"token": token, "uuid": user_uuid, "username": user["username"]}


def _save_recovery_change(user_uuid, user, *, tokens=None):
    """Commit the updated credentials and sessions together, with users_lock held."""
    global users_db
    updated = {**users_db, "users": {**users_db["users"], user_uuid: user}}
    if tokens is not None:
        updated["tokens"] = tokens
    _write_json_atomic(USERS_DB_FILE, updated)
    users_db = updated


def _live_reset(user):
    reset = user.get("password_reset")
    return reset if reset and reset["expires_at"] > time.time() else None


def _deliver_reset_link(mailer, email):
    with users_lock:
        matches = [(uid, user) for uid, user in users_db["users"].items()
                   if str(user.get("email", "")).lower() == email]
        if len(matches) != 1:
            return
        uid, user = matches[0]
        if _is_user_banned(uid) or _live_reset(user):
            return
        recipient = mailbox(user.get("email"))
        if recipient is None:
            return
        token = generate_token()
        reset = {"digest": hashlib.sha256(token.encode("ascii")).hexdigest(),
                 "expires_at": time.time() + RESET_SECONDS}
        _save_recovery_change(uid, {**user, "password_reset": reset})
    try:
        mailer.send(recipient, token)
    except (OSError, ValueError) as exc:
        # SMTP exceptions may contain the destination address. Log only the error type.
        log.warning("Password reset mail failed (%s)", type(exc).__name__)
        with users_lock:
            current = users_db["users"].get(uid)
            if current and current.get("password_reset") == reset:
                updated = dict(current)
                del updated["password_reset"]
                _save_recovery_change(uid, updated)


def _finish_reset_mail(future):
    _reset_mail_slots.release()
    if not future.cancelled() and (error := future.exception()) is not None:
        log.error("Password reset job failed (%s)", type(error).__name__)


async def _read_json_object(request: Request, max_bytes: int = 4096):
    content_type = request.headers.get("content-type", "").partition(";")[0].strip().lower()
    if content_type != "application/json":
        raise HTTPException(415, "Expected application/json")
    body = bytearray()
    try:
        async for chunk in request.stream():
            if len(body) + len(chunk) > max_bytes:
                raise HTTPException(413, "Request body too large")
            body.extend(chunk)
    except ClientDisconnect:
        raise HTTPException(499, "Client disconnected") from None
    try:
        data = json.loads(body)
    except (ValueError, RecursionError):
        raise HTTPException(400, "Invalid JSON") from None
    if not isinstance(data, dict):
        raise HTTPException(400, "Expected a JSON object")
    return data


async def _read_recovery_json(request: Request):
    return await _read_json_object(request, 4096)


@app.get(RESET_PATH, response_class=HTMLResponse)
def auth_recovery_page():
    return recovery_page(True, mail_enabled=_reset_mailer is not None, min_length=PASSWORD_MIN_LEN)


@app.post("/auth/forgot-password", status_code=202)
async def auth_forgot_password(request: Request):
    if _reset_mailer is None:
        raise HTTPException(503, "Password recovery is unavailable")
    if not _rate_limit_auth(get_client_ip(request), _reset_requests, 5, 3600):
        raise HTTPException(429, "Too many recovery requests; try again later")
    data = await _read_recovery_json(request)
    email = data.get("email")
    if not isinstance(email, str) or mailbox(email.strip()) is None:
        raise HTTPException(400, "Invalid email address")
    # Queue the same work before any account lookup, so mail and disk I/O do not affect the response.
    if not _reset_mail_slots.acquire(blocking=False):
        raise HTTPException(503, "Password recovery is busy; try again shortly")
    try:
        future = _reset_mail_executor.submit(_deliver_reset_link, _reset_mailer, email.strip().lower())
    except RuntimeError:
        _reset_mail_slots.release()
        raise HTTPException(503, "Password recovery is unavailable") from None
    future.add_done_callback(_finish_reset_mail)
    return {"status": "accepted"}


def _confirm_password_reset(token, password):
    digest = hashlib.sha256(token.encode("ascii")).hexdigest()
    now = time.time()
    with users_lock:
        uid = next((uid for uid, user in users_db["users"].items()
                    if (reset := user.get("password_reset")) and reset["expires_at"] > now
                    and secrets.compare_digest(reset["digest"], digest)), None)
        if uid is None or _is_user_banned(uid):
            raise HTTPException(400, "Invalid or expired reset link")
    salt = secrets.token_hex(16)
    try:
        password_hash = hash_password(password, salt, PBKDF2_ITERATIONS)
    except UnicodeEncodeError:
        raise HTTPException(400, "Invalid password") from None
    with users_lock:
        user = users_db["users"].get(uid)
        reset = _live_reset(user) if user else None
        if not reset or not secrets.compare_digest(reset["digest"], digest) or _is_user_banned(uid):
            raise HTTPException(400, "Invalid or expired reset link")
        updated = {**user, "salt": salt, "password_hash": password_hash, "pbkdf2_iterations": PBKDF2_ITERATIONS}
        del updated["password_reset"]
        tokens = {value: owner for value, owner in users_db["tokens"].items() if owner != uid}
        try:
            _save_recovery_change(uid, updated, tokens=tokens)
        except OSError:
            log.error("Could not save password reset")
            raise HTTPException(503, "Could not save new password; try again") from None
    return {"status": "reset"}


@app.post(RESET_PATH)
async def auth_reset_password(request: Request):
    if not _rate_limit_auth(get_client_ip(request), _reset_attempts, 10, 900):
        raise HTTPException(429, "Too many recovery attempts; try again later")
    data = await _read_recovery_json(request)
    token, password = data.get("token"), data.get("password")
    if not isinstance(token, str) or not re.fullmatch(r"[A-Za-z0-9_-]{43}", token):
        raise HTTPException(400, "Invalid or expired reset link")
    if not isinstance(password, str) or not PASSWORD_MIN_LEN <= len(password) <= 128:
        raise HTTPException(400, f"Password must be {PASSWORD_MIN_LEN}-128 characters")
    return await run_in_threadpool(_confirm_password_reset, token, password)

@app.get("/auth/me")
def auth_me(request: Request):
    user = get_current_user(request)
    if not user: raise HTTPException(401, "Invalid or expired token")
    return {"uuid": user["uuid"], "username": user["username"], "email": user.get("email"),
            "stats": user["stats"], "trustScore": compute_trust_score(user["stats"]),
            "adaptiveReplication": ADAPTIVE_POLICY.user_adaptive_summary(
                user["stats"], _get_adaptive_cfg(),
                verified_submissions=_verified_orch_submissions(user["uuid"]),
            ),
            "globalRank": compute_global_rank(user["uuid"])}

@app.post("/auth/logout")
async def auth_logout(request: Request):
    """End this session, or with {"others": true} every other session of the account (the console
    sends both)."""
    data = await _read_recovery_json(request)
    return await run_in_threadpool(_end_sessions, _session_token(request), data.get("others") is True)

def _end_sessions(token: str, others: bool):
    with users_lock:
        key = _session_key(token) if token else ""
        uid = users_db["tokens"].get(key)
        if not uid or uid not in users_db["users"]: raise HTTPException(401, "Invalid or expired token")
        tokens = {k: owner for k, owner in users_db["tokens"].items()
                  if (k == key or owner != uid if others else k != key)}
        ended = len(users_db["tokens"]) - len(tokens)
        try: _save_recovery_change(uid, users_db["users"][uid], tokens=tokens)
        except OSError:
            log.error("Could not end sessions")
            raise HTTPException(503, "Could not log out; try again") from None
    return {"status": "ok", "ended": ended}

# ============ ADMIN ROUTES ============
@app.get("/audit")
def audit_page():
    return HTMLResponse("""<!doctype html><html><head><meta charset="utf-8">
<title>CrowdGPT audit</title><style>body{font:14px system-ui;max-width:1100px;margin:2rem auto}
table{border-collapse:collapse;width:100%}td,th{border-bottom:1px solid #ddd;padding:.35rem;text-align:left}
code{font-size:12px}</style></head><body>
<h1>CrowdGPT audit</h1><p>Append-only signed round records. Reported, checked and held-out values are never merged.</p>
<p id="chain"></p><table><thead><tr><th>round</th><th>leader</th><th>record hash</th><th>weights</th><th>bytes</th></tr></thead>
<tbody id="rows"></tbody></table>
<script>
async function main(){
 const r=await fetch('/api/audit/rounds').then(x=>x.json());
 const c=await fetch('/api/audit/chain').then(x=>x.json());
 document.getElementById('chain').textContent=`chain ok=${c.ok} rounds=${c.rounds} broken=${JSON.stringify(c.broken)}`;
 const tb=document.getElementById('rows');
 for(const item of r.rounds){
  const rec=item.record, tr=document.createElement('tr');
  tr.innerHTML=`<td>${rec.round}</td><td><code>${rec.leader}</code></td>`+
   `<td><code>${(rec.certificate&&rec.certificate[0]?rec.certificate[0].sig:'').slice(0,16)}…</code></td>`+
   `<td><code>${rec.aggregate_weights.slice(0,16)}…</code></td>`+
   `<td>${rec.bytes.down}/${rec.bytes.up}</td>`;
  tb.appendChild(tr);
 }
}
main();
</script></body></html>""", media_type="text/html")

@app.get("/api/audit/rounds")
def audit_rounds():
    if ORCH is None: return {"rounds": []}
    return {"rounds": ORCH.audit.rounds()}

@app.get("/api/audit/checkpoint")
def audit_checkpoint(upto: int | None = None):
    if ORCH is None: raise HTTPException(404, "Orchestrator state disabled")
    return ORCH.audit.checkpoint(upto)

@app.get("/api/audit/proof")
def audit_proof(round: int):
    if ORCH is None: raise HTTPException(404, "Orchestrator state disabled")
    try: return ORCH.audit.inclusion(round)
    except KeyError: raise HTTPException(404, f"round {round} not published")

@app.get("/api/audit/chain")
def audit_chain():
    if ORCH is None: return {"rounds": 0, "broken": [], "ok": True}
    return ORCH.audit.verify_chain()

@app.get("/api/node")
def get_node():
    if ORCH is None: raise HTTPException(404, "Orchestrator state disabled")
    nodes = NodeRegistry(ORCH.store).active()
    return {"nodes": [n.record for n in nodes]}

@app.get("/api/nodes")
def get_nodes():
    return get_node()

@app.get("/api/checkpoints")
def list_checkpoints(request: Request = None, secret: str = ""):
    if not _admin_ok(_admin_secret(request, secret)): raise HTTPException(403, "Invalid secret")
    checkpoints = []
    for f in CHECKPOINT_DIR.iterdir():
        if f.name.startswith("model_step_") and f.suffix == ".bin":
            try: checkpoints.append({"step": int(f.stem.split("_")[2]), "size": f.stat().st_size, "mtime": f.stat().st_mtime})
            except Exception: continue
    return {"current_step": global_step, "checkpoints": sorted(checkpoints, key=lambda x: x["step"], reverse=True)}

@app.get("/api/admin/clients")
def admin_list_clients(request: Request = None, secret: str = ""):
    if not _admin_ok(_admin_secret(request, secret)): raise HTTPException(403, "Invalid secret")
    now = time.time()
    with pool_lock:
        client_to_pool = {}
        for pool in pools.values():
            for c in pool["clients"]:
                client_to_pool[c] = {"poolId": pool["pool_id"], "status": pool["status"],
                    "poolSize": len(pool["clients"]), "chunk": pool["chunk_idx"],
                    "ageS": int(now - pool["created_at"])}
        clients = []
        for ck, last_seen in sorted(active_clients.items(), key=lambda x: -x[1]):
            age = now - last_seen
            if age > FL_CONFIG["IP_TIMEOUT_S"]: continue
            hw = client_hardware.get(ck, {})
            clients.append({"clientKey": ck, "lastSeenS": int(age),
                "hardware": {"backend": hw.get("backend", "?"), "bs": hw.get("bs", 0),
                    "vram_gb": hw.get("vram_gb", 0.0), "gpu": hw.get("gpu", ""),
                    "autocast": hw.get("autocast", "any"), "optim": hw.get("optim", "any"),
                    "arch": _gpu_arch_class(hw.get("gpu") or ""),
                    "card": _gpu_card_class(hw.get("gpu") or ""),
                    "force_fp32": _force_fp32_arch(hw.get("gpu") or "")},
                "power": _is_power_client(ck),
                "pool": client_to_pool.get(ck)})
        forming_pools = sum(1 for p in pools.values() if p["status"] == "forming")
        training_pools = sum(1 for p in pools.values() if p["status"] == "training")
    return {"now": datetime.now(timezone.utc).isoformat(), "activeClients": len(clients),
        "formingPools": forming_pools,
        "trainingPools": training_pools,
        "clients": clients}

@app.get("/api/chunk_state")
def chunk_state(request: Request = None, secret: str = ""):
    if not _admin_ok(_admin_secret(request, secret)): raise HTTPException(403, "Invalid secret")
    with pool_lock:
        pool_snapshot = [{"poolId": p["pool_id"], "status": p["status"], "clients": list(p["clients"]),
            "chunkIdx": p["chunk_idx"], "datasetRepoId": p.get("dataset_repo_id") or DATASET_CONFIG["repoId"],
            "deltas": len(p["deltas"]),
            "ageS": int(time.time() - p["created_at"]),
            "targetAutocast": p.get("target_autocast"),
            "targetOptimizer": p.get("target_optimizer"),
            "targetLr": p.get("target_lr"),
            "targetWarmupSteps": p.get("target_warmup_steps")}
            for p in pools.values()]
        ready_count = len(ready_pools)
    return {"epoch": data_position["epoch"], "permutationPos": data_position["permutationPos"],
        "permutationLength": len(data_position["permutation"]),
        "currentChunkIdx": data_position["currentChunkIdx"],
        "consumedThroughPos": data_position.get("consumed_through_pos", -1),
        "currentShard": {"chunkIdx": current_data_shard["chunkIdx"], "round": current_data_shard.get("round"),
            "consumed": current_data_shard.get("consumed", False), "shardId": current_data_shard["shardId"],
            "assignedClients": list(current_data_shard.get("assignedClients", []))},
        **_wsd_status(),
        **(_aux_dataset_status() if "_aux_dataset_status" in globals() else {}),
        "currentRound": round_state["current_round"], "globalStep": global_step,
        "totalChunks": dataset_info["totalChunks"],
        "validChunkRange": [min(dataset_info["validChunkIndices"]), max(dataset_info["validChunkIndices"])]
                           if dataset_info["validChunkIndices"] else None,
        "force_end_at": round_state.get("force_end_at"),
        "is_aggregating": round_state.get("is_aggregating", False),
        "crossCheck": {"enabled": CROSS_CHECK["ENABLED"], "cohortSize": CROSS_CHECK["COHORT_SIZE"],
            "maxOverflow": CROSS_CHECK["MAX_OVERFLOW"], "threshold": CROSS_CHECK["DISTANCE_THRESHOLD_RATIO"],
            "targetOptimizer": CROSS_CHECK["TARGET_OPTIMIZER"], "targetLr": CROSS_CHECK["TARGET_LR"],
            "targetWarmupSteps": CROSS_CHECK["TARGET_WARMUP_STEPS"]},
        "adaptiveReplication": {**_get_adaptive_cfg().describe(), "refPools": _get_adaptive_ref_count()},
        "matchmaking": {"poolSize": MATCHMAKING["POOL_SIZE"], "poolTimeoutS": MATCHMAKING["POOL_TIMEOUT_S"],
            "bf16SoloDissolveS": MATCHMAKING["BF16_SOLO_DISSOLVE_S"],
            "fp32SoloDissolveS": MATCHMAKING["FP32_SOLO_DISSOLVE_S"],
            "activePools": pool_snapshot, "readyPoolCount": ready_count},
        "byzantineFlagCounts": _snapshot_byzantine_flag_counts(),
        "clientHardware": {k: v for k, v in client_hardware.items()
                           if k in current_data_shard.get("assignedClients", [])}}

@app.post("/api/admin/dissolve_pool")
def admin_dissolve_pool(request: Request = None, secret: str = "", pool_id: str = ""):
    if not _admin_ok(_admin_secret(request, secret)): raise HTTPException(403, "Invalid secret")
    if not pool_id: raise HTTPException(400, "pool_id required")
    with pool_lock:
        pool = pools.pop(pool_id, None)
        if not pool: raise HTTPException(404, "Pool not found")
        freed = []
        for c in pool.get("clients", []):
            if client_pool_map.get(c) == pool_id:
                client_pool_map.pop(c, None)
                freed.append(c)
        for p in pool.get("deltas", {}).values():
            try: os.remove(p)
            except Exception: pass
        _persist_pool_removed(pool_id)
    log.warning(f"🔧 Admin dissolved pool {pool_id} ({len(freed)} clients freed)")
    return {"status": "dissolved", "pool_id": pool_id, "clients_freed": freed}

@app.post("/api/admin/reload")
def reload_checkpoint(request: Request = None, step: int = -1, secret: str = ""):
    global global_weights, global_engram_weights, global_step
    global _wsd_progress
    if not _admin_ok(_admin_secret(request, secret)): raise HTTPException(403, "Invalid secret")
    if type(step) is not int or step < -1:
        raise HTTPException(400, "Invalid checkpoint step")
    # Admin routes run in the threadpool, so a reload could otherwise swap the weights in the middle of a merge.
    _al = globals().get("_apply_lock")
    if _al is not None: _al.acquire()
    try:
        with shard_lock:
            if round_state.get("is_aggregating"): raise HTTPException(409, "Aggregation in progress, retry in a minute")
            _wl = globals().get("weights_lock")
            if _wl is not None: _wl.acquire()
            try:
                if step == -1:
                    # Check the clock before replacing any in-memory training state.
                    if globals().get("WSD"):
                        try:
                            step_on_disk = json.loads(GLOBAL_STATE_FILE.read_text(encoding="utf-8"))["globalStep"]
                            restored = _read_wsd_checkpoint(step_on_disk)
                        except (OSError, ValueError, KeyError, TypeError) as exc:
                            raise HTTPException(409, f"Cannot restore WSD progress: {exc}") from exc
                    load_global_state(); load_model_weights(); load_engram_weights()
                else:
                    # The request selects an existing directory entry. Never use a
                    # request-derived path or follow links for any numbered artifact.
                    names = {f"model_step_{step}.bin", f"engram_step_{step}.bin"}
                    if globals().get("WSD"):
                        names.add(f"model_step_{step}.json")
                    files = {}
                    for entry in CHECKPOINT_DIR.iterdir():
                        if entry.name in names:
                            if entry.is_symlink() or not entry.is_file():
                                raise HTTPException(409, "Invalid checkpoint file")
                            files[entry.name] = entry
                    cp_file = files.get(f"model_step_{step}.bin")
                    cp_eng_file = files.get(f"engram_step_{step}.bin")
                    if cp_file is None: raise HTTPException(404, "Not found")
                    if cp_file.stat().st_size != MODEL_SIZE * 4: raise HTTPException(400, "Size mismatch")
                    if globals().get("WSD"):
                        meta = files.get(f"model_step_{step}.json")
                        try:
                            info = json.loads(meta.read_text(encoding="utf-8")) if meta is not None else {}
                            restored = token_wsd.Progress.restore(info, step, WSD.enabled)
                        except (OSError, ValueError, KeyError, TypeError) as exc:
                            raise HTTPException(409, f"Cannot restore WSD progress: {exc}") from exc
                    globals()["global_weights"] = None
                    _gt = globals().get("_gc_trim")
                    if callable(_gt): _gt()
                    buf = np.fromfile(cp_file, dtype=np.float32)
                    if len(buf) != MODEL_SIZE: raise HTTPException(400, "Size mismatch")
                    global_weights = torch.from_numpy(buf); del buf
                    _dpc = globals().get("_drop_page_cache")
                    if callable(_dpc): _dpc(cp_file)
                    if cp_eng_file is not None and cp_eng_file.stat().st_size == ENG_PARAMS * 4:
                        globals()["global_engram_weights"] = None
                        if callable(_gt): _gt()
                        buf_eng = np.fromfile(cp_eng_file, dtype=np.float32)
                        if len(buf_eng) == ENG_PARAMS:
                            global_engram_weights = torch.from_numpy(buf_eng)
                            if callable(_dpc): _dpc(cp_eng_file)
                        del buf_eng
                    global_step = step
                if globals().get("WSD"):
                    _wsd_progress = restored
                _OUTER.update(grad=None, rounds=0)  # momentum from the replaced weights would push the reloaded ones
                _OUTER["wte_zeroed"] = False
                if "OUTER_MOMENTUM_FILE" in globals():
                    try:
                        if OUTER_MOMENTUM_FILE.exists(): OUTER_MOMENTUM_FILE.unlink()
                        _om_meta = OUTER_MOMENTUM_FILE.with_suffix(".meta.json")
                        if _om_meta.exists(): _om_meta.unlink()
                    except Exception as e:
                        log.warning(f"could not remove {OUTER_MOMENTUM_FILE.name} on reload: {e}")
                _rst_mla = globals().get("_reset_outer_mla")
                if callable(_rst_mla):
                    _rst_mla("reload")
                else:
                    _mlaf = globals().get("OUTER_MLA_PREV_FILE")
                    if _mlaf is not None:
                        try:
                            if _mlaf.exists(): _mlaf.unlink()
                            _mla_meta = _mlaf.with_suffix(".meta.json")
                            if _mla_meta.exists(): _mla_meta.unlink()
                        except Exception as e:
                            log.warning(f"could not remove {_mlaf.name} on reload: {e}")
                    _OUTER.pop("mla_prev", None)
                    _OUTER.pop("mla_has_prev", None)
                if "_reset_weight_ema" in globals():
                    _reset_weight_ema()
                if "_reset_round_base_digest" in globals():
                    _reset_round_base_digest()
                _rst_aref = globals().get("_reset_adaptive_ref")
                if callable(_rst_aref): _rst_aref()
                loss_ratchet_state.update({"lastAcceptedLoss": None, "lastAcceptedStep": None}); _save_loss_state()
            finally:
                if _wl is not None: _wl.release()
            _rel = globals().get("_release_weight_snapshot")
            if callable(_rel): _rel(purge_ring=True)
        save_latest_checkpoint()
    finally:
        if _al is not None: _al.release()
    sync_huggingface_state(); update_and_save_status(push_hf=True)
    return {"status": "reloaded", "step": global_step}

@app.post("/api/admin/push_hf")
def force_hf_push(request: Request = None, secret: str = ""):
    global last_hf_upload_time
    if not _admin_ok(_admin_secret(request, secret)): raise HTTPException(403, "Invalid secret")
    last_hf_upload_time = 0
    ok = upload_to_huggingface()
    update_and_save_status(push_hf=True)
    return {"status": "uploaded" if ok else "failed", "step": int(global_step), "hfUpload": _hf_upload_status()}

@app.post("/api/admin/promote_ema")
def admin_promote_ema(request: Request = None, secret: str = "", push: int = 1):
    """Promote the smoothed disk EMA weights to live weights, reset outer momentum, and optionally push HF."""
    global last_hf_upload_time
    if not _admin_ok(_admin_secret(request, secret)): raise HTTPException(403, "Invalid secret")
    if not EMA_WEIGHTS_FILE.exists() or EMA_WEIGHTS_FILE.stat().st_size != MODEL_SIZE * 4:
        raise HTTPException(404, "EMA weights file missing or size mismatch")
    _mode_fn = globals().get("weight_ema_mode")
    if callable(_mode_fn) and _EMA.get("mode") is not None and _EMA.get("mode") != _mode_fn():
        raise HTTPException(409, f"EMA disk file mode ({_EMA.get('mode')}) does not match configured mode ({_mode_fn()})")
    if global_weights is None:
        raise HTTPException(400, "Model weights not loaded")
    with _apply_lock:
        if not EMA_WEIGHTS_FILE.exists() or EMA_WEIGHTS_FILE.stat().st_size != MODEL_SIZE * 4:
            raise HTTPException(404, "EMA weights file missing or size mismatch")
        if callable(_mode_fn) and _EMA.get("mode") is not None and _EMA.get("mode") != _mode_fn():
            raise HTTPException(409, f"EMA disk file mode ({_EMA.get('mode')}) does not match configured mode ({_mode_fn()})")
        with shard_lock:
            if round_state.get("is_aggregating"):
                raise HTTPException(409, "Aggregation in progress, retry in a minute")
            _wl = globals().get("weights_lock")
            if _wl is not None: _wl.acquire()
            try:
                norm_before = flat_norm(global_weights)
                if not _load_f32_file_into_tensor(EMA_WEIGHTS_FILE, global_weights):
                    raise HTTPException(500, "Failed to read EMA base weights")
                engram_promoted = False
                if global_engram_weights is not None and EMA_ENGRAM_FILE.exists() and EMA_ENGRAM_FILE.stat().st_size == ENG_PARAMS * 4:
                    engram_promoted = _load_f32_file_into_tensor(EMA_ENGRAM_FILE, global_engram_weights)
                norm_after = flat_norm(global_weights)
                _OUTER.update(grad=None, rounds=0)
                _OUTER["wte_zeroed"] = False
                if "OUTER_MOMENTUM_FILE" in globals():
                    try:
                        if OUTER_MOMENTUM_FILE.exists(): OUTER_MOMENTUM_FILE.unlink()
                        _om_meta = OUTER_MOMENTUM_FILE.with_suffix(".meta.json")
                        if _om_meta.exists(): _om_meta.unlink()
                    except Exception as e:
                        log.warning(f"could not remove {OUTER_MOMENTUM_FILE.name} on promote_ema: {e}")
                _rst_mla = globals().get("_reset_outer_mla")
                if callable(_rst_mla):
                    _rst_mla("promote_ema")
                else:
                    _mlaf = globals().get("OUTER_MLA_PREV_FILE")
                    if _mlaf is not None:
                        try:
                            if _mlaf.exists(): _mlaf.unlink()
                            _mla_meta = _mlaf.with_suffix(".meta.json")
                            if _mla_meta.exists(): _mla_meta.unlink()
                        except Exception as e:
                            log.warning(f"could not remove {_mlaf.name} on promote_ema: {e}")
                    _OUTER.pop("mla_prev", None)
                    _OUTER.pop("mla_has_prev", None)
                _EMA["pending_dt"] = 0.0
                _EMA["step"] = int(global_step)
                _clk_fn = globals().get("_weight_ema_clock")
                if callable(_clk_fn):
                    _EMA["clock"], _EMA["clock_unit"] = _clk_fn(int(global_step))
                _wm_fn = globals().get("_write_weight_ema_meta")
                if callable(_wm_fn):
                    try:
                        _wm_fn(EMA_WEIGHTS_FILE.with_suffix(".meta.json"), {
                            "mode": _EMA.get("mode") or (weight_ema_mode() if callable(globals().get("weight_ema_mode")) else "fixed"),
                            "gamma": weight_ema_power_gamma() if callable(globals().get("weight_ema_power_gamma")) else 64.0,
                            "decay": weight_ema_decay() if callable(globals().get("weight_ema_decay")) else 0.95,
                            "step": int(global_step), "updates": int(_EMA.get("updates", 0)), "pending_dt": 0.0,
                            "clock": float(_EMA.get("clock", 0.0)), "clock_unit": _EMA.get("clock_unit") or "steps",
                        })
                    except Exception:
                        pass
                if "_reset_round_base_digest" in globals():
                    _reset_round_base_digest()
                _rst_aref = globals().get("_reset_adaptive_ref")
                if callable(_rst_aref): _rst_aref()
                gc.collect(); _trim_heap()
            finally:
                if _wl is not None: _wl.release()
            _rel = globals().get("_release_weight_snapshot")
            if callable(_rel): _rel(purge_ring=True)
            loss_ratchet_state.update({"lastAcceptedLoss": None, "lastAcceptedStep": None}); _save_loss_state()
        save_latest_checkpoint()
    pushed = False
    if push:
        last_hf_upload_time = 0
        pushed = bool(upload_to_huggingface())
        update_and_save_status(push_hf=True)
    else:
        update_and_save_status(push_hf=False)
    log.warning(f"✨ Promoted disk EMA → live weights at step {global_step} (‖W‖ {norm_before:.2f} → {norm_after:.2f}, engram={engram_promoted}, pushed={pushed})")
    return {
        "status": "promoted_ema", "step": global_step,
        "emaUpdates": int(_EMA.get("updates", 0)), "emaStep": int(_EMA.get("step", 0)),
        "engramPromoted": engram_promoted,
        "normBefore": round(norm_before, 3), "normAfter": round(norm_after, 3),
        "pushedToHuggingFace": pushed,
    }

@app.get("/api/admin/candidate/{part}")
def get_candidate(part: str, token: str = ""):
    if not _candidate_token or not token or not secrets.compare_digest(token, _candidate_token):
        raise HTTPException(403, "Invalid or expired token")
    p = CANDIDATE_MODEL_FILE if part == "model" else CANDIDATE_ENGRAM_FILE if part == "engram" else None
    if p is None or not p.exists(): raise HTTPException(404, "No candidate")
    return FileResponse(str(p), media_type="application/octet-stream", headers={"X-Global-Step": str(global_step)})

@app.api_route("/api/admin/loss_ratchet", methods=["GET", "POST"])
def admin_loss_ratchet(request: Request = None, secret: str = "", mode: str = ""):
    if not _admin_ok(_admin_secret(request, secret)): raise HTTPException(403, "Invalid secret")
    if mode:
        if mode not in ("off", "log", "enforce"): raise HTTPException(400, "mode must be off|log|enforce")
        prev_mode = HARDEN["LOSS_CHECK_MODE"]
        if mode == "enforce" and prev_mode != "enforce":
            _al = globals().get("_apply_lock")
            if _al is not None: _al.acquire()
            try:
                _sl = globals().get("shard_lock")
                if _sl is not None: _sl.acquire()
                try:
                    _rs_chk = globals().get("round_state")
                    if isinstance(_rs_chk, dict) and _rs_chk.get("is_aggregating"):
                        raise HTTPException(409, "Aggregation in progress, retry in a minute")
                finally:
                    if _sl is not None: _sl.release()
                _slc = globals().get("save_latest_checkpoint")
                if callable(_slc): _slc()
                if _sl is not None: _sl.acquire()
                try:
                    _rs = globals().get("round_state")
                    if isinstance(_rs, dict):
                        _rs["round_start_step"] = global_step
                    HARDEN["LOSS_CHECK_MODE"] = mode
                finally:
                    if _sl is not None: _sl.release()
            finally:
                if _al is not None: _al.release()
        else:
            HARDEN["LOSS_CHECK_MODE"] = mode
        log.warning(f"🔧 Loss ratchet mode → {mode}")
    return {"mode": HARDEN["LOSS_CHECK_MODE"], "failOpen": HARDEN["LOSS_FAIL_OPEN"],
            "tolerance": HARDEN["LOSS_TOLERANCE"], "evaluatorConfigured": bool(HARDEN["LOSS_CHECK_URL"]),
            "lastAcceptedLoss": loss_ratchet_state.get("lastAcceptedLoss"),
            "lastAcceptedStep": loss_ratchet_state.get("lastAcceptedStep"),
            "recent": loss_ratchet_state["history"][-10:]}

@app.post("/api/admin/clear_byzantine_flags")
def admin_clear_byzantine(request: Request = None, secret: str = "", client_key: str = ""):
    if not _admin_ok(_admin_secret(request, secret)): raise HTTPException(403, "Invalid secret")
    if client_key:
        uid = _user_id_from_key(client_key)
        if uid:
            with users_lock:
                if uid in users_db["users"]:
                    users_db["users"][uid]["stats"]["byzantine_flags"] = 0
                    save_users_db()
            try: update_and_save_status(push_hf=False)
            except Exception as e: log.error(f"status refresh after clear: {e}")
            return {"status": "cleared", "client": client_key}
    else:
        with users_lock:
            for u in users_db["users"].values(): u["stats"]["byzantine_flags"] = 0
            save_users_db()
        with _subnet_ban_lock:
            byzantine_flag_counts.clear()
        try: update_and_save_status(push_hf=False)
        except Exception as e: log.error(f"status refresh after clear: {e}")
        return {"status": "all_cleared"}
    raise HTTPException(404, "Not found")

@app.post("/api/admin/set_user_stats")
def admin_set_user_stats(request: Request = None, secret: str = "", user_id: str = "",
    contributions: Optional[int] = None, byzantine_flags: Optional[int] = None,
    total_tokens: Optional[int] = None, total_steps: Optional[int] = None):
    if not _admin_ok(_admin_secret(request, secret)): raise HTTPException(403, "Invalid secret")
    if not user_id: raise HTTPException(400, "user_id required")
    with users_lock:
        u = users_db["users"].get(user_id)
        if not u: raise HTTPException(404, "User not found")
        s = u.setdefault("stats", {})
        if contributions is not None: s["contributions"] = max(0, int(contributions))
        if byzantine_flags is not None: s["byzantine_flags"] = max(0, int(byzantine_flags))
        if total_tokens is not None: s["totalTokens"] = max(0, int(total_tokens))
        if total_steps is not None: s["totalSteps"] = max(0, int(total_steps))
        save_users_db()
    try: update_and_save_status(push_hf=False)
    except Exception as e: log.error(f"status refresh after set_user_stats: {e}")
    return {"user_id": user_id, "username": u["username"],
        "stats": {k: s.get(k, 0) for k in ("contributions","byzantine_flags","totalTokens","totalSteps")},
        "trustScore": compute_trust_score(s)}

@app.api_route("/api/admin/password_reset", methods=["GET", "POST"])
def admin_password_reset(request: Request = None, secret: str = "", email: str = "", username: str = ""):
    """Issue a password-reset link for manual delivery, without needing SMTP. Requires the admin
    secret and a username or email. Replaces any previous reset link on the account."""
    if not _admin_ok(_admin_secret(request, secret)): raise HTTPException(403, "Invalid secret")
    want_user = username.strip().lower()
    want_email = email.strip().lower()
    if not want_user and not want_email:
        raise HTTPException(400, "username or email required")
    with users_lock:
        matches = [(uid, user) for uid, user in users_db["users"].items()
                   if (want_user and str(user.get("username", "")).lower() == want_user)
                   or (want_email and str(user.get("email", "")).lower() == want_email)]
        if not matches: raise HTTPException(404, "Account not found")
        if len(matches) > 1: raise HTTPException(409, "More than one account matches")
        uid, user = matches[0]
        if _is_user_banned(uid): raise HTTPException(403, "Account suspended")
        token = generate_token()
        reset = {"digest": hashlib.sha256(token.encode("ascii")).hexdigest(),
                 "expires_at": time.time() + RESET_SECONDS}
        try:
            _save_recovery_change(uid, {**user, "password_reset": reset})
        except OSError:
            log.error("Could not save admin password reset link")
            raise HTTPException(503, "Could not save the reset link; try again") from None
    base = (CROWDGPT_PUBLIC_URL or HARDEN.get("PUBLIC_URL") or "https://server.crowdgpt.net").rstrip("/")
    link = f"{base}{RESET_PATH}#token={token}"
    log.info(f"🔑 Admin issued a password reset link for {user['username']}")
    return JSONResponse({
        "status": "ok",
        "username": user["username"],
        "email": user.get("email"),
        "reset_url": link,
        "expires_in_seconds": RESET_SECONDS,
    }, headers={"Cache-Control": "no-store"})

def _reset_weights_to_init():
    """Same initialisation as startup (initialize_model): mode-aware base init + model-aware engram std."""
    global global_weights, global_engram_weights, global_step, global_stats, lora_stats, _wsd_progress
    global_weights = build_init_weights()
    torch.manual_seed(43)          # same stream as initialize_model: must match it
    _is_v17_fam = globals().get("_is_v17_family_config") or globals().get("_is_v17_config")
    engram_init_std = 0.01 if (callable(_is_v17_fam) and _is_v17_fam(globals().get("MODEL_CONFIG"))) else 0.02
    global_engram_weights = (torch.randn(ENG_PARAMS) * engram_init_std).float()
    global_step = 0
    if globals().get("WSD"):
        _wsd_progress = token_wsd.Progress()
    _ROUND_TOKENS.update(est=float(TARGET_TOKENS_PER_ROUND), seen=0)
    _ROUND_WEIGHT["applied"] = 0.0
    try:
        if os.path.exists(_ROUND_TOKENS_FILE): os.unlink(_ROUND_TOKENS_FILE)
    except OSError: pass
    _OUTER.update(grad=None, rounds=0)
    loss_ratchet_state.update({"lastAcceptedLoss": None, "lastAcceptedStep": None, "history": []}); _save_loss_state()
    global_stats = {"totalTokens": 0, "totalSteps": 0, "lastLoss": 0.0, "lossHistory": []}
    lora_stats = {"total_submissions": 0, "rank_distribution": {}, "avg_effective_rank": 0, "last_update": None}
    _WN_CACHE.update(step=None, t=0.0, v=0.0)
    # A reset must not resurrect the momentum from before the reset: the carried gradient
    # belongs to a weight trajectory that no longer exists.
    _OUTER["grad"] = None
    _OUTER["wte_zeroed"] = False
    _OUTER["rounds"] = 0
    _aref = globals().get("_ADAPTIVE_REF")
    _alock = globals().get("_adaptive_ref_lock")
    if _aref is not None and _alock is not None:
        with _alock:
            _aref.reset(MODEL_SIZE)
    _afile = globals().get("ADAPTIVE_REF_FILE")
    if _afile is not None:
        try:
            if Path(_afile).exists(): Path(_afile).unlink()
        except OSError:
            pass
    try:
        if OUTER_MOMENTUM_FILE.exists(): OUTER_MOMENTUM_FILE.unlink()
        _om_meta = OUTER_MOMENTUM_FILE.with_suffix(".meta.json")
        if _om_meta.exists(): _om_meta.unlink()
    except Exception as e:
        log.warning(f"could not remove {OUTER_MOMENTUM_FILE.name}: {e}")
    _rst_mla = globals().get("_reset_outer_mla")
    if callable(_rst_mla):
        _rst_mla("reset")
    else:
        _mlaf = globals().get("OUTER_MLA_PREV_FILE")
        if _mlaf is not None:
            try:
                if _mlaf.exists(): _mlaf.unlink()
                _mla_meta = _mlaf.with_suffix(".meta.json")
                if _mla_meta.exists(): _mla_meta.unlink()
            except Exception as e:
                log.warning(f"could not remove {_mlaf.name}: {e}")
        _OUTER.pop("mla_prev", None)
        _OUTER.pop("mla_has_prev", None)
    if "_reset_weight_ema" in globals():
        _reset_weight_ema()
    if "_reset_round_base_digest" in globals():
        _reset_round_base_digest()

@app.post("/api/admin/reset")
def admin_reset(request: Request = None, secret: str = "", push: int = 1):
    """Weights back to init; step, tokens, contributions and loss state to 0.
    push=0 skips the Hugging Face upload (use it if HF_REPO_ID is not the repo you want overwritten)."""
    if not _admin_ok(_admin_secret(request, secret)): raise HTTPException(403, "Invalid secret")
    _al = globals().get("_apply_lock")
    if _al is not None: _al.acquire()
    try:
        with shard_lock:
            if round_state.get("is_aggregating"): raise HTTPException(409, "Aggregation in progress, retry in a minute")
            _wl = globals().get("weights_lock")
            if _wl is not None: _wl.acquire()
            try:
                _reset_weights_to_init()
            finally:
                if _wl is not None: _wl.release()
            _rel = globals().get("_release_weight_snapshot")
            if callable(_rel): _rel(purge_ring=True)
        save_latest_checkpoint()
    finally:
        if _al is not None: _al.release()
    if push:
        sync_huggingface_state(); update_and_save_status(push_hf=True)
    else:
        update_and_save_status(push_hf=False)
    return {"status": "reset", "pushedToHuggingFace": bool(push), "globalStep": global_step}

@app.post("/api/admin/reset_run")
def admin_reset_run(request: Request = None, secret: str = "", dataset: int = 1, pools_and_round: int = 1, push: int = 0):
    """Full fresh run: weights/step/tokens/contributions (as /reset) + optionally the dataset position and the
    live pools/round. Users, tokens and the leaderboard are NOT touched. HF push is off by default."""
    if not _admin_ok(_admin_secret(request, secret)): raise HTTPException(403, "Invalid secret")
    cleared = ["weights", "step", "tokens", "contributions", "loss_state"]
    _al = globals().get("_apply_lock")
    if _al is not None: _al.acquire()
    try:
        # Lock hierarchy: _apply_lock -> pool_lock -> shard_lock -> weights_lock.
        _pl = pool_lock if pools_and_round else None
        if _pl is not None: _pl.acquire()
        try:
            with shard_lock:
                if round_state.get("is_aggregating"): raise HTTPException(409, "Aggregation in progress, retry in a minute")
                _wl = globals().get("weights_lock")
                if _wl is not None: _wl.acquire()
                try:
                    _reset_weights_to_init()
                finally:
                    if _wl is not None: _wl.release()
                _rel = globals().get("_release_weight_snapshot")
                if callable(_rel): _rel(purge_ring=True)
                if dataset:
                    data_position.update({"currentChunkIdx": 0, "epoch": 0, "totalSamplesSeen": 0,
                                          "permutation": [], "permutationPos": 0, "consumed_through_pos": -1})
                    dataset_stats.update({"totalShardsProcessed": 0, "epochsCompleted": 0, "samplesProcessed": 0, "lastUpdate": None})
                    _aux_pos = globals().get("aux_data_position")
                    if isinstance(_aux_pos, dict):
                        _aux_pos.update({"currentChunkIdx": 0, "epoch": 0,
                                         "permutation": [], "permutationPos": 0, "consumed_through_pos": -1})
                    _aux_st = globals().get("aux_dataset_stats")
                    if isinstance(_aux_st, dict):
                        _aux_st.update({"totalShardsProcessed": 0, "epochsCompleted": 0, "totalTokensTrained": 0, "lastUpdate": None})
                    try: save_dataset_state()
                    except Exception as e: log.warning(f"save_dataset_state: {e}")
                    cleared.append("dataset_position")
                if pools_and_round:
                    pools.clear(); client_pool_map.clear(); ready_pools.clear()
                    _oaq = globals().get("_online_agg_queue")
                    if isinstance(_oaq, list): _oaq.clear()
                    _iad = globals().get("_inflight_agg_deltas")
                    if isinstance(_iad, dict): _iad.clear()
                    task_tickets.clear()
                    _tbt = globals().get("tickets_by_task")
                    if isinstance(_tbt, dict): _tbt.clear()
                    _db = globals().get("db")
                    if isinstance(_db, dict) and isinstance(_db.get("tasks"), dict): _db["tasks"].clear()
                    _ss = globals().get("_STREAM_STEP")
                    if isinstance(_ss, dict): _ss.clear()
                    round_state.update({"current_round": 1, "round_start_time": time.time(),
                                        "participating_clients": {}, "last_aggregation_time": 0.0, "force_end_at": None})
                    cleared.append("pools_and_round")
                    _orch = globals().get("ORCH")
                    if _orch is not None:
                        try: _orch.scheduling.reset_run()
                        except Exception as e: log.warning(f"⚠️ orchestrator reset_run failed: {e}")
                try: _persist_round_state("open")
                except Exception: pass
        finally:
            if _pl is not None: _pl.release()
        save_latest_checkpoint()
    finally:
        if _al is not None: _al.release()
    if push:
        sync_huggingface_state(); update_and_save_status(push_hf=True)
    else:
        update_and_save_status(push_hf=False)
    log.warning(f"🔁 admin reset_run: {cleared} push={bool(push)}")
    return {"ok": True, "cleared": cleared, "globalStep": global_step, "pushedToHuggingFace": bool(push),
            "usersPreserved": len(users_db.get("users", {}))}

@app.post("/api/admin/force_round_end")
def admin_force_round_end(request: Request = None, secret: str = "", minutes: float = 0):
    if not _admin_ok(_admin_secret(request, secret)): raise HTTPException(403, "Invalid secret")
    if minutes < 0 or minutes > 24 * 60: raise HTTPException(400, "minutes must be 0..1440")
    with shard_lock:
        if round_state.get("is_aggregating"): raise HTTPException(409, "Round is already ending — wait for the next round")
        round_state["force_end_at"] = time.time() + minutes * 60
        _persist_round_state()
        ends_at, current = round_state["force_end_at"], round_state["current_round"]
    PUB.event("admin", action="force_round_end", minutes=minutes)
    log.warning(f"⏱️ Admin scheduled end of round {current} in {minutes:.1f} min")
    return {"status": "scheduled", "round": current, "minutes": minutes,
        "endsAt": datetime.fromtimestamp(ends_at, tz=timezone.utc).isoformat()}

@app.delete("/api/admin/force_round_end")
def admin_cancel_force_round_end(request: Request = None, secret: str = ""):
    if not _admin_ok(_admin_secret(request, secret)): raise HTTPException(403, "Invalid secret")
    with shard_lock: old = round_state.pop("force_end_at", None)
    _persist_round_state()
    return {"status": "cancelled" if old is not None else "no_pending_force_end",
        "cancelledAt": datetime.fromtimestamp(old, tz=timezone.utc).isoformat() if old else None}

@app.post("/api/admin/force_update")
def admin_force_update(request: Request = None, secret: str = "", min_version: str = "", end_round: bool = True):
    if not _admin_ok(_admin_secret(request, secret)): raise HTTPException(403, "Invalid secret")
    if min_version and not _vtuple(min_version): raise HTTPException(400, "min_version must look like 1.9")
    _set_min_client_version(min_version)
    ended = "skipped"
    if end_round:
        with shard_lock:
            if round_state.get("is_aggregating"): ended = "already_ending"
            else:
                round_state["force_end_at"] = time.time()
                ended = "scheduled_now"
    PUB.event("admin", action="force_update", min_version=_min_client_version, round_end=ended)
    log.warning(f"⬆️ Admin force_update: min_version={_min_client_version or '(none)'} round_end={ended}")
    return {"status": "ok", "minClientVersion": _min_client_version or None, "roundEnd": ended,
            "blockUnversioned": _block_unversioned}

@app.get("/api/admin/force_update")
def admin_force_update_status(request: Request = None, secret: str = ""):
    if not _admin_ok(_admin_secret(request, secret)): raise HTTPException(403, "Invalid secret")
    return {"minClientVersion": _min_client_version or None, "blockUnversioned": _block_unversioned}

def _delta_metadata(path: str) -> Optional[dict]:
    try:
        with open(path, "rb") as f:
            n = struct.unpack("<I", f.read(4))[0]
            return json.loads(f.read(n))
    except Exception: return None

REF_MICRO_BATCH_TOKENS = 4096     # bs=2 x sl=2048: the nominal client micro-batch

def _round_ref_steps(local_steps=None) -> int:
    """Optimizer steps a round of `local_steps` chunks contains (A3's `n_ref`).

    Derived from mainline's own accumulation target: `ceil(chunks / TARGET_ACCUM_STEPS)`,
    i.e. with the shipped default accum of 8: 63 steps for a 500-chunk round and 250 for
    a 2000-chunk round (at accum=32 those are 16 and 63). 0 when unknown.
    """
    try: local = int(local_steps or 0)
    except (TypeError, ValueError): local = 0
    try: accum = max(1, int(CROSS_CHECK.get("TARGET_ACCUM_STEPS") or 32))
    except (TypeError, ValueError): accum = 32
    return max(1, int(math.ceil(local / accum))) if local > 0 else 0

def _delta_opt_steps(md: Optional[dict]) -> Optional[int]:
    """Optimizer steps a delta actually took, or None for a legacy client (field absent).

    None is deliberately not 1: a legacy delta carries ~15 optimizer steps, and scaling it
    by n_ref/1 would double its magnitude instead of leaving it alone.
    """
    if not md: return None
    raw = md.get("optimizerSteps")
    if raw is None: return None
    try: n = int(raw)
    except (TypeError, ValueError): return None
    return n if n > 0 else None

def _step_scale(n_ref: int, md: Optional[dict]) -> float:
    """A3: target optimizer steps / delta optimizer steps, clamped to [0.5, 2.0].

    The clamp keeps bad or hostile metadata from inverting or blowing up a delta; legacy
    deltas (no `optimizerSteps`) are applied unscaled.
    """
    if n_ref <= 0: return 1.0
    n = _delta_opt_steps(md)
    if n is None: return 1.0
    return min(2.0, max(0.5, float(n_ref) / float(n)))

def _pool_delta_stats(survivors: list) -> dict:
    """Token count and agreed optimizer-step count of one pool's survivors (A3 metadata)."""
    tokens = 0; steps = []
    for path, _w in survivors:
        md = _delta_metadata(path) or {}
        try: tokens += max(0, int(md.get("tokensProcessed") or md.get("tokens") or 0))
        except (TypeError, ValueError): pass
        n = _delta_opt_steps(md)
        if n is not None: steps.append(n)
    agreed = None
    if steps:
        agreed = max(set(steps), key=steps.count)
        if len(set(steps)) > 1:
            log.warning(f"⚠️ pool members disagree on optimizerSteps={sorted(set(steps))}; using {agreed}")
    return {"tokens": tokens, "optimizerSteps": agreed}

def _pool_token_count(pool_result: dict) -> int:
    """Tokens a ready pool entry represents; 0 when the metadata is absent."""
    try: t = int(pool_result.get("tokens") or 0)
    except (TypeError, ValueError): t = 0
    if t > 0: return t
    total = 0
    for path, _w in pool_result.get("deltas", []):
        md = _delta_metadata(path) or {}
        try: total += max(0, int(md.get("tokensProcessed") or md.get("tokens") or 0))
        except (TypeError, ValueError): pass
    return total


def _pool_verified_tokens(pool_result: dict) -> int:
    """Server-bounded unique token count for fixed-unit online weighting.

    Client-reported ``tokensProcessed`` is untrusted and summed across duplicate
    cross-check peers. Bounding per-peer reported tokens by the server-assigned
    ``target_steps * target_bs * maxSeqLen`` prevents inflated client headers from
    scaling up ``pool_w`` / ``step_fraction`` without reintroducing a fleet-size cap.
    """
    raw = _pool_token_count(pool_result)
    n_deltas = max(1, len(pool_result.get("deltas") or []))
    per_peer = (raw // n_deltas) if raw > 0 else 0
    t_steps = int(pool_result.get("target_steps") or 0)
    t_bs = int(pool_result.get("target_bs") or CROSS_CHECK.get("TARGET_BATCH_SIZE") or 2)
    seq = int(MODEL_CONFIG.get("maxSeqLen") or 2048)
    if t_steps > 0:
        assigned = max(1, t_steps * max(1, t_bs) * max(1, seq))
        return min(per_peer, assigned) if per_peer > 0 else 0
    fallback_cap = max(1, int(CROSS_CHECK.get("TARGET_LOCAL_STEPS") or 500) * max(1, t_bs) * max(1, seq))
    return min(per_peer, fallback_cap) if per_peer > 0 else 0

def _find_user_uuid(user_id: str = "", username: str = "") -> Optional[str]:
    if user_id and user_id in users_db["users"]: return user_id
    if username:
        for u in users_db["users"].values():
            if u.get("username_lower") == username.lower(): return u["uuid"]
    return None

@app.post("/api/admin/power_user")
def admin_power_user(request: Request = None, secret: str = "", user_id: str = "", username: str = "",
                           enabled: bool = True, note: str = ""):
    """Make an account a power user (enabled=true, default) or remove it (enabled=false).
    Identify the account by user_id (uuid) or username."""
    if not _admin_ok(_admin_secret(request, secret)): raise HTTPException(403, "Invalid secret")
    if not user_id and not username: raise HTTPException(400, "user_id or username required")
    with users_lock:
        uid = _find_user_uuid(user_id, username)
        if not uid: raise HTTPException(404, "User not found")
        u = users_db["users"][uid]
        if enabled:
            u["power"] = True; u["power_since"] = datetime.now(timezone.utc).isoformat()
            if note: u["power_note"] = note[:200]
        else:
            u.pop("power", None); u.pop("power_since", None); u.pop("power_note", None)
            # Earn solo again through paired checks, not through power solo contributions
            u.setdefault("stats", {}).setdefault("consecutive_valid", 0)
        save_users_db()
        name = u["username"]
    log.warning(f"⚡ Admin {'granted' if enabled else 'removed'} power user: {name} ({uid})")
    try: update_and_save_status(push_hf=False)       # refresh leaderboard.json so the shield shows up
    except Exception as e: log.error(f"status refresh after power_user: {e}")
    return {"status": "power_enabled" if enabled else "power_removed", "user_id": uid, "username": name}

def _custom_dataset_user(user_id: str, username: str):
    with users_lock:
        uid = _find_user_uuid(user_id, username)
        return uid, (users_db["users"][uid]["username"] if uid else "")


@app.post("/api/admin/custom_dataset")
async def admin_custom_dataset(request: Request = None, secret: str = ""):
    """Authorize one account to train solo on an arbitrary HF dataset spec.

    Admin-only; the task payload carries the dataset record under
    datasetConfig.custom and the account is forced into a power-solo pool.
    Pass {"clear": true} to remove the assignment.
    """
    if not _admin_ok(_admin_secret(request, secret)): raise HTTPException(403, "Invalid secret")
    try:
        payload = await request.json()
    except Exception:
        raise HTTPException(400, "JSON body required")
    if not isinstance(payload, dict): raise HTTPException(400, "JSON object required")
    username = str(payload.get("username") or "").strip()
    user_id = str(payload.get("user_id") or "").strip()
    if not username and not user_id: raise HTTPException(400, "user_id or username required")
    # users_lock is a threading lock, so the lookup runs off the event loop
    uid, name = await run_in_threadpool(_custom_dataset_user, user_id, username)
    if not uid: raise HTTPException(404, "User not found")
    if payload.get("clear") or payload.get("enabled") is False:
        with CUSTOM_DATASET_LOCK:
            CUSTOM_DATASET_ASSIGNMENTS.pop(uid, None)
        log.warning(f"🧪 Admin cleared custom dataset for {name} ({uid})")
        return {"status": "custom_dataset_cleared", "user_id": uid, "username": name}
    try:
        record = _custom_dataset_record_from_payload(payload)
    except ValueError as e:
        raise HTTPException(400, str(e))
    with CUSTOM_DATASET_LOCK:
        CUSTOM_DATASET_ASSIGNMENTS[uid] = record
    log.warning(f"🧪 Admin authorized custom dataset for {name} ({uid}): "
                f"{record['repo_id']} config={record['config']} split={record['split']}")
    return {"status": "custom_dataset_enabled", "user_id": uid, "username": name,
            "dataset": record}


@app.get("/api/admin/custom_datasets")
def admin_list_custom_datasets(request: Request = None, secret: str = ""):
    if not _admin_ok(_admin_secret(request, secret)): raise HTTPException(403, "Invalid secret")
    with CUSTOM_DATASET_LOCK:
        snapshot = list(CUSTOM_DATASET_ASSIGNMENTS.items())
    items = [{"user_id": uid, **rec} for uid, rec in snapshot]
    with users_lock:
        names = {uid: users_db["users"].get(uid, {}).get("username", "") for uid, _ in snapshot}
    for item in items:
        item["username"] = names.get(item["user_id"], "")
    return {"count": len(items), "customDatasets": items}


@app.get("/api/admin/power_users")
def admin_list_power_users(request: Request = None, secret: str = ""):
    if not _admin_ok(_admin_secret(request, secret)): raise HTTPException(403, "Invalid secret")
    with users_lock:
        out = [{"user_id": u["uuid"], "username": u["username"], "since": u.get("power_since"),
                "note": u.get("power_note", "")} for u in users_db["users"].values() if u.get("power")]
    return {"count": len(out), "soloWeight": POWER["SOLO_WEIGHT"], "soloEnabled": POWER["SOLO_ENABLED"], "joinAnyPool": POWER["JOIN_ANY_POOL"], "powerUsers": out}

@app.get("/api/admin/adaptive_replication")
def admin_get_adaptive_replication(request: Request = None, secret: str = ""):
    if not _admin_ok(_admin_secret(request, secret)): raise HTTPException(403, "Invalid secret")
    with _adaptive_cfg_lock:
        cfg = ADAPTIVE_CFG
        overrides = dict(_ADAPTIVE_OVERRIDES)
    return {
        "adaptiveReplication": {**cfg.describe(), "refPools": _get_adaptive_ref_count()},
        "overrides": overrides,
        "envDefaults": ADAPTIVE_POLICY.config_from_env().describe(),
    }

@app.post("/api/admin/adaptive_replication")
def admin_set_adaptive_replication(
    request: Request = None,
    secret: str = "",
    min_rate: Optional[float] = None,
    enabled: Optional[bool] = None,
    min_streak: Optional[int] = None,
    solo_weight: Optional[float] = None,
    reset: bool = False,
):
    """Tune BOINC adaptive-replication parameters live without restarting.

    Persists overrides to ``adaptive_config.json`` under ``CHECKPOINT_DIR`` so
    stepwise rollout changes (e.g. lowering ``min_rate`` from 1.0 -> 0.75 ->
    0.50 -> 0.25 -> 0.10) survive restarts. Pass ``reset=true`` to clear all
    persisted overrides and restore env defaults.
    """
    global ADAPTIVE_CFG, _ADAPTIVE_OVERRIDES
    if not _admin_ok(_admin_secret(request, secret)): raise HTTPException(403, "Invalid secret")
    env_cfg = ADAPTIVE_POLICY.config_from_env()
    if reset:
        with _adaptive_cfg_lock:
            _ADAPTIVE_OVERRIDES = {}
            ADAPTIVE_CFG = env_cfg
            ADAPTIVE_POLICY.save_overrides(ADAPTIVE_CONFIG_FILE, _ADAPTIVE_OVERRIDES)
            cfg = ADAPTIVE_CFG
            overrides = dict(_ADAPTIVE_OVERRIDES)
        PUB.event("admin", action="adaptive_replication", reset=True, min_rate=cfg.min_rate,
                  enabled=cfg.enabled, min_streak=cfg.min_streak, solo_weight=cfg.solo_weight)
        log.warning(f"🎲 Admin reset adaptive replication to env defaults: "
                    f"enabled={cfg.enabled}, min_rate={cfg.min_rate:.2%}, min_streak={cfg.min_streak}")
        return {"status": "reset", "adaptiveReplication": {**cfg.describe(), "refPools": _get_adaptive_ref_count()},
                "overrides": overrides}
    try:
        patch = ADAPTIVE_POLICY.validate_override_fields(
            min_rate=min_rate, enabled=enabled, min_streak=min_streak, solo_weight=solo_weight,
        )
    except ValueError as e:
        raise HTTPException(400, str(e))
    if not patch:
        raise HTTPException(400, "Provide at least one of min_rate, enabled, min_streak, solo_weight, or reset=true")
    with _adaptive_cfg_lock:
        merged = {**_ADAPTIVE_OVERRIDES, **patch}
        new_cfg = ADAPTIVE_POLICY.apply_overrides(env_cfg, merged)
        ADAPTIVE_POLICY.save_overrides(ADAPTIVE_CONFIG_FILE, merged)
        _ADAPTIVE_OVERRIDES = merged
        ADAPTIVE_CFG = new_cfg
        cfg = ADAPTIVE_CFG
        overrides = dict(_ADAPTIVE_OVERRIDES)
    PUB.event("admin", action="adaptive_replication", reset=False, min_rate=cfg.min_rate,
              enabled=cfg.enabled, min_streak=cfg.min_streak, solo_weight=cfg.solo_weight)
    log.warning(f"🎲 Admin updated adaptive replication: enabled={cfg.enabled}, "
                f"min_rate={cfg.min_rate:.2%}, min_streak={cfg.min_streak}, solo_weight={cfg.solo_weight}")
    return {"status": "ok", "adaptiveReplication": {**cfg.describe(), "refPools": _get_adaptive_ref_count()},
            "overrides": overrides}

@app.post("/api/admin/ban_user")
def admin_ban_user(request: Request = None, secret: str = "", user_id: str = "", reason: str = "",
    hours: int = 0, ban_ip: bool = False, purge_pending: bool = True):
    if not _admin_ok(_admin_secret(request, secret)): raise HTTPException(403, "Invalid secret")
    if not user_id: raise HTTPException(400, "user_id required")
    until = time.time() + hours * 3600 if hours > 0 else 0.0
    purged = 0
    with users_lock:
        user = users_db["users"].get(user_id)
        if not user: raise HTTPException(404, "User not found")
        # Tasks never record the requester's IP; the country tracker keeps the last one seen.
        with user_countries_lock:
            last_ip = (user_countries.get(f"user:{user_id}") or {}).get("last_ip")
        ips = {last_ip} if last_ip else set()
        banned_users[user_id] = {"username": user["username"], "reason": reason,
            "bannedAt": time.time(), "until": until, "ips": list(ips)}
        banned_client_keys[f"user:{user_id}"] = until
        for token, owner in list(users_db["tokens"].items()):
            if owner == user_id:
                del users_db["tokens"][token]
        if ban_ip:
            for ip in ips: ban_subnet(ip, f"user {user['username']} banned", hours or 24)
        save_users_db()
    if purge_pending:
        with shard_lock:
            kept = []
            for p in round_state["pending_deltas"]:
                m = _delta_metadata(p)
                if m and _user_id_from_key(m.get("nodeKey", "")) == user_id:
                    try: os.remove(p)
                    except Exception: pass
                    purged += 1
                else: kept.append(p)
            round_state["pending_deltas"] = kept
        with pool_lock:
            for pid, pool in list(pools.items()):
                if pool["status"] == "forming":
                    gone = [c for c in pool["clients"] if _user_id_from_key(c) == user_id]
                    for c in gone:
                        pool["clients"].remove(c)
                        if client_pool_map.get(c) == pid: client_pool_map.pop(c, None)
                    if gone and not pool["clients"]:
                        pools.pop(pid, None); _persist_pool_removed(pid)
                    elif gone:
                        _persist_pool_join(pool, pool["clients"][0])
                for ck in list(pool["deltas"].keys()):
                    if _user_id_from_key(ck) == user_id:
                        try: os.remove(pool["deltas"][ck])
                        except Exception: pass
                        del pool["deltas"][ck]
                        purged += 1
    _crt_ban = globals().get("CANARY_RT")
    if _crt_ban is not None:
        if purge_pending:
            purged += int(_crt_ban.purge_user(user_id))
        else:
            _crt_ban.registry.revoke_user(user_id, clear_pins=True)
    PUB.event("admin_ban", user=PUB.who(user_id), hours=hours, reason=reason)
    log.warning(f"🔨 Admin banned {user['username']} ({user_id}) for {hours or 'permanent'}h — {reason} (ips={list(ips)}, purged={purged})")
    return {"status": "banned", "user_id": user_id, "username": user["username"],
        "until": datetime.fromtimestamp(until, tz=timezone.utc).isoformat() if until else "permanent",
        "ips_banned": list(ips) if ban_ip else [], "pending_deltas_purged": purged}

@app.post("/api/admin/unban_user")
def admin_unban_user(request: Request = None, secret: str = "", user_id: str = ""):
    if not _admin_ok(_admin_secret(request, secret)): raise HTTPException(403, "Invalid secret")
    if not user_id: raise HTTPException(400, "user_id required")
    with users_lock:
        had = banned_users.pop(user_id, None)
        banned_client_keys.pop(f"user:{user_id}", None)
    if had: PUB.event("admin_unban", user=PUB.who(user_id))
    return {"status": "unbanned" if had else "not_banned", "user_id": user_id}

@app.post("/api/admin/ban_ip")
def admin_ban_ip(request: Request = None, secret: str = "", ip: str = "", reason: str = "", hours: int = 24):
    if not _admin_ok(_admin_secret(request, secret)): raise HTTPException(403, "Invalid secret")
    if not ip: raise HTTPException(400, "ip required")
    ban_subnet(ip, reason or "admin", hours)
    return {"status": "banned", "ip": ip, "subnet": get_subnet(ip), "hours": hours}

@app.post("/api/admin/clear_subnet_bans")
def admin_clear_subnet_bans(request: Request = None, secret: str = "", subnet: str = ""):
    if not _admin_ok(_admin_secret(request, secret)): raise HTTPException(403, "Invalid secret")
    with _subnet_ban_lock:
        if subnet:
            n = 1 if blacklisted_subnets.pop(subnet, None) else 0
            byzantine_flag_counts.pop(subnet, None)
            return {"status": "cleared_one" if n else "not_found", "subnet": subnet}
        count = len(blacklisted_subnets)
        blacklisted_subnets.clear()
        byzantine_flag_counts.clear()
    log.warning(f"🔧 Admin cleared {count} subnet ban(s) + all flag counters")
    try: update_and_save_status(push_hf=False)
    except Exception: pass
    return {"status": "cleared", "subnets_cleared": count}

@app.get("/api/admin/bans")
def admin_list_bans(request: Request = None, secret: str = ""):
    if not _admin_ok(_admin_secret(request, secret)): raise HTTPException(403, "Invalid secret")
    now = time.time()
    with _subnet_ban_lock:
        subnets_snap = list(blacklisted_subnets.items())
    return {"users": [{"user_id": uid, **b} for uid, b in banned_users.items() if not b.get("until") or b["until"] > now],
        "client_keys": [{"client_key": k, "expires_in_s": int(v - now) if v else None}
                        for k, v in banned_client_keys.items() if not v or v > now],
        "subnets": [{"subnet": k, "expires_in_s": int(v - now)} for k, v in subnets_snap if v > now],
        "force_end_at": round_state.get("force_end_at"), "current_round": round_state["current_round"],
        "is_aggregating": round_state.get("is_aggregating", False)}

# ============ PUBLIC STATS ============
_STARTED_AT = time.time()


@app.get("/health")
async def health():
    """Liveness for uptime checks and the site status pill.

    Deliberately cheap: no model work, no disk, no locks. A monitor has to be able
    to tell "the process is up" apart from "the process is gone" without competing
    with a round for the coordinator's memory, and a missing /health makes a
    healthy server look offline to anything that probes it.
    """
    return {
        "status": "ok",
        "version": SERVER_VERSION,
        "round": int(round_state.get("current_round", 0) or 0),
        "aggregating": bool(round_state.get("is_aggregating", False)),
        "uptimeSeconds": round(time.time() - _STARTED_AT, 1),
        "modelSize": int(MODEL_SIZE),
    }


@app.get("/api/stats")
def get_stats(request: Request):
    recent = global_stats["lossHistory"][-10:]
    avg_loss = sum(recent) / len(recent) if recent else 0.0
    loss_history = global_stats["lossHistory"]
    training_loss_change = (round(((loss_history[-1] - loss_history[0]) / loss_history[0]) * 100, 1)
        if len(loss_history) >= 2 and loss_history[0] > 0 else 0.0)
    with users_lock: total_users = len(users_db["users"])
    active_gpus = _active_client_count()
    auth_user = get_current_user(request)
    your_contribution = 0.0
    if auth_user:
        total_tokens = global_stats["totalTokens"]
        if total_tokens > 0: your_contribution = round((auth_user["stats"].get("totalTokens", 0) / total_tokens) * 100, 4)
    with pool_lock:
        mm = {"poolSize": MATCHMAKING["POOL_SIZE"], "activePools": len(pools),
            "formingPools": sum(1 for p in pools.values() if p["status"] == "forming"),
            "trainingPools": sum(1 for p in pools.values() if p["status"] == "training"),
            "readyPools": len(ready_pools)}
        mm["poolBreakdown"] = _pool_hardware_breakdown(pools.values())
        mm["trainingTargets"] = _training_targets(pools.values())
        mm["engines"] = _engine_counts(pools.values())
        mm["poolTimes"] = _pool_times_summary()
    return {"serverVersion": SERVER_VERSION, "modelVersion": MODEL_VERSION,
        **_wsd_status(),
        **(_aux_dataset_status() if "_aux_dataset_status" in globals() else {}),
        "totalParticipants": total_users, "totalContributions": lora_stats.get("total_submissions", 0),
        "activeGpus": active_gpus, "totalTokens": global_stats["totalTokens"],
        "throughput": PUB.hourly_throughput(), "sequenceLength": MODEL_CONFIG["maxSeqLen"],
        "activeClientWindowSeconds": FL_CONFIG["IP_TIMEOUT_S"],
        "trainingLossChange": training_loss_change, "yourContribution": your_contribution,
        "activeNow": active_gpus, "totalSteps": global_stats["totalSteps"], "globalStep": global_step,
        "modelSize": MODEL_SIZE, "lastLoss": global_stats["lastLoss"], "avgLoss": avg_loss,
        "weightNorm": _weight_norm_for_stats(),
        "loraStats": lora_stats, "totalUsers": total_users, "activeContributors": active_gpus,
        "lossHistory": global_stats["lossHistory"][-20:],
        "datasetStats": {"totalChunks": dataset_info["totalChunks"], "currentChunk": data_position["currentChunkIdx"],
            "currentEpoch": data_position["epoch"], "totalShardsProcessed": dataset_stats["totalShardsProcessed"],
            "epochsCompleted": dataset_stats["epochsCompleted"],
            "shuffleEnabled": FL_CONFIG.get("SHUFFLE_CHUNKS", True),
            "permutationProgress": data_position.get("permutationPos", 0),
            "permutationSize": len(data_position.get("permutation", [])),
            "consumedThroughPos": data_position.get("consumed_through_pos", -1)},
        "currentRound": round_state["current_round"], "forceEndAt": round_state.get("force_end_at"),
        "crossCheck": {"enabled": CROSS_CHECK["ENABLED"], "cohortSize": CROSS_CHECK["COHORT_SIZE"],
            "maxOverflow": CROSS_CHECK["MAX_OVERFLOW"], "threshold": CROSS_CHECK["DISTANCE_THRESHOLD_RATIO"],
            "targetBatchSize": CROSS_CHECK["TARGET_BATCH_SIZE"], "targetLocalSteps": CROSS_CHECK["TARGET_LOCAL_STEPS"],
            "targetOptimizer": CROSS_CHECK["TARGET_OPTIMIZER"], "targetLr": CROSS_CHECK["TARGET_LR"],
            "targetWarmupSteps": CROSS_CHECK["TARGET_WARMUP_STEPS"],
            "banThreshold": CROSS_CHECK["BAN_THRESHOLD"]},
        "matchmaking": mm, "byzantineFlagCounts": _snapshot_byzantine_flag_counts(),
        "poolLag": _pool_lag_summary(),
        "canary": (
            {
                "enabled": bool(CANARY_RT.registry.enabled),
                "activeTracks": [
                    {
                        "trackId": t.track_id,
                        "modelVersion": t.model_version,
                        "trafficShare": t.traffic_share,
                        "globalStep": t.global_step,
                        "totalTokens": t.total_tokens,
                        "lastLoss": t.last_loss,
                    }
                    for t in CANARY_RT.registry.list_tracks()
                    if t.status == "active"
                ],
            }
            if globals().get("CANARY_RT") is not None else {"enabled": False, "activeTracks": []}
        ),
        "huggingface": {"repoId": HF_REPO_ID, "enabled": HF_ENABLED,
            "uploadIntervalHours": HF_UPLOAD_INTERVAL_HOURS,
            "revision": current_hf_revision, "revisionStep": hf_revision_global_step,
            "directDownloads": bool(_build_hf_weights_metadata("bf16")),
            "uploadHealth": _hf_upload_status()} if HF_ENABLED else {}}

@app.get("/api/admin/disk")
async def admin_disk(request: Request = None, secret: str = ""):
    if not _admin_ok(_admin_secret(request, secret)): raise HTTPException(403, "Invalid secret")
    return await run_in_threadpool(_disk_report)

# ============ PUBLIC LOG ENDPOINTS (no secret needed, no private data inside) ============
@app.get("/api/public_log")
def api_public_log(limit: int = 200, type: str = "", since: int = 0):
    return {"events": PUB.tail(limit, type, since)}

@app.get("/api/loss_history")
def api_loss_history(rounds: int = 2000, pools: int = 2000):
    with PUB._lock:
        r = list(PUB.rounds)[-max(1, min(rounds, 20000)):]
        p = list(PUB.pools)[-max(1, min(pools, 2000)):]
    return {"rounds": r, "pools": p, "note": "loss = token-weighted client-reported training loss of cross-checked deltas; "
            "heldoutLoss (when present) is the server-side evaluator's loss"}

@app.get("/api/proposals")
def list_proposals(limit: int = 100):
    if ORCH is None: return {"proposals": []}
    return {"proposals": ORCH.proposals.list(limit)}

@app.post("/api/proposals")
async def create_proposal(request: Request):
    if ORCH is None: raise HTTPException(404, "Orchestrator state disabled")
    _offload = globals().get("run_in_threadpool")
    async def _io(fn, *args):
        if _offload is not None:
            return await _offload(fn, *args)
        return fn(*args)
    def _auth_and_limit():
        user = get_current_user(request)
        if not user: raise HTTPException(401, "Invalid or expired token")
        if not _rate_limit_auth(get_client_ip(request), _proposal_create_attempts, 5, 3600):
            raise HTTPException(429, "Too many proposals; try again later")
        return user["uuid"]
    user_uuid = await _io(_auth_and_limit)
    body = await _read_json_object(request, 32768)
    title = body.get("title")
    text = body.get("body", "")
    if not isinstance(title, str) or not isinstance(text, str):
        raise HTTPException(400, {"reason": "title and body must be strings"})
    try:
        return await _io(ORCH.proposals.create, title, text, user_uuid)
    except ValueError as exc:
        raise HTTPException(400, {"reason": str(exc)})

@app.post("/api/proposals/{proposal_id}/vote")
def vote_proposal(proposal_id: str, request: Request):
    if ORCH is None: raise HTTPException(404, "Orchestrator state disabled")
    if not _rate_limit_auth(get_client_ip(request), _proposal_vote_attempts, 120, 3600):
        raise HTTPException(429, "Too many votes; try again later")
    user = get_current_user(request)
    actor = user["uuid"] if user else get_client_key(request)
    try:
        return ORCH.proposals.vote_with_ledger(proposal_id, actor)
    except KeyError:
        raise HTTPException(404, {"reason": "proposal_not_found"})
    except PermissionError as exc:
        raise HTTPException(403, {"reason": str(exc)})

@app.get("/api/leaderboard/verified")
def get_verified_leaderboard(limit: int = 100):
    if ORCH is None:
        return {"source": "verified", "entries": [],
                "totals": {"actors": 0, "tokens": 0, "submissions": 0}}
    return ORCH.leaderboard.verified(limit)

@app.get("/api/leaderboard/reported")
def get_reported_leaderboard():
    with users_lock:
        entries = [{"uuid": u["uuid"], "username": u["username"],
                    "contributions": u["stats"].get("contributions", 0),
                    "totalTokens": u["stats"].get("totalTokens", 0),
                    "totalSteps": u["stats"].get("totalSteps", 0),
                    "trustScore": compute_trust_score(u["stats"]),
                    "byzantineFlags": u["stats"].get("byzantine_flags", 0),
                    "power": bool(u.get("power", False))}
                   for u in users_db["users"].values()]
    entries.sort(key=lambda x: x["totalTokens"], reverse=True)
    if ORCH is None:
        return {"source": "reported", "entries": entries}
    return ORCH.leaderboard.legacy(entries)

@app.get("/api/leaderboard")
def get_leaderboard():
    lb_file = BASE_DIR / "leaderboard.json"
    if lb_file.exists():
        try:
            with open(lb_file, 'r', encoding='utf-8') as f: return json.load(f)
        except Exception: pass
    with users_lock:
        users_list = [{"uuid": u["uuid"], "username": u["username"],
            "contributions": u["stats"].get("contributions", 0),
            "totalTokens": u["stats"].get("totalTokens", 0),
            "totalSteps": u["stats"].get("totalSteps", 0),
            "trustScore": compute_trust_score(u["stats"]),
            "byzantineFlags": u["stats"].get("byzantine_flags", 0),
            "power": bool(u.get("power", False))} for u in users_db["users"].values()]
    return sorted(users_list, key=lambda x: x["totalTokens"], reverse=True)

@app.get("/api/leaderboard/daily")
def get_daily_leaderboard(date: str = "", days: int = 1, limit: int = 100):
    """Tokens processed per user over UTC days. `date=YYYY-MM-DD` (default: today, UTC),
    `days=N` sums that day and the N-1 days before it (1..30), `limit` caps the rows (1..1000).
    Counts what each user's accepted submissions claimed, same basis as the all-time leaderboard.
    History starts when this endpoint was deployed."""
    try: end = datetime.strptime(date, "%Y-%m-%d").replace(tzinfo=timezone.utc) if date else datetime.now(timezone.utc)
    except ValueError: raise HTTPException(400, "date must be YYYY-MM-DD")
    days = max(1, min(int(days), 30)); limit = max(1, min(int(limit), 1000))
    keys = [(end - timedelta(days=i)).strftime("%Y-%m-%d") for i in range(days)]
    rows = []
    with users_lock:
        for u in users_db["users"].values():
            d = (u.get("stats") or {}).get("daily") or {}
            t = st = sub = 0
            for k in keys:
                r = d.get(k)
                if r: t += r.get("tokens", 0); st += r.get("steps", 0); sub += r.get("submissions", 0)
            if t > 0:
                rows.append({"uuid": u["uuid"], "username": u["username"], "tokens": t, "steps": st,
                             "submissions": sub, "trustScore": compute_trust_score(u["stats"]),
                             "byzantineFlags": u["stats"].get("byzantine_flags", 0), "power": bool(u.get("power", False))})
    rows.sort(key=lambda r: r["tokens"], reverse=True)
    total = sum(r["tokens"] for r in rows)
    for i, r in enumerate(rows): r["rank"] = i + 1
    now = datetime.now(timezone.utc)
    nxt = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    return {"from": keys[-1], "to": keys[0], "days": days, "timezone": "UTC",
            "totalTokens": total, "participants": len(rows), "resetsAt": nxt.isoformat(), "leaderboard": rows[:limit]}

@app.get("/api/checkpoint")
def get_checkpoint(request: Request, format: str = "bf16"):
    if not LATEST_CHECKPOINT_FILE.exists(): raise HTTPException(404, "No checkpoint")
    return StreamingResponse(_stream_f32_file(LATEST_CHECKPOINT_FILE, MODEL_SIZE, format),
        media_type="application/octet-stream",
        headers={"X-Global-Step": str(global_step), "X-Model-Size": str(MODEL_SIZE)})

@app.get("/api/engram_checkpoint")
def get_engram_checkpoint(request: Request, format: str = "bf16"):
    if not ENGRAM_CHECKPOINT_FILE.exists(): raise HTTPException(404, "No engram checkpoint")
    return StreamingResponse(_stream_f32_file(ENGRAM_CHECKPOINT_FILE, ENG_PARAMS, format),
        media_type="application/octet-stream",
        headers={"X-Global-Step": str(global_step), "X-Engram-Size": str(ENG_PARAMS)})

@app.get("/api/model_info")
def get_model_info():
    return {"modelVersion": MODEL_VERSION, "architecture": MODEL_CONFIG["architecture"],
        **_wsd_status(),
        "parameters": MODEL_SIZE, "engramParams": ENG_PARAMS, "engramDim": ENG_DIM,
        "config": MODEL_CONFIG, "globalStep": global_step, "currentRound": round_state["current_round"],
        "crossCheck": {"enabled": CROSS_CHECK["ENABLED"], "cohortSize": CROSS_CHECK["COHORT_SIZE"],
            "maxOverflow": CROSS_CHECK["MAX_OVERFLOW"], "threshold": CROSS_CHECK["DISTANCE_THRESHOLD_RATIO"],
            "targetBatchSize": CROSS_CHECK["TARGET_BATCH_SIZE"], "targetLocalSteps": CROSS_CHECK["TARGET_LOCAL_STEPS"],
            "targetOptimizer": CROSS_CHECK["TARGET_OPTIMIZER"], "targetLr": CROSS_CHECK["TARGET_LR"],
            "targetWarmupSteps": CROSS_CHECK["TARGET_WARMUP_STEPS"]},
        "adaptiveReplication": {**_get_adaptive_cfg().describe(), "refPools": _get_adaptive_ref_count()},
        "matchmaking": {"poolSize": MATCHMAKING["POOL_SIZE"], "poolTimeoutS": MATCHMAKING["POOL_TIMEOUT_S"],
            "formingTimeoutS": MATCHMAKING["FORMING_TIMEOUT_S"],
            "bf16SoloDissolveS": MATCHMAKING["BF16_SOLO_DISSOLVE_S"],
            "fp32SoloDissolveS": MATCHMAKING["FP32_SOLO_DISSOLVE_S"],
            "hwBsTolerance": MATCHMAKING["HW_BS_TOLERANCE"],
            "unifiedPool": bool(UNIFIED_POOL and POOL_BF16 != "off"),
            "unifiedEngines": sorted(UNIFIED_ENGINES) if (UNIFIED_POOL and POOL_BF16 != "off") else [],
            "speedMatchMaxRatio": MATCHMAKING["SPEED_MATCH_MAX_RATIO"],
            "matchingRule": (
                "v3.40 unified: desktop PyTorch backends and allowlisted engines (crowdgpt-v2) share one pool with per-client native precision/optimizer/DeltaNet kernel and speed-affinity pairing; Burn, unlisted engines (crowdgpt-rs), and WebGPU stay isolated"
                if (UNIFIED_POOL and POOL_BF16 != "off")
                else "v2.3: backend exact; optim normalize+wildcard+fp32/8bit mix; autocast asymmetric (fp32 pool accepts any, bf16 pool bf16 only); solo forming pools re-matched on every poll"
            )},
        "huggingface": {"repoId": HF_REPO_ID, "enabled": HF_ENABLED, "revision": current_hf_revision,
            "revisionStep": hf_revision_global_step,
            "directDownloads": bool(_build_hf_weights_metadata("bf16"))} if HF_ENABLED else {}}

@app.post("/api/admin/restore_from_hf")
def admin_restore_from_hf(request: Request = None, secret: str = "", revision: str = "", step: int = -1):
    global global_weights, global_engram_weights, global_step, _wsd_progress
    if not _admin_ok(_admin_secret(request, secret)): raise HTTPException(403, "Invalid secret")
    if not HF_ENABLED: raise HTTPException(503, "HF disabled")
    if not revision: raise HTTPException(400, "revision required (commit SHA or tag)")
    try:
        step = int(step)
    except (TypeError, ValueError):
        raise HTTPException(400, "Invalid step")
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    hf_cache = CHECKPOINT_DIR / "hf_cache"
    hf_cache.mkdir(parents=True, exist_ok=True)
    log.warning(f"🔧 Restore-from-HF: revision={revision[:12]} requested_step={step}")
    try:
        cfg_path = hf_hub_download(repo_id=HF_REPO_ID, filename="training_state.json",
            revision=revision, token=HF_TOKEN, cache_dir=str(hf_cache))
        with open(cfg_path, 'r', encoding='utf-8') as f: hf_cfg = json.load(f)
        hf_step = int(hf_cfg.get("globalStep", -1))
        if hf_step < 0: raise ValueError("no globalStep in training_state.json")
    except Exception as e: raise HTTPException(500, f"training_state.json at {revision}: {e}")
    if step < 0: step = hf_step
    elif step != hf_step:
        if WSD is not None and (WSD.enabled or "wsdProgress" in hf_cfg):
            raise HTTPException(409, "WSD progress belongs to the original HF step")
        log.warning(f"⚠️ Requested step={step} but training_state.json says {hf_step}; using requested")
    if WSD is not None:
        try:
            restored = token_wsd.Progress.restore(hf_cfg, step, WSD.enabled)
        except (ValueError, KeyError, TypeError) as exc:
            raise HTTPException(409, f"Cannot restore WSD progress: {exc}") from exc
    try:
        st_path = hf_hub_download(repo_id=HF_REPO_ID, filename="model_bf16.safetensors",
            revision=revision, token=HF_TOKEN, cache_dir=str(hf_cache))
        tensors = load_file(st_path)
        if "weights" not in tensors: raise ValueError(f"no 'weights' key; keys={list(tensors.keys())[:5]}")
        w = tensors["weights"]
        if w.numel() != MODEL_SIZE: raise ValueError(f"numel mismatch: {w.numel():,} vs {MODEL_SIZE:,}")
        arr = w.float().numpy().astype(np.float32)
        del w, tensors; gc.collect(); _trim_heap()
    except Exception as e: raise HTTPException(500, f"weights at {revision}: {e}")
    ckpt_root = os.path.normpath(str(CHECKPOINT_DIR))
    ckpt_prefix = ckpt_root if ckpt_root.endswith(os.sep) else ckpt_root + os.sep
    def _ckpt_file(name: str) -> Path:
        full = os.path.normpath(os.path.join(ckpt_root, name))
        if not full.startswith(ckpt_prefix):
            raise HTTPException(400, "Invalid checkpoint path")
        return Path(full)
    step_bin = _ckpt_file(f"model_step_{step}.bin")
    tmp = _ckpt_file(f"model_step_{step}.bin.tmp")
    try:
        with open(tmp, 'wb') as f:
            for i in range(0, len(arr), 10_000_000): arr[i:i + 10_000_000].tofile(f)
    except Exception as e:
        try: tmp.unlink(missing_ok=True)
        except Exception: pass
        raise HTTPException(500, f"write .bin: {e}")
    finally:
        del arr; gc.collect(); _trim_heap()
    step_eng = _ckpt_file(f"engram_step_{step}.bin")
    tmp_e = _ckpt_file(f"engram_step_{step}.bin.tmp")
    has_eng = False
    try:
        eng_path = hf_hub_download(repo_id=HF_REPO_ID, filename="engram_bf16.safetensors",
            revision=revision, token=HF_TOKEN, cache_dir=str(hf_cache))
        et = load_file(eng_path)
        ew = None
        try:
            if "weights" in et:
                ew = et["weights"]
                if ew.numel() == ENG_PARAMS:
                    with open(tmp_e, 'wb') as f:
                        for i in range(0, ENG_PARAMS, 10_000_000):
                            ew[i:i+10_000_000].float().cpu().numpy().astype(np.float32).tofile(f)
                    has_eng = True
        finally:
            del ew, et; gc.collect(); _trim_heap()
    except Exception as e:
        try: tmp_e.unlink(missing_ok=True)
        except Exception: pass
        log.warning(f"⚠️ Engram restore skipped: {e}")
    _al = globals().get("_apply_lock")
    if _al is not None: _al.acquire()
    try:
        with shard_lock:
            if round_state.get("is_aggregating"): raise HTTPException(409, "Aggregation in progress, retry in a minute")
            _wl = globals().get("weights_lock")
            if _wl is not None: _wl.acquire()
            try:
                if tmp.stat().st_size != MODEL_SIZE * 4:
                    raise ValueError(f"size {tmp.stat().st_size} != {MODEL_SIZE * 4}")
                if has_eng and (not tmp_e.exists() or tmp_e.stat().st_size != ENG_PARAMS * 4):
                    has_eng = False
                os.replace(tmp, step_bin)
                log.info(f"💾 Wrote {step_bin} ({step_bin.stat().st_size / 1024**2:.1f} MB)")
                if has_eng:
                    os.replace(tmp_e, step_eng)
                global_weights = None
                gc.collect(); _trim_heap()
                try:
                    new_w = np.fromfile(step_bin, dtype=np.float32)
                    if len(new_w) != MODEL_SIZE:
                        raise ValueError(f"size {len(new_w):,} != {MODEL_SIZE:,}")
                    global_weights = torch.from_numpy(new_w); del new_w
                except Exception as exc:
                    _lmw = globals().get("load_model_weights")
                    if callable(_lmw):
                        try: _lmw()
                        except Exception: pass
                    raise HTTPException(500, f"Failed to reload restored model weights: {exc}") from exc
                _dpc = globals().get("_drop_page_cache")
                if callable(_dpc): _dpc(step_bin)
                if has_eng:
                    global_engram_weights = None
                    gc.collect(); _trim_heap()
                    try:
                        new_ew = np.fromfile(step_eng, dtype=np.float32)
                        if len(new_ew) != ENG_PARAMS:
                            raise ValueError(f"engram size {len(new_ew):,} != {ENG_PARAMS:,}")
                        global_engram_weights = torch.from_numpy(new_ew); del new_ew
                    except Exception as exc:
                        _lmw = globals().get("load_model_weights")
                        _lew = globals().get("load_engram_weights")
                        if callable(_lmw):
                            try: _lmw()
                            except Exception: pass
                        if callable(_lew):
                            try: _lew()
                            except Exception: pass
                        raise HTTPException(500, f"Failed to reload restored engram weights: {exc}") from exc
                    if callable(_dpc): _dpc(step_eng)
                    log.info(f"🧠 Restored engram step {step}")
                with stats_lock:
                    global_step = step
                    if WSD is not None:
                        _wsd_progress = restored
                _outer = globals().get("_OUTER")
                if isinstance(_outer, dict):
                    _outer.update(grad=None, rounds=0)
                    _outer["wte_zeroed"] = False
                _omf = globals().get("OUTER_MOMENTUM_FILE")
                if _omf is not None:
                    try:
                        if _omf.exists(): _omf.unlink()
                        _om_meta = _omf.with_suffix(".meta.json")
                        if _om_meta.exists(): _om_meta.unlink()
                    except Exception as e:
                        log.warning(f"could not remove {_omf.name} on restore_from_hf: {e}")
                _rst_mla = globals().get("_reset_outer_mla")
                if callable(_rst_mla):
                    _rst_mla("restore_from_hf")
                else:
                    _mlaf = globals().get("OUTER_MLA_PREV_FILE")
                    if _mlaf is not None:
                        try:
                            if _mlaf.exists(): _mlaf.unlink()
                            _mla_meta = _mlaf.with_suffix(".meta.json")
                            if _mla_meta.exists(): _mla_meta.unlink()
                        except Exception as e:
                            log.warning(f"could not remove {_mlaf.name} on restore_from_hf: {e}")
                    if isinstance(_outer, dict):
                        _outer.pop("mla_prev", None)
                        _outer.pop("mla_has_prev", None)
                _rst_ema = globals().get("_reset_weight_ema")
                if callable(_rst_ema): _rst_ema()
                if "_reset_round_base_digest" in globals():
                    _reset_round_base_digest()
                _rst_aref = globals().get("_reset_adaptive_ref")
                if callable(_rst_aref): _rst_aref()
                _lrs = globals().get("loss_ratchet_state")
                if isinstance(_lrs, dict):
                    _lrs.update({"lastAcceptedLoss": None, "lastAcceptedStep": None})
                    _sls = globals().get("_save_loss_state")
                    if callable(_sls): _sls()
                log.warning(f"🔧 global_weights ← step {step} (revision {revision[:12]})")
            finally:
                if _wl is not None: _wl.release()
            _rel = globals().get("_release_weight_snapshot")
            if callable(_rel): _rel(purge_ring=True)
        if WSD is not None:
            # HF restore also replaces the numbered weights. Replace old metadata at
            # this step even when the revision came from a different run.
            meta = _ckpt_file(f"model_step_{step}.json")
            temp_meta = _ckpt_file(f"model_step_{step}.json.tmp")
            temp_meta.write_text(json.dumps({"globalStep": step, "modelSize": MODEL_SIZE,
                                            "engramParams": ENG_PARAMS, "wsdProgress": restored.snapshot(),
                                            "savedAt": datetime.now(timezone.utc).isoformat()}), encoding="utf-8")
            os.replace(temp_meta, meta)
        save_latest_checkpoint()
        wte_norm = flat_norm(global_weights[:MODEL_CONFIG["vocabSize"] * MODEL_CONFIG["dim"]])
    finally:
        try: tmp.unlink(missing_ok=True)
        except Exception: pass
        try: tmp_e.unlink(missing_ok=True)
        except Exception: pass
        if _al is not None: _al.release()
    pushed = upload_to_huggingface()
    try: update_and_save_status(push_hf=True)
    except Exception as e: log.error(f"status: {e}")
    return {"status": "restored", "revision": revision, "step": step, "hf_step": hf_step,
        "model_size": MODEL_SIZE, "wte_norm": wte_norm, "pushed_to_hf": pushed}

# ============ CANARY SERVER MODE (SINGLE-PROCESS MULTI-TRACK) ============

def _rebind_canonical_state_paths(new_state_dir: Path) -> None:
    """Rebind canonical path globals and reopen ORCH/PUB on ``new_state_dir``.

    Keeps ``UPLOAD_DIR`` and ``OBJECT_STORE`` stable across live promotion so
    in-flight chunked/object-store uploads on sibling tracks are not orphaned,
    and opens the new SQLite Orchestrator BEFORE closing the old handle under
    ``uploads_lock``.
    """
    global STATE_DIR, CHECKPOINT_DIR, DATA_DIR, LATEST_CHECKPOINT_FILE, ENGRAM_CHECKPOINT_FILE
    global GLOBAL_STATE_FILE, DATASET_CACHE_FILE, DELTA_TEMP_DIR, WORK_TMP
    global SNAPSHOT_DIR, USER_COUNTRIES_FILE, MIN_CLIENT_VERSION_FILE
    global ADAPTIVE_CONFIG_FILE, ADAPTIVE_REF_FILE, LOSS_STATE_FILE
    global CANDIDATE_MODEL_FILE, CANDIDATE_ENGRAM_FILE
    global OUTER_MOMENTUM_FILE, OUTER_MLA_PREV_FILE, EMA_WEIGHTS_FILE, EMA_ENGRAM_FILE
    global _ROUND_TOKENS_FILE, ORCH_DB_PATH, PUB, ORCH

    STATE_DIR = Path(new_state_dir)
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR = STATE_DIR / "checkpoints"
    DATA_DIR = STATE_DIR / "data"
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    LATEST_CHECKPOINT_FILE = CHECKPOINT_DIR / "model_latest.bin"
    ENGRAM_CHECKPOINT_FILE = CHECKPOINT_DIR / "engram_latest.bin"
    GLOBAL_STATE_FILE = CHECKPOINT_DIR / "global_state.json"
    DATASET_CACHE_FILE = DATA_DIR / "dataset_info.json"
    DELTA_TEMP_DIR = CHECKPOINT_DIR / "pending_deltas"
    DELTA_TEMP_DIR.mkdir(parents=True, exist_ok=True)
    WORK_TMP = STATE_DIR / "work_tmp"
    WORK_TMP.mkdir(parents=True, exist_ok=True)
    tempfile.tempdir = str(WORK_TMP)
    SNAPSHOT_DIR = CHECKPOINT_DIR / "snapshots"
    USER_COUNTRIES_FILE = DATA_DIR / "user_countries.json"
    MIN_CLIENT_VERSION_FILE = CHECKPOINT_DIR / "min_client_version.json"
    ADAPTIVE_CONFIG_FILE = CHECKPOINT_DIR / "adaptive_config.json"
    ADAPTIVE_REF_FILE = CHECKPOINT_DIR / "adaptive_ref_stats.json"
    LOSS_STATE_FILE = CHECKPOINT_DIR / "loss_ratchet.json"
    CANDIDATE_MODEL_FILE = CHECKPOINT_DIR / "candidate_model_bf16.bin"
    CANDIDATE_ENGRAM_FILE = CHECKPOINT_DIR / "candidate_engram_bf16.bin"
    OUTER_MOMENTUM_FILE = CHECKPOINT_DIR / "outer_momentum.f32"
    OUTER_MLA_PREV_FILE = CHECKPOINT_DIR / "outer_mla_prev.f32"
    EMA_WEIGHTS_FILE = CHECKPOINT_DIR / "ema_weights.f32"
    EMA_ENGRAM_FILE = CHECKPOINT_DIR / "ema_engram.f32"
    _ROUND_TOKENS_FILE = str(CHECKPOINT_DIR / "round_tokens.json")
    ORCH_DB_PATH = STATE_DIR / "orchestrator_state.sqlite3"

    prev_resolver = getattr(PUB, "resolver", None)
    new_pub = PublicLog(STATE_DIR)
    if prev_resolver is not None:
        new_pub.resolver = prev_resolver
    PUB = new_pub

    if Orchestrator is not None:
        new_orch = Orchestrator.open(
            ORCH_DB_PATH,
            publication_jsonl=DATA_DIR / "public_rounds.jsonl",
            identity_path=BASE_DIR / "orchestrator_node_key.pem",
        )
        with uploads_lock:
            old_orch = ORCH
            ORCH = new_orch
        if old_orch is not None:
            try:
                old_orch.store.close()
            except Exception:
                pass


def _promote_canary_to_canonical(
    track: CANARY_POLICY.CanaryTrack,
    track_dir: Path,
    override: CANARY_POLICY.CanonicalOverride,
    *,
    push_hf: bool = False,
) -> dict:
    """Atomically and rollback-safely promote a disk-backed canary track to canonical."""
    global MODEL_VERSION, MODEL_CONFIG, MODEL_SIZE, ENG_NUM_BUCKETS, ENG_DIM, ENG_PARAMS
    global HF_REPO_ID, DATASET_REPO_ID, USE_SPK3, UNIFIED_POOL, UNIFIED_ENGINES
    global global_weights, global_engram_weights, global_step
    global current_hf_revision, hf_revision_global_step, hf_files_info, _HF_DIFF
    global _last_periodic_hf_attempt
    global _ADAPTIVE_REF, WSD, _wsd_progress, _LAST_SAVED_STEP
    global CROWDGPT_OUTER_MOMENTUM, CROWDGPT_WTE_OUTER_MOMENTUM, CROWDGPT_OUTER_MLA_ALPHA, ONLINE_STEP_TOKENS
    global _CANONICAL_OVERRIDE_ACTIVE

    # Pre-validate checkpoint files, SPK3 invariants, and available memory BEFORE mutating any global.
    t_ckpt = Path(track_dir) / "checkpoints"
    m_src = t_ckpt / "model_latest.bin"
    if not m_src.exists() or m_src.stat().st_size != int(track.model_size) * 4:
        raise ValueError(f"Promoted canary model checkpoint missing or size mismatch: {m_src}")
    if int(track.engram_params) > 0:
        e_src = t_ckpt / "engram_latest.bin"
        if not e_src.exists() or e_src.stat().st_size != int(track.engram_params) * 4:
            raise ValueError(f"Promoted canary engram checkpoint missing or size mismatch: {e_src}")
    if override.use_spk3:
        if int(track.model_size) != spk3.MODEL:
            raise ValueError(f"Promoted canary use_spk3 requires model_size={spk3.MODEL}, got {track.model_size}")
        if float(CLIENT_SPARSE_FRAC) != 0.0625:
            raise ValueError(f"Promoted canary use_spk3 requires CLIENT_SPARSE_FRAC=0.0625, got {CLIENT_SPARSE_FRAC}")
        spk3.layout_bytes((o, n) for o, n, *_ in _v17_param_layout(override.model_config) if n <= spk3.MAX_CONTROL_SIZE)
    if not _mem_guard(0.25, f"promote canary {track.track_id}"):
        raise HTTPException(503, "Insufficient free memory for canary promotion")

    # Lock hierarchy: hf_upload_lock -> _apply_lock -> pool_lock -> shard_lock -> weights_lock.
    # Refuses promotion if an in-flight canonical HF upload is currently publishing so old
    # weights can never be uploaded under the promoted repo/metadata.
    if not hf_upload_lock.acquire(blocking=False):
        raise HTTPException(409, "Canonical Hugging Face upload in progress; retry promotion shortly")
    try:
        with _apply_lock:
            # Flush the outgoing canonical run to its own disk directory before switching paths.
            if global_weights is not None:
                try:
                    flushed = save_latest_checkpoint()
                except Exception as exc:
                    log.error(f"❌ Failed to flush previous canonical checkpoint before promotion: {exc}")
                    flushed = False
                if not flushed:
                    raise HTTPException(503, "Failed to flush outgoing canonical checkpoint before promotion")

            with pool_lock:
                with shard_lock:
                    if round_state.get("is_aggregating"):
                        raise HTTPException(409, "Canonical aggregation in progress; retry shortly")
                    with weights_lock:
                        with hf_info_lock:
                            hf_snap = {
                                "current_hf_revision": current_hf_revision,
                                "hf_revision_global_step": int(hf_revision_global_step),
                                "hf_files_info": dict(hf_files_info),
                                "_HF_REVISIONS": [dict(r) for r in _HF_REVISIONS],
                                "_HF_UPLOAD_STATE": dict(_HF_UPLOAD_STATE),
                                "_last_periodic_hf_attempt": float(_last_periodic_hf_attempt),
                                "_HF_UPLOAD_TIMESTAMPS": dict(_HF_UPLOAD_TIMESTAMPS),
                                "_HF_PUBLISHED_EMA": dict(_HF_PUBLISHED_EMA),
                            }
                        with _adaptive_ref_lock:
                            adaptive_ref_snap = _ADAPTIVE_REF
                        with stats_lock:
                            gstats_snap = {
                                **global_stats,
                                "lossHistory": list(global_stats.get("lossHistory") or []),
                            }
                            lstats_snap = {
                                **lora_stats,
                                "rank_distribution": dict(lora_stats.get("rank_distribution") or {}),
                            }
                        prev_override = CANARY_POLICY.load_canonical_override(CANARY_ROOT)
                        snap = {
                            "STATE_DIR": STATE_DIR,
                            "MODEL_VERSION": MODEL_VERSION,
                            "MODEL_CONFIG": dict(MODEL_CONFIG),
                            "MODEL_SIZE": int(MODEL_SIZE),
                            "ENG_NUM_BUCKETS": int(ENG_NUM_BUCKETS),
                            "ENG_DIM": int(ENG_DIM),
                            "ENG_PARAMS": int(ENG_PARAMS),
                            "HF_REPO_ID": HF_REPO_ID,
                            "DATASET_REPO_ID": DATASET_REPO_ID,
                            "DATASET_CONFIG": dict(DATASET_CONFIG),
                            "USE_SPK3": bool(USE_SPK3),
                            "UNIFIED_POOL": bool(UNIFIED_POOL),
                            "UNIFIED_ENGINES": UNIFIED_ENGINES,
                            "CROSS_CHECK": dict(CROSS_CHECK),
                            "FL_CONFIG": dict(FL_CONFIG),
                            "LORA_CONFIG": {**LORA_CONFIG, "RANK_TIERS": dict(LORA_CONFIG["RANK_TIERS"])},
                            "CROWDGPT_OUTER_MOMENTUM": CROWDGPT_OUTER_MOMENTUM,
                            "CROWDGPT_WTE_OUTER_MOMENTUM": CROWDGPT_WTE_OUTER_MOMENTUM,
                            "CROWDGPT_OUTER_MLA_ALPHA": CROWDGPT_OUTER_MLA_ALPHA,
                            "ONLINE_STEP_TOKENS": ONLINE_STEP_TOKENS,
                            "_CANONICAL_OVERRIDE_ACTIVE": _CANONICAL_OVERRIDE_ACTIVE,
                            "WSD": WSD,
                            "_wsd_progress": _wsd_progress,
                            "_LAST_SAVED_STEP": _LAST_SAVED_STEP,
                            "global_step": int(global_step),
                            "_HF_DIFF": _HF_DIFF,
                            "data_position": dict(data_position),
                            "dataset_info": dict(dataset_info),
                            "dataset_stats": dict(dataset_stats),
                            "aux_data_position": {
                                **aux_data_position,
                                "permutation": list(aux_data_position.get("permutation") or []),
                            },
                            "aux_dataset_stats": dict(aux_dataset_stats),
                            "loss_ratchet_state": dict(loss_ratchet_state),
                            "_ROUND_TOKENS": dict(_ROUND_TOKENS),
                            "_ROUND_WEIGHT": dict(_ROUND_WEIGHT),
                            "round_state": {
                                **round_state,
                                "participating_clients": dict(round_state.get("participating_clients") or {}),
                                "pending_deltas": list(round_state.get("pending_deltas") or []),
                            },
                            "global_stats": gstats_snap,
                            "lora_stats": lstats_snap,
                            "_ADAPTIVE_REF": adaptive_ref_snap,
                            "hf_snap": hf_snap,
                            "prev_override": prev_override,
                        }
                        try:
                            _rel = globals().get("_release_weight_snapshot")
                            if callable(_rel):
                                _rel(purge_ring=True)

                            # Drop old resident tensors before allocating the promoted run's tensors
                            # so peak RAM stays within the container ceiling.
                            global_weights = None
                            global_engram_weights = None
                            _OUTER.update(grad=None, rounds=0, wte_zeroed=False)
                            _prev_mla = _OUTER.pop("mla_prev", None)
                            _OUTER.pop("mla_has_prev", None)
                            _close_outer_mla_memmap(_prev_mla)
                            gc.collect()
                            _trim_heap()

                            # Rebind model, repo, and full hyperparameter globals to the promoted track.
                            MODEL_VERSION = override.model_version
                            MODEL_CONFIG = dict(override.model_config)
                            MODEL_SIZE = int(track.model_size)
                            ENG_NUM_BUCKETS = int(track.engram_buckets)
                            ENG_DIM = int(track.engram_dim)
                            ENG_PARAMS = int(track.engram_params)
                            HF_REPO_ID = override.hf_repo_id
                            DATASET_REPO_ID = override.dataset_repo_id
                            DATASET_CONFIG["repoId"] = DATASET_REPO_ID
                            DATASET_CONFIG["tokensPerSample"] = int(MODEL_CONFIG.get("maxSeqLen", 4096)) + 1
                            DATASET_CONFIG["tokenBytes"] = 2 if MODEL_VERSION != "v1.6" else 4
                            USE_SPK3 = bool(override.use_spk3)
                            _apply_canonical_override_hyperparams(override)
                            if not (os.getenv("CROWDGPT_UNIFIED_POOL") or "").strip():
                                UNIFIED_POOL = (MODEL_VERSION != "v1.6")
                            UNIFIED_ENGINES = _parse_unified_engines(os.getenv("CROWDGPT_UNIFIED_ENGINES"), MODEL_VERSION)

                            _rebind_canonical_state_paths(track_dir)

                            # Complete ALL fallible disk reads/writes BEFORE clearing live canonical pools/tickets!
                            if not load_model_weights():
                                raise RuntimeError("Failed to load promoted canary model_latest.bin")
                            if not load_engram_weights():
                                raise RuntimeError("Failed to load promoted canary engram_latest.bin")
                            wnorm = flat_norm(global_weights)

                            with stats_lock:
                                load_global_state()
                                global_step = int(track.global_step)

                            # Migrate canary track's dataset permutation cursor into canonical data_position
                            # and reset run-scoped primary/aux dataset stats so outgoing canonical budgets
                            # (such as MathMix 10B token exhaustion) never leak into the promoted run.
                            track_ds_file = Path(track_dir) / "data" / "dataset_state.json"
                            if override.dataset_repo_id != snap["DATASET_REPO_ID"]:
                                dataset_info.update({
                                    "repoId": override.dataset_repo_id,
                                    "initialized": False,
                                    "totalChunks": 0,
                                    "validChunkIndices": [],
                                    "lastChecked": None,
                                })
                            else:
                                dataset_info["repoId"] = override.dataset_repo_id
                            dataset_stats.update({
                                "totalShardsProcessed": 0,
                                "epochsCompleted": 0,
                                "samplesProcessed": 0,
                                "lastUpdate": None,
                            })
                            aux_data_position.update({
                                "currentChunkIdx": 0,
                                "epoch": 0,
                                "permutation": [],
                                "permutationPos": 0,
                                "consumed_through_pos": -1,
                            })
                            aux_dataset_stats.update({
                                "totalShardsProcessed": 0,
                                "epochsCompleted": 0,
                                "totalTokensTrained": 0,
                                "lastUpdate": None,
                            })
                            if track_ds_file.exists():
                                try:
                                    tds = json.loads(track_ds_file.read_text(encoding="utf-8"))
                                    if isinstance(tds, dict):
                                        data_position.update({
                                            "currentChunkIdx": int(tds.get("currentChunkIdx", 0) or 0),
                                            "epoch": int(tds.get("epoch", 0) or 0),
                                            "permutation": list(tds.get("permutation") or []),
                                            "permutationPos": int(tds.get("permutationPos", 0) or 0),
                                            "consumed_through_pos": int(tds.get("permutationPos", 0) or 0) - 1,
                                        })
                                except (OSError, ValueError):
                                    pass

                            # Keep WSD progress consistent across promotion & restarts (including CROWDGPT_WSD=1).
                            if MODEL_VERSION != "v1.6" and WSD is None:
                                WSD = token_wsd.Schedule.from_env(os.environ)
                            if WSD is not None:
                                _wsd_progress = token_wsd.Progress(tokens=int(track.total_tokens), since_step=0)
                                _record_wsd_checkpoint()

                            loss_ratchet_state.update({"lastAcceptedLoss": None, "lastAcceptedStep": None})
                            _save_loss_state()
                            save_global_state()
                            save_dataset_state()
                            CANARY_POLICY.save_canonical_override(CANARY_ROOT, override)

                            # Point of no return (all fallible I/O succeeded): flip in-memory caches & clear old pools.
                            with _adaptive_ref_lock:
                                _ADAPTIVE_REF = ADAPTIVE_POLICY.PairedRefStats(
                                    model_size=MODEL_SIZE,
                                    max_entries=ADAPTIVE_CFG.ref_window,
                                    profile_bands=ADAPTIVE_CFG.profile_bands,
                                )
                            if "_reset_weight_ema" in globals():
                                _reset_weight_ema()
                            if "_reset_round_base_digest" in globals():
                                _reset_round_base_digest()

                            with hf_info_lock:
                                current_hf_revision = track.hf_revision
                                hf_revision_global_step = int(track.hf_revision_step)
                                hf_files_info = dict(track.hf_files_info or {})
                                _HF_REVISIONS.clear()
                                if current_hf_revision and hf_files_info:
                                    _HF_REVISIONS.append({
                                        "revision": current_hf_revision,
                                        "step": hf_revision_global_step,
                                        "files": dict(hf_files_info),
                                    })
                                _HF_UPLOAD_STATE.update({
                                    "consecutive_failures": 0,
                                    "last_error": None,
                                    "last_error_at": None,
                                    "last_ok_at": None,
                                    "last_attempt_at": None,
                                    "last_step": None,
                                })
                                _last_periodic_hf_attempt = 0.0
                                _HF_UPLOAD_TIMESTAMPS.update({"fp32": 0.0, "ema": 0.0})
                                _HF_PUBLISHED_EMA.update({"step": 0, "updates": 0, "mode": None})
                            _HF_DIFF = checkpoint_diff.Publisher.from_env(MODEL_VERSION, HF_ENABLED and ENG_PARAMS > 0)

                            pools.clear()
                            client_pool_map.clear()
                            ready_pools.clear()
                            _online_agg_queue.clear()
                            _inflight_agg_deltas.clear()
                            task_tickets.clear()
                            tickets_by_task.clear()
                            db["tasks"].clear()
                            _STREAM_STEP.clear()
                            _ROUND_TOKENS.update(est=float(TARGET_TOKENS_PER_ROUND), seen=0)
                            _ROUND_WEIGHT["applied"] = 0.0
                            round_state.update({
                                "current_round": max(int(round_state.get("current_round", 1)) + 1, int(global_step) + 1),
                                "round_start_step": int(global_step),
                                "round_start_time": time.time(),
                                "participating_clients": {},
                                "aggregations_this_round": 0,
                                "last_aggregation_time": 0.0,
                                "is_aggregating": False,
                                "force_end_at": None,
                            })
                            _persist_round_state("open")
                        except Exception:
                            # Full rollback: restore every snapshotted global, override file, path, and tensor!
                            log.error(f"🚨 Canary promotion of {track.track_id} failed; rolling back to {snap['MODEL_VERSION']}")
                            MODEL_VERSION = snap["MODEL_VERSION"]
                            MODEL_CONFIG = snap["MODEL_CONFIG"]
                            MODEL_SIZE = snap["MODEL_SIZE"]
                            ENG_NUM_BUCKETS = snap["ENG_NUM_BUCKETS"]
                            ENG_DIM = snap["ENG_DIM"]
                            ENG_PARAMS = snap["ENG_PARAMS"]
                            HF_REPO_ID = snap["HF_REPO_ID"]
                            DATASET_REPO_ID = snap["DATASET_REPO_ID"]
                            DATASET_CONFIG.clear()
                            DATASET_CONFIG.update(snap["DATASET_CONFIG"])
                            USE_SPK3 = snap["USE_SPK3"]
                            UNIFIED_POOL = snap["UNIFIED_POOL"]
                            UNIFIED_ENGINES = snap["UNIFIED_ENGINES"]
                            CROSS_CHECK.clear()
                            CROSS_CHECK.update(snap["CROSS_CHECK"])
                            FL_CONFIG.clear()
                            FL_CONFIG.update(snap["FL_CONFIG"])
                            LORA_CONFIG.clear()
                            LORA_CONFIG.update(snap["LORA_CONFIG"])
                            CROWDGPT_OUTER_MOMENTUM = snap["CROWDGPT_OUTER_MOMENTUM"]
                            CROWDGPT_WTE_OUTER_MOMENTUM = snap["CROWDGPT_WTE_OUTER_MOMENTUM"]
                            CROWDGPT_OUTER_MLA_ALPHA = snap["CROWDGPT_OUTER_MLA_ALPHA"]
                            ONLINE_STEP_TOKENS = snap["ONLINE_STEP_TOKENS"]
                            _CANONICAL_OVERRIDE_ACTIVE = snap["_CANONICAL_OVERRIDE_ACTIVE"]
                            WSD = snap["WSD"]
                            _wsd_progress = snap["_wsd_progress"]
                            _LAST_SAVED_STEP = snap["_LAST_SAVED_STEP"]
                            global_step = snap["global_step"]
                            _HF_DIFF = snap["_HF_DIFF"]
                            data_position.clear()
                            data_position.update(snap["data_position"])
                            dataset_info.clear()
                            dataset_info.update(snap["dataset_info"])
                            dataset_stats.clear()
                            dataset_stats.update(snap["dataset_stats"])
                            aux_data_position.clear()
                            aux_data_position.update(snap["aux_data_position"])
                            aux_dataset_stats.clear()
                            aux_dataset_stats.update(snap["aux_dataset_stats"])
                            loss_ratchet_state.clear()
                            loss_ratchet_state.update(snap["loss_ratchet_state"])
                            _ROUND_TOKENS.clear()
                            _ROUND_TOKENS.update(snap["_ROUND_TOKENS"])
                            _ROUND_WEIGHT.clear()
                            _ROUND_WEIGHT.update(snap["_ROUND_WEIGHT"])
                            round_state.clear()
                            round_state.update(snap["round_state"])
                            with stats_lock:
                                global_stats.clear()
                                global_stats.update(snap["global_stats"])
                                lora_stats.clear()
                                lora_stats.update(snap["lora_stats"])
                            with _adaptive_ref_lock:
                                _ADAPTIVE_REF = snap["_ADAPTIVE_REF"]
                            with hf_info_lock:
                                current_hf_revision = snap["hf_snap"]["current_hf_revision"]
                                hf_revision_global_step = snap["hf_snap"]["hf_revision_global_step"]
                                hf_files_info = snap["hf_snap"]["hf_files_info"]
                                _HF_REVISIONS[:] = snap["hf_snap"]["_HF_REVISIONS"]
                                _HF_UPLOAD_STATE.clear()
                                _HF_UPLOAD_STATE.update(snap["hf_snap"]["_HF_UPLOAD_STATE"])
                                _last_periodic_hf_attempt = snap["hf_snap"]["_last_periodic_hf_attempt"]
                                _HF_UPLOAD_TIMESTAMPS.clear()
                                _HF_UPLOAD_TIMESTAMPS.update(snap["hf_snap"]["_HF_UPLOAD_TIMESTAMPS"])
                                _HF_PUBLISHED_EMA.clear()
                                _HF_PUBLISHED_EMA.update(snap["hf_snap"]["_HF_PUBLISHED_EMA"])
                            try:
                                if snap["prev_override"] is not None:
                                    CANARY_POLICY.save_canonical_override(CANARY_ROOT, snap["prev_override"])
                                else:
                                    CANARY_POLICY.clear_canonical_override(CANARY_ROOT)
                            except Exception as ov_exc:
                                log.error(f"❌ Rollback canonical_override restore error: {ov_exc}")
                            try:
                                _rebind_canonical_state_paths(snap["STATE_DIR"])
                                load_model_weights()
                                load_engram_weights()
                            except Exception as rb_exc:
                                log.error(f"❌ Rollback reload error: {rb_exc}")
                            raise
    finally:
        hf_upload_lock.release()

    pushed = False
    if push_hf and HF_ENABLED:
        pushed = bool(upload_to_huggingface())
    try:
        update_and_save_status(push_hf=bool(push_hf))
    except Exception as exc:
        log.warning(f"⚠️ status update after canary promotion failed: {exc}")
    PUB.event("canary_promoted", track=track.track_id, modelVersion=MODEL_VERSION, step=int(global_step))
    return {"newCanonicalRound": int(round_state["current_round"]), "weightNorm": round(wnorm, 4), "pushedToHuggingFace": pushed}


class _CanaryHost:
    """Thin callback adapter wiring ``CanaryRuntime`` to ``server.py`` without circular imports."""

    apply_lock = _apply_lock

    def get_canonical_info(self) -> dict:
        return {
            "model_version": MODEL_VERSION,
            "model_config": dict(MODEL_CONFIG),
            "model_size": int(MODEL_SIZE),
            "engram_buckets": int(ENG_NUM_BUCKETS),
            "engram_dim": int(ENG_DIM),
            "engram_params": int(ENG_PARAMS),
            "hf_repo_id": HF_REPO_ID,
            "dataset_repo_id": DATASET_REPO_ID,
            "state_dir": str(STATE_DIR),
            "global_step": int(global_step),
            "current_round": int(round_state["current_round"]),
            "total_tokens": int(global_stats.get("totalTokens", 0)),
            "last_loss": float(global_stats.get("lastLoss", 0.0)),
            "active_gpus": int(_active_client_count()),
            "dataset_info": dict(dataset_info),
        }

    def canonical_pub(self):
        return PUB

    def get_model_presets(self) -> dict:
        return MODEL_PRESETS

    def calculate_model_size(self, cfg: dict) -> int:
        return int(calculate_model_size(cfg))

    def is_v17_like_config(self, cfg: dict) -> bool:
        return bool(_is_v17_family_config(cfg))

    def init_slices_for_config(self, cfg: dict):
        return (
            flat_ln_slices(cfg),
            flat_residual_out_slices(cfg),
            residual_init_gain(cfg),
            flat_extra_scaled_slices(cfg),
        )

    def clone_canonical_weights_to(self, model_path: Path, engram_path: Optional[Path]) -> float:
        """Clone canonical weights to disk under ``_apply_lock`` without holding ``weights_lock`` across disk I/O."""
        fdatasync = getattr(os, "fdatasync", None) or getattr(os, "fsync", None)
        fadvise = getattr(os, "posix_fadvise", None)
        dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
        with _apply_lock:
            if global_weights is None:
                raise RuntimeError("Canonical global_weights not initialized")
            tmp_m = model_path.with_name(f".{model_path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
            norm_sq = 0.0
            dirty = 0
            try:
                with open(tmp_m, "wb") as f:
                    fd = f.fileno()
                    for i in range(0, MODEL_SIZE, 4_194_304):
                        with weights_lock:
                            chunk = global_weights[i:i + 4_194_304].detach().cpu().float().clone()
                        norm_sq += float(torch.sum(chunk.double() * chunk.double()).item())
                        raw = chunk.numpy().astype("<f4", copy=False).tobytes()
                        f.write(raw)
                        dirty += len(raw)
                        del chunk, raw
                        if dirty >= 128 * 1024 * 1024:
                            f.flush()
                            if fdatasync is not None:
                                try: fdatasync(fd)
                                except OSError: pass
                            if fadvise is not None and dontneed is not None:
                                try: fadvise(fd, 0, f.tell(), dontneed)
                                except OSError: pass
                            dirty = 0
                    f.flush()
                    if fdatasync is not None:
                        try: fdatasync(fd)
                        except OSError: pass
                    if fadvise is not None and dontneed is not None:
                        try: fadvise(fd, 0, 0, dontneed)
                        except OSError: pass
                os.replace(tmp_m, model_path)
                _drop_page_cache(model_path)
            finally:
                if tmp_m.exists():
                    try: tmp_m.unlink()
                    except OSError: pass

            if engram_path is not None and global_engram_weights is not None and ENG_PARAMS > 0:
                tmp_e = engram_path.with_name(f".{engram_path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
                dirty_e = 0
                try:
                    with open(tmp_e, "wb") as f:
                        fd = f.fileno()
                        for i in range(0, ENG_PARAMS, 4_194_304):
                            with weights_lock:
                                chunk = global_engram_weights[i:i + 4_194_304].detach().cpu().float().clone()
                            raw = chunk.numpy().astype("<f4", copy=False).tobytes()
                            f.write(raw)
                            dirty_e += len(raw)
                            del chunk, raw
                            if dirty_e >= 128 * 1024 * 1024:
                                f.flush()
                                if fdatasync is not None:
                                    try: fdatasync(fd)
                                    except OSError: pass
                                if fadvise is not None and dontneed is not None:
                                    try: fadvise(fd, 0, f.tell(), dontneed)
                                    except OSError: pass
                                dirty_e = 0
                        f.flush()
                        if fdatasync is not None:
                            try: fdatasync(fd)
                            except OSError: pass
                        if fadvise is not None and dontneed is not None:
                            try: fadvise(fd, 0, 0, dontneed)
                            except OSError: pass
                    os.replace(tmp_e, engram_path)
                    _drop_page_cache(engram_path)
                finally:
                    if tmp_e.exists():
                        try: tmp_e.unlink()
                        except OSError: pass
        return math.sqrt(max(0.0, norm_sq))

    def get_user_info(self, client_key: str) -> dict:
        uid = _user_id_from_key(client_key)
        cfg = _get_adaptive_cfg()
        if not uid:
            return {"user_id": None, "user_record": None, "banned": _is_client_banned(client_key),
                    "verified_submissions": 0, "adaptive_cfg": cfg}
        orch_v = _verified_orch_submissions(uid)
        with users_lock:
            banned = _is_user_banned(uid) or _is_client_banned(client_key)
            u = users_db["users"].get(uid)
            rec = {"uuid": u["uuid"], "power": bool(u.get("power")), "stats": dict(u.get("stats") or {})} if u else None
        return {"user_id": uid, "user_record": rec, "banned": banned,
                "verified_submissions": orch_v, "adaptive_cfg": cfg}

    def is_canonical_locked(self, client_key: str) -> bool:
        with pool_lock:
            return _client_locked_in_pool(client_key)

    def get_client_hardware(self, client_key: str) -> dict:
        return dict(client_hardware.get(client_key) or {})

    def get_active_client_count(self) -> int:
        return max(1, int(_active_client_count()))

    def get_eligible_client_fraction(self, *, model_version: Optional[str] = None,
                                     required_capabilities=()) -> float:
        now = time.time()
        cutoff = now - FL_CONFIG["IP_TIMEOUT_S"]
        active = [ck for ck, ts in list(active_clients.items()) if ts >= cutoff]
        if not active:
            return 1.0
        req_caps = {str(c).strip().lower() for c in (required_capabilities or ()) if str(c).strip()}
        elig = 0
        for ck in active:
            info = self.get_user_info(ck)
            ok, _ = CANARY_POLICY.is_solo_eligible_user(
                info["user_record"], info["adaptive_cfg"],
                verified_submissions=info["verified_submissions"], banned=info["banned"],
            )
            if not ok:
                continue
            hw = client_hardware.get(ck) or {}
            if model_version:
                mvs = hw.get("model_versions")
                if mvs and model_version not in mvs:
                    continue
            if "spk3" in req_caps and hw and not hw.get("spk3"):
                continue
            elig += 1
        return max(0.20, min(1.0, elig / len(active)))

    def parse_client_model_versions(self, raw: Optional[str]) -> set:
        return _parse_client_model_versions(raw)

    def credit_user_submission(self, user_id: str, client_key: str, tokens: int, steps: int, accepted: bool) -> None:
        if not user_id or not accepted:
            return
        orch_v = _verified_orch_submissions(user_id)
        with users_lock:
            u = users_db["users"].get(user_id)
            if not u:
                return
            s = u.setdefault("stats", {})
            # Freeze consecutive_valid BEFORE incrementing contributions so solo canary work can
            # never silently inflate canonical effective_streak for new or pre-adaptive accounts.
            if s.get("consecutive_valid") is None:
                s["consecutive_valid"] = ADAPTIVE_POLICY.effective_streak(s, verified_submissions=orch_v)
            s["totalTokens"] = int(s.get("totalTokens", 0) or 0) + int(tokens)
            s["totalSteps"] = int(s.get("totalSteps", 0) or 0) + int(steps)
            s["contributions"] = int(s.get("contributions", 0) or 0) + 1
            s["canary_contributions"] = int(s.get("canary_contributions", 0) or 0) + 1
            _credit_daily(s, int(tokens), int(steps))
            save_users_db()
        _mark_status_dirty()

    def record_user_violation(self, user_id: Optional[str], client_key: str, client_ip: str,
                              reason: str, *, ban_on_nan: bool = False) -> None:
        if user_id:
            with users_lock:
                u = users_db["users"].get(user_id)
                if u:
                    ADAPTIVE_POLICY.record_violation(u.setdefault("stats", {}), reason)
                    save_users_db()
        if ban_on_nan and client_ip and client_ip != "unknown":
            ban_subnet(client_ip, reason)

    def decode_delta_chunk(self, buf, fmt: str):
        return _decode_delta_chunk(buf, fmt)

    def encode_float32_to_bf16_bytes(self, t):
        return _encode_float32_to_bf16_bytes(t)

    def encode_f32_array(self, arr: np.ndarray, fmt: str) -> bytes:
        if fmt == "fp8":
            return float32_to_fp8_array(arr).tobytes()
        if fmt == "fp16":
            return float32_to_fp16_array(arr).tobytes()
        if fmt == "fp32":
            return np.ascontiguousarray(arr, dtype="<f4").tobytes()
        return float32_to_bf16_array(arr).tobytes()

    async def run_bulk(self, fn, *args):
        return await _run_bulk(fn, *args)

    def decode_engram_q4_rows(self, raw: bytes, take: int, dim: int):
        return _decode_engram_q4_rows(raw, take, dim)

    def engram_q4_row_bytes(self, dim: int) -> int:
        return int(_engram_q4_row_bytes(dim))

    def write_engram_tail_from_file(self, out_f, idx, path, dim: int, scale: float = 1.0):
        return _write_engram_tail_from_file(out_f, idx, path, dim, scale)

    def canonical_sparse(self, idx, vals):
        return _canonical_sparse(idx, vals)

    def encode_sparse_block(self, idx, vals, model_size: int) -> bytes:
        return _encode_sparse_block(idx, vals, model_size)

    def dense_delta_to_spk1(self, path: str, model_size: int, frac: float):
        return _dense_delta_to_spk1(path, model_size, frac)

    def dense_delta_policy(self) -> str:
        return DENSE_DELTA_POLICY

    def projection_required_now(self) -> bool:
        try:
            anchor = datetime.fromisoformat(_EMB_SHARED_AT.replace("Z", "+00:00"))
            return datetime.now(timezone.utc) >= anchor
        except Exception:
            return False

    def compute_max_allowed_norm(self, local_steps: int, rank: Optional[int] = None,
                                 full_rank: Optional[int] = None) -> float:
        return float(compute_max_allowed_norm(local_steps, rank, full_rank=full_rank))

    def get_subnet(self, client_ip: str) -> str:
        return str(get_subnet(client_ip))

    def stale_damp_half_steps(self) -> float:
        return float(STALE_DAMP_HALF_STEPS)

    def stream_f32_file(self, path: Path, n_params: int, fmt: str):
        return _stream_f32_file(path, n_params, fmt)

    def drop_page_cache(self, path):
        _drop_page_cache(path)

    def evict_memmap(self, mm_obj, path):
        _evict_memmap(mm_obj, path)

    def mem_guard(self, min_gb: float, context: str) -> bool:
        return bool(_mem_guard(min_gb, context))

    def trim_heap(self):
        _trim_heap()

    def free_disk_bytes(self) -> int:
        return int(_free_disk_bytes())

    def client_codec(self) -> str:
        return CLIENT_CODEC

    def client_sparse_frac(self) -> float:
        return float(CLIENT_SPARSE_FRAC)

    def client_engram_codec(self) -> str:
        return CLIENT_ENGRAM_CODEC

    def engram_codec_policy(self) -> str:
        return ENGRAM_CODEC_POLICY

    def harden(self) -> dict:
        return HARDEN

    def fl_config(self) -> dict:
        return FL_CONFIG

    def hf_enabled(self) -> bool:
        return bool(HF_ENABLED)

    def block_coordinator_weight_streams(self) -> bool:
        return bool(BLOCK_COORDINATOR_WEIGHT_STREAMS)

    def eval_url(self) -> str:
        return os.getenv("CROWDGPT_EVAL_URL", "")

    def save_flat_safetensors_from_f32_file(self, out_path, f32_path, n, dtype):
        return _save_flat_safetensors_from_f32_file(out_path, f32_path, n, dtype)

    def sanitize_hf_error(self, err: object) -> str:
        return _sanitize_hf_error(err)

    def validate_spk3_layout(self, model_cfg: dict) -> None:
        spk3.layout_bytes((o, n) for o, n, *_ in _v17_param_layout(model_cfg) if n <= spk3.MAX_CONTROL_SIZE)

    def upload_dir_to_hf(self, repo_id: str, tmp_dir: Path, message: str):
        if not HF_ENABLED:
            return None, {}
        api = HfApi(token=HF_TOKEN)
        commit = checkpoint_diff.publish(api, CommitOperationAdd, repo_id, tmp_dir, message, None)
        rev = _extract_commit_sha(commit)
        if not rev:
            return None, {}
        info: Dict[str, dict] = {}
        try:
            hdrs = {"Authorization": f"Bearer {HF_TOKEN}"} if HF_TOKEN else {}
            r = requests.get(f"https://huggingface.co/api/models/{repo_id}/tree/{rev}",
                             params={"recursive": "true"}, headers=hdrs, timeout=30)
            if r.ok:
                for entry in r.json():
                    p = entry.get("path")
                    if p in HF_WEIGHT_FILES:
                        oid = (entry.get("lfs") or {}).get("oid") or entry.get("oid")
                        sz = int((entry.get("lfs") or {}).get("size") or entry.get("size") or 0)
                        if sz > 0:
                            info[p] = {"size": sz, "sha256": oid.lower() if oid and len(oid) == 64 else None}
        except Exception as exc:
            log.warning(f"⚠️ Could not fetch HF tree info for {repo_id}: {_sanitize_hf_error(exc)}")
        return rev, info

    def discover_hf_chunk_indices(self, repo_id: str) -> Optional[List[int]]:
        if not repo_id:
            return None
        try:
            if HF_AVAILABLE:
                api = HfApi(token=HF_TOKEN or None)
                files = api.list_repo_files(repo_id=repo_id, repo_type="dataset")
                out = []
                for path in files:
                    m = re.match(r"^(?:chunks/)?chunk_(\d+)\.bin$", str(path))
                    if m:
                        out.append(int(m.group(1)))
                return sorted(set(out)) or None
            hdrs = {"Authorization": f"Bearer {HF_TOKEN}"} if HF_TOKEN else {}
            r = requests.get(
                f"https://huggingface.co/api/datasets/{repo_id}/tree/main",
                params={"recursive": "true"}, headers=hdrs, timeout=30,
            )
            if not r.ok:
                return None
            out = []
            for item in r.json():
                m = re.match(r"^(?:chunks/)?chunk_(\d+)\.bin$", str(item.get("path") or ""))
                if m:
                    out.append(int(m.group(1)))
            return sorted(set(out)) or None
        except Exception:
            return None

    def promote_canonical(self, track, track_dir, override, *, push_hf: bool = False) -> dict:
        return _promote_canary_to_canonical(track, track_dir, override, push_hf=push_hf)


_CANARY_ENV_RAW = os.getenv("CROWDGPT_CANARY_ENABLED", "").strip().lower()
_CANARY_ENV_ENABLED = _CANARY_ENV_RAW in _ENV_TRUE
_CANARY_ENV_DISABLED = _CANARY_ENV_RAW in _ENV_FALSE
if _CANARY_ENV_RAW and not (_CANARY_ENV_ENABLED or _CANARY_ENV_DISABLED):
    log.warning(f"CROWDGPT_CANARY_ENABLED={_CANARY_ENV_RAW!r} is not an on/off word, treating as unset (default disabled)")
CANARY_RT = CANARY_RUNTIME.CanaryRuntime(
    CANARY_ROOT,
    _CanaryHost(),
    enabled=_CANARY_ENV_ENABLED,
    env_hard_disable=_CANARY_ENV_DISABLED,
)


@app.get("/api/canary/status")
def api_canary_status():
    return CANARY_RT.public_status()


@app.get("/api/canary/tracks/{track_id}/loss_history")
def api_canary_loss_history(track_id: str, rounds: int = 2000, pools: int = 2000):
    try:
        return CANARY_RT.track_loss_history(track_id, rounds=rounds, pools=pools)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    except KeyError as exc:
        raise HTTPException(404, str(exc))


@app.get("/api/canary/tracks/{track_id}/public_log")
def api_canary_public_log(track_id: str, limit: int = 200, type: str = "", since: int = 0):
    try:
        return CANARY_RT.track_public_log(track_id, limit=limit, event_type=type, since=since)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    except KeyError as exc:
        raise HTTPException(404, str(exc))


@app.get("/api/admin/canary")
def admin_get_canary(request: Request = None, secret: str = ""):
    if not _admin_ok(_admin_secret(request, secret)):
        raise HTTPException(403, "Invalid secret")
    return CANARY_RT.admin_status()


@app.post("/api/admin/canary/enabled")
def admin_set_canary_enabled(request: Request = None, secret: str = "", enabled: bool = True):
    if not _admin_ok(_admin_secret(request, secret)):
        raise HTTPException(403, "Invalid secret")
    try:
        val = CANARY_RT.registry.set_enabled(bool(enabled))
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    PUB.event("admin", action="canary_enabled", enabled=val)
    return {"status": "ok", "enabled": val}


@app.post("/api/admin/canary/tracks")
async def admin_create_canary_track(request: Request, secret: str = ""):
    if not _admin_ok(_admin_secret(request, secret)):
        raise HTTPException(403, "Invalid secret")
    try:
        body = await request.json()
    except Exception:
        raise HTTPException(400, "Invalid JSON body")
    try:
        result = await run_in_threadpool(CANARY_RT.create_track, body)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    except Exception as exc:
        log.error(f"❌ Canary track create failed: {exc}")
        raise HTTPException(500, "Track creation failed")
    PUB.event("admin", action="canary_create", track=result["trackId"],
              modelVersion=result["modelVersion"], trafficShare=result["trafficShare"])
    return result


@app.api_route("/api/admin/canary/tracks/{track_id}", methods=["PATCH", "POST"])
@app.post("/api/admin/canary/tracks/{track_id}/update")
async def admin_update_canary_track(track_id: str, request: Request, secret: str = ""):
    if not _admin_ok(_admin_secret(request, secret)):
        raise HTTPException(403, "Invalid secret")
    try:
        body = await request.json()
    except Exception:
        raise HTTPException(400, "Invalid JSON body")
    if not isinstance(body, dict):
        raise HTTPException(400, "Request body must be a JSON object")
    try:
        result = await run_in_threadpool(CANARY_RT.update_track, track_id, body)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    except KeyError as exc:
        raise HTTPException(404, str(exc))
    PUB.event("admin", action="canary_update", track=result["trackId"],
              status=result["status"], trafficShare=result["trafficShare"])
    return result


@app.delete("/api/admin/canary/tracks/{track_id}")
def admin_delete_canary_track(track_id: str, request: Request = None, secret: str = "", purge_files: bool = False):
    if not _admin_ok(_admin_secret(request, secret)):
        raise HTTPException(403, "Invalid secret")
    try:
        result = CANARY_RT.delete_track(track_id, purge_files=bool(purge_files))
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    except KeyError as exc:
        raise HTTPException(404, str(exc))
    PUB.event("admin", action="canary_retire", track=result["trackId"], purged=result["purgedFiles"])
    return result


@app.post("/api/admin/canary/pin")
def admin_pin_canary_client(request: Request = None, secret: str = "", target: str = "", track_id: str = ""):
    if not _admin_ok(_admin_secret(request, secret)):
        raise HTTPException(403, "Invalid secret")
    try:
        return CANARY_RT.registry.set_pin(target, track_id or None)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    except KeyError as exc:
        raise HTTPException(404, str(exc))


@app.post("/api/admin/canary/eval/{track_id}")
async def admin_eval_canary_track(track_id: str, request: Request = None, secret: str = ""):
    if not _admin_ok(_admin_secret(request, secret)):
        raise HTTPException(403, "Invalid secret")
    try:
        return await run_in_threadpool(CANARY_RT.evaluate_track, track_id)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    except KeyError as exc:
        raise HTTPException(404, str(exc))
    except Exception as exc:
        log.error(f"❌ Canary eval for {track_id} failed: {exc}")
        raise HTTPException(502, "Canary evaluation failed")


@app.post("/api/admin/canary/push_hf/{track_id}")
async def admin_push_canary_hf(track_id: str, request: Request = None, secret: str = ""):
    if not _admin_ok(_admin_secret(request, secret)):
        raise HTTPException(403, "Invalid secret")
    try:
        ok = await run_in_threadpool(CANARY_RT.upload_track_to_hf, track_id, force=True)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    return {"status": "uploaded" if ok else "failed", "trackId": track_id}


@app.post("/api/admin/canary/promote")
async def admin_promote_canary_track(request: Request, secret: str = ""):
    if not _admin_ok(_admin_secret(request, secret)):
        raise HTTPException(403, "Invalid secret")
    try:
        body = await request.json()
    except Exception:
        raise HTTPException(400, "Invalid JSON body")
    if not isinstance(body, dict):
        raise HTTPException(400, "Request body must be a JSON object")
    tid = body.get("trackId") or body.get("track_id")
    if not tid:
        raise HTTPException(400, "trackId required")
    push_hf = bool(body.get("pushHf", body.get("push_hf", False)))
    retire_others = bool(body.get("retireOtherCanaries", body.get("retire_other_canaries", True)))
    try:
        return await run_in_threadpool(
            CANARY_RT.promote_track,
            str(tid),
            push_hf=push_hf,
            retire_other_canaries=retire_others,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    except KeyError as exc:
        raise HTTPException(404, str(exc))
    except HTTPException:
        raise
    except Exception as exc:
        log.error(f"❌ Canary promotion failed: {exc}")
        raise HTTPException(500, "Canary promotion failed")


# ============ STARTUP ============
@app.on_event("startup")
async def startup():
    # The route handlers are plain `def` (threadpool). Bound the pool so a burst of polling clients
    # cannot exhaust pids.max; it must stay well above the number of requests that can wait on a lock.
    # Set here because the limiter only exists inside the running event loop.
    anyio.to_thread.current_default_thread_limiter().total_tokens = int(os.environ.get("CROWDGPT_REQUEST_THREADS", "24"))
    log.info(f"🔧 Request thread pool: {anyio.to_thread.current_default_thread_limiter().total_tokens}")
    load_dataset_state(); load_users_db(); load_global_state(); _load_loss_state()
    initialize_model()
    weights_ok = load_model_weights()
    engram_ok = True if ENG_PARAMS == 0 else load_engram_weights()
    if global_step > 0 and not (weights_ok and engram_ok):
        raise RuntimeError(f"Saved state is at step {global_step} but its checkpoint could not be loaded; "
                           "refusing to continue on random weights. Restore model_latest.bin / "
                           "engram_latest.bin or reset the run.")
    _load_wsd_checkpoint()
    _release_weight_snapshot()     # lazy: built by _weight_snapshot_for on the first /fl/task that needs it
    # Registered only now: an exit before state is loaded must not overwrite real files with empty state.
    atexit.register(emergency_save)
    _load_user_countries() 
    initialize_dataset(); _ensure_permutation(); _crash_recovery()
    restored = _restore_orchestrator_state()
    # The round duration is configuration, not saved state.  MAX_ROUND_HOURS has no other
    # executable consumer: the live value is round_state["round_duration_hours"], which the
    # restore above overwrites from SQLite and every round end re-persists — so a persisted
    # 4.0 would otherwise survive this edit forever.  One operator edit must win.
    round_state["round_duration_hours"] = ROUND_CONFIG["MAX_ROUND_HOURS"]
    round_state["round_start_step"] = global_step
    if restored:
        _persist_round_state()
    if not restored:
        with pool_lock:
            pools.clear(); client_pool_map.clear(); ready_pools.clear()
        round_state["round_start_time"] = time.time()
        last = ORCH.scheduling.load_round() if ORCH is not None else None
        # Never reuse a round number: records and receipts are keyed by round.
        round_state["current_round"] = max(global_step + 1, (last.round + 1) if last else 0)
        _persist_round_state()
    requeued = _restore_agg_queue()
    try:
        if not restored:
            _clear_pending_deltas()
            log.info("🧹 Cleared old pending delta files")
        else:
            log.info("🧹 Kept pending delta files referenced by the restored round")
    except Exception: pass
    try:
        for p in UPLOAD_DIR.iterdir():
            if p.is_dir(): shutil.rmtree(p, ignore_errors=True)
            else: p.unlink(missing_ok=True)
        log.info("🧹 Cleared old pending upload dirs")
    except Exception: pass
    try:
        for f in WORK_TMP.iterdir():
            if f.is_file(): f.unlink(missing_ok=True)
        log.info("🧹 Cleared old work_tmp files")
    except Exception: pass
    try:
        if SNAPSHOT_DIR.exists():
            for f in SNAPSHOT_DIR.iterdir():
                if f.is_file(): f.unlink(missing_ok=True)
            log.info("🧹 Cleared old bf16 snapshot files")
    except Exception: pass
    try:
        if CHECKPOINT_DIR.exists():
            for pat in (f".{OUTER_MLA_PREV_FILE.name}.*.stage.tmp", f".{OUTER_MOMENTUM_FILE.name}.*.tmp"):
                for f in CHECKPOINT_DIR.glob(pat):
                    if f.is_file(): f.unlink(missing_ok=True)
    except Exception: pass
    _load_weight_ema_meta()
    sync_huggingface_state(); update_and_save_status(push_hf=True)
    log.info("=" * 60)
    log.info(f"🚀 CrowdGPT Coordinator on port {PORT} (v2.3 solo-rematch + optim-normalize)")
    log.info(f"⏱️  Round: {round_state['round_duration_hours']}h")
    log.info(f"🎲 Shuffle: {FL_CONFIG['SHUFFLE_CHUNKS']} | epoch={data_position['epoch']} | "
             f"pos={data_position['permutationPos']}/{len(data_position['permutation'])}")
    log.info(f"📦 Dataset: {dataset_info['totalChunks']} chunks")
    if isinstance(AUX_DATASET_CONFIG, dict) and AUX_DATASET_CONFIG.get("repoId"):
        log.info(f"📚 Aux Dataset: {AUX_DATASET_CONFIG['repoId']} | "
                 f"poolProb={AUX_DATASET_CONFIG['poolProb']} | "
                 f"chunks={aux_dataset_info['totalChunks']} | "
                 f"initialized={aux_dataset_info['initialized']}")
    log.info(f"🎚️ Delta codec: ask={CLIENT_CODEC} frac={CLIENT_SPARSE_FRAC}, "
             f"dense={DENSE_DELTA_POLICY}, engram={CLIENT_ENGRAM_CODEC} ({ENGRAM_CODEC_POLICY}), "
             f"min_client={_min_client_version or 'none'}, hf_patch_mode={_HF_DIFF.mode}")
    if CLIENT_CODEC == "sparse" and DENSE_DELTA_POLICY == "deprecated":
        log.warning(f"⚠️ Dense deltas are ACCEPTED (deprecated): one costs "
                    f"{MODEL_SIZE * 2 / 2**30:.2f} GB on disk, twice transiently. A peer's "
                    f"training cycle is not discarded for it; it is recorded in the delta "
                    f"metadata and listed under denseDeltas in /fl/round_status.")
    log.info(f"👥 Matchmaking: pool_size={MATCHMAKING['POOL_SIZE']} "
             f"overflow={MATCHMAKING['POOL_OVERFLOW_MAX']}"
             f"{' (duos only)' if MATCHMAKING['POOL_OVERFLOW_MAX'] == 0 else ''} "
             f"ticket_ttl={MATCHMAKING['POOL_TIMEOUT_S']}s "
             f"complete_by={MATCHMAKING['POOL_COMPLETE_S']}s")
    _gcfg = globals().get("_get_adaptive_cfg")
    _acfg = _gcfg() if callable(_gcfg) else globals().get("ADAPTIVE_CFG")
    _grefc = globals().get("_get_adaptive_ref_count")
    _aref_count = _grefc() if callable(_grefc) else getattr(globals().get("_ADAPTIVE_REF"), "count", 0)
    if _acfg is not None and isinstance(getattr(_acfg, "min_rate", None), (int, float)):
        log.info(f"🎲 Adaptive replication: {'ON' if _acfg.enabled else 'OFF'} "
                 f"(min_streak={_acfg.min_streak}, min_rate={_acfg.min_rate:.0%}, "
                 f"ref_pools={_aref_count}/{_acfg.min_ref_pools})")
    log.info(f"   → bf16 solo dissolve={MATCHMAKING['BF16_SOLO_DISSOLVE_S']}s, "
             f"fp32 solo dissolve={MATCHMAKING['FP32_SOLO_DISSOLVE_S']}s")
    log.info(f"🎯 Priority: FP32 pools > BF16 pools; FP32 accepts any, BF16 bf16-only")
    log.info(f"🎯 Optim: normalize aliases + allow fp32/8bit AdamW to mix; 'any' = wildcard")
    log.info(f"🔄 Solo forming pools re-matched on every poll (v2.3)")
    log.info(f"🔒 Exactly-once: chunk advances per-pool at activation; merge only at round-end.")
    log.info(f"🔄 Initialized round {round_state['current_round']}")
    _log_hardening_summary()
    _log_cross_check_summary()
    PUB.event("server_start", step=global_step, round=round_state["current_round"], users=len(users_db["users"]),
              requeuedPools=requeued)
    log.info("=" * 60)
    if requeued:
        threading.Thread(target=_drain_restored_agg_queue, daemon=True).start()


@app.on_event("shutdown")
def shutdown():
    # uvicorn re-raises SIGTERM/SIGINT after a clean shutdown, which skips atexit hooks, so save here.
    # Not reached when startup() failed, so state that was never loaded is never written.
    atexit.unregister(emergency_save)
    emergency_save()

def wire_anchor_from_env() -> dict | None:
    """Register the deployment's anchor step if one was configured.

    See ``anchor_runtime``: ``CROWDGPT_ANCHOR_FACTORY=module:callable`` supplies a
    step, ``CROWDGPT_ANCHOR_EVERY`` supplies the cadence. Both unset (the default)
    leaves the server exactly as it was. A broken factory is logged and ignored —
    anchoring is an optimisation, not a correctness requirement of a round.
    """
    try:
        from crowdgpt_server import anchor_runtime
        state = anchor_runtime.wire_from_env(set_anchor_step)
    except Exception as exc:                              # noqa: BLE001 - env wiring
        log.error("❌ Anchor factory wiring failed: %s", exc)
        return None
    if state is not None:
        log.info("⚓ Anchor factory wired: every %s round(s)", state.get("every"))
    return state

import socket
def _bind_host():
    try:
        s = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
        s.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)   # dual-stack
        s.bind(("::", 0)); s.close()
        return "::"
    except OSError:
        return "0.0.0.0"          # no IPv6 in this container

def main():
    """Run the coordinator (the `crowdgpt-server` command)."""
    import uvicorn
    log.info(f"📁 State directory: {BASE_DIR}")
    wire_anchor_from_env()
    from logging.handlers import RotatingFileHandler
    log_file = BASE_DIR / "server.log"
    file_handler = RotatingFileHandler(log_file, maxBytes=50 * 1024 * 1024, backupCount=5)
    file_handler.setFormatter(logging.Formatter('%(asctime)s [%(levelname)s] %(message)s', datefmt='%Y-%m-%d %H:%M:%S'))
    logging.getLogger().addHandler(file_handler)
    logging.getLogger().setLevel(logging.INFO)

    import threading as _th
    try: import resource; _np = resource.getrlimit(resource.RLIMIT_NPROC)[0]
    except Exception: _np = '?'
    log.info(f"🔧 Threads: cpu={os.cpu_count()} torch={torch.get_num_threads()} active={_th.active_count()} "
             f"nproc_soft={_np}")
    uvicorn.run(app, host="0.0.0.0", port=PORT, log_level="info",
                access_log=_env_bool("CROWDGPT_ACCESS_LOG", "1"))


if __name__ == "__main__":
    main()
