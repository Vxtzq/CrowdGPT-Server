"""Crowd research: declarative, signed, paired experiment units.

A slice of the pool runs small, server-chosen experiments. The workload a
client receives is data, never code:

* An experiment is two *arms* (baseline, candidate). Each arm is a flat JSON
  object over a fixed allowlist: an enumerated built-in architecture, optimizer
  and schedule, plus bounded numbers. The client maps each enum to code that
  ships in its own signed release and validates every field again itself.
* Training data is named only by SHA-256; the client derives the URL and
  checks the hash. No paths, URLs, module names or free text travel.
* Units are signed with a dedicated research key (not the release keys, not
  the ticket key) over the exact bytes sent.
* A unit runs both arms back to back on one machine for the same wall-clock
  budget, so hardware differences cancel; results are scored at equal time.
* Each rung is replicated on distinct nodes. Disagreeing replicas trigger a
  tie-break; promotion between rungs is successive halving.

Upload checks go the other way too: client results are strictly typed numbers,
and checkpoints are only ever inspected as safetensors headers here, never
unpickled.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import secrets
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

from .identity import NodeIdentity
from .state import StateStore

RUNGS = (450, 1800, 7200)          # seconds per arm: screen, confirm, scale
VOCAB = 50304                      # fixed by the shared tokenizer
MEM_CAP_BYTES = int(3.5 * 2 ** 30)  # fits a 4 GB card
MAX_TTL_S = 24 * 3600
MAX_CURVE = 64
AGREE_TOL = 0.05                   # loss-delta spread allowed between replicas
RESCORE_TOL = 0.05

ARCHES = ("rope_attn", "hybrid_mingru")
OPTIMIZERS = ("adamw", "muon")
SCHEDULES = ("wsd", "cosine")
DEVICES = ("cuda", "mps", "cpu", "rocm", "xpu", "other")

_ID = re.compile(r"^[A-Za-z0-9_-]{8,64}$")
_SHA = re.compile(r"^[0-9a-f]{64}$")

_ARM_INTS = {  # name: (lo, hi, multiple_of)
    "d_model": (64, 1024, 32),
    "n_layers": (1, 24, 1),
    "n_heads": (1, 16, 1),
    "seq_len": (64, 2048, 32),
    "batch": (1, 128, 1),
}
_ARM_FLOATS = {"lr": (1e-5, 5e-2), "warmup_frac": (0.0, 0.5)}
_ARM_ENUMS = {"arch": ARCHES, "optimizer": OPTIMIZERS, "schedule": SCHEDULES}
ARM_KEYS = frozenset(_ARM_INTS) | frozenset(_ARM_FLOATS) | frozenset(_ARM_ENUMS) | {"attn_layers"}
UNIT_KEYS = frozenset({"v", "unit_id", "experiment_id", "rung", "time_budget_s", "seed",
                       "data_sha256", "arms", "issued_at", "expires_at", "nonce"})


class SpecError(ValueError):
    pass


# ------------------------------------------------------------------ primitives

def _int(v: Any, name: str, lo: int, hi: int) -> int:
    if type(v) is not int or not lo <= v <= hi:
        raise SpecError(f"{name} must be an int in [{lo}, {hi}]")
    return v


def _float(v: Any, name: str, lo: float, hi: float) -> float:
    if type(v) not in (int, float) or isinstance(v, bool):
        raise SpecError(f"{name} must be a number")
    v = float(v)
    if not math.isfinite(v) or not lo <= v <= hi:
        raise SpecError(f"{name} must be finite and in [{lo}, {hi}]")
    return v


def _keys(obj: Any, want: frozenset, name: str) -> dict:
    if not isinstance(obj, dict):
        raise SpecError(f"{name} must be an object")
    have = set(obj)
    if have != want:
        raise SpecError(f"{name} keys: missing {sorted(want - have)}, unexpected {sorted(map(str, have - want))}")
    return obj


def estimate_train_bytes(a: dict) -> int:
    """Pessimistic fp32 training footprint: weights+grads+2 Adam moments, activations, logits."""
    d, n, t, b = a["d_model"], a["n_layers"], a["seq_len"], a["batch"]
    params = VOCAB * d + n * 12 * d * d
    acts = b * t * n * d * 16 * 4
    logits = b * t * VOCAB * 4 * 2
    return params * 16 + acts + logits


def validate_arm(a: Any) -> dict:
    a = _keys(a, ARM_KEYS, "arm")
    out: dict = {}
    for k, opts in _ARM_ENUMS.items():
        if type(a[k]) is not str or a[k] not in opts:
            raise SpecError(f"{k} must be one of {list(opts)}")
        out[k] = a[k]
    for k, (lo, hi, mult) in _ARM_INTS.items():
        out[k] = _int(a[k], k, lo, hi)
        if out[k] % mult:
            raise SpecError(f"{k} must be a multiple of {mult}")
    for k, (lo, hi) in _ARM_FLOATS.items():
        out[k] = _float(a[k], k, lo, hi)
    d, h = out["d_model"], out["n_heads"]
    if d % h or d // h < 16:
        raise SpecError("n_heads must divide d_model with head size >= 16")
    layers = a["attn_layers"]
    if not isinstance(layers, list) or len(layers) > out["n_layers"]:
        raise SpecError("attn_layers must be a list no longer than n_layers")
    layers = [_int(x, "attn_layers[]", 0, out["n_layers"] - 1) for x in layers]
    if len(set(layers)) != len(layers):
        raise SpecError("attn_layers must be unique")
    if out["arch"] == "rope_attn" and layers:
        raise SpecError("rope_attn is attention in every layer; attn_layers must be []")
    out["attn_layers"] = sorted(layers)
    if estimate_train_bytes(out) > MEM_CAP_BYTES:
        raise SpecError("arm exceeds the low-VRAM memory cap")
    return out


def validate_unit(u: Any) -> dict:
    u = _keys(u, UNIT_KEYS, "unit")
    if u["v"] != 1 or type(u["v"]) is not int:
        raise SpecError("unsupported unit version")
    for k in ("unit_id", "experiment_id", "nonce"):
        if type(u[k]) is not str or not _ID.match(u[k]):
            raise SpecError(f"{k} must match {_ID.pattern}")
    if type(u["data_sha256"]) is not str or not _SHA.match(u["data_sha256"]):
        raise SpecError("data_sha256 must be 64 lowercase hex chars")
    rung = _int(u["rung"], "rung", 0, len(RUNGS) - 1)
    if _int(u["time_budget_s"], "time_budget_s", 60, max(RUNGS)) != RUNGS[rung]:
        raise SpecError("time_budget_s must match the rung")
    _int(u["seed"], "seed", 0, 2 ** 31 - 1)
    issued = _float(u["issued_at"], "issued_at", 0, 1e11)
    expires = _float(u["expires_at"], "expires_at", 0, 1e11)
    if not issued < expires <= issued + MAX_TTL_S:
        raise SpecError("expires_at must be after issued_at and within 24h")
    arms = _keys(u["arms"], frozenset({"baseline", "candidate"}), "arms")
    out = dict(u)
    out["arms"] = {k: validate_arm(v) for k, v in arms.items()}
    return out


def canonical_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, allow_nan=False).encode("ascii")


def strict_loads(data: bytes) -> Any:
    def no_dupes(pairs):
        d = {}
        for k, v in pairs:
            if k in d:
                raise SpecError(f"duplicate key {k!r}")
            d[k] = v
        return d

    def no_const(c):
        raise SpecError(f"non-finite number {c}")

    if len(data) > 64 * 1024:
        raise SpecError("document too large")
    try:
        return json.loads(data.decode("ascii"), object_pairs_hook=no_dupes, parse_constant=no_const)
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise SpecError(f"bad json: {e}") from None


def verify_unit(payload: bytes, signature_hex: str, public_key_hex: str, now: float) -> dict:
    """Verify the signature over the received bytes, then parse and validate them."""
    if not NodeIdentity.generate().verify(payload, signature_hex, public_key_hex):
        raise SpecError("bad signature")
    u = validate_unit(strict_loads(payload))
    if now >= u["expires_at"]:
        raise SpecError("unit expired")
    if now < u["issued_at"] - 300:
        raise SpecError("unit issued in the future")
    return u


# ------------------------------------------------------------------ results

def _curve(c: Any, budget: int) -> list[dict]:
    if not isinstance(c, list) or not 1 <= len(c) <= MAX_CURVE:
        raise SpecError(f"curve must have 1..{MAX_CURVE} points")
    out, last = [], 0.0
    for p in c:
        p = _keys(p, frozenset({"t", "loss"}), "curve point")
        t = _float(p["t"], "t", 1e-3, budget * 1.1)
        if t <= last:
            raise SpecError("curve times must increase")
        last = t
        out.append({"t": t, "loss": _float(p["loss"], "loss", 0.0, 20.0)})
    return out


def validate_result(r: Any, time_budget_s: int) -> dict:
    r = _keys(r, frozenset({"baseline", "candidate", "device"}), "result")
    if type(r["device"]) is not str or r["device"] not in DEVICES:
        raise SpecError(f"device must be one of {list(DEVICES)}")
    out = {"device": r["device"]}
    for k in ("baseline", "candidate"):
        a = _keys(r[k], frozenset({"curve", "tokens", "steps"}), k)
        out[k] = {"curve": _curve(a["curve"], time_budget_s),
                  "tokens": _int(a["tokens"], "tokens", 0, 10 ** 12),
                  "steps": _int(a["steps"], "steps", 0, 10 ** 9)}
    return out


def speedup_at_equal_time(base_curve: list[dict], target_loss: float, t_cand: float) -> Optional[float]:
    """How much longer the baseline needs to reach ``target_loss`` than the candidate did.

    Interpolates the baseline curve in log-time. ``None`` means the baseline never
    got there within its budget, so the speedup is only known to exceed budget/t_cand.
    """
    prev = None
    for p in base_curve:
        if p["loss"] <= target_loss:
            if prev is None or prev["loss"] == p["loss"]:
                t = p["t"]
            else:
                frac = (prev["loss"] - target_loss) / (prev["loss"] - p["loss"])
                t = math.exp(math.log(prev["t"]) + frac * (math.log(p["t"]) - math.log(prev["t"])))
            return t / t_cand
        prev = p
    return None


def check_safetensors_header(blob: bytes, expected_shapes: dict, max_bytes: int) -> dict:
    """Inspect an uploaded checkpoint without deserialising any code-bearing format."""
    if len(blob) > max_bytes or len(blob) < 8:
        raise SpecError("checkpoint size out of bounds")
    n = int.from_bytes(blob[:8], "little")
    if not 2 <= n <= min(len(blob) - 8, 1 << 20):
        raise SpecError("not a safetensors file")
    header = strict_loads(blob[8:8 + n])
    if not isinstance(header, dict):
        raise SpecError("not a safetensors file")
    header.pop("__metadata__", None)
    shapes = {k: v.get("shape") for k, v in header.items() if isinstance(v, dict)}
    if shapes != {k: list(v) for k, v in expected_shapes.items()}:
        raise SpecError("checkpoint tensors do not match the spec")
    return header


# ------------------------------------------------------------------ service

_SCHEMA = """
CREATE TABLE IF NOT EXISTS research_experiments (
    experiment_id TEXT PRIMARY KEY,
    baseline TEXT NOT NULL,
    candidate TEXT NOT NULL,
    rationale TEXT NOT NULL DEFAULT '',
    source TEXT NOT NULL,
    status TEXT NOT NULL,
    rung INTEGER NOT NULL DEFAULT 0,
    decided_by TEXT,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS research_units (
    unit_id TEXT PRIMARY KEY,
    experiment_id TEXT NOT NULL,
    rung INTEGER NOT NULL,
    node_id TEXT NOT NULL,
    payload TEXT NOT NULL,
    signature TEXT NOT NULL,
    issued_at REAL NOT NULL,
    expires_at REAL NOT NULL,
    status TEXT NOT NULL,
    result TEXT,
    loss_delta REAL,
    speedup REAL,
    UNIQUE (experiment_id, rung, node_id)
);
CREATE INDEX IF NOT EXISTS idx_research_units_exp ON research_units(experiment_id, rung, status);
"""

_COUNTED = ("issued", "submitted")


class ResearchService:
    def __init__(self, store: StateStore, signer: NodeIdentity, *, data_sha256: str,
                 replicas: int = 2, max_active_units: int = 8,
                 clock: Callable[[], float] = time.time):
        if not _SHA.match(str(data_sha256)):
            raise SpecError("data_sha256 must be 64 lowercase hex chars")
        self.store, self.signer, self.data_sha256 = store, signer, data_sha256
        self.data_dir: Optional[Path] = None
        self.replicas, self.max_active_units, self.clock = int(replicas), int(max_active_units), clock
        for stmt in filter(str.strip, _SCHEMA.split(";")):
            store.execute(stmt)

    @property
    def public_key_hex(self) -> str:
        return self.signer.public_key_hex

    def data_path(self) -> Optional[Path]:
        return None if self.data_dir is None else self.data_dir / f"{self.data_sha256}.bin"

    # -------------------------------------------------------------- experiments
    def propose(self, baseline: Any, candidate: Any, *, source: str, rationale: str = "") -> dict:
        if source not in ("admin", "llm"):
            raise SpecError("source must be admin or llm")
        b, c = validate_arm(baseline), validate_arm(candidate)
        if b == c:
            raise SpecError("candidate is identical to baseline")
        rationale = str(rationale)[:2000]
        eid = secrets.token_hex(16)
        with self.store.transaction() as conn:
            conn.execute(
                "INSERT INTO research_experiments(experiment_id,baseline,candidate,rationale,source,status,created_at)"
                " VALUES(?,?,?,?,?,?,?)",
                (eid, canonical_bytes(b).decode(), canonical_bytes(c).decode(), rationale, source,
                 "proposed", self.clock()))
        return self.get(eid)

    def _decide(self, eid: str, admin: str, status: str) -> dict:
        with self.store.transaction() as conn:
            cur = conn.execute(
                "UPDATE research_experiments SET status=?, decided_by=? WHERE experiment_id=? AND status='proposed'",
                (status, str(admin), str(eid)))
            if cur.rowcount != 1:
                raise KeyError("no proposed experiment with that id")
        return self.get(eid)

    def approve(self, eid: str, admin: str) -> dict:
        return self._decide(eid, admin, "approved")

    def reject(self, eid: str, admin: str) -> dict:
        return self._decide(eid, admin, "rejected")

    def get(self, eid: str) -> Optional[dict]:
        r = self.store.query_one("SELECT * FROM research_experiments WHERE experiment_id=?", (str(eid),))
        if not r:
            return None
        return {"experimentId": r["experiment_id"], "status": r["status"], "rung": r["rung"],
                "source": r["source"], "rationale": r["rationale"], "decidedBy": r["decided_by"],
                "baseline": json.loads(r["baseline"]), "candidate": json.loads(r["candidate"]),
                "createdAt": r["created_at"]}

    def list(self, status: Optional[str] = None, limit: int = 200) -> list[dict]:
        sql, args = "SELECT experiment_id FROM research_experiments", ()
        if status:
            sql, args = sql + " WHERE status=?", (status,)
        rows = self.store.query(sql + " ORDER BY created_at DESC LIMIT ?", args + (max(1, int(limit)),))
        return [self.get(r["experiment_id"]) for r in rows]

    # -------------------------------------------------------------- units
    def _expire(self, conn, now: float) -> None:
        conn.execute("UPDATE research_units SET status='expired' WHERE status='issued' AND expires_at<=?", (now,))

    def _wanted(self, eid: str, rung: int) -> int:
        st = self._rung(eid, rung)["status"]
        return self.replicas + 1 if st == "disputed" else self.replicas

    def next_unit(self, node_id: str) -> Optional[dict]:
        node_id, now = str(node_id), self.clock()
        with self.store.transaction() as conn:
            self._expire(conn, now)
            active = conn.execute("SELECT COUNT(*) FROM research_units WHERE status='issued'").fetchone()[0]
            if active >= self.max_active_units:
                return None
            exps = conn.execute(
                "SELECT * FROM research_experiments WHERE status='approved' ORDER BY rung DESC, created_at").fetchall()
            for e in exps:
                eid, rung = e["experiment_id"], e["rung"]
                counted = conn.execute(
                    "SELECT COUNT(*) FROM research_units WHERE experiment_id=? AND rung=? AND status IN (?,?)",
                    (eid, rung, *_COUNTED)).fetchone()[0]
                if counted >= self._wanted(eid, rung):
                    continue
                if conn.execute("SELECT 1 FROM research_units WHERE experiment_id=? AND rung=? AND node_id=?",
                                (eid, rung, node_id)).fetchone():
                    continue
                return self._issue(conn, e, node_id, now)
        return None

    def _issue(self, conn, e, node_id: str, now: float) -> dict:
        rung = e["rung"]
        budget = RUNGS[rung]
        # The client runs the baseline first on an even seed and the candidate first on an odd one.
        # Alternating parity across replicas turns any arm-order effect into replica disagreement.
        prior = conn.execute("SELECT COUNT(*) FROM research_units WHERE experiment_id=? AND rung=?",
                             (e["experiment_id"], rung)).fetchone()[0]
        seed = (secrets.randbelow(2 ** 30) << 1) | (prior & 1)
        unit = {"v": 1, "unit_id": secrets.token_hex(16), "experiment_id": e["experiment_id"],
                "rung": rung, "time_budget_s": budget, "seed": seed,
                "data_sha256": self.data_sha256,
                "arms": {"baseline": json.loads(e["baseline"]), "candidate": json.loads(e["candidate"])},
                "issued_at": now, "expires_at": now + min(MAX_TTL_S, 4 * budget + 3600),
                "nonce": secrets.token_hex(16)}
        payload = canonical_bytes(validate_unit(unit))
        sig = self.signer.sign(payload)
        conn.execute(
            "INSERT INTO research_units(unit_id,experiment_id,rung,node_id,payload,signature,issued_at,expires_at,status)"
            " VALUES(?,?,?,?,?,?,?,?,?)",
            (unit["unit_id"], e["experiment_id"], rung, node_id, payload.decode(), sig, now,
             unit["expires_at"], "issued"))
        return {"unitId": unit["unit_id"], "experimentId": e["experiment_id"],
                "payload": payload.decode(), "signature": sig, "publicKey": self.public_key_hex}

    def submit(self, unit_id: str, node_id: str, result: Any) -> dict:
        now = self.clock()
        with self.store.transaction() as conn:
            self._expire(conn, now)
            u = conn.execute("SELECT * FROM research_units WHERE unit_id=?", (str(unit_id),)).fetchone()
            if not u:
                raise KeyError("unknown unit")
            if u["node_id"] != str(node_id):
                raise PermissionError("unit belongs to another node")
            if u["status"] == "expired":
                raise ValueError("unit expired")
            if u["status"] != "issued":
                raise ValueError("unit already submitted")
            r = validate_result(result, RUNGS[u["rung"]])
            b, c = r["baseline"]["curve"], r["candidate"]["curve"]
            delta = b[-1]["loss"] - c[-1]["loss"]
            sp = speedup_at_equal_time(b, c[-1]["loss"], c[-1]["t"])
            conn.execute(
                "UPDATE research_units SET status='submitted', result=?, loss_delta=?, speedup=? WHERE unit_id=?",
                (canonical_bytes(r).decode(), delta, sp, u["unit_id"]))
        return {"unitId": u["unit_id"], "lossDelta": delta, "speedup": sp}

    def units(self, eid: str) -> list[dict]:
        rows = self.store.query("SELECT * FROM research_units WHERE experiment_id=? ORDER BY issued_at", (str(eid),))
        return [{"unitId": r["unit_id"], "rung": r["rung"], "nodeId": r["node_id"], "status": r["status"],
                 "lossDelta": r["loss_delta"], "speedup": r["speedup"]} for r in rows]

    def record_rescore(self, unit_id: str, server_loss: float) -> bool:
        """Compare a server-side re-evaluation of the uploaded candidate with the reported loss."""
        server_loss = _float(server_loss, "server_loss", 0.0, 20.0)
        r = self.store.query_one("SELECT result FROM research_units WHERE unit_id=? AND status='submitted'",
                                 (str(unit_id),))
        if not r:
            raise KeyError("no submitted unit with that id")
        reported = json.loads(r["result"])["candidate"]["curve"][-1]["loss"]
        if abs(reported - server_loss) <= RESCORE_TOL:
            return True
        with self.store.transaction() as conn:
            conn.execute("UPDATE research_units SET status='mismatch' WHERE unit_id=?", (str(unit_id),))
        return False

    # -------------------------------------------------------------- aggregation
    def _rung(self, eid: str, rung: int) -> dict:
        rows = self.store.query(
            "SELECT loss_delta, speedup FROM research_units WHERE experiment_id=? AND rung=? AND status='submitted'",
            (eid, rung))
        deltas = sorted(r["loss_delta"] for r in rows)
        out = {"rung": rung, "budgetS": RUNGS[rung], "n": len(deltas), "status": "pending",
               "meanLossDelta": None, "meanSpeedup": None}
        if len(deltas) < self.replicas:
            return out
        sps = [r["speedup"] for r in rows if r["speedup"] is not None]
        out["meanSpeedup"] = sum(sps) / len(sps) if sps else None
        if deltas[-1] - deltas[0] <= AGREE_TOL:
            out.update(status="verified", meanLossDelta=sum(deltas) / len(deltas))
        elif len(deltas) > self.replicas:
            out.update(status="resolved", meanLossDelta=deltas[len(deltas) // 2])   # median
        else:
            out["status"] = "disputed"
        return out

    def summary(self, eid: str) -> dict:
        e = self.get(eid)
        if e is None:
            raise KeyError("unknown experiment")
        e["rungs"] = [self._rung(eid, r) for r in range(e["rung"] + 1)]
        return e

    def promote(self, rung: int, eta: int = 3, min_gain: float = 0.01) -> dict:
        """Successive halving: keep the top 1/eta of experiments that finished ``rung``."""
        ready = []
        for e in self.store.query("SELECT experiment_id FROM research_experiments WHERE status='approved' AND rung=?",
                                  (int(rung),)):
            r = self._rung(e["experiment_id"], int(rung))
            if r["status"] in ("verified", "resolved"):
                ready.append((r["meanLossDelta"], e["experiment_id"]))
        ready.sort(reverse=True)
        keep = max(1, math.ceil(len(ready) / max(1, int(eta)))) if ready else 0
        promoted = [eid for d, eid in ready[:keep] if d >= min_gain]
        stopped = sorted(eid for _, eid in ready if eid not in promoted)
        last = int(rung) >= len(RUNGS) - 1
        with self.store.transaction() as conn:
            for eid in promoted:
                if last:
                    conn.execute("UPDATE research_experiments SET status='done' WHERE experiment_id=?", (eid,))
                else:
                    conn.execute("UPDATE research_experiments SET rung=rung+1 WHERE experiment_id=?", (eid,))
            for eid in stopped:
                conn.execute("UPDATE research_experiments SET status='stopped' WHERE experiment_id=?", (eid,))
        return {"promoted": promoted, "stopped": stopped}

    def coordinator_view(self, limit: int = 100) -> dict:
        """What the LLM coordinator sees: validated arm configs and numbers, no free text."""
        exps = []
        for e in self.list(limit=limit):
            if e["status"] == "rejected":
                continue
            s = self.summary(e["experimentId"])
            exps.append({"experimentId": s["experimentId"], "status": s["status"], "rung": s["rung"],
                         "baseline": s["baseline"], "candidate": s["candidate"],
                         "rungs": [{k: r[k] for k in ("rung", "budgetS", "n", "status", "meanLossDelta", "meanSpeedup")}
                                   for r in s["rungs"]]})
        return {"rungs": list(RUNGS), "experiments": exps}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def open_from_env(store: StateStore, base_dir: Path, env: Mapping[str, str]) -> Optional[ResearchService]:
    """Build the service from environment settings; ``None`` unless CROWDGPT_RESEARCH=1.

    The token shard lives at ``<base>/data/research/<sha256>.bin`` and must hash to
    its name. Units are signed with ``<base>/research_signing_key.pem``, a key used
    for nothing else; clients pin its public half.
    """
    if str(env.get("CROWDGPT_RESEARCH", "0")).strip() != "1":
        return None
    sha = str(env.get("CROWDGPT_RESEARCH_DATA_SHA256", "")).strip().lower()
    if not _SHA.match(sha):
        raise SpecError("CROWDGPT_RESEARCH_DATA_SHA256 must be set to the shard's sha256")
    base_dir = Path(base_dir)
    data_dir = base_dir / "data" / "research"
    path = data_dir / f"{sha}.bin"
    if not path.is_file() or _sha256_file(path) != sha:
        raise SpecError(f"research shard {path} is missing or its hash does not match")
    svc = ResearchService(
        store, NodeIdentity.load_or_create(base_dir / "research_signing_key.pem"), data_sha256=sha,
        replicas=int(env.get("CROWDGPT_RESEARCH_REPLICAS", "2")),
        max_active_units=int(env.get("CROWDGPT_RESEARCH_MAX_ACTIVE", "8")))
    svc.data_dir = data_dir
    return svc


__all__ = [
    "open_from_env", "strict_loads",
    "ARCHES", "OPTIMIZERS", "SCHEDULES", "RUNGS", "ResearchService", "SpecError",
    "canonical_bytes", "check_safetensors_header", "estimate_train_bytes", "speedup_at_equal_time",
    "validate_arm", "validate_result", "validate_unit", "verify_unit",
]
