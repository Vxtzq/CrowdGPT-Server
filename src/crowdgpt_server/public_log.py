#!/usr/bin/env python3
"""
public_log.py — sanitized PUBLIC event log + loss history for the CrowdGPT server.

Drop next to server.py (apply_public_log.py wires it in).  Nothing private ever goes in:
  * no IPs / subnets / client keys / tokens / secrets / emails (IPv4/IPv6 patterns are scrubbed from every string),
  * users appear by their real USERNAME (the leaderboard already shows these). Set
    CROWDGPT_PUBLIC_LOG_USERNAMES=0 to show a stable pseudonym "user-ab12cd" instead.

Files written next to server.py:
  public_events.jsonl   append-only, rotated at 20 MB (public_events.jsonl.1)
  public_log.json       last 1000 events          (static copy, pushed to HF every 5 min)
  loss_history.json     {"rounds": [...], "pools": [last 2000]}   (what your site graphs)
  public_log_salt.txt   secret salt for the pseudonyms (do NOT publish)
"""
import ipaddress, json, math, os, re, secrets, threading, time, hashlib, collections
from datetime import datetime, timezone
from pathlib import Path

from crowdgpt_server.paths import home

_IPV4 = re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}(?:/\d{1,2})?\b")
_IPV6 = re.compile(
    r"(?:(?<![0-9A-Za-z:_])|(?<![0-9A-Fa-f:]:)(?<=:))"
    r"(?:[0-9a-fA-F]{0,4}:){2,7}[0-9a-fA-F]{0,4}"
    r"(?:\.\d{1,3}){0,3}(?:/\d{1,3})?"
    r"(?:%[0-9A-Za-z_-]+(?:\.[0-9A-Za-z_-]+)*)?"
    r"(?![0-9A-Za-z:_])"
)
_BAD_KEYS = ("ipv4", "ipv6", "ipaddr", "key", "secret", "token", "email", "password", "subnet", "client")
_BAD_KEY_WORDS = frozenset({"ip", "ips"})
_IP_UPPER = re.compile(r"(?<![A-Z])IP(s)?(?=$|[^a-z])")
_CAMEL_1 = re.compile(r"([a-z0-9])([A-Z])")
_CAMEL_2 = re.compile(r"([A-Z]+)([A-Z][a-z])")
_WORD_SEP = re.compile(r"[^a-z]+")


def _is_bad_key(key: str) -> bool:
    low = key.lower()
    if any(b in low for b in _BAD_KEYS):
        return True
    s = _IP_UPPER.sub(lambda m: f"_ip{(m.group(1) or '').lower()}_", key)
    s = _CAMEL_1.sub(r"\1_\2", s)
    s = _CAMEL_2.sub(r"\1_\2", s)
    return any(part in _BAD_KEY_WORDS for part in _WORD_SEP.split(s.lower()) if part)


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _replace_ipv6(match: re.Match) -> str:
    token = match.group(0)
    raw = token.split("%", 1)[0]
    if "/" in raw:
        addr_part, prefix = raw.split("/", 1)
        try:
            if not (0 <= int(prefix) <= 128):
                return token
        except ValueError:
            return token
    else:
        addr_part = raw
    try:
        ipaddress.IPv6Address(addr_part)
        return "[ip]"
    except ValueError:
        return token


def _scrub(s: str, limit: int = 140) -> str:
    s = _IPV6.sub(_replace_ipv6, str(s))
    s = _IPV4.sub("[ip]", s)
    return s.replace("\n", " ").replace("\r", " ")[:limit]


_MAX_PENDING_ROUNDS = 8
_MAX_PENDING_POOL_IDS = 4000


class PublicLog:
    def __init__(self, base_dir, max_events_mem=2000, rotate_bytes=20 * 1024 * 1024):
        self.base = Path(base_dir)
        self.events_file = self.base / "public_events.jsonl"
        self.public_file = self.base / "public_log.json"
        self.loss_file = self.base / "loss_history.json"
        self.salt_file = self.base / "public_log_salt.txt"
        self.rotate_bytes = rotate_bytes
        self.show_usernames = os.getenv("CROWDGPT_PUBLIC_LOG_USERNAMES", "1") == "1"
        self._lock = threading.Lock()
        self._events = collections.deque(maxlen=max_events_mem)
        # One bucket per second, independent of the public tail's event limit.
        self._work = {}
        self.resolver = None              # server sets: uuid -> username
        self._salt = self._load_salt()
        self._pending_rounds = {}         # int(rnd) -> persisted in-progress round accumulator
        self.rounds = []                  # one entry per finished round
        self.pools = collections.deque(maxlen=2000)   # one entry per surviving pool
        self._load()

    # ---------- persistence ----------
    def _load_salt(self) -> str:
        try:
            if self.salt_file.exists():
                return self.salt_file.read_text(encoding="utf-8").strip()
            self.salt_file.parent.mkdir(parents=True, exist_ok=True)
            s = secrets.token_hex(16)
            tmp = self.salt_file.with_name(
                f".{self.salt_file.name}.{os.getpid()}.{threading.get_ident()}.{secrets.token_hex(4)}.tmp"
            )
            try:
                fd = os.open(
                    tmp,
                    os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0),
                    0o600,
                )
                try:
                    os.write(fd, s.encode("utf-8"))
                    try: os.fsync(fd)
                    except OSError: pass
                finally:
                    os.close(fd)
                try: os.chmod(tmp, 0o600)
                except OSError: pass
                os.replace(tmp, self.salt_file)
            finally:
                if tmp.exists():
                    try: tmp.unlink()
                    except OSError: pass
            return s
        except Exception:
            return secrets.token_hex(16)

    def _load(self):
        now = int(time.time())
        for path in (self.events_file.with_suffix(".jsonl.1"), self.events_file):
            try:
                if not path.exists() or (path != self.events_file and path.stat().st_mtime <= now - 3600):
                    continue
                with path.open(encoding="utf-8") as f:
                    for line in f:
                        try:
                            ev = json.loads(line)
                            if not isinstance(ev, dict): continue
                            if path == self.events_file: self._events.append(ev)
                            if type(ev.get("ts")) is int and now - 3600 < ev["ts"] <= now:
                                self._record_work(ev)
                        except ValueError:
                            continue
            except OSError:
                continue
        try:
            if self.loss_file.exists():
                d = json.loads(self.loss_file.read_text(encoding="utf-8"))
                if isinstance(d, dict):
                    self.rounds = list(d.get("rounds", []))[-20000:]
                    for p in d.get("pools", [])[-2000:]: self.pools.append(p)
                    self._load_pending_rounds(d)
                    self._sanitize_solo_history(list(d.get("pools", [])[-2000:]))
        except Exception: pass

    def _sanitize_solo_history(self, raw_pools: list) -> None:
        if not raw_pools:
            return

        def pool_n(p):
            n = p.get("n")
            return int(n) if type(n) is int and n > 0 else 1

        raw_counts = {}
        aggs = {}
        for p in raw_pools:
            if not isinstance(p, dict):
                continue
            rnd = p.get("round")
            if type(rnd) is not int:
                continue
            raw_counts[rnd] = raw_counts.get(rnd, 0) + 1
            if pool_n(p) < 2:
                continue
            loss = self._valid_loss(p.get("loss"))
            if loss is None:
                continue
            tok = self._valid_tokens(p.get("tokens"))
            lmin = self._valid_loss(p.get("lossMin"))
            lmax = self._valid_loss(p.get("lossMax"))
            lmin = lmin if lmin is not None else loss
            lmax = lmax if lmax is not None else loss
            a = aggs.setdefault(rnd, {
                "pools": 0, "deltas": 0, "tokens": 0, "loss_sum": 0.0,
                "loss_min": float("inf"), "loss_max": float("-inf"),
            })
            a["pools"] += 1
            a["deltas"] += pool_n(p)
            a["tokens"] += tok
            a["loss_sum"] += loss * tok
            a["loss_min"] = min(a["loss_min"], lmin)
            a["loss_max"] = max(a["loss_max"], lmax)
        self.pools = collections.deque(
            [p for p in raw_pools if isinstance(p, dict) and pool_n(p) >= 2], maxlen=2000
        )
        for row in self.rounds:
            if not isinstance(row, dict):
                continue
            rnd = row.get("round")
            if type(rnd) is not int or rnd not in aggs:
                continue
            if row.get("pools") != raw_counts.get(rnd):
                continue
            a = aggs[rnd]
            if a["tokens"] <= 0:
                continue
            row["loss"] = round(a["loss_sum"] / a["tokens"], 5)
            row["lossMin"] = round(a["loss_min"], 5)
            row["lossMax"] = round(a["loss_max"], 5)
            row["pools"] = a["pools"]
            row["deltas"] = a["deltas"]
            row["tokens"] = a["tokens"]
        for rnd, acc in list(self._pending_rounds.items()):
            if rnd not in raw_counts or acc.get("pools") != raw_counts[rnd]:
                continue
            a = aggs.get(rnd)
            if a and a["tokens"] > 0:
                acc["pools"] = a["pools"]
                acc["deltas"] = a["deltas"]
                acc["tokens"] = a["tokens"]
                acc["loss_sum"] = a["loss_sum"]
                acc["loss_min"] = a["loss_min"]
                acc["loss_max"] = a["loss_max"]
            else:
                acc["pools"] = 0
                acc["deltas"] = 0
                acc["tokens"] = 0
                acc["loss_sum"] = 0.0
                acc["loss_min"] = float("inf")
                acc["loss_max"] = float("-inf")

    @staticmethod
    def _valid_loss(val) -> float | None:
        if val is None or isinstance(val, bool):
            return None
        try:
            lf = float(val)
        except (TypeError, ValueError):
            return None
        if math.isfinite(lf) and 0.0 < lf < 1e6:
            return lf
        return None

    @staticmethod
    def _valid_tokens(val) -> int:
        if val is None or isinstance(val, bool):
            return 1
        try:
            t = int(val)
        except (TypeError, ValueError):
            return 1
        return max(1, t)

    @staticmethod
    def _pool_hash(pool_id) -> str:
        if pool_id is None:
            return ""
        raw = str(pool_id).strip()
        if not raw:
            return ""
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]

    @staticmethod
    def _new_round_acc() -> dict:
        return {
            "pools": 0,
            "deltas": 0,
            "tokens": 0,
            "loss_sum": 0.0,
            "loss_min": float("inf"),
            "loss_max": float("-inf"),
            "pool_hashes": collections.deque(maxlen=_MAX_PENDING_POOL_IDS),
            "pool_hash_set": set(),
        }

    @staticmethod
    def _remember_pool_hash(acc: dict, ph: str) -> None:
        if not ph or ph in acc["pool_hash_set"]:
            return
        q = acc["pool_hashes"]
        if len(q) == q.maxlen:
            acc["pool_hash_set"].discard(q.popleft())
        q.append(ph)
        acc["pool_hash_set"].add(ph)

    def _trim_pending_rounds(self) -> None:
        while len(self._pending_rounds) > _MAX_PENDING_ROUNDS:
            del self._pending_rounds[next(iter(self._pending_rounds))]

    def _serialize_pending_rounds(self) -> dict:
        out = {}
        for rnd, acc in self._pending_rounds.items():
            if (acc["pools"] <= 0 or acc["deltas"] <= 0 or acc["tokens"] <= 0
                    or not math.isfinite(acc["loss_sum"])
                    or not math.isfinite(acc["loss_min"])
                    or not math.isfinite(acc["loss_max"])):
                continue
            entry = {
                "pools": int(acc["pools"]),
                "deltas": int(acc["deltas"]),
                "tokens": int(acc["tokens"]),
                "lossSum": float(acc["loss_sum"]),
                "lossMin": float(acc["loss_min"]),
                "lossMax": float(acc["loss_max"]),
            }
            if acc["pool_hashes"]:
                entry["poolHashes"] = list(acc["pool_hashes"])
            out[str(rnd)] = entry
        return out

    def _load_pending_rounds(self, data: dict) -> None:
        self._pending_rounds = {}
        raw = data.get("pendingRounds")
        if isinstance(raw, dict):
            for k, item in raw.items():
                if not isinstance(item, dict):
                    continue
                if any(isinstance(item.get(f), bool)
                       for f in ("pools", "deltas", "tokens", "lossSum", "lossMin", "lossMax")):
                    continue
                try:
                    rnd = int(k)
                    pools = int(item.get("pools", 0))
                    deltas = int(item.get("deltas", 0))
                    tokens = int(item.get("tokens", 0))
                    loss_sum = float(item.get("lossSum"))
                    loss_min = float(item.get("lossMin"))
                    loss_max = float(item.get("lossMax"))
                except (TypeError, ValueError):
                    continue
                if (pools <= 0 or deltas < pools or tokens <= 0
                        or not (math.isfinite(loss_sum) and 0.0 < loss_sum / tokens < 1e6)
                        or not (math.isfinite(loss_min) and 0.0 < loss_min < 1e6)
                        or not (math.isfinite(loss_max) and 0.0 < loss_max < 1e6)
                        or loss_min > loss_max):
                    continue
                acc = self._new_round_acc()
                acc["pools"] = pools
                acc["deltas"] = deltas
                acc["tokens"] = tokens
                acc["loss_sum"] = loss_sum
                acc["loss_min"] = loss_min
                acc["loss_max"] = loss_max
                raw_hashes = item.get("poolHashes")
                if isinstance(raw_hashes, list):
                    for ph in raw_hashes[-_MAX_PENDING_POOL_IDS:]:
                        if isinstance(ph, str):
                            clean = ph.strip()[:64]
                            if clean:
                                self._remember_pool_hash(acc, clean)
                self._pending_rounds[rnd] = acc
            self._trim_pending_rounds()
            return

        # Legacy loss_history.json (written before pendingRounds existed): reconstruct any
        # still-open round(s) from self.pools so an upgrade restart mid-round keeps them.
        finished = {r["round"] for r in self.rounds
                    if isinstance(r, dict) and type(r.get("round")) is int}
        last_finished = max(finished) if finished else None
        for p in self.pools:
            if not isinstance(p, dict):
                continue
            prnd = p.get("round")
            if type(prnd) is not int or prnd in finished:
                continue
            if last_finished is not None and prnd <= last_finished:
                continue
            loss = self._valid_loss(p.get("loss"))
            if loss is None:
                continue
            tok_raw = p.get("tokens")
            if isinstance(tok_raw, bool) or not isinstance(tok_raw, (int, float)) or not math.isfinite(tok_raw):
                continue
            tok = max(1, int(tok_raw))
            n_raw = p.get("n")
            n = int(n_raw) if (type(n_raw) is int and n_raw > 0) else 1
            lmin = self._valid_loss(p.get("lossMin"))
            lmax = self._valid_loss(p.get("lossMax"))
            lmin = lmin if lmin is not None else loss
            lmax = lmax if lmax is not None else loss
            acc = self._pending_rounds.get(prnd)
            if acc is None:
                acc = self._new_round_acc()
                self._pending_rounds[prnd] = acc
            acc["pools"] += 1
            acc["deltas"] += n
            acc["tokens"] += tok
            acc["loss_sum"] += loss * tok
            acc["loss_min"] = min(acc["loss_min"], lmin)
            acc["loss_max"] = max(acc["loss_max"], lmax)
        self._trim_pending_rounds()

    @staticmethod
    def _atomic_write(path: Path, text: str):
        tmp = path.with_name(
            f".{path.name}.{os.getpid()}.{threading.get_ident()}.{secrets.token_hex(4)}.tmp"
        )
        try:
            tmp.write_text(text, encoding="utf-8")
            os.replace(tmp, path)
        except BaseException:
            try:
                tmp.unlink()
            except OSError:
                pass
            raise

    # ---------- identity ----------
    def who(self, client_key_or_uuid, username: str = None) -> str:
        """Public name for an account. Accepts 'user:<uuid>[:dev:x]' or a bare uuid."""
        s = str(client_key_or_uuid or "")
        if s.startswith("user:"):
            s = s[5:].split(":dev:", 1)[0]
        if not s or s.startswith("ip:"):
            return "anonymous"
        if self.show_usernames:
            try: username = username or (self.resolver(s) if self.resolver else None)
            except Exception: username = None
            if username: return _scrub(username, 24)
        return "user-" + hashlib.sha256((self._salt + s).encode()).hexdigest()[:6]

    # ---------- trailing hour of volunteer work ----------
    def _record_work(self, ev):
        kind = ev.get("type")
        if kind not in ("submission", "pool_passed"): return
        ts = ev["ts"]
        if len(self._work) >= 3600 and ts not in self._work:
            self._work = {s: v for s, v in self._work.items() if ts - 3600 < s <= ts}
        counts = self._work.setdefault(ts, [0, 0])
        i = 0 if kind == "submission" else 1
        value = ev.get("workIds")
        # A pre-upgrade event without a count makes that metric unknown until
        # it leaves the window. Never silently turn a partial hour into zero.
        if type(value) is not int or value <= 0:
            counts[i] = None
        elif counts[i] is not None:
            counts[i] += value

    def hourly_throughput(self):
        """Counts by arrival and by pool verdict, both over (now-3600, now]."""
        with self._lock:
            now = int(time.time())
            rows = [v for s, v in self._work.items() if now - 3600 < s <= now]
            def total(i):
                if any(v[i] is None for v in rows): return None
                return sum(v[i] for v in rows)
            return {"asOf": now, "windowSeconds": 3600,
                    "submittedTokens": total(0), "checkedTokens": total(1)}

    # ---------- events ----------
    def event(self, etype: str, **fields):
        try:
            ev = {"t": _now_iso(), "ts": int(time.time()), "type": str(etype)[:32]}
            for k, v in fields.items():
                if _is_bad_key(k): continue
                if k == "workIds" and (type(v) is not int or v <= 0): continue
                if isinstance(v, bool) or v is None: ev[k] = v
                elif isinstance(v, int): ev[k] = v
                elif isinstance(v, float): ev[k] = round(v, 5) if v == v and abs(v) != float("inf") else None
                else: ev[k] = _scrub(v)
            line = json.dumps(ev, ensure_ascii=False)
            with self._lock:
                self._events.append(ev)
                self._record_work(ev)
                try:
                    if self.events_file.exists() and self.events_file.stat().st_size > self.rotate_bytes:
                        os.replace(self.events_file, self.events_file.with_suffix(".jsonl.1"))
                    with open(self.events_file, "a", encoding="utf-8") as f: f.write(line + "\n")
                except Exception: pass
        except Exception:
            pass   # logging must NEVER break training

    def tail(self, limit: int = 200, etype: str = "", since: int = 0) -> list:
        limit = max(1, min(int(limit or 200), 2000))
        with self._lock:
            ev = [e for e in self._events
                  if (not etype or e.get("type") == etype) and e.get("ts", 0) > since]
        return ev[-limit:]

    # ---------- loss history ----------
    def note_pool_losses(self, rnd: int, pool_id: str, samples: list, step: int):
        """samples = [(loss, tokens), ...] of the deltas that SURVIVED the cross-check in one pool."""
        if not samples:
            return
        good = []
        for l, t in samples:
            lf = self._valid_loss(l)
            if lf is not None:
                good.append((lf, self._valid_tokens(t)))
        if not good:
            return
        if len(good) < 2:
            # Solo/power tasks are not cohort-cross-checked; keep them out of public loss stats.
            return
        rnd_key = int(rnd)
        pid_hash = self._pool_hash(pool_id)
        tok = sum(t for _, t in good)
        loss_sum = sum(l * t for l, t in good)
        mean = loss_sum / tok
        lmin = min(l for l, _ in good)
        lmax = max(l for l, _ in good)
        with self._lock:
            acc = self._pending_rounds.get(rnd_key)
            if pid_hash and acc is not None and pid_hash in acc["pool_hash_set"]:
                return
            if acc is None:
                acc = self._new_round_acc()
                self._pending_rounds[rnd_key] = acc
                self._trim_pending_rounds()
            acc["pools"] += 1
            acc["deltas"] += len(good)
            acc["tokens"] += tok
            acc["loss_sum"] += loss_sum
            acc["loss_min"] = min(acc["loss_min"], lmin)
            acc["loss_max"] = max(acc["loss_max"], lmax)
            if pid_hash:
                self._remember_pool_hash(acc, pid_hash)
            self.pools.append({"t": _now_iso(), "ts": int(time.time()), "round": rnd_key, "step": step,
                               "loss": round(mean, 5), "n": len(good), "tokens": tok})

    def end_round(self, rnd: int, step: int, applied: bool, tokens_total: int = 0,
                  heldout=None, extra: dict = None):
        rnd_key = int(rnd)
        with self._lock:
            acc = self._pending_rounds.pop(rnd_key, None)
            for stale in [k for k in self._pending_rounds if k < rnd_key]:
                del self._pending_rounds[stale]
            row = {"t": _now_iso(), "ts": int(time.time()), "round": rnd_key, "step": step, "applied": bool(applied)}
            has_samples = bool(acc and acc["deltas"] > 0 and acc["tokens"] > 0)
            if has_samples:
                tok = acc["tokens"]
                row["loss"] = round(acc["loss_sum"] / tok, 5)
                row["lossMin"] = round(acc["loss_min"], 5)
                row["lossMax"] = round(acc["loss_max"], 5)
                row["pools"] = acc["pools"]
                row["deltas"] = acc["deltas"]
                row["tokens"] = tok
            if heldout is not None: row["heldoutLoss"] = round(float(heldout), 5)
            if extra: row.update(extra)
            if has_samples or applied:
                self.rounds.append(row)
                self.rounds = self.rounds[-20000:]
            return row

    # ---------- static export (for the website / HF) ----------
    def export_static(self):
        try:
            with self._lock:
                ev = list(self._events)[-1000:]
                loss = {"updatedAt": _now_iso(), "rounds": list(self.rounds), "pools": list(self.pools),
                        "pendingRounds": self._serialize_pending_rounds()}
            self._atomic_write(self.public_file, json.dumps({"updatedAt": _now_iso(), "events": ev},
                                                            ensure_ascii=False))
            self._atomic_write(self.loss_file, json.dumps(loss, ensure_ascii=False))
        except Exception:
            pass

    def hf_operations(self, temp_dir, CommitOperationAdd) -> list:
        """Copies the static files into temp_dir and returns CommitOperationAdd ops for HF."""
        ops = []
        try:
            for src in (self.public_file, self.loss_file):
                if src.exists():
                    dst = Path(temp_dir) / src.name
                    dst.write_bytes(src.read_bytes())
                    ops.append(CommitOperationAdd(path_in_repo=src.name, path_or_fileobj=str(dst)))
        except Exception:
            pass
        return ops


PUB = PublicLog(home())   # the server's state directory (crowdgpt_server.paths, server.BASE_DIR)
