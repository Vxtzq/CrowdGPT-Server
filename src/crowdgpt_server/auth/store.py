"""Account storage: users.json, its sessions and password hashing.

users.json keeps a SHA-256 of each session token, never the token itself, so a copy of the file (a
backup, a support dump) can't be used to sign in. Tokens are 256-bit random, so a plain hash is
enough. Files written by older servers hold tokens in clear; load() converts them.
"""
import hashlib
import json
import logging
import os
import re
import secrets
import threading
from pathlib import Path

log = logging.getLogger(__name__)

# New hashes use OWASP's figure for PBKDF2-HMAC-SHA256. Accounts saved before the count was stored
# used 100k and are rehashed at the current count on their next successful login.
PBKDF2_ITERATIONS = 600000
LEGACY_PBKDF2_ITERATIONS = 100000
PASSWORD_MIN_LEN = 8

_SESSION_KEY = re.compile(r"[0-9a-f]{64}")


def hash_password(password: str, salt: str, iterations: int = LEGACY_PBKDF2_ITERATIONS) -> str:
    return hashlib.pbkdf2_hmac('sha256', password.encode('utf-8'), salt.encode('utf-8'), iterations).hex()


def generate_token() -> str:
    return secrets.token_urlsafe(32)


def session_key(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def write_json_atomic(path: Path, obj) -> None:
    """Write to a temp file, fsync, then rename, so a crash mid-write never leaves a truncated file."""
    tmp = path.with_suffix(path.suffix + '.tmp')
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=2); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def _hash_stored_sessions(db: dict) -> int:
    """Replace tokens saved in clear by an older server with their hash. Returns how many changed."""
    tokens = db.get("tokens") or {}
    legacy = sum(1 for k in tokens if not _SESSION_KEY.fullmatch(k))
    if legacy:
        db["tokens"] = {(k if _SESSION_KEY.fullmatch(k) else session_key(k)): owner for k, owner in tokens.items()}
    return legacy


def trust_score(stats: dict) -> float:
    contributions = stats.get("contributions", 0)
    flags = stats.get("byzantine_flags", 0)
    base = min(1.0, 0.5 + (contributions / 200.0))
    penalty = min(0.5, flags * 0.1)
    return round(max(0.0, base - penalty), 2)


class UserStore:
    """users.json in memory. Hold ``lock`` while reading or changing ``db``.

    ``db`` is replaced as a whole by load() and commit(), so keep a reference to the store, not to
    ``db``."""

    def __init__(self, path: Path, sessions_per_account: int = 50):
        self.path = path
        self.sessions_per_account = sessions_per_account   # 0 = no cap
        self.db = {"users": {}, "tokens": {}}
        self.lock = threading.Lock()

    def load(self) -> None:
        """Raises on an unreadable users.json: starting with an empty DB would overwrite every account on the next save."""
        if not self.path.exists():
            return
        with open(self.path, 'r', encoding='utf-8') as f:
            self.db = json.load(f)
        log.info(f"👥 Loaded {len(self.db['users'])} users from disk")
        converted = _hash_stored_sessions(self.db)
        if converted:
            self.save()
            log.info(f"🔒 Stored {converted} sessions as hashes")

    def save(self) -> None:
        try: write_json_atomic(self.path, self.db)
        except Exception as e: log.error(f"❌ saving {self.path.name}: {e}")

    def commit(self, db: dict) -> None:
        """Write ``db`` to disk, then make it current. On a failed write the old db stays and the error propagates."""
        write_json_atomic(self.path, db)
        self.db = db

    def replace_user(self, user_uuid: str, user: dict, *, tokens=None) -> None:
        """Save one account (and, if given, the whole session table) as a single commit. Hold the lock."""
        updated = {**self.db, "users": {**self.db["users"], user_uuid: user}}
        if tokens is not None:
            updated["tokens"] = tokens
        self.commit(updated)

    def global_rank(self, user_uuid: str) -> int:
        """1-based rank by total tokens, 0 for an unknown account. Takes the lock."""
        with self.lock:
            ranked = sorted(self.db["users"].values(), key=lambda u: u["stats"].get("totalTokens", 0), reverse=True)
        return next((i + 1 for i, u in enumerate(ranked) if u["uuid"] == user_uuid), 0)

    def session_owner(self, token: str):
        return self.db["tokens"].get(session_key(token)) if token else None

    def add_session(self, token: str, user_uuid: str) -> None:
        """Store a new session and drop the account's oldest ones past the cap. Hold the lock.
        db["tokens"] keeps insertion order (json keeps it too), so the first keys are the oldest."""
        tokens = self.db["tokens"]
        tokens[session_key(token)] = user_uuid
        if self.sessions_per_account > 0:
            mine = [k for k, owner in tokens.items() if owner == user_uuid]
            for k in mine[:max(0, len(mine) - self.sessions_per_account)]:
                del tokens[k]
