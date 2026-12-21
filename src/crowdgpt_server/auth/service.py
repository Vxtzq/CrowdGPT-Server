"""Account work behind the auth routes: registration, login, password recovery and logout.

Every function takes the UserStore it works on. The slow ones (PBKDF2, the users.json rewrite) are
called from a worker thread, never on the event loop.
"""
import hashlib
import logging
import secrets
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Dict, Optional

from fastapi import HTTPException

from crowdgpt_server.bans import is_user_banned
from crowdgpt_server.password_recovery import RESET_SECONDS, mailbox
from crowdgpt_server.auth.store import (
    LEGACY_PBKDF2_ITERATIONS, PASSWORD_MIN_LEN, PBKDF2_ITERATIONS, UserStore, generate_token, hash_password,
    session_key)

log = logging.getLogger(__name__)

# TODO: Should be replaced with a more comprehensive dictionary
BAD_WORDS = ["fuck", "shit", "ass", "bitch", "dick", "cock", "pussy", "cunt", "bastard", "damn", "piss", "crap", "twat",
    "nigger", "nigga", "faggot", "fag", "retard", "tranny", "whore", "slut", "rape", "pedo", "nazi", "hitler",
    "porn", "xxx", "hentai", "admin", "administrator", "root", "system", "moderator", "mod", "staff", "official"]

_UNKNOWN_USER_SALT = secrets.token_hex(16)


def contains_bad_word(text: str) -> bool:
    if not text: return False
    lower = text.lower()
    normalized = lower.translate(str.maketrans("013@$", "oieas"))
    for word in BAD_WORDS:
        if word in lower or word in normalized: return True
    return any(c in text for c in ['\n', '\r', '\t'])


class AttemptWindow:
    """Sliding-window limit per IP: at most ``limit`` attempts in ``window_s`` seconds."""

    def __init__(self, limit: int, window_s: int):
        self.limit, self.window_s = limit, window_s
        self.attempts: Dict[str, list] = {}
        self._lock = threading.Lock()

    def allow(self, ip: str, now: Optional[float] = None) -> bool:
        now = time.time() if now is None else now
        with self._lock:
            arr = [t for t in self.attempts.get(ip, []) if now - t < self.window_s]
            if len(arr) >= self.limit:
                self.attempts[ip] = arr
                return False
            arr.append(now)
            self.attempts[ip] = arr
            return True

    def prune(self, now: Optional[float] = None) -> None:
        """Drop attempts that fell out of the window, so memory stays bounded."""
        now = time.time() if now is None else now
        with self._lock:
            for ip in list(self.attempts):
                kept = [t for t in self.attempts[ip] if now - t < self.window_s]
                if kept: self.attempts[ip] = kept
                else: del self.attempts[ip]


class AuthLimits:
    def __init__(self):
        self.register = AttemptWindow(3, 3600)
        self.login = AttemptWindow(20, 600)
        self.reset_requests = AttemptWindow(5, 3600)
        self.reset_attempts = AttemptWindow(10, 900)

    def prune(self, now: Optional[float] = None) -> None:
        for w in (self.register, self.login, self.reset_requests, self.reset_attempts):
            w.prune(now)


class ResetMail:
    """Sends reset links on its own threads. Mail delivery must neither occupy the coordinator's request
    workers nor queue without bound, so at most ``slots`` jobs wait at a time."""

    def __init__(self, mailer, executor: Optional[ThreadPoolExecutor] = None, slots: int = 4):
        self.mailer = mailer
        self.executor = executor or ThreadPoolExecutor(max_workers=2, thread_name_prefix="crowd-reset-mail")
        self.slots = threading.BoundedSemaphore(slots)

    def submit(self, users: UserStore, email: str) -> bool:
        """Queue a reset link for ``email``. False when the queue is full; RuntimeError once shut down."""
        if not self.slots.acquire(blocking=False):
            return False
        try:
            future = self.executor.submit(deliver_reset_link, users, self.mailer, email)
        except RuntimeError:
            self.slots.release()
            raise
        future.add_done_callback(self._finished)
        return True

    def _finished(self, future):
        self.slots.release()
        if not future.cancelled() and (error := future.exception()) is not None:
            log.error("Password reset job failed (%s)", type(error).__name__)


def register_user(users: UserStore, data: dict):
    username = data.get("username", "").strip(); email = data.get("email", "").strip()
    password = data.get("password", "")
    if not username or not (3 <= len(username) <= 20): raise HTTPException(400, "Username 3-20 chars")
    if not username.replace("_", "").replace("-", "").isalnum(): raise HTTPException(400, "Invalid chars")
    if contains_bad_word(username): raise HTTPException(400, "Prohibited words")
    if not email or "@" not in email: raise HTTPException(400, "Invalid email")
    if not password or len(password) < PASSWORD_MIN_LEN: raise HTTPException(400, "Password too short")
    salt = secrets.token_hex(16); password_hash = hash_password(password, salt, PBKDF2_ITERATIONS)
    with users.lock:
        for u in users.db["users"].values():
            if u["username_lower"] == username.lower():
                if is_user_banned(u["uuid"]): raise HTTPException(403, "Username belongs to a suspended account")
                raise HTTPException(400, "Username taken")
            if u.get("email", "").lower() == email.lower(): raise HTTPException(400, "Email registered")
        user_uuid = str(uuid.uuid4()); token = generate_token()
        users.db["users"][user_uuid] = {
            "uuid": user_uuid, "username": username, "username_lower": username.lower(),
            "email": email, "password_hash": password_hash, "salt": salt,
            "pbkdf2_iterations": PBKDF2_ITERATIONS,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "stats": {"contributions": 0, "totalTokens": 0, "totalSteps": 0, "byzantine_flags": 0}}
        users.add_session(token, user_uuid)
        users.save()
        log.info(f"✅ Registered {username}")
    return {"token": token, "uuid": user_uuid, "username": username}


def login_user(users: UserStore, data: dict):
    username = data.get("username", "").strip(); password = data.get("password", "")
    with users.lock:
        user = next((u for u in users.db["users"].values() if u["username_lower"] == username.lower()), None)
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
    with users.lock:
        # A reset may have changed the credentials while PBKDF2 ran outside the lock.
        user = users.db["users"].get(user_uuid)
        if not user or (user["salt"], user["password_hash"]) != (salt, password_hash):
            raise HTTPException(401, "Invalid credentials")
        # Checked after the password, so only the owner learns the account is suspended.
        if is_user_banned(user_uuid): raise HTTPException(403, "Account suspended")
        if upgraded:
            user["password_hash"], user["pbkdf2_iterations"] = upgraded, PBKDF2_ITERATIONS
        token = generate_token(); users.add_session(token, user_uuid); users.save()
        log.info(f"✅ Login {username}")
    return {"token": token, "uuid": user_uuid, "username": user["username"]}


def _live_reset(user):
    reset = user.get("password_reset")
    return reset if reset and reset["expires_at"] > time.time() else None


def deliver_reset_link(users: UserStore, mailer, email):
    with users.lock:
        matches = [(uid, user) for uid, user in users.db["users"].items()
                   if str(user.get("email", "")).lower() == email]
        if len(matches) != 1:
            return
        uid, user = matches[0]
        if is_user_banned(uid) or _live_reset(user):
            return
        recipient = mailbox(user.get("email"))
        if recipient is None:
            return
        token = generate_token()
        reset = {"digest": hashlib.sha256(token.encode("ascii")).hexdigest(),
                 "expires_at": time.time() + RESET_SECONDS}
        users.replace_user(uid, {**user, "password_reset": reset})
    try:
        mailer.send(recipient, token)
    except (OSError, ValueError) as exc:
        # SMTP exceptions may contain the destination address. Log only the error type.
        log.warning("Password reset mail failed (%s)", type(exc).__name__)
        with users.lock:
            current = users.db["users"].get(uid)
            if current and current.get("password_reset") == reset:
                updated = dict(current)
                del updated["password_reset"]
                users.replace_user(uid, updated)


def confirm_password_reset(users: UserStore, token, password):
    digest = hashlib.sha256(token.encode("ascii")).hexdigest()
    now = time.time()
    with users.lock:
        uid = next((uid for uid, user in users.db["users"].items()
                    if (reset := user.get("password_reset")) and reset["expires_at"] > now
                    and secrets.compare_digest(reset["digest"], digest)), None)
        if uid is None or is_user_banned(uid):
            raise HTTPException(400, "Invalid or expired reset link")
    salt = secrets.token_hex(16)
    try:
        password_hash = hash_password(password, salt, PBKDF2_ITERATIONS)
    except UnicodeEncodeError:
        raise HTTPException(400, "Invalid password") from None
    with users.lock:
        user = users.db["users"].get(uid)
        reset = _live_reset(user) if user else None
        if not reset or not secrets.compare_digest(reset["digest"], digest) or is_user_banned(uid):
            raise HTTPException(400, "Invalid or expired reset link")
        updated = {**user, "salt": salt, "password_hash": password_hash, "pbkdf2_iterations": PBKDF2_ITERATIONS}
        del updated["password_reset"]
        tokens = {value: owner for value, owner in users.db["tokens"].items() if owner != uid}
        try:
            users.replace_user(uid, updated, tokens=tokens)
        except OSError:
            log.error("Could not save password reset")
            raise HTTPException(503, "Could not save new password; try again") from None
    return {"status": "reset"}


def end_sessions(users: UserStore, token: str, others: bool):
    with users.lock:
        key = session_key(token) if token else ""
        uid = users.db["tokens"].get(key)
        if not uid or uid not in users.db["users"]: raise HTTPException(401, "Invalid or expired token")
        tokens = {k: owner for k, owner in users.db["tokens"].items()
                  if (k == key or owner != uid if others else k != key)}
        ended = len(users.db["tokens"]) - len(tokens)
        try: users.replace_user(uid, users.db["users"][uid], tokens=tokens)
        except OSError:
            log.error("Could not end sessions")
            raise HTTPException(503, "Could not log out; try again") from None
    return {"status": "ok", "ended": ended}
