"""Banned accounts and clients.

``until`` is a Unix time, or 0/None for a permanent ban. Expired entries are dropped when checked and
by expire(), which the cleanup loop calls.
"""
import time
from typing import Dict

banned_users: Dict[str, dict] = {}        # user uuid -> {"username", "reason", "bannedAt", "until", "ips"}
banned_client_keys: Dict[str, float] = {}  # client key -> until


def is_user_banned(user_uuid: str) -> bool:
    b = banned_users.get(user_uuid)
    if not b: return False
    exp = b.get("until", 0)
    if exp and time.time() > exp:
        banned_users.pop(user_uuid, None); return False
    return True


def is_client_banned(client_key: str) -> bool:
    if client_key not in banned_client_keys: return False
    exp = banned_client_keys[client_key]
    if exp and time.time() > exp:
        banned_client_keys.pop(client_key, None); return False
    return True


def expire(now: float) -> None:
    for k in list(banned_client_keys.keys()):
        if banned_client_keys[k] and banned_client_keys[k] < now: del banned_client_keys[k]
    for k, ban in list(banned_users.items()):
        if ban.get("until") and ban["until"] < now: banned_users.pop(k, None)
