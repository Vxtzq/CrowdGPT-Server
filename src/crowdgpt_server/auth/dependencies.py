"""What the auth routes, and any other route, can ask FastAPI for.

The app owns its services: it puts them on ``app.state`` at startup (see server.py), and handlers
reach them with ``Depends``. A test builds its own app with its own services, or swaps one with
``app.dependency_overrides``.
"""
from typing import Annotated, Optional

from fastapi import Depends, Request

from crowdgpt_server.bans import is_user_banned
from crowdgpt_server.client_ip import get_client_ip
from crowdgpt_server.auth.service import AuthLimits, ResetMail
from crowdgpt_server.auth.store import UserStore


def get_users(request: Request) -> UserStore:
    return request.app.state.users


def get_reset_mail(request: Request) -> Optional[ResetMail]:
    """None when password recovery is not configured."""
    return request.app.state.reset_mail


def get_auth_limits(request: Request) -> AuthLimits:
    return request.app.state.auth_limits


Users = Annotated[UserStore, Depends(get_users)]
ClientIP = Annotated[str, Depends(get_client_ip)]


def session_token(request: Request) -> str:
    auth_header = request.headers.get("authorization") or ""
    return auth_header[7:].strip() if auth_header.startswith("Bearer ") else ""


def get_current_user(request: Request, users: Users) -> Optional[dict]:
    """The signed-in account, or None (no token, unknown token, or a banned account)."""
    token = session_token(request)
    if not token: return None
    with users.lock:
        user_uuid = users.session_owner(token)
        if not user_uuid: return None
        if is_user_banned(user_uuid): return None
        return users.db["users"].get(user_uuid)


CurrentUser = Annotated[Optional[dict], Depends(get_current_user)]
