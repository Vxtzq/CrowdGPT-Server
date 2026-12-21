"""/auth routes: register, login, me, logout, and password recovery."""
import json
import logging
import re
from typing import Annotated, Optional

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import HTMLResponse
from starlette.concurrency import run_in_threadpool
from starlette.requests import ClientDisconnect

from crowdgpt_server.password_recovery import RESET_PATH, mailbox, recovery_page
from crowdgpt_server.auth import service
from crowdgpt_server.auth.dependencies import (
    ClientIP, CurrentUser, Users, get_auth_limits, get_reset_mail, session_token)
from crowdgpt_server.auth.service import AuthLimits, ResetMail
from crowdgpt_server.auth.store import PASSWORD_MIN_LEN, trust_score

log = logging.getLogger(__name__)
router = APIRouter()

Limits = Annotated[AuthLimits, Depends(get_auth_limits)]
Mail = Annotated[Optional[ResetMail], Depends(get_reset_mail)]


async def _read_json(request: Request):
    try: return await request.json()
    except ClientDisconnect: raise HTTPException(499, "Client disconnected")
    except Exception: raise HTTPException(400, "Invalid JSON")


async def _read_small_json(request: Request):
    content_type = request.headers.get("content-type", "").partition(";")[0].strip().lower()
    if content_type != "application/json":
        raise HTTPException(415, "Expected application/json")
    body = bytearray()
    try:
        async for chunk in request.stream():
            if len(body) + len(chunk) > 4096:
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


@router.post("/auth/register")
async def register(request: Request, users: Users, limits: Limits, client_ip: ClientIP):
    if not limits.register.allow(client_ip):
        log.warning(f"🚫 Rate-limited registration from {client_ip}")
        raise HTTPException(429, "Too many registrations from this IP; try again later")
    data = await _read_json(request)
    # Password hashing and the users.json rewrite are slow; keep them off the event loop.
    return await run_in_threadpool(service.register_user, users, data)


@router.post("/auth/login")
async def auth_login(request: Request, users: Users, limits: Limits, client_ip: ClientIP):
    if not limits.login.allow(client_ip):
        log.warning(f"🚫 Rate-limited login from {client_ip}")
        raise HTTPException(429, "Too many login attempts; try again later")
    data = await _read_json(request)
    return await run_in_threadpool(service.login_user, users, data)


@router.get(RESET_PATH, response_class=HTMLResponse)
def auth_recovery_page(mail: Mail):
    return recovery_page(True, mail_enabled=mail is not None, min_length=PASSWORD_MIN_LEN)


@router.post("/auth/forgot-password", status_code=202)
async def auth_forgot_password(request: Request, users: Users, limits: Limits, mail: Mail, client_ip: ClientIP):
    if mail is None:
        raise HTTPException(503, "Password recovery is unavailable")
    if not limits.reset_requests.allow(client_ip):
        raise HTTPException(429, "Too many recovery requests; try again later")
    data = await _read_small_json(request)
    email = data.get("email")
    if not isinstance(email, str) or mailbox(email.strip()) is None:
        raise HTTPException(400, "Invalid email address")
    # Queue the same work before any account lookup, so mail and disk I/O do not affect the response.
    try:
        queued = mail.submit(users, email.strip().lower())
    except RuntimeError:
        raise HTTPException(503, "Password recovery is unavailable") from None
    if not queued:
        raise HTTPException(503, "Password recovery is busy; try again shortly")
    return {"status": "accepted"}


@router.post(RESET_PATH)
async def auth_reset_password(request: Request, users: Users, limits: Limits, client_ip: ClientIP):
    if not limits.reset_attempts.allow(client_ip):
        raise HTTPException(429, "Too many recovery attempts; try again later")
    data = await _read_small_json(request)
    token, password = data.get("token"), data.get("password")
    if not isinstance(token, str) or not re.fullmatch(r"[A-Za-z0-9_-]{43}", token):
        raise HTTPException(400, "Invalid or expired reset link")
    if not isinstance(password, str) or not PASSWORD_MIN_LEN <= len(password) <= 128:
        raise HTTPException(400, f"Password must be {PASSWORD_MIN_LEN}-128 characters")
    return await run_in_threadpool(service.confirm_password_reset, users, token, password)


@router.get("/auth/me")
def auth_me(user: CurrentUser, users: Users):
    if not user: raise HTTPException(401, "Invalid or expired token")
    return {"uuid": user["uuid"], "username": user["username"], "email": user.get("email"),
            "stats": user["stats"], "trustScore": trust_score(user["stats"]),
            "globalRank": users.global_rank(user["uuid"])}


@router.post("/auth/logout")
async def auth_logout(request: Request, users: Users):
    """End this session, or with {"others": true} every other session of the account (the console
    sends both)."""
    data = await _read_small_json(request)
    return await run_in_threadpool(service.end_sessions, users, session_token(request), data.get("others") is True)
