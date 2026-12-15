"""Localhost security guardrails and authentication extension hook for `brain.web`."""
from __future__ import annotations

import ipaddress
import inspect
from typing import Awaitable, Callable

from fastapi import Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

LOOPBACK_BIND_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})
_LOCAL_HOST_HEADERS = frozenset({"127.0.0.1", "::1", "[::1]", "localhost", "testserver"})

AuthHook = Callable[[Request], Awaitable[None] | None]


def noop_auth_hook(request: Request) -> None:
    """Extension point for future remote-server authentication (intentionally no-op on localhost)."""
    return None


def validate_bind_host(host: str, *, allow_remote: bool = False) -> str:
    """Validate server bind address; refuses non-loopback bindings unless `allow_remote=True`."""
    cleaned = host.strip().lower()
    if allow_remote:
        return host
    if cleaned in LOOPBACK_BIND_HOSTS:
        return host
    try:
        if ipaddress.ip_address(cleaned).is_loopback:
            return host
    except ValueError:
        pass
    raise PermissionError(
        f"Refusing to bind Web UI to non-local host {host!r}. "
        "Brain serves on localhost (127.0.0.1) only by default."
    )


def _strip_port(host_header: str) -> str:
    h = host_header.strip().lower()
    if h.startswith("["):
        end = h.find("]")
        return h[: end + 1] if end != -1 else h
    return h.split(":", 1)[0]


def is_local_request(request: Request, *, allow_testclient: bool = True) -> bool:
    """Return True only when both client IP and Host header represent localhost."""
    # Reject proxied requests forwarding a non-local origin
    xff = request.headers.get("x-forwarded-for")
    if xff:
        first_ip = xff.split(",")[0].strip()
        try:
            if not ipaddress.ip_address(first_ip).is_loopback:
                return False
        except ValueError:
            return False

    client_host = request.client.host if request.client else None
    if client_host is None:
        return False
    if client_host == "testclient":
        if not allow_testclient:
            return False
    else:
        try:
            if not ipaddress.ip_address(client_host).is_loopback:
                return False
        except ValueError:
            return False

    raw_host = request.headers.get("host")
    if raw_host:
        bare = _strip_port(raw_host)
        if bare not in _LOCAL_HOST_HEADERS:
            try:
                if not ipaddress.ip_address(bare.strip("[]")).is_loopback:
                    return False
            except ValueError:
                return False
    return True


class LocalhostGuardMiddleware(BaseHTTPMiddleware):
    """Rejects non-local HTTP requests with 403 unless `allow_remote=True`."""

    def __init__(self, app, *, allow_remote: bool = False, allow_testclient: bool = True):
        super().__init__(app)
        self.allow_remote = allow_remote
        self.allow_testclient = allow_testclient

    async def dispatch(self, request: Request, call_next):
        if not self.allow_remote and not is_local_request(request, allow_testclient=self.allow_testclient):
            return JSONResponse(
                status_code=403,
                content={"detail": "Non-local connections are refused (Brain runs on localhost only)."},
            )
        return await call_next(request)


class AuthHookMiddleware(BaseHTTPMiddleware):
    """Invokes the configured `auth_hook` (no-op on localhost, extension point for server deployment)."""

    def __init__(self, app, auth_hook: AuthHook | None = None):
        super().__init__(app)
        self.auth_hook = auth_hook or noop_auth_hook

    async def dispatch(self, request: Request, call_next):
        res = self.auth_hook(request)
        if inspect.isawaitable(res):
            await res
        return await call_next(request)
