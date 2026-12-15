"""FastAPI application factory and localhost-only Uvicorn runner."""
from __future__ import annotations

import sqlite3
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from brain.config import load_config
from brain.config.loader import resolve_config_path
from brain.config.schema import BrainConfig
from brain.fs.storage import Storage
from brain.index import open_db
from brain.models import ModelRouter
from brain.sandbox import Sandbox

from .routes_admin import router as admin_router
from .routes_chat import router as chat_router
from .security import AuthHook, AuthHookMiddleware, LocalhostGuardMiddleware, validate_bind_host
from .state import WebState

STATIC_DIR = Path(__file__).parent / "static"


def create_app(
    cfg: BrainConfig,
    conn: sqlite3.Connection | None = None,
    *,
    config_path: Path | None = None,
    router: ModelRouter | None = None,
    storage: Storage | None = None,
    sandbox: Sandbox | None = None,
    allow_remote: bool = False,
    allow_testclient: bool = True,
    auth_hook: AuthHook | None = None,
    start_scheduler: bool = False,
) -> FastAPI:
    """Build the FastAPI app for Brain's localhost Web UI."""
    db_conn = conn or open_db(cfg.db_path)
    state = WebState(
        cfg,
        db_conn,
        config_path=config_path,
        router=router,
        storage=storage,
        sandbox=sandbox,
        start_scheduler=start_scheduler,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            yield
        finally:
            state.shutdown()

    app = FastAPI(title="Brain Local UI", version="0.1.0", lifespan=lifespan)
    app.state.web = state

    # Auth hook first, then localhost guard outermost so non-local requests fail fast with 403
    app.add_middleware(AuthHookMiddleware, auth_hook=auth_hook)
    app.add_middleware(LocalhostGuardMiddleware, allow_remote=allow_remote, allow_testclient=allow_testclient)

    app.include_router(chat_router)
    app.include_router(admin_router)
    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC_DIR / "index.html")

    return app


def serve(
    config_path: str | Path | None = None,
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    allow_remote: bool = False,
    auth_hook: AuthHook | None = None,
) -> None:
    """Load config, validate localhost bind address, and run Uvicorn."""
    import uvicorn

    validate_bind_host(host, allow_remote=allow_remote)
    resolved = resolve_config_path(config_path)
    cfg = load_config(resolved)
    app = create_app(
        cfg,
        config_path=resolved,
        allow_remote=allow_remote,
        auth_hook=auth_hook,
        start_scheduler=True,
    )
    uvicorn.run(app, host=host, port=port, log_level="info")
