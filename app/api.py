from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from urllib.parse import urlparse

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from . import __version__
from .config import Settings
from .core.db import Database
from .core.errors import ConflictError, NotFoundError, ValidationError
from .engines.models import ModelEngine
from .engines.purifier import PurifierEngine
from .engines.tts import TtsEngine, TtsError
from .routers import clips, episodes, exports, references, system, tts as tts_router
from .services.runner import TaskRunner
from .store import Store


def create_app(
    settings: Settings | None = None,
    start_workers: bool = True,
    purifier: PurifierEngine | None = None,
    tts: TtsEngine | None = None,
) -> FastAPI:
    cfg = settings or Settings()
    cfg.prepare()
    db = Database(cfg.database)
    store = Store(db)
    models = ModelEngine(cfg.models, cfg.cache)
    purifier_engine = purifier or PurifierEngine(cfg.root, cfg.models)
    tts_engine = tts or TtsEngine(cfg.root)
    runner = TaskRunner(cfg, store, models, purifier=purifier_engine, enabled=start_workers)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        runner.start()
        try:
            yield
        finally:
            await asyncio.to_thread(runner.stop)
            await asyncio.to_thread(tts_engine.close)

    app = FastAPI(title="YukoShionji · 整集时间轴 EDL 角色声学工作站", version=__version__, lifespan=lifespan)
    app.state.settings = cfg
    app.state.store = store
    app.state.models = models
    app.state.purifier = purifier_engine
    app.state.tts = tts_engine
    app.state.runner = runner

    @app.middleware("http")
    async def local_security(request: Request, call_next):
        host = request.headers.get("host", "").split(":")[0].lower()
        if host not in ("127.0.0.1", "localhost", "testserver"):
            return JSONResponse({"detail": "仅允许本机回环地址访问"}, status_code=403)
        origin = request.headers.get("origin")
        if origin:
            parsed = urlparse(origin)
            if parsed.netloc != request.headers.get("host"):
                return JSONResponse({"detail": "拒绝跨站请求"}, status_code=403)
        response = await call_next(request)
        if request.url.path.startswith("/api/") and "cache-control" not in response.headers:
            response.headers["Cache-Control"] = "no-store"
        return response

    for exc_cls, code in (
        (NotFoundError, 404),
        (ConflictError, 409),
        (ValidationError, 422),
        (TtsError, 422),
        (ValueError, 422),
    ):
        app.add_exception_handler(
            exc_cls,
            lambda _req, exc, status=code: JSONResponse({"detail": str(exc)}, status_code=status),
        )

    app.include_router(system.router)
    app.include_router(episodes.router)
    app.include_router(clips.router)
    app.include_router(references.router)
    app.include_router(exports.router)
    app.include_router(tts_router.router)

    dist = cfg.web_dist
    if (dist / "assets").is_dir():
        app.mount("/assets", StaticFiles(directory=dist / "assets"), name="assets")

    root_static_icons = {"favicon.ico", "favicon.svg", "favicon-32x32.png", "apple-touch-icon.png"}

    @app.get("/{path:path}", include_in_schema=False)
    def spa_fallback(path: str):
        if path.startswith("api/"):
            raise HTTPException(404, "API 路由不存在")
        if path in root_static_icons:
            icon_file = dist / path
            if icon_file.is_file():
                media_type = "image/svg+xml" if path.endswith(".svg") else "image/x-icon" if path.endswith(".ico") else "image/png"
                return FileResponse(icon_file, media_type=media_type, headers={"Cache-Control": "public, max-age=604800"})
        index_html = dist / "index.html"
        if index_html.is_file():
            return FileResponse(index_html, headers={"Cache-Control": "no-cache, no-store, must-revalidate"})
        return JSONResponse({"message": "前端静态文件尚未构建，请运行 .\\studio.bat build", "docs": "/docs"})

    return app
