from __future__ import annotations

import logging
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware

from backend.api.routes_analysis import cancel_running_jobs, router as analysis_router
from backend.api.routes_colab import router as colab_router
from backend.api.routes_settings import router as settings_router
from backend.api.ws_live import router as live_router
from backend.config import ROOT_DIR
from backend.core.pipeline import recover_stale_sessions
from backend.core.colab_runner import COLAB_POOL, retry_pending_cleanup

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Cleanly mark any abandoned processing jobs from prior crash/Ctrl+C as interrupted
    recover_stale_sessions(set())
    COLAB_POOL.ensure_watchdog()
    threading.Thread(target=retry_pending_cleanup, daemon=True).start()
    try:
        yield
    finally:
        cancel_running_jobs()
        COLAB_POOL.release_gpu(reason="服务关闭，自动释放云端显卡", silent_if_offline=True)


app = FastAPI(
    title="AffectLens API",
    version="0.2.0",
    description="Multimodal Facial Expression, Micro-Expression, Stress/Cognitive-Load & Verbal-Nonverbal Congruence Workbench",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5173",
        "http://localhost:5173",
        "http://127.0.0.1:8000",
        "http://localhost:8000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"])


@app.middleware("http")
async def protect_local_api(request, call_next):
    origin = request.headers.get("origin")
    if request.url.path.startswith("/api/") and origin and origin not in {
        "http://localhost:5173", "http://127.0.0.1:5173", "http://localhost:8000",
        "http://127.0.0.1:8000", f"{request.url.scheme}://{request.headers.get('host')}",
    }:
        return JSONResponse({"detail": "不允许跨站访问本地 API"}, status_code=403)
    response = await call_next(request)
    if request.url.path.startswith("/api/settings"):
        response.headers["Cache-Control"] = "no-store"
    return response


app.include_router(analysis_router)
app.include_router(colab_router)
app.include_router(settings_router)
app.include_router(live_router)


@app.get("/api/health")
async def health_check() -> dict:
    return {"status": "ok", "service": "affectlens", "version": "0.2.0"}


# Serve production frontend build if present
_DIST_DIR = ROOT_DIR / "frontend" / "dist"
if _DIST_DIR.exists() and (_DIST_DIR / "index.html").exists():
    app.mount("/", StaticFiles(directory=str(_DIST_DIR), html=True), name="frontend")
