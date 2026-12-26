from __future__ import annotations

import asyncio
import json

from typing import Literal

from fastapi import APIRouter, Query, Request
from pydantic import BaseModel, Field

from backend.api.routes_analysis import (
    cancel_colab_jobs_and_release,
    get_colab_queue_snapshot,
)
from backend.config import load_settings
from backend.core.colab_runner import (
    COLAB_HUNTER,
    COLAB_POOL,
    get_colab_status,
    stop_all_colab_sessions,
)

router = APIRouter(prefix="/api/colab", tags=["colab"])


class ClientPingRequest(BaseModel):
    client_id: str
    user_active: bool = True


class ReleaseAfterQueueRequest(BaseModel):
    enabled: bool


class StartHunterRequest(BaseModel):
    target_tier: Literal["A100", "H100"] = "A100"
    high_mem: bool = True
    interval_sec: int = Field(default=20, ge=10, le=120)
    auto_prewarm: bool = True


@router.get("/status")
async def colab_status() -> dict:
    cfg = load_settings()
    return await asyncio.to_thread(get_colab_status, cfg)


@router.get("/pool")
async def colab_pool_status() -> dict:
    """Lightweight (<2ms) warm GPU pool + task queue status polled by the persistent UI banner."""
    return COLAB_POOL.get_snapshot(get_colab_queue_snapshot())


@router.post("/release")
async def colab_release_gpu(force: bool = Query(default=False)) -> dict:
    """Manually release the warm Colab GPU (optionally aborting active/queued jobs when force=true)."""
    return await asyncio.to_thread(cancel_colab_jobs_and_release, force)


@router.post("/release-after-queue")
async def colab_release_after_queue(req: ReleaseAfterQueueRequest) -> dict:
    COLAB_POOL.set_release_after_queue(req.enabled)
    if req.enabled:
        await asyncio.to_thread(COLAB_POOL.check_watchdog_once)
    return COLAB_POOL.get_snapshot(get_colab_queue_snapshot())


@router.post("/client-ping")
async def colab_client_ping(req: ClientPingRequest) -> dict:
    if req.client_id.strip():
        COLAB_POOL.record_client_ping(req.client_id.strip(), req.user_active)
    return {"ok": True}


@router.post("/client-leave")
async def colab_client_leave(request: Request) -> dict:
    """Accepts both application/json and text/plain payloads sent by navigator.sendBeacon on tab close."""
    client_id = ""
    try:
        raw = (await request.body()).decode("utf-8", errors="ignore").strip()
        if raw:
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    client_id = str(parsed.get("client_id", "")).strip()
                elif isinstance(parsed, str):
                    client_id = parsed.strip()
            except json.JSONDecodeError:
                client_id = raw[:128]
    except Exception:
        pass
    if client_id:
        COLAB_POOL.record_client_leave(client_id)
    return {"ok": True}


@router.post("/stop-all")
async def colab_stop_all() -> dict:
    COLAB_HUNTER.stop()
    return await asyncio.to_thread(stop_all_colab_sessions)


@router.get("/hunter")
async def colab_hunter_status() -> dict:
    return COLAB_HUNTER.get_snapshot()


@router.post("/hunter/start")
async def colab_hunter_start(req: StartHunterRequest) -> dict:
    return COLAB_HUNTER.start(
        target_tier=req.target_tier,
        high_mem=req.high_mem,
        interval_sec=req.interval_sec,
        auto_prewarm=req.auto_prewarm,
    )


@router.post("/hunter/stop")
async def colab_hunter_stop() -> dict:
    return COLAB_HUNTER.stop()
