from __future__ import annotations

import asyncio
import json
import logging
import shutil
import threading
import time
import re
from functools import wraps
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from urllib.parse import quote
from fastapi import Depends, Request, APIRouter, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse, StreamingResponse

from backend.config import SESSIONS_DIR, load_settings, safe_error
from backend.core.html_exporter import ShareVideoQuality, build_share_html_file
from backend.core.colab_runner import (
    COLAB_POOL,
    ColabGPUUnavailableError,
    backup_session_to_gdrive,
    run_colab_video_pipeline,
)
from backend.core.llm_reasoner import render_report_markdown
from backend.core.pipeline import (
    atomic_write,
    JobCancelledError,
    get_session_dir,
    list_all_sessions,
    load_metadata,
    load_result,
    merge_session_speakers,
    reanalyze_session_llm,
    rediarize_session_speakers,
    run_video_pipeline,
    save_metadata,
    update_utterance_speaker,
)
from backend.core.speaker_discovery import discover_speakers_in_video
from backend.schemas import (
    ConfirmedSpeakerGroup,
    MergeSpeakersRequest,
    ReanalyzeRequest,
    RetrySessionRequest,
    SessionAnalysisResult,
    SessionMetadata,
    SpeakerDiscoveryResult,
    StartConfirmedSessionRequest,
    UpdateUtteranceSpeakerRequest,
)

logger = logging.getLogger("affectlens.routes.analysis")

def _validate_paths(request: Request):
    sid = request.path_params.get("session_id")
    if sid and (not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", sid) or (SESSIONS_DIR / sid).is_symlink()):
        raise HTTPException(400, "非法会话 ID")


router = APIRouter(prefix="/api/sessions", tags=["sessions"], dependencies=[Depends(_validate_paths)])

# Strict single-worker FIFO queue for Colab GPU so multiple uploaded videos
# run sequentially on the SAME warm A100 without concurrent allocation conflicts.
_COLAB_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="affectlens-colab-q")
_LOCAL_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="affectlens-local-q")
_EXECUTOR = _LOCAL_EXECUTOR  # legacy alias

_LIVE_JOBS: dict[str, SessionMetadata] = {}
_CANCEL_EVENTS: dict[str, threading.Event] = {}
_JOB_FUTURES: dict[str, Future] = {}
_COLAB_QUEUE_IDS: list[str] = []
_CLEANUP_ON_CANCEL: set[str] = set()


_JOBS_LOCK = threading.RLock()
_EDITING: set[str] = set()


def get_colab_queue_snapshot() -> list[dict]:
    """Ordered list of currently running / queued Colab GPU jobs."""
    with _JOBS_LOCK:
        items: list[dict] = []
        pos = 0
        for sid in list(_COLAB_QUEUE_IDS):
            meta = _LIVE_JOBS.get(sid)
            if meta is None or meta.status not in ("queued", "processing"):
                continue
            pos += 1
            items.append(
                {
                    "session_id": meta.session_id,
                    "title": meta.title,
                    "status": meta.status,
                    "progress": meta.progress,
                    "stage_label": meta.stage_label,
                    "queue_position": pos,
                }
            )
        return items


COLAB_POOL.bind_queue_counter(lambda: len(get_colab_queue_snapshot()))


def _snapshot(session_id):
    with _JOBS_LOCK:
        meta = _LIVE_JOBS.get(session_id)
        return meta.model_copy(deep=True) if meta else load_metadata(session_id)


def _publish(meta, *, persist=True):
    with _JOBS_LOCK:
        if persist:
            save_metadata(meta)
        _LIVE_JOBS[meta.session_id] = meta.model_copy(deep=True)


def _exclusive(fn):
    """Reserve a session across awaits, without blocking other sessions."""
    @wraps(fn)
    async def wrapped(session_id, *args, **kwargs):
        with _JOBS_LOCK:
            if session_id in _EDITING or session_id in _CANCEL_EVENTS:
                raise HTTPException(409, "会话正在运行或保存，请等待任务结束")
            _EDITING.add(session_id)
        try:
            return await fn(session_id, *args, **kwargs)
        finally:
            with _JOBS_LOCK:
                _EDITING.discard(session_id)
    return wrapped


def _submit(meta, *args, cancel_event, **options):
    sid = meta.session_id
    cfg = load_settings()
    eff_target = (options.get("compute_target_override") or cfg.compute_target or "local").strip()
    is_colab = eff_target == "colab"
    executor = _COLAB_EXECUTOR if is_colab else _LOCAL_EXECUTOR

    with _JOBS_LOCK:
        if sid in _CANCEL_EVENTS:
            raise HTTPException(409, "会话仍在运行")
        meta.started_at = None
        meta.recent_logs = []
        if is_colab:
            if sid not in _COLAB_QUEUE_IDS:
                _COLAB_QUEUE_IDS.append(sid)
            q_pos = _COLAB_QUEUE_IDS.index(sid) + 1
            if q_pos > 1:
                meta.stage_label = f"已加入云端队列（第 {q_pos} 位 · 前序完成后将直接复用暖机 GPU）"
        _publish(meta)
        _CANCEL_EVENTS[sid] = cancel_event
        try:
            fut = executor.submit(_run_job_sync, *args, cancel_event=cancel_event, **options)
            _JOB_FUTURES[sid] = fut
        except Exception:
            _CANCEL_EVENTS.pop(sid, None)
            _JOB_FUTURES.pop(sid, None)
            if sid in _COLAB_QUEUE_IDS:
                _COLAB_QUEUE_IDS.remove(sid)
            _LIVE_JOBS.pop(sid, None)
            meta.status = "failed"
            meta.stage_label = "任务提交失败"
            save_metadata(meta)
            raise


def cancel_running_jobs():
    with _JOBS_LOCK:
        for sid, fut in list(_JOB_FUTURES.items()):
            fut.cancel()
        for event in _CANCEL_EVENTS.values():
            event.set()
        _COLAB_QUEUE_IDS.clear()
    try:
        COLAB_POOL.release_gpu(reason="后端服务退出，已自动释放云端显卡", silent_if_offline=True)
    except Exception:
        pass


def cancel_colab_jobs_and_release(force: bool = False) -> dict:
    """Manual release entry point used by /api/colab/release."""
    snap = COLAB_POOL.get_snapshot(get_colab_queue_snapshot())
    has_running = snap["state"] in ("busy", "provisioning") or len(snap["queue"]) > 0
    if has_running and not force:
        return {
            "ok": False,
            "busy": True,
            "released": False,
            "message": "当前仍有任务在云端显卡运行或排队中。你可以勾选「队列跑完后自动释放」，或点击「强制中止并释放显卡」。",
        }
    if force:
        with _JOBS_LOCK:
            for sid in list(_COLAB_QUEUE_IDS):
                fut = _JOB_FUTURES.get(sid)
                ev = _CANCEL_EVENTS.get(sid)
                if fut is not None and fut.cancel():
                    _JOB_FUTURES.pop(sid, None)
                    _CANCEL_EVENTS.pop(sid, None)
                    _COLAB_QUEUE_IDS.remove(sid)
                    m = _LIVE_JOBS.pop(sid, None) or load_metadata(sid)
                    if m is not None:
                        m.status = "cancelled"
                        m.eta_seconds = None
                        m.stage_label = "已随云端显卡强制释放而取消排队"
                        save_metadata(m)
                elif ev is not None:
                    ev.set()
        # Give active subprocess a brief moment to react to cancel_event, then force release GPU!
        time.sleep(0.35)
        return COLAB_POOL.release_gpu(reason="用户强制中止任务并手动释放云端显卡")
    return COLAB_POOL.release_gpu(reason="用户手动释放云端显卡")


def get_active_video_jobs() -> list[dict]:
    """Used by Live Webcam WS to detect resource contention with active Video Studio jobs."""
    with _JOBS_LOCK:
        jobs = list(_LIVE_JOBS.values())
    return [
        {
            "session_id": m.session_id,
            "title": m.title,
            "progress": m.progress,
            "stage_label": m.stage_label,
        }
        for m in jobs
        if m.status in ("queued", "processing")
    ]


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _run_job_sync(
    session_id: str,
    video_path: Path,
    title: str,
    provider_override: Optional[str],
    asr_provider_override: Optional[str],
    vision_verify_override: Optional[str],
    analysis_fps_override: Optional[int],
    confirmed_speakers: Optional[list[ConfirmedSpeakerGroup]],
    expected_speaker_count: Optional[int],
    focus_context: str,
    cancel_event: threading.Event,
    compute_target_override: Optional[str] = None,
    colab_gpu_tier_override: Optional[str] = None,
    colab_vlm_model_override: Optional[str] = None,
    gdrive_backup_override: Optional[bool] = None,
) -> None:
    meta = _snapshot(session_id)
    if meta is None:
        return
    cfg = load_settings()
    eff_target = (compute_target_override or cfg.compute_target or "local").strip()

    meta.status = "processing"
    meta.progress = 1.0
    meta.started_at = _now_iso()
    meta.recent_logs = [
        f"[{datetime.now().strftime('%H:%M:%S')}] "
        + (
            "启动 Google Colab Pro GPU 全自动流水线"
            if eff_target == "colab"
            else "启动本地高精度分析流水线"
        )
    ]
    meta.stage_label = (
        "正在启动 Google Colab Pro GPU 全自动流水线..."
        if eff_target == "colab"
        else "启动分析流水线..."
    )
    meta.error_message = None
    last_flush = time.monotonic()

    def _on_progress(pct: float, label: str, eta_sec: Optional[float]) -> None:
        nonlocal last_flush
        m = meta
        if pct < 100.0 and not cancel_event.is_set():
            ts_str = datetime.now().strftime("%H:%M:%S")
            entry = f"[{ts_str}] ({pct:.0f}%) {label}"
            if m.recent_logs:
                # Avoid spamming 100 identical-prefix frame/chunk lines; replace last if same stage prefix
                last_body = m.recent_logs[-1].split(") ", 1)[-1]
                same_ticker = (
                    ("正在分片上传" in last_body and "正在分片上传" in label)
                    or ("正在分析人脸微表情" in last_body and "正在分析人脸微表情" in label)
                    or ("结果分片已校验" in last_body and "结果分片已校验" in label)
                    or ("正在下载模型" in last_body and "正在下载模型" in label)
                    or ("正在转写语音" in last_body and "正在转写语音" in label)
                )
                if same_ticker:
                    m.recent_logs[-1] = entry
                elif last_body != label:
                    m.recent_logs.append(entry)
            else:
                m.recent_logs.append(entry)
            if len(m.recent_logs) > 40:
                m.recent_logs = m.recent_logs[-40:]
            m.progress = pct
            m.stage_label = label
            m.eta_seconds = eta_sec
            m.status = "processing"
            now = time.monotonic()
            persist = now - last_flush >= 1.0
            if persist:
                last_flush = now
            with _JOBS_LOCK:
                if not cancel_event.is_set():
                    _publish(m, persist=persist)

    try:
        if cancel_event.is_set():
            raise JobCancelledError()
        _publish(meta)

        def _run_local_with_backup() -> SessionAnalysisResult:
            fallback_provider = (
                None
                if (provider_override or "").strip() == "colab_gpu"
                else (provider_override or None)
            )
            res = run_video_pipeline(
                session_id=session_id,
                video_path=video_path,
                title=title,
                settings=cfg,
                provider_override=fallback_provider,
                asr_provider_override=asr_provider_override or None,
                vision_verify_override=vision_verify_override or None,
                analysis_fps_override=analysis_fps_override,
                confirmed_speakers=confirmed_speakers,
                expected_speaker_count=expected_speaker_count,
                focus_context=focus_context,
                progress_cb=_on_progress,
                cancel_event=cancel_event,
            )
            do_gdrive = cfg.gdrive_auto_backup if gdrive_backup_override is None else gdrive_backup_override
            if do_gdrive:
                try:
                    saved_dir = backup_session_to_gdrive(session_id, res, cfg)
                    if saved_dir:
                        from backend.core.pipeline import save_result

                        res.processing_stats["gdrive_backup_path"] = saved_dir
                        save_result(res)
                except Exception as exc:
                    logger.warning("Local Google Drive backup skipped: %s", exc)
            return res

        if eff_target == "colab":
            try:
                result = run_colab_video_pipeline(
                    session_id=session_id,
                    video_path=video_path,
                    title=title,
                    settings=cfg,
                    colab_gpu_tier_override=colab_gpu_tier_override,
                    colab_vlm_model_override=colab_vlm_model_override,
                    gdrive_backup_override=gdrive_backup_override,
                    provider_override=provider_override or None,
                    vision_verify_override=vision_verify_override or None,
                    analysis_fps_override=analysis_fps_override,
                    confirmed_speakers=confirmed_speakers,
                    expected_speaker_count=expected_speaker_count,
                    focus_context=focus_context,
                    progress_cb=_on_progress,
                    cancel_event=cancel_event,
                    keep_alive=bool(cfg.colab_keep_alive_mode),
                )
            except ColabGPUUnavailableError as exc:
                if not cfg.colab_fallback_to_local:
                    raise
                logger.warning(
                    "Colab GPU unavailable for %s (%s); automatically falling back to local Mac pipeline.",
                    session_id,
                    exc,
                )
                fallback_prov = (
                    cfg.llm_provider
                    if (provider_override or "").strip() in ("", "colab_gpu")
                    else (provider_override or cfg.llm_provider)
                )
                meta.provider = fallback_prov
                _on_progress(
                    4.0,
                    f"⚠️ 未申请到目标 Colab GPU（{str(exc)[:90]}）· 已自动转本机 Mac / 云端 API 运行（绝不降级 T4）...",
                    None,
                )
                COLAB_POOL.record_notice(f"未申请到目标 GPU，任务「{title[:20]}」已自动切换本机 Mac 运行")
                result = _run_local_with_backup()
        else:
            result = _run_local_with_backup()
        if cancel_event.is_set():
            raise JobCancelledError()
        done = load_metadata(session_id) or meta
        if done.status != "completed":
            done.stage_label = "分析完成"
        done.status = "completed"
        done.progress = 100.0
        done.eta_seconds = 0
        done.recent_logs = meta.recent_logs
        done.started_at = meta.started_at
        _publish(done)
    except JobCancelledError:
        meta.status = "cancelled"
        meta.eta_seconds = None
        meta.stage_label = "已安全中止（可免重传重试）"
        _publish(meta)
    except Exception as exc:
        logger.error("Video pipeline failed for session %s: %s", session_id, safe_error(exc, cfg))
        meta.status = "failed"
        meta.eta_seconds = None
        meta.stage_label = "分析失败"
        meta.error_message = safe_error(exc, cfg)
        meta.recent_logs = (meta.recent_logs + [f"❌ {meta.error_message}"])[-40:]
        _publish(meta)
    finally:
        should_check_pool = False
        with _JOBS_LOCK:
            if session_id in _CLEANUP_ON_CANCEL:
                _CLEANUP_ON_CANCEL.discard(session_id)
                shutil.rmtree(SESSIONS_DIR / session_id, ignore_errors=True)
            _CANCEL_EVENTS.pop(session_id, None)
            _JOB_FUTURES.pop(session_id, None)
            if session_id in _COLAB_QUEUE_IDS:
                _COLAB_QUEUE_IDS.remove(session_id)
                should_check_pool = len(_COLAB_QUEUE_IDS) == 0
            _LIVE_JOBS.pop(session_id, None)
        if should_check_pool and COLAB_POOL.release_after_queue:
            threading.Thread(target=COLAB_POOL.check_watchdog_once, daemon=True).start()


async def _save_uploaded_video(file: UploadFile) -> tuple[str, Path, int]:
    if not file.filename:
        raise HTTPException(status_code=400, detail="缺少文件名")
    ext = Path(file.filename).suffix.lower() or ".mp4"
    if ext not in {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}:
        raise HTTPException(
            status_code=400,
            detail=f"暂不支持的视频格式 {ext}，请上传 MP4 / MOV / WEBM / MKV / AVI",
        )
    session_id = uuid.uuid4().hex[:12]
    sdir = get_session_dir(session_id)
    video_path = sdir / f"source{ext}"

    total_bytes = 0
    try:
        with video_path.open("wb") as out:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                total_bytes += len(chunk)
        if not total_bytes:
            raise HTTPException(400, "空视频")
    except BaseException:
        shutil.rmtree(sdir, ignore_errors=True)
        raise
    return session_id, video_path, total_bytes


@router.get("", response_model=list[SessionMetadata])
async def get_sessions() -> list[SessionMetadata]:
    persisted = {m.session_id: m for m in await asyncio.to_thread(list_all_sessions)}
    with _JOBS_LOCK:
        persisted.update({sid: m.model_copy(deep=True) for sid, m in _LIVE_JOBS.items()})
    items = list(persisted.values())
    items.sort(key=lambda m: m.created_at, reverse=True)
    return items


@router.post("/prepare", response_model=SpeakerDiscoveryResult)
async def prepare_video_session(
    file: UploadFile = File(...),
    title: str = Form(default=""),
) -> SpeakerDiscoveryResult:
    """
    Phase 1 of interactive two-step analysis:
    Uploads the video, runs a fast (~3s) face discovery scan, and returns
    candidate face clusters so the user can confirm exact speaker count,
    merge duplicate angles, remove noise faces, and name each speaker BEFORE
    launching full analysis.
    """
    session_id, video_path, total_bytes = await _save_uploaded_video(file)
    clean_title = title.strip() or Path(file.filename or "video").stem
    sdir = get_session_dir(session_id)

    try:
        discovery = await asyncio.to_thread(
            discover_speakers_in_video,
            session_id,
            video_path,
            sdir,
            clean_title,
        )
    except Exception as exc:
        shutil.rmtree(sdir, ignore_errors=True)
        raise HTTPException(status_code=500, detail=f"快速人脸预检失败: {exc}") from exc

    cfg = load_settings()
    meta = SessionMetadata(
        session_id=session_id,
        title=clean_title,
        source_type="video",
        filename=video_path.name,
        created_at=_now_iso(),
        status="awaiting_confirmation",
        progress=0.0,
        stage_label=f"待确认人物（预检发现 {len(discovery.clusters)} 组候选人脸）",
        duration_sec=discovery.duration_sec,
        person_count=discovery.suggested_speaker_count,
        provider=cfg.llm_provider,
        file_size_mb=round(total_bytes / (1024 * 1024), 2),
        has_source_video=True,
    )
    save_metadata(meta)
    return discovery


@router.get("/{session_id}/discovery", response_model=SpeakerDiscoveryResult)
async def get_session_discovery(session_id: str) -> SpeakerDiscoveryResult:
    p = SESSIONS_DIR / session_id / "discovery.json"
    if not p.exists():
        raise HTTPException(status_code=404, detail="该会话暂无人物预检数据")
    return SpeakerDiscoveryResult.model_validate_json(p.read_text(encoding="utf-8"))


@router.post("/{session_id}/start", response_model=SessionMetadata)
@_exclusive
async def start_confirmed_session(
    session_id: str, req: StartConfirmedSessionRequest
) -> SessionMetadata:
    """Phase 2: Launch full analysis using user-confirmed speakers and stage providers."""
    meta = load_metadata(session_id)
    if meta is None:
        raise HTTPException(status_code=404, detail="会话不存在")
    directory = SESSIONS_DIR / session_id
    if not meta.filename or Path(meta.filename).name != meta.filename:
        raise HTTPException(404, "原始视频不可用")
    video_path = directory / meta.filename
    if not video_path.is_file() or video_path.is_symlink():
        raise HTTPException(status_code=400, detail="视频文件不存在，请重新上传")

    cfg = load_settings()
    eff_target = (req.compute_target or cfg.compute_target or "local").strip()
    eff_provider = (
        "colab_gpu"
        if eff_target == "colab" and (req.colab_vlm_model or cfg.colab_vlm_model) != "use_stage3_api"
        else (req.llm_provider or cfg.llm_provider).strip()
    )
    clamped_fps = max(5, min(30, req.analysis_fps)) if req.analysis_fps else None

    meta.status = "queued"
    meta.progress = 0.0
    meta.stage_label = (
        f"已确认 {len(req.confirmed_speakers)} 位人物，准备申请 Google Colab GPU 满血分析..."
        if eff_target == "colab"
        else (
            f"已确认 {len(req.confirmed_speakers)} 位主讲人，准备开始高精度分析..."
            if req.confirmed_speakers
            else "已入队，准备开始分析..."
        )
    )
    meta.error_message = None
    meta.provider = eff_provider
    meta.eta_seconds = None

    cancel_ev = threading.Event()

    # Persist confirmed speakers so a 1-click Retry automatically reuses them!
    atomic_write(SESSIONS_DIR / session_id / "confirmed_speakers.json", req.model_dump_json())

    _submit(
        meta,
        session_id,
        video_path,
        meta.title,
        req.llm_provider or cfg.llm_provider,
        req.asr_provider,
        req.vision_verify_mode,
        clamped_fps,
        req.confirmed_speakers or None,
        len(req.confirmed_speakers) or req.expected_speaker_count,
        req.focus_context.strip(),
        cancel_event=cancel_ev,
        compute_target_override=eff_target,
        colab_gpu_tier_override=req.colab_gpu_tier,
        colab_vlm_model_override=req.colab_vlm_model,
        gdrive_backup_override=req.gdrive_auto_backup,
    )
    return meta


@router.post("/upload", response_model=SessionMetadata)
async def upload_video(
    file: UploadFile = File(...),
    title: str = Form(default=""),
    provider: str = Form(default=""),
    asr_provider: str = Form(default=""),
    vision_verify_mode: str = Form(default=""),
    focus_context: str = Form(default=""),
    analysis_fps: Optional[int] = Form(default=None),
    expected_speaker_count: Optional[int] = Form(default=None, ge=1, le=12),
) -> SessionMetadata:
    session_id, video_path, total_bytes = await _save_uploaded_video(file)
    clean_title = title.strip() or Path(file.filename or "video").stem
    cfg = load_settings()
    eff_provider = provider.strip() or cfg.llm_provider
    clamped_fps = max(5, min(30, analysis_fps)) if analysis_fps else None

    meta = SessionMetadata(
        session_id=session_id,
        title=clean_title,
        source_type="video",
        filename=video_path.name,
        created_at=_now_iso(),
        status="queued",
        progress=0.0,
        stage_label="已入队，准备开始分析...",
        provider=eff_provider,
        file_size_mb=round(total_bytes / (1024 * 1024), 2),
        has_source_video=True,
    )
    cancel_ev = threading.Event()

    atomic_write(video_path.parent / "confirmed_speakers.json",
                 json.dumps(dict(expected_speaker_count=expected_speaker_count, focus_context=focus_context)))
    _submit(
        meta,
        session_id,
        video_path,
        clean_title,
        provider.strip() or None,
        asr_provider.strip() or None,
        vision_verify_mode.strip() or None,
        clamped_fps,
        None,
        expected_speaker_count,
        focus_context.strip(),
        cancel_event=cancel_ev,
    )
    return meta


@router.post("/{session_id}/merge-speakers", response_model=SessionAnalysisResult)
@_exclusive
async def merge_speakers(
    session_id: str, req: MergeSpeakersRequest
) -> SessionAnalysisResult:
    """Instant post-hoc speaker merge/rename on an existing completed session."""
    try:
        return await asyncio.to_thread(
            merge_session_speakers, session_id, req.groups, req.reanalyze_llm
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"合并人物失败: {exc}") from exc


@router.patch("/{session_id}/utterances/{utt_id}", response_model=SessionAnalysisResult)
@_exclusive
async def patch_utterance_speaker(
    session_id: str, utt_id: str, req: UpdateUtteranceSpeakerRequest
) -> SessionAnalysisResult:
    try:
        return await asyncio.to_thread(
            update_utterance_speaker, session_id, utt_id, req.speaker_id
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/{session_id}/cancel", response_model=SessionMetadata)
async def cancel_session(
    session_id: str,
    cleanup_files: bool = Query(default=False),
) -> SessionMetadata:
    meta = _snapshot(session_id)
    if meta is None:
        raise HTTPException(status_code=404, detail="会话不存在")

    with _JOBS_LOCK:
        if session_id in _EDITING:
            raise HTTPException(409, "会话正在保存")
        cancel_ev = _CANCEL_EVENTS.get(session_id)
        fut = _JOB_FUTURES.get(session_id)
        if cancel_ev is not None:
            # If the job hasn't started executing yet (waiting in queue), cancel immediately!
            if fut is not None and fut.cancel():
                _CANCEL_EVENTS.pop(session_id, None)
                _JOB_FUTURES.pop(session_id, None)
                if session_id in _COLAB_QUEUE_IDS:
                    _COLAB_QUEUE_IDS.remove(session_id)
                _LIVE_JOBS.pop(session_id, None)
                sdir = SESSIONS_DIR / session_id
                meta.status = "cancelled"
                meta.eta_seconds = None
                meta.stage_label = "已移出排队队列（原视频保留，随时可重排）"
                if cleanup_files and sdir.exists():
                    shutil.rmtree(sdir, ignore_errors=True)
                    meta.has_source_video = False
                    meta.file_size_mb = 0.0
                elif sdir.exists():
                    save_metadata(meta)
                return meta
            if cleanup_files:
                _CLEANUP_ON_CANCEL.add(session_id)
            cancel_ev.set()
            meta.eta_seconds = None
            meta.stage_label = "正在安全中止并清理资源..."
            _publish(meta, persist=False)
            return meta

    sdir = SESSIONS_DIR / session_id
    meta.status = "cancelled"
    meta.eta_seconds = None
    meta.stage_label = "已中止"
    if cleanup_files and sdir.exists():
        shutil.rmtree(sdir, ignore_errors=True)
        meta.has_source_video = False
        meta.file_size_mb = 0.0
    elif sdir.exists():
        save_metadata(meta)
    return meta


@router.post("/{session_id}/retry", response_model=SessionMetadata)
@_exclusive
async def retry_session(
    session_id: str,
    req: RetrySessionRequest = RetrySessionRequest(),
) -> SessionMetadata:
    meta = load_metadata(session_id)
    if meta is None:
        raise HTTPException(status_code=404, detail="会话不存在")
    video_path = SESSIONS_DIR / session_id / meta.filename
    if (not meta.filename or Path(meta.filename).name != meta.filename
            or not video_path.is_file() or video_path.is_symlink()):
        raise HTTPException(status_code=400, detail="原视频文件已删除，无法免重传重试，请重新上传")

    cfg = load_settings()
    eff_target = (req.compute_target or cfg.compute_target or "local").strip()
    eff_provider = (
        "colab_gpu"
        if eff_target == "colab" and (req.colab_vlm_model or cfg.colab_vlm_model) != "use_stage3_api"
        else (req.provider or cfg.llm_provider).strip()
    )
    clamped_fps = max(5, min(30, req.analysis_fps)) if req.analysis_fps else None

    meta.status = "queued"
    meta.progress = 0.0
    meta.stage_label = (
        "已重新入队（将先在 Mac 硬件瘦身再分片上传至 Colab GPU）..."
        if eff_target == "colab"
        else "已重新入队（复用已上传视频与断点缓存）..."
    )
    meta.error_message = None
    meta.provider = eff_provider
    meta.eta_seconds = None

    cancel_ev = threading.Event()

    saved_conf_groups: Optional[list[ConfirmedSpeakerGroup]] = None
    saved_exp_spk: Optional[int] = None
    saved_focus = req.focus_context.strip()
    conf_file = SESSIONS_DIR / session_id / "confirmed_speakers.json"
    try:
        saved = StartConfirmedSessionRequest.model_validate_json(conf_file.read_bytes())
        if not {"confirmed_speakers", "expected_speaker_count"} & saved.model_fields_set:
            raise ValueError("缺少确认记录")
        saved_conf_groups = saved.confirmed_speakers or None
        saved_exp_spk = len(saved_conf_groups) if saved_conf_groups else saved.expected_speaker_count
        saved_focus = saved_focus or saved.focus_context.strip()
    except (OSError, ValueError, TypeError, AttributeError):
        # Legacy jobs must never silently invent a mapping or start billing.
        discovery = conf_file.parent / "discovery.json"
        if not discovery.exists() or not (conf_file.parent / "discovery_clusters.json").exists():
            await asyncio.to_thread(discover_speakers_in_video, session_id, video_path, conf_file.parent, meta.title)
        meta.status = "awaiting_confirmation"
        meta.stage_label = "缺少原人物分组，请重新确认后开始（无需上传）"
        save_metadata(meta)
        return meta

    _submit(
        meta,
        session_id,
        video_path,
        meta.title,
        req.provider or cfg.llm_provider,
        req.asr_provider,
        req.vision_verify_mode,
        clamped_fps,
        saved_conf_groups,
        saved_exp_spk,
        saved_focus,
        cancel_event=cancel_ev,
        compute_target_override=eff_target,
        colab_gpu_tier_override=req.colab_gpu_tier,
        colab_vlm_model_override=req.colab_vlm_model,
    )
    return meta


@router.post("/{session_id}/backup-gdrive")
@_exclusive
async def manual_backup_gdrive(session_id: str) -> dict:
    """One-click archive of any completed session into mounted Google Drive."""
    result = load_result(session_id)
    if result is None:
        raise HTTPException(status_code=404, detail="分析结果不存在")
    cfg = load_settings()
    saved_dir = await asyncio.to_thread(backup_session_to_gdrive, session_id, result, cfg)
    if not saved_dir:
        raise HTTPException(
            status_code=400,
            detail="未检测到本机 Google Drive 挂载目录，请在设置页手动填写云盘备份路径。",
        )
    from backend.core.pipeline import save_result

    result.processing_stats["gdrive_backup_path"] = saved_dir
    save_result(result)
    return {"ok": True, "path": saved_dir}


@router.get("/{session_id}/status", response_model=SessionMetadata)
async def get_session_status(session_id: str) -> SessionMetadata:
    meta = _snapshot(session_id)
    if meta is None:
        raise HTTPException(status_code=404, detail="会话不存在")
    return meta


@router.get("/{session_id}/progress")
async def stream_session_progress(session_id: str) -> StreamingResponse:
    async def _gen():
        yield "retry: 1500\n\n"
        previous = ""
        last_sent = time.monotonic()
        while True:
            meta = _snapshot(session_id)
            if meta is None:
                yield f"data: {json.dumps({'status': 'cancelled'}, ensure_ascii=False)}\n\n"
                break
            data = meta.model_dump_json()
            if data != previous:
                yield f"data: {data}\n\n"
                previous = data
                last_sent = time.monotonic()
            elif time.monotonic() - last_sent >= 12:
                yield ": keepalive\n\n"
                last_sent = time.monotonic()
            if meta.status in ("completed", "failed", "cancelled", "interrupted", "awaiting_confirmation"):
                break
            await asyncio.sleep(0.35)

    return StreamingResponse(
        _gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/{session_id}", response_model=SessionAnalysisResult)
async def get_session_result(session_id: str) -> FileResponse:
    meta = _snapshot(session_id)
    if meta and meta.status in ("queued", "processing"):
        raise HTTPException(202, "会话仍在分析中")
    path = SESSIONS_DIR / session_id / "analysis.json"
    if not path.is_file():
        raise HTTPException(404, "分析结果不存在")
    return FileResponse(path, media_type="application/json")


@router.get("/{session_id}/face-mesh")
async def get_session_face_mesh(session_id: str) -> FileResponse:
    """Lazy-loaded compact gzipped 478-point 3D face mesh sidecar for the HUD wireframe toggle."""
    path = SESSIONS_DIR / session_id / "face_mesh.json.gz"
    if not path.is_file():
        raise HTTPException(404, "该历史会话未保存 478 点全脸网格数据")
    return FileResponse(
        path,
        media_type="application/json",
        headers={"Content-Encoding": "gzip", "Cache-Control": "private, max-age=3600"},
    )


@router.post("/{session_id}/rediarize", response_model=SessionAnalysisResult)
@_exclusive
async def rediarize_speakers_route(
    session_id: str,
    reanalyze_llm: bool = Query(default=False),
) -> SessionAnalysisResult:
    """Re-align multi-speaker attribution across chunks via FunASR CAM++ voiceprints + lip motion."""
    try:
        return await asyncio.to_thread(rediarize_session_speakers, session_id, reanalyze_llm)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Voiceprint rediarization failed for %s", session_id)
        raise HTTPException(status_code=500, detail=f"声纹重校失败: {safe_error(exc)}") from exc


@router.post("/{session_id}/reanalyze-llm", response_model=SessionAnalysisResult)
@_exclusive
async def reanalyze_llm(
    session_id: str, req: ReanalyzeRequest
) -> SessionAnalysisResult:
    try:
        return await asyncio.to_thread(
            reanalyze_session_llm,
            session_id,
            req.provider,
            req.focus_context,
            req.prompt_profile_id,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"重新推理失败: {exc}") from exc


@router.delete("/{session_id}")
async def delete_session(session_id: str) -> dict:
    with _JOBS_LOCK:
        if session_id in _EDITING:
            raise HTTPException(409, "会话正在保存")
        cancel_ev = _CANCEL_EVENTS.get(session_id)
        if cancel_ev is not None:
            _CLEANUP_ON_CANCEL.add(session_id)
            cancel_ev.set()
            return {"deleted": True, "session_id": session_id, "cancelling": True}

    sdir = SESSIONS_DIR / session_id
    if sdir.exists():
        shutil.rmtree(sdir, ignore_errors=True)
        return {"deleted": True, "session_id": session_id}
    raise HTTPException(status_code=404, detail="会话不存在")


@router.post("/{session_id}/attach-recording", response_model=SessionMetadata)
@_exclusive
async def attach_webcam_recording(
    session_id: str,
    file: UploadFile = File(...),
) -> SessionMetadata:
    """Attach a browser-recorded webcam video (WebM/MP4) to an archived live session
    so it gains full video playback and optional offline high-precision re-analysis!
    """
    from backend.core.pipeline import save_result

    meta = load_metadata(session_id)
    if meta is None:
        raise HTTPException(status_code=404, detail="会话不存在")
    ext = Path(file.filename or "recording.webm").suffix.lower() or ".webm"
    if ext not in {".webm", ".mp4", ".mov", ".mkv"}:
        ext = ".webm"
    sdir = get_session_dir(session_id)
    out_path = sdir / f"source{ext}"
    if meta.source_type != "webcam":
        raise HTTPException(400, "仅实时会话可绑定录像")
    tmp = sdir / f".recording-{uuid.uuid4().hex}.part"
    total_bytes = 0
    try:
        with tmp.open("xb") as out:
            while chunk := await file.read(1024**2):
                out.write(chunk)
                total_bytes += len(chunk)
        if not total_bytes:
            raise HTTPException(400, "录像为空")
        tmp.replace(out_path)
    finally:
        tmp.unlink(missing_ok=True)

    meta.filename = out_path.name
    meta.has_source_video = True
    meta.file_size_mb = round(total_bytes / (1024 * 1024), 2)
    meta.stage_label = "实时会话已归档（含录制视频）"
    save_metadata(meta)

    res = load_result(session_id)
    if res is not None:
        res.filename = out_path.name
        save_result(res)
    return meta


@router.get("/{session_id}/media/video")
async def get_session_video(session_id: str, proxy: bool = False) -> FileResponse:
    meta = load_metadata(session_id)
    if meta is None:
        raise HTTPException(status_code=404, detail="会话不存在")
    directory = SESSIONS_DIR / session_id
    if not meta.filename or Path(meta.filename).name != meta.filename:
        raise HTTPException(404, "原始视频不可用")
    video_path = directory / meta.filename
    if proxy:
        # Colab already generated H.264 for the original. Reuse it on HEVC decode failure.
        choices = [p for p in directory.glob("colab_proxy_*fps.mp4")
                   if re.fullmatch(r"colab_proxy_\d{1,2}fps\.mp4", p.name)
                   and not p.is_symlink() and p.is_file()]
        if not choices:
            raise HTTPException(404, "此会话没有兼容播放副本")
        video_path = max(choices, key=lambda p: p.stat().st_mtime)
    if not video_path.is_file() or video_path.is_symlink():
        raise HTTPException(status_code=404, detail="视频文件不存在")
    media_map = {
        ".mp4": "video/mp4",
        ".mov": "video/quicktime",
        ".webm": "video/webm",
        ".mkv": "video/x-matroska",
        ".avi": "video/x-msvideo",
        ".m4v": "video/mp4",
    }
    media_type = media_map.get(video_path.suffix.lower(), "application/octet-stream")
    return FileResponse(path=video_path, media_type=media_type, filename=video_path.name)


@router.get("/{session_id}/media/crops/{filename}")
async def get_session_crop(session_id: str, filename: str) -> FileResponse:
    safe_name = Path(filename).name
    crop_path = SESSIONS_DIR / session_id / "crops" / safe_name
    if crop_path.parent.is_symlink() or not crop_path.is_file() or crop_path.is_symlink():
        raise HTTPException(status_code=404, detail="截图不存在")
    return FileResponse(path=crop_path, media_type="image/jpeg")


@router.get("/{session_id}/export")
async def export_session_report(
    session_id: str,
    format: str = Query(default="markdown", pattern="^(markdown|json)$"),
):
    if format == "json":
        path = SESSIONS_DIR / session_id / "analysis.json"
        if not path.is_file():
            raise HTTPException(404, "分析结果不存在")
        return FileResponse(path, media_type="application/json", filename=f"affectlens_{session_id}.json")
    result = await asyncio.to_thread(load_result, session_id)
    if result is None:
        raise HTTPException(status_code=404, detail="分析结果不存在")
    md = render_report_markdown(
        title=result.title,
        duration_sec=result.duration_sec,
        persons=result.persons,
        utterances=result.utterances,
        micro_expressions=result.micro_expressions,
        report=result.report,
    )
    return PlainTextResponse(
        content=md,
        media_type="text/markdown; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="affectlens_{session_id}.md"'
        },
    )


@router.get("/{session_id}/export-html")
async def export_session_html_replay(
    session_id: str,
    quality: ShareVideoQuality = Query(default="balanced"),
    include_mesh: bool = Query(default=True),
) -> FileResponse:
    """Export a self-contained single-file offline interactive HTML replay package."""
    try:
        html_path, download_name = await asyncio.to_thread(
            build_share_html_file,
            session_id,
            quality,
            include_mesh,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("HTML replay export failed for %s", session_id)
        raise HTTPException(status_code=500, detail=f"生成 HTML 分享回放失败: {safe_error(exc)}") from exc

    ascii_fallback = f"affectlens_{session_id[:8]}_{quality}.html"
    encoded_utf8 = quote(download_name)
    return FileResponse(
        html_path,
        media_type="text/html; charset=utf-8",
        headers={
            "Content-Disposition": (
                f'attachment; filename="{ascii_fallback}"; '
                f"filename*=UTF-8''{encoded_utf8}"
            ),
            "Cache-Control": "no-store",
        },
    )
