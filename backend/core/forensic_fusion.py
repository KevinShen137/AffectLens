from __future__ import annotations

import asyncio
import base64
import json
import logging
import math
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import numpy as np

from backend.config import RuntimeSettings, safe_error
from backend.core.llm_reasoner import (
    _call_gemini,
    _extract_json_block,
    _is_provider_via_dashscope,
    _resolve_cloud_provider_creds,
)
from backend.core.prompt_profiles import DEFAULT_STEP3_FORENSIC_PROMPT
from backend.core.visual_analyzer import FaceFrameMetrics
from backend.schemas import (
    ForensicFinding,
    MicroExpressionEvent,
    TrackAEvent,
    TrackBEvent,
    UtteranceAnalysis,
)

logger = logging.getLogger("affectlens.forensic")


@dataclass
class FusedCandidateEvent:
    event_id: str
    person_id: str
    timestamp: float
    start_time: float
    end_time: float
    event_type: str  # spike | freeze | track_b
    sources: list[str]  # ["track_a"], ["track_b"], or ["track_a", "track_b"]
    anomaly_score: float
    track_a_events: list[TrackAEvent] = field(default_factory=list)
    track_b_events: list[TrackBEvent] = field(default_factory=list)
    grid_crop: Optional[str] = None
    context_crop: Optional[str] = None


def _resolve_person_for_track_b(
    ev: TrackBEvent,
    utterances: list[UtteranceAnalysis],
    fallback_person_id: str,
) -> str:
    """Resolve which speaker_id owns a Track B event (voice cluster or temporal overlap with utterances)."""
    best_pid = fallback_person_id
    best_dist = 999.0
    for u in utterances:
        if u.start_t - 0.8 <= ev.timestamp <= u.end_t + 0.8:
            if ev.speaker_hint and u.voice_cluster_id == ev.speaker_hint:
                return u.speaker_id
            dist = abs(ev.timestamp - 0.5 * (u.start_t + u.end_t))
            if dist < best_dist:
                best_dist = dist
                best_pid = u.speaker_id
    return best_pid


def fuse_and_schedule_events(
    track_a_events: list[TrackAEvent],
    track_b_events: list[TrackBEvent],
    utterances: list[UtteranceAnalysis],
    duration_sec: float,
    default_person_id: str = "P1",
    merge_gap_sec: float = 1.5,
    max_events_per_min: int = 7,
) -> list[FusedCandidateEvent]:
    """
    Fuse Track A (facial muscle spike/freeze, per-person) and Track B (paralinguistic/body) events:
      - Multi-speaker preservation: Track A events for different people (e.g. speaker P1 + listener P2)
        at the same timestamp are kept as SEPARATE candidates so listener reactions are never lost!
      - Events belonging to the same person within `merge_gap_sec` (default 1.5s) merge cleanly while
        retaining dual-source provenance (`["track_a", "track_b"]`).
      - Enforce `max_events_per_min` cap across the video, prioritizing dual-hit (A+B) events first,
        then highest `anomaly_score`.
    """
    per_person_items: list[tuple[str, float, float, float, str, str, float, Optional[TrackAEvent], Optional[TrackBEvent]]] = []

    for a in track_a_events:
        per_person_items.append(
            (a.person_id, a.timestamp, a.start_time, a.end_time, a.event_type, "track_a", a.anomaly_score, a, None)
        )

    for b in track_b_events:
        pid = _resolve_person_for_track_b(b, utterances, default_person_id)
        # Map Track B severity (0.4..2.0) onto comparable anomaly scale (~2.8..4.8)
        b_score = round(2.4 + float(b.severity) * 1.25, 2)
        per_person_items.append(
            (pid, b.timestamp, b.start_time, b.end_time, b.category, "track_b", b_score, None, b)
        )

    if not per_person_items:
        return []

    # Group per person so P1 and P2 at the same moment never swallow each other
    by_person: dict[str, list] = {}
    for item in per_person_items:
        by_person.setdefault(item[0], []).append(item)

    merged: list[FusedCandidateEvent] = []
    for pid, items in by_person.items():
        items.sort(key=lambda x: x[1])
        clusters: list[list] = []
        for it in items:
            if clusters and (it[1] - clusters[-1][-1][1]) <= merge_gap_sec:
                clusters[-1].append(it)
            else:
                clusters.append([it])

        for cl in clusters:
            a_list = [x[7] for x in cl if x[7] is not None]
            b_list = [x[8] for x in cl if x[8] is not None]
            sources: list[str] = []
            if a_list:
                sources.append("track_a")
            if b_list:
                sources.append("track_b")
            # Anchor center timestamp on highest-scoring Track A event if present, else strongest item
            anchor = max(a_list, key=lambda e: e.anomaly_score).timestamp if a_list else max(cl, key=lambda x: x[6])[1]
            start_t = min(x[2] for x in cl)
            end_t = max(x[3] for x in cl)
            base_score = max(x[6] for x in cl)
            # Strong priority bonus for dual-track A+B co-occurrence!
            dual_bonus = 2.0 if len(sources) == 2 else 0.0
            ev_type = (
                "freeze"
                if any(a.event_type == "freeze" for a in a_list)
                else ("spike" if a_list else cl[0][4])
            )
            merged.append(
                FusedCandidateEvent(
                    event_id="",
                    person_id=pid,
                    timestamp=round(float(anchor), 3),
                    start_time=round(float(start_t), 3),
                    end_time=round(float(end_t), 3),
                    event_type=ev_type,
                    sources=sources,
                    anomaly_score=round(float(base_score + dual_bonus), 2),
                    track_a_events=a_list,
                    track_b_events=b_list,
                )
            )

    # Budget cap: MAX_EVENTS_PER_MINUTE (with minimum floor of 4 events for short clips)
    minutes = max(0.5, duration_sec / 60.0)
    budget = max(4, int(math.ceil(minutes * max(2, max_events_per_min))))
    if len(merged) > budget:
        merged.sort(key=lambda c: (len(c.sources), c.anomaly_score), reverse=True)
        merged = merged[:budget]

    merged.sort(key=lambda c: (c.timestamp, c.person_id))
    for idx, cand in enumerate(merged, start=1):
        cand.event_id = f"FE_{idx:03d}"
    return merged


def _format_stamp(sec: float) -> str:
    s = max(0.0, sec)
    m = int(s // 60)
    rem = s - m * 60
    return f"{m:02d}:{rem:05.2f}"


def _nearest_bbox_for_person(
    frames: list[FaceFrameMetrics],
    target_t: float,
) -> Optional[tuple[int, int, int, int]]:
    if not frames:
        return None
    lo, hi = 0, len(frames) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if frames[mid].t < target_t:
            lo = mid + 1
        else:
            hi = mid
    best = frames[lo]
    if lo > 0 and abs(frames[lo - 1].t - target_t) < abs(best.t - target_t):
        best = frames[lo - 1]
    return best.bbox_px


def _crop_face_25pct(
    frame_bgr: np.ndarray,
    bbox_px: Optional[tuple[int, int, int, int]],
    tile_size: int = 320,
) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    if bbox_px is None:
        # Fallback center square crop if bbox unavailable
        side = min(h, w)
        cy, cx = h // 2, w // 2
        crop = frame_bgr[max(0, cy - side // 2) : min(h, cy + side // 2), max(0, cx - side // 2) : min(w, cx + side // 2)]
    else:
        x1, y1, x2, y2 = bbox_px
        fw = max(16, x2 - x1)
        fh = max(16, y2 - y1)
        # Expand 25% around face box and make square so aspect ratio never warps
        side = int(round(max(fw, fh) * 1.50))  # +25% each side = 1.5x box
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2
        cx1 = max(0, cx - side // 2)
        cy1 = max(0, cy - side // 2)
        cx2 = min(w, cx1 + side)
        cy2 = min(h, cy1 + side)
        cx1 = max(0, cx2 - side)
        cy1 = max(0, cy2 - side)
        crop = frame_bgr[cy1:cy2, cx1:cx2]
    if crop.size == 0:
        crop = frame_bgr
    return cv2.resize(crop, (tile_size, tile_size), interpolation=cv2.INTER_AREA)


def _stamp_tile(tile: np.ndarray, label: str) -> np.ndarray:
    """Stamp crisp high-contrast `#1 00:12.40` label onto top-left corner of a 320x320 grid tile."""
    out = tile.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.62
    thickness = 2
    (tw, th), _ = cv2.getTextSize(label, font, scale, thickness)
    pad_x, pad_y = 8, 6
    cv2.rectangle(out, (0, 0), (tw + pad_x * 2, th + pad_y * 2 + 4), (16, 19, 21), -1)
    cv2.rectangle(out, (0, 0), (tw + pad_x * 2, th + pad_y * 2 + 4), (72, 82, 89), 1)
    cv2.putText(
        out,
        label,
        (pad_x, th + pad_y + 1),
        font,
        scale,
        (240, 246, 248),
        thickness,
        cv2.LINE_AA,
    )
    return out


def generate_forensic_visual_slices(
    video_path: Path,
    duration_sec: float,
    candidates: list[FusedCandidateEvent],
    frames_by_person: dict[str, list[FaceFrameMetrics]],
    crops_dir: Path,
    grid_frames: int = 6,
    tile_size: int = 320,
    context_max_side: int = 1024,
    debug_dir: Optional[Path] = None,
    cancel_event: Optional[threading.Event] = None,
) -> None:
    """
    Stream-seek original video (NEVER loads full video into RAM!) to generate:
      1. High-res `2x3` (or `2x4`) face sequence grid over [t - 1.0s, t + 1.0s] with `#1 00:12.40` stamps
      2. 1 full context frame at `t` (long side <= 1024px) preserving hands & posture
    Saves JPEGs directly into `crops_dir` (and optionally copies to `debug_dir`).
    """
    if not candidates or not video_path.exists():
        return
    crops_dir.mkdir(parents=True, exist_ok=True)
    if debug_dir is not None:
        debug_dir.mkdir(parents=True, exist_ok=True)

    n_tiles = 8 if grid_frames == 8 else 6
    cols = 4 if n_tiles == 8 else 3
    rows = 2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        logger.warning("Cannot open video for forensic slicing: %s", video_path)
        return

    def _read_at(ts: float) -> Optional[np.ndarray]:
        clamped = max(0.0, min(max(0.0, duration_sec - 0.04), ts))
        cap.set(cv2.CAP_PROP_POS_MSEC, clamped * 1000.0)
        ok, frame = cap.read()
        if ok and frame is not None and frame.size > 0:
            return frame
        return None

    try:
        for cand in candidates:
            if cancel_event is not None and cancel_event.is_set():
                break
            p_frames = frames_by_person.get(cand.person_id, [])
            t_start = max(0.0, cand.timestamp - 1.0)
            t_end = min(max(0.1, duration_sec - 0.04), cand.timestamp + 1.0)
            if t_end <= t_start + 0.1:
                sample_ts = [cand.timestamp] * n_tiles
            else:
                sample_ts = list(np.linspace(t_start, t_end, n_tiles))

            tiles: list[np.ndarray] = []
            for idx, ts in enumerate(sample_ts, start=1):
                frm = _read_at(float(ts))
                if frm is None:
                    tile = np.full((tile_size, tile_size, 3), 24, dtype=np.uint8)
                else:
                    bbox = _nearest_bbox_for_person(p_frames, float(ts))
                    tile = _crop_face_25pct(frm, bbox, tile_size=tile_size)
                tiles.append(_stamp_tile(tile, f"#{idx} {_format_stamp(float(ts))}"))

            # Assemble 2x3 or 2x4 grid with 2px dark seam between cells
            seam = 2
            grid_h = rows * tile_size + (rows - 1) * seam
            grid_w = cols * tile_size + (cols - 1) * seam
            canvas = np.full((grid_h, grid_w, 3), 16, dtype=np.uint8)
            for idx, tile in enumerate(tiles):
                r, c = divmod(idx, cols)
                y0 = r * (tile_size + seam)
                x0 = c * (tile_size + seam)
                canvas[y0 : y0 + tile_size, x0 : x0 + tile_size] = tile

            grid_name = f"{cand.event_id}_{cand.person_id}_grid.jpg"
            grid_path = crops_dir / grid_name
            if cv2.imwrite(str(grid_path), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 88]):
                cand.grid_crop = grid_name
                if debug_dir is not None:
                    cv2.imwrite(str(debug_dir / grid_name), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 88])

            # Full context frame at center timestamp `t` (long side <= 1024px)
            ctx_frm = _read_at(cand.timestamp)
            if ctx_frm is not None:
                ch, cw = ctx_frm.shape[:2]
                scale = min(1.0, float(context_max_side) / max(1, max(ch, cw)))
                if scale < 1.0:
                    ctx_frm = cv2.resize(
                        ctx_frm,
                        (max(2, int(round(cw * scale))), max(2, int(round(ch * scale)))),
                        interpolation=cv2.INTER_AREA,
                    )
                ctx_name = f"{cand.event_id}_{cand.person_id}_ctx.jpg"
                ctx_path = crops_dir / ctx_name
                if cv2.imwrite(str(ctx_path), ctx_frm, [int(cv2.IMWRITE_JPEG_QUALITY), 84]):
                    cand.context_crop = ctx_name
                    if debug_dir is not None:
                        cv2.imwrite(str(debug_dir / ctx_name), ctx_frm, [int(cv2.IMWRITE_JPEG_QUALITY), 84])
    finally:
        cap.release()


def _transcript_around(utterances: list[UtteranceAnalysis], center_t: float, radius: float = 5.0) -> str:
    lines: list[str] = []
    for u in utterances:
        if u.end_t >= center_t - radius and u.start_t <= center_t + radius:
            lines.append(f"[{u.start_t:.1f}-{u.end_t:.1f}s {u.speaker_id}] {u.text}")
    return "\n".join(lines) if lines else "（前后 5 秒无明显语音，可能为沉默聆听或停顿瞬间）"


def _summarize_track_a(cand: FusedCandidateEvent) -> str:
    if not cand.track_a_events:
        return "（本时刻由 B 路语音/肢体异常触发，无 A 路阈值级肌肉突变）"
    parts = []
    for a in cand.track_a_events:
        chs = "、".join(
            f"{c.get('label_zh', c.get('channel', ''))}({c.get('z_score', '')}σ)"
            for c in a.top_channels[:3]
        )
        parts.append(f"[{a.event_type} {a.start_time:.2f}-{a.end_time:.2f}s | {a.label_zh}] {chs}")
    return "；".join(parts)


def _summarize_track_b(cand: FusedCandidateEvent) -> str:
    if not cand.track_b_events:
        return "（无 B 路语音/肢体异常锚点）"
    return "；".join(f"[{b.cue_type} @{b.timestamp:.1f}s] {b.description}" for b in cand.track_b_events)


def _resolve_forensic_vlm_provider(
    settings: RuntimeSettings,
    provider_hint: Optional[str],
) -> Optional[tuple[str, str]]:
    """Resolve (provider_name, display_model_name) for Step 3 async forensic VLM."""
    def _has_key(p: str) -> bool:
        if p == "gemini":
            return bool(settings.gemini_api_key.strip())
        creds = _resolve_cloud_provider_creds(settings, p)
        return bool(creds and creds[0].strip())

    req = provider_hint if (provider_hint and provider_hint != "cloud_vlm") else settings.llm_provider
    provider = req
    auto_note = ""
    if (
        provider == "doubao"
        and _is_provider_via_dashscope(settings, "doubao")
        and (settings.doubao_model or "").lower().startswith("doubao")
        and _has_key("dashscope")
    ):
        provider = "dashscope"
        auto_note = f"百炼未托管豆包，已自动改用百炼 {settings.dashscope_model}"

    if provider_hint and provider_hint != "cloud_vlm" and not _has_key(provider):
        return None
    if provider not in ("doubao", "dashscope", "gemini", "zhipu", "openai_compatible") or not _has_key(provider):
        for cand in ("dashscope", "zhipu", "doubao", "gemini", "openai_compatible"):
            if _has_key(cand):
                provider = cand
                break
        else:
            return None
    return provider, auto_note


def _call_forensic_single_sync(
    settings: RuntimeSettings,
    provider: str,
    prompt_text: str,
    img_paths: list[Path],
) -> tuple[dict[str, Any], str]:
    if provider == "gemini":
        return _call_gemini(settings, prompt_text, img_paths)
    creds = _resolve_cloud_provider_creds(settings, provider)
    assert creds is not None
    api_key, base_url, model_name, _ = creds
    from openai import OpenAI

    client = OpenAI(api_key=api_key.strip(), base_url=base_url.strip() or None, timeout=90.0, max_retries=0)
    parts: list[dict[str, Any]] = [{"type": "text", "text": prompt_text}]
    for p in img_paths:
        b64 = base64.b64encode(p.read_bytes()).decode("ascii")
        parts.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": "high"}})

    kwargs: dict[str, Any] = dict(model=model_name, messages=[{"role": "user", "content": parts}])
    try:
        resp = client.chat.completions.create(**kwargs, temperature=0.2)
    except Exception as exc:
        if getattr(exc, "status_code", None) not in (400, 422) or "temperature" not in str(exc).lower():
            raise
        resp = client.chat.completions.create(**kwargs)
    raw = resp.choices[0].message.content or ""
    parsed = _extract_json_block(raw)
    via_b = provider != "dashscope" and "dashscope" in base_url.lower()
    disp = f"{model_name} (经百炼)" if via_b else model_name
    return parsed, disp


async def _run_forensic_batch_async(
    settings: RuntimeSettings,
    provider: str,
    candidates: list[FusedCandidateEvent],
    utterances: list[UtteranceAnalysis],
    crops_dir: Path,
    system_instruction: str,
    concurrency: int = 6,
    cancel_event: Optional[threading.Event] = None,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> list[ForensicFinding]:
    sem = asyncio.Semaphore(max(1, concurrency))
    completed = 0
    total = len(candidates)

    async def _process_one(cand: FusedCandidateEvent) -> ForensicFinding:
        nonlocal completed
        tr_win = _transcript_around(utterances, cand.timestamp, radius=5.0)
        ta_sum = _summarize_track_a(cand)
        tb_sum = _summarize_track_b(cand)
        finding = ForensicFinding(
            event_id=cand.event_id,
            person_id=cand.person_id,
            timestamp=cand.timestamp,
            start_time=cand.start_time,
            end_time=cand.end_time,
            event_type=cand.event_type,
            sources=list(cand.sources),
            anomaly_score=cand.anomaly_score,
            grid_crop=cand.grid_crop,
            context_crop=cand.context_crop,
            transcript_window=tr_win,
            track_a_summary=ta_sum,
            track_b_summary=tb_sum,
        )

        img_paths: list[Path] = []
        if cand.grid_crop and (crops_dir / cand.grid_crop).exists():
            img_paths.append(crops_dir / cand.grid_crop)
        if cand.context_crop and (crops_dir / cand.context_crop).exists():
            img_paths.append(crops_dir / cand.context_crop)
        if not img_paths:
            finding.error = "缺少视觉网格图"
            completed += 1
            if progress_cb:
                progress_cb(completed, total)
            return finding

        prompt = (
            f"{system_instruction}\n\n"
            f"【事件元信息】编号 {cand.event_id} · 人物 {cand.person_id} · 中心时刻 {cand.timestamp:.2f}s"
            f"（来源：{'+'.join(cand.sources)}，类型：{cand.event_type}）\n"
            f"【A路客观肌肉偏离】{ta_sum}\n"
            f"【B路声音与肢体锚点】{tb_sum}\n"
            f"【前后 5 秒对话上下文】\n{tr_win}\n\n"
            "严格仅返回合法 JSON 对象（不要包含 JSON 之外的任何文字）：\n"
            "{\n"
            '  "frame_sequence_notes": "逐格客观描述 #1 -> #6 的眉眼/嘴部/视线动态变化（40-90字）",\n'
            '  "expression_transition": "一句概括动态切换（如：瞬时微厌恶 → 抿嘴压抑 → 礼貌假笑覆盖）",\n'
            '  "smile_authenticity": "杜氏真笑 | 礼貌假笑 | 无微笑 | 无法判断",\n'
            '  "speech_artifact_ruled_out": true,\n'
            '  "body_context_note": "基于全景语境帧的客观手部/肩颈/躯干姿态描述（未入镜写未入镜）",\n'
            '  "facs_aus_observed": ["AU4", "AU9", "AU24"],\n'
            '  "confidence": "high|medium|low"\n'
            "}\n"
        )

        async with sem:
            last_err = ""
            for attempt in range(3):
                if cancel_event is not None and cancel_event.is_set():
                    finding.error = "已取消"
                    break
                try:
                    parsed, disp_model = await asyncio.to_thread(
                        _call_forensic_single_sync, settings, provider, prompt, img_paths
                    )
                    finding.frame_sequence_notes = str(parsed.get("frame_sequence_notes", "")).strip()[:260]
                    finding.expression_transition = str(parsed.get("expression_transition", "")).strip()[:120]
                    finding.smile_authenticity = str(parsed.get("smile_authenticity", "")).strip()[:40]
                    finding.speech_artifact_ruled_out = bool(parsed.get("speech_artifact_ruled_out", True))
                    finding.body_context_note = str(parsed.get("body_context_note", "")).strip()[:120]
                    raw_aus = parsed.get("facs_aus_observed") or []
                    if isinstance(raw_aus, list):
                        finding.facs_aus_observed = [str(a).strip() for a in raw_aus if str(a).strip()][:8]
                    conf = str(parsed.get("confidence", "medium")).strip().lower()
                    finding.confidence = conf if conf in ("high", "medium", "low") else "medium"  # type: ignore[assignment]
                    finding.model_name = disp_model
                    finding.error = ""
                    break
                except Exception as exc:
                    last_err = safe_error(exc, settings)[:160]
                    if attempt < 2:
                        await asyncio.sleep(1.2 * (2 ** attempt))
            else:
                finding.error = last_err or "精核调用失败"

        completed += 1
        if progress_cb:
            progress_cb(completed, total)
        return finding

    return list(await asyncio.gather(*(_process_one(c) for c in candidates)))


def run_concurrent_forensic_verification(
    settings: RuntimeSettings,
    candidates: list[FusedCandidateEvent],
    utterances: list[UtteranceAnalysis],
    micro_expressions: list[MicroExpressionEvent],
    crops_dir: Path,
    provider_hint: Optional[str] = None,
    step3_prompt: str = "",
    cancel_event: Optional[threading.Event] = None,
    progress_cb: Optional[Callable[[int, int], None]] = None,
    detail_out: Optional[dict[str, Any]] = None,
) -> list[ForensicFinding]:
    """
    Execute Step 3 concurrent forensic VLM verification with `asyncio.Semaphore`,
    exponential backoff, and per-event fault isolation. Also links `grid_crop`,
    `context_crop`, and concise forensic conclusions back onto matching `MicroExpressionEvent`s!
    """
    def _rec(**kw: Any) -> None:
        if detail_out is not None:
            detail_out.update(kw)

    if not candidates:
        _rec(status="skipped", verified_count=0, target_count=0, actual_model="无异常候选")
        return []

    resolved = _resolve_forensic_vlm_provider(settings, provider_hint)
    if resolved is None:
        _rec(
            status="failed",
            verified_count=0,
            target_count=len(candidates),
            error="未配置可用的云端视觉精核模型 API Key",
            actual_model="未配置",
        )
        return []

    provider, auto_note = resolved
    sys_prompt = (step3_prompt or DEFAULT_STEP3_FORENSIC_PROMPT).strip()
    conc = max(1, min(12, int(settings.forensic_concurrency or 6)))

    coro = _run_forensic_batch_async(
        settings=settings,
        provider=provider,
        candidates=candidates,
        utterances=utterances,
        crops_dir=crops_dir,
        system_instruction=sys_prompt,
        concurrency=conc,
        cancel_event=cancel_event,
        progress_cb=progress_cb,
    )
    try:
        asyncio.get_running_loop()
        # Running inside an existing event loop -> execute in dedicated thread loop safely
        holder: list[list[ForensicFinding]] = []
        err_holder: list[BaseException] = []

        def _runner() -> None:
            try:
                holder.append(asyncio.run(coro))
            except BaseException as exc:
                err_holder.append(exc)

        t = threading.Thread(target=_runner, daemon=True)
        t.start()
        t.join()
        if err_holder:
            raise err_holder[0]
        findings = holder[0] if holder else []
    except RuntimeError:
        findings = asyncio.run(coro)

    ok_findings = [f for f in findings if not f.error and (f.frame_sequence_notes or f.expression_transition)]
    used_model = ok_findings[0].model_name if ok_findings else provider
    first_err = next((f.error for f in findings if f.error), "")
    _rec(
        status="ok" if ok_findings else "failed",
        actual_provider=provider,
        actual_model=used_model,
        verified_count=len(ok_findings),
        target_count=len(candidates),
        error="" if ok_findings else (first_err or "精核全部失败"),
        note=auto_note,
    )

    # Back-propagate forensic grid crops & transition notes onto matching MicroExpressionEvents
    for f in findings:
        matched_me: Optional[MicroExpressionEvent] = None
        best_dt = 1.6
        for me in micro_expressions:
            if me.person_id != f.person_id:
                continue
            dt = abs(me.apex_t - f.timestamp)
            if dt < best_dt:
                best_dt = dt
                matched_me = me
        if matched_me is not None:
            if f.grid_crop:
                matched_me.grid_crop = f.grid_crop
            if f.context_crop:
                matched_me.context_crop = f.context_crop
            matched_me.sources = sorted(set(matched_me.sources) | set(f.sources))
            if not f.error and (f.expression_transition or f.frame_sequence_notes):
                summary = f.expression_transition or f.frame_sequence_notes
                if f.smile_authenticity and f.smile_authenticity not in ("无微笑", "无法判断"):
                    summary = f"{summary}（{f.smile_authenticity}）"
                matched_me.cloud_vlm_note = f"[{f.model_name}] {summary}"

    return findings


def dump_debug_artifacts(
    debug_dir: Path,
    baselines: dict[str, Any],
    track_a_events: list[TrackAEvent],
    track_b_events: list[TrackBEvent],
    findings: list[ForensicFinding],
    unified_timeline: dict[str, Any],
) -> None:
    """When DEBUG_SAVE_ARTIFACTS is enabled, dump all intermediate forensic JSONs for inspection."""
    debug_dir.mkdir(parents=True, exist_ok=True)
    (debug_dir / "track_a_baseline.json").write_text(
        json.dumps({k: v.model_dump() for k, v in baselines.items()}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (debug_dir / "track_a_events.json").write_text(
        json.dumps([e.model_dump() for e in track_a_events], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (debug_dir / "track_b_events.json").write_text(
        json.dumps([e.model_dump() for e in track_b_events], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (debug_dir / "step3_forensic_findings.json").write_text(
        json.dumps([f.model_dump() for f in findings], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (debug_dir / "step4_unified_timeline.json").write_text(
        json.dumps(unified_timeline, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
