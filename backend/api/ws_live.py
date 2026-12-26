from __future__ import annotations

import asyncio
import base64
import logging
import time
import uuid
from collections import deque
from datetime import datetime, timezone
from typing import Any, Optional

import cv2
import numpy as np
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from backend.config import load_settings
from backend.core.audio_analyzer import AudioAnalysisResult, AudioAnalyzer, RawUtterance
from backend.core.behavioral_engine import (
    analyze_text_linguistics,
    detect_head_gesture,
    run_behavioral_analysis,
)
from backend.core.llm_reasoner import generate_deep_report
from backend.core.micro_expression import StreamingMicroExpressionTracker
from backend.core.pipeline import get_session_dir, save_metadata, save_result
from backend.core.tracker import MultiFaceTracker
from backend.core.visual_analyzer import FaceFrameMetrics, VisualAnalyzer, crop_face_with_margin
from backend.schemas import (
    EmotionScores,
    FrameFaceOverlay,
    FrameOverlaySample,
    MicroExpressionEvent,
    SessionAnalysisResult,
    SessionMetadata,
    UtteranceAnalysis,
)

logger = logging.getLogger("affectlens.ws_live")

router = APIRouter(tags=["live"])


class LiveSessionProcessor:
    """Stateful real-time webcam analyzer mirroring the full offline precision pipeline."""

    def __init__(self) -> None:
        cfg = load_settings()
        self.cfg = cfg
        self.tracker = MultiFaceTracker(max_faces=min(4, cfg.max_faces))
        self.visual = VisualAnalyzer(
            use_emotieff=True,
            emotion_model="enet_b0_8_va_mtl",
            neural_au_model="off",
            enable_smirk_3d=False,
        )
        self.micro_tracker = StreamingMicroExpressionTracker(window_sec=6.0, cooldown_sec=1.5)
        self.audio = AudioAnalyzer(
            whisper_model_size=cfg.whisper_model,
            enable_funasr_ser=False,
            enable_voiceprint=False,
            asr_provider=cfg.live_asr_provider,
            settings=cfg,
        )
        self.live_asr_provider = cfg.live_asr_provider
        self.live_llm_provider = cfg.live_llm_provider

        self.frames_by_person: dict[str, list[FaceFrameMetrics]] = {}
        self.last_emo_by_person: dict[str, EmotionScores] = {}
        self.blink_times_by_person: dict[str, deque[float]] = {}
        self.in_blink_by_person: dict[str, bool] = {}
        self.micro_events: list[MicroExpressionEvent] = []
        self.raw_utterances: list[RawUtterance] = []
        self.live_utterances: list[UtteranceAnalysis] = []
        self.frame_overlays: list[FrameOverlaySample] = []
        self.frame_count = 0
        self.last_t = 0.0
        self.frame_size = (640, 480)

    def close(self) -> None:
        self.visual.close()

    def reset(self) -> None:
        self.tracker.reset()
        self.micro_tracker = StreamingMicroExpressionTracker(window_sec=6.0, cooldown_sec=1.5)
        self.frames_by_person.clear()
        self.last_emo_by_person.clear()
        self.blink_times_by_person.clear()
        self.in_blink_by_person.clear()
        self.micro_events.clear()
        self.raw_utterances.clear()
        self.live_utterances.clear()
        self.frame_overlays.clear()
        self.frame_count = 0
        self.last_t = 0.0

    def process_jpeg_frame(self, jpeg_b64: str, t_sec: float) -> dict[str, Any]:
        t0 = time.perf_counter()
        raw_bytes = base64.b64decode(jpeg_b64.split(",")[-1])
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        frame_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame_bgr is None:
            return {"type": "frame_result", "t": t_sec, "faces": [], "micro_alerts": [], "latency_ms": 0}

        h, w = frame_bgr.shape[:2]
        self.frame_size = (w, h)
        self.frame_count += 1
        self.last_t = max(self.last_t, t_sec)

        detected = self.tracker.detect_and_track(frame_bgr, t_sec)
        run_cnn = (self.frame_count % 2 == 1)  # Run EmotiEffLib every 2nd frame (~6-8 Hz live)

        overlays: list[FrameFaceOverlay] = []
        alerts: list[dict[str, Any]] = []

        for det in detected:
            metrics = self.visual.analyze_face_crop(
                frame_bgr=frame_bgr,
                t=t_sec,
                person_id=det.person_id,
                bbox_px=det.bbox_px,
                bbox_norm=det.bbox_norm,
                run_emotion_cnn=run_cnn,
                previous_emotions=self.last_emo_by_person.get(det.person_id),
                keep_crop=False,
            )
            if metrics is None:
                continue

            pid = det.person_id
            self.last_emo_by_person[pid] = metrics.emotions
            plist = self.frames_by_person.setdefault(pid, [])
            metrics.blendshapes = {}
            plist.append(metrics)
            # Keep memory bounded (~15 min at 12fps)
            if len(plist) > 10800:
                del plist[:1000]

            if self.frame_count % 5 == 0:
                av_crop, _ = crop_face_with_margin(frame_bgr, det.bbox_px, margin_ratio=0.25)
                self.tracker.update_track_prototype(pid, det.embedding, metrics.face_quality, av_crop)

            # Live blink rate (rolling 12s window)
            b_deque = self.blink_times_by_person.setdefault(pid, deque())
            was_blink = self.in_blink_by_person.get(pid, False)
            if metrics.blink and not was_blink:
                b_deque.append(t_sec)
                self.in_blink_by_person[pid] = True
            elif not metrics.blink:
                self.in_blink_by_person[pid] = False
            while b_deque and t_sec - b_deque[0] > 12.0:
                b_deque.popleft()
            span = max(3.0, min(12.0, t_sec - plist[0].t)) if plist else 6.0
            blink_bpm = round(min(50.0, (len(b_deque) / span) * 60.0), 1)

            # Instantaneous causal stress & cognitive load estimate
            recent = plist[-45:]
            base_tension = float(
                np.median(
                    [
                        0.32 * f.aus["AU4"] + 0.22 * f.aus["AU7"] + 0.30 * f.aus["AU23_24"] + 0.16 * f.aus["AU20"]
                        for f in recent
                    ]
                )
            )
            cur_tension = (
                0.32 * metrics.aus["AU4"]
                + 0.22 * metrics.aus["AU7"]
                + 0.30 * metrics.aus["AU23_24"]
                + 0.16 * metrics.aus["AU20"]
            )
            neg_aro = max(0.0, -metrics.emotions.valence) * (0.45 + 0.55 * max(0.0, metrics.emotions.arousal + 0.2))
            gaze_ex = max(0.0, (metrics.gaze.aversion_deg - 14.0) / 28.0)
            blink_ex = max(0.0, (blink_bpm - 18.0) / 20.0)
            stress = round(
                float(
                    np.clip(
                        (0.14 + 0.90 * max(0.0, cur_tension - base_tension) + 0.42 * cur_tension + 0.42 * neg_aro + 0.22 * min(1.0, gaze_ex) + 0.18 * min(1.0, blink_ex)) * 100.0,
                        4.0,
                        98.0,
                    )
                ),
                1,
            )
            cog = round(
                float(
                    np.clip(
                        (0.15 + 0.52 * metrics.aus["AU4"] + 0.34 * min(1.0, gaze_ex) + 0.24 * metrics.aus["AU23_24"] + (0.16 if blink_bpm < 9.0 else 0.0)) * 100.0,
                        5.0,
                        98.0,
                    )
                ),
                1,
            )

            # Live micro-expression check
            alert_ev = self.micro_tracker.push(metrics)
            if alert_ev is not None:
                self.micro_events.append(alert_ev)
                alerts.append(alert_ev.model_dump())

            top_aus = sorted(
                [(k, round(v, 2)) for k, v in metrics.aus.items() if k != "AU45" and v >= 0.15],
                key=lambda kv: kv[1],
                reverse=True,
            )[:4]
            dom_conf = float(metrics.emotions.scores.get(metrics.emotions.dominant, 0.0))
            ov = FrameFaceOverlay(
                person_id=pid,
                bbox=metrics.bbox_norm,
                face_quality=metrics.face_quality,
                is_frontal=metrics.is_frontal,
                is_active_speaker=(metrics.lip_openness >= 0.16),
                dominant_emotion=metrics.emotions.dominant,
                emotion_confidence=round(dom_conf, 3),
                valence=metrics.emotions.valence,
                arousal=metrics.emotions.arousal,
                duchenne_label=metrics.duchenne.label,
                duchenne_score=metrics.duchenne.duchenne_score,
                gaze=metrics.gaze,
                head_pose=metrics.head_pose,
                top_aus=top_aus,
                stress_score=stress,
                cognitive_load_score=cog,
                landmarks_preview=metrics.landmarks_preview,
            )
            overlays.append(ov)

        if overlays:
            self.frame_overlays.append(FrameOverlaySample(t=round(t_sec, 3), faces=overlays))
            if len(self.frame_overlays) > 6000:
                del self.frame_overlays[:500]

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        primary_metrics = None
        if overlays:
            pid0 = overlays[0].person_id
            latest_m = self.frames_by_person[pid0][-1]
            b_deque = self.blink_times_by_person.get(pid0, deque())
            span = max(3.0, min(12.0, t_sec - self.frames_by_person[pid0][0].t))
            primary_metrics = {
                "person_id": pid0,
                "emotions": latest_m.emotions.scores,
                "aus": latest_m.aus,
                "blink_rate_bpm": round(min(50.0, (len(b_deque) / span) * 60.0), 1),
                "stress_score": overlays[0].stress_score,
                "cognitive_load_score": overlays[0].cognitive_load_score,
                "valence": latest_m.emotions.valence,
                "arousal": latest_m.emotions.arousal,
            }

        return {
            "type": "frame_result",
            "t": round(t_sec, 3),
            "latency_ms": latency_ms,
            "faces": [o.model_dump() for o in overlays],
            "primary_metrics": primary_metrics,
            "micro_alerts": alerts,
        }

    def decode_audio_chunk(
        self,
        pcm_f32_b64: str,
        sr: int = 16000,
        asr_provider: Optional[str] = None,
    ):
        if sr != 16000 or len(pcm_f32_b64) > 1024**2:
            raise ValueError("实时音频块格式或长度异常")
        raw = base64.b64decode(pcm_f32_b64, validate=True)
        pcm = np.frombuffer(raw, dtype=np.float32)
        self.audio.settings = load_settings()
        eff_asr = (asr_provider or self.live_asr_provider or "local").strip()
        return self.audio.transcribe_pcm_chunk(pcm, sr=sr, asr_mode=eff_asr)

    def record_transcript(self, text, acoustic, t_start, t_end):
        if not text:
            return None

        idx = len(self.raw_utterances) + 1
        raw_u = RawUtterance(
            index=idx,
            start_t=round(t_start, 2),
            end_t=round(t_end, 2),
            text=text,
            language="zh",
            acoustic=acoustic,
        )
        self.raw_utterances.append(raw_u)

        # Quick live congruence against face frames in [t_start - 0.4, t_end + 0.4]
        pid = next(iter(self.frames_by_person.keys()), "P1")
        seg_frames = [
            f for f in self.frames_by_person.get(pid, [])
            if t_start - 0.4 <= f.t <= t_end + 0.4
        ]
        sentiment, stance, ling_cues = analyze_text_linguistics(text)
        dom_emo = seg_frames[-1].emotions.dominant if seg_frames else "neutral"
        mean_val = round(float(np.mean([f.emotions.valence for f in seg_frames])), 2) if seg_frames else 0.0
        gesture = detect_head_gesture(seg_frames) if seg_frames else "none"
        recent_micros = [m for m in self.micro_events if t_start - 0.5 <= m.apex_t <= t_end + 0.5]

        cong = 84.0
        tags: list[str] = []
        if sentiment == "positive" and mean_val < -0.15:
            cong -= 18.0
            tags.append("语义积极但面部效价偏负")
        if stance == "affirmative" and gesture == "shake":
            cong -= 18.0
            tags.append("肯定措辞伴随轻微摇头")
        elif stance == "denial" and gesture == "nod":
            cong -= 16.0
            tags.append("否定措辞伴随轻微点头")
        for ev in recent_micros:
            cong -= 13.0
            tags.append(f"触发「{ev.label_zh}」")
        if ling_cues:
            cong -= min(8.0, len(ling_cues) * 4.0)
            tags.extend(ling_cues)
        if acoustic.filler_words:
            cong -= 4.0
            tags.append(f"填充词: {', '.join(acoustic.filler_words[:2])}")
        if not tags:
            tags.append("实时言行信号协调")
        cong = round(float(np.clip(cong, 20.0, 96.0)), 1)
        level = "high_congruence" if cong >= 72 else ("moderate_cues" if cong >= 52 else "notable_incongruence")

        utt = UtteranceAnalysis(
            id=f"LIVE_UTT_{idx:03d}",
            index=idx,
            start_t=round(t_start, 2),
            end_t=round(t_end, 2),
            text=text,
            speaker_id=pid,
            text_sentiment=sentiment,  # type: ignore[arg-type]
            linguistic_cues=ling_cues,
            acoustic=acoustic,
            dominant_face_emotion=dom_emo,
            mean_valence=mean_val,
            head_gesture=gesture,  # type: ignore[arg-type]
            micro_expression_ids=[m.id for m in recent_micros],
            congruence_score=cong,
            credibility_cue_level=level,  # type: ignore[arg-type]
            evidence_tags=tags,
            inferred_thought="；".join(tags),
        )
        self.live_utterances.append(utt)
        return {"type": "transcript_event", "utterance": utt.model_dump()}

    def build_summary_or_save(
        self, save_to_disk: bool = False, title: str = "", provider: Optional[str] = None
    ) -> dict[str, Any]:
        duration = max(1.0, round(self.last_t, 2))
        micro_by_p: dict[str, list[MicroExpressionEvent]] = {}
        for ev in self.micro_events:
            micro_by_p.setdefault(ev.person_id, []).append(ev)

        audio_res = AudioAnalysisResult(
            has_audio=bool(self.raw_utterances),
            language="zh",
            utterances=self.raw_utterances,
            acoustic_stress_timeline=[],
            voice_activity_intervals=[(u.start_t, u.end_t) for u in self.raw_utterances],
        )

        session_id = uuid.uuid4().hex[:12] if save_to_disk else "live_preview"
        avatars: dict[str, str] = {}
        crops_dir = None
        if save_to_disk:
            crops_dir = get_session_dir(session_id) / "crops"
            avatars = self.tracker.save_avatars(crops_dir)

        persons, utterances, _, _ = run_behavioral_analysis(
            frames_by_person=self.frames_by_person,
            micro_by_person=micro_by_p,
            audio_result=audio_res,
            duration_sec=duration,
            avatars=avatars,
            total_sampled_frames=max(1, self.frame_count),
        )
        cfg = load_settings()
        report = generate_deep_report(
            settings=cfg,
            persons=persons,
            utterances=utterances,
            micro_expressions=self.micro_events,
            duration_sec=duration,
            crops_dir=crops_dir,
            provider_override=provider or cfg.llm_provider,
        )

        if save_to_disk:
            now_iso = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
            clean_title = title.strip() or f"实时摄像头记录 {now_iso[11:19]}"
            result = SessionAnalysisResult(
                session_id=session_id,
                title=clean_title,
                source_type="webcam",
                filename="",
                created_at=now_iso,
                duration_sec=duration,
                fps=12.0,
                analysis_fps=12.0,
                width=self.frame_size[0],
                height=self.frame_size[1],
                language="zh",
                primary_person_id=persons[0].person_id if persons else None,
                persons=persons,
                utterances=utterances,
                micro_expressions=self.micro_events,
                frame_overlays=self.frame_overlays,
                report=report,
            )
            save_result(result)
            save_metadata(
                SessionMetadata(
                    session_id=session_id,
                    title=clean_title,
                    source_type="webcam",
                    filename="",
                    created_at=now_iso,
                    status="completed",
                    progress=100.0,
                    stage_label="实时会话已归档",
                    duration_sec=duration,
                    person_count=len(persons),
                    micro_expression_count=len(self.micro_events),
                    overall_congruence_score=report.overall_congruence_score,
                    provider=report.provider,
                )
            )
            return {
                "type": "session_saved",
                "session_id": session_id,
                "report": report.model_dump(),
            }

        return {"type": "summary_result", "report": report.model_dump()}


@router.websocket("/ws/live")
async def websocket_live(ws: WebSocket) -> None:
    from backend.api.routes_analysis import get_active_video_jobs

    origin = ws.headers.get("origin")
    if origin and origin not in {"http://localhost:5173", "http://127.0.0.1:5173",
                                 "http://localhost:8000", "http://127.0.0.1:8000",
                                 f"http://{ws.headers.get('host')}", f"https://{ws.headers.get('host')}"}:
        await ws.close(code=1008)
        return
    await ws.accept()
    processor = await asyncio.to_thread(LiveSessionProcessor)
    active_jobs = get_active_video_jobs()
    await ws.send_json(
        {
            "type": "ready",
            "message": "实时多模态分析引擎已就绪",
            "video_studio_busy": bool(active_jobs),
            "active_video_jobs": active_jobs,
            "recommended_fps": 5 if active_jobs else processor.cfg.live_fps,
        }
    )

    frame_lock = asyncio.Lock()
    audio_task = None

    async def transcribe(pcm, start, end, sr, provider):
        try:
            text, acoustic = await asyncio.to_thread(processor.decode_audio_chunk, pcm, sr, provider)
            async with frame_lock:
                event = processor.record_transcript(text, acoustic, start, end)
            if event:
                await ws.send_json(event)
        except Exception as exc:
            logger.warning("Live ASR skipped: %s", type(exc).__name__)
        finally:
            try:
                await ws.send_json({"type": "audio_ready"})
            except Exception:
                pass

    try:
        while True:
            msg = await ws.receive_json()
            mtype = msg.get("type")
            if mtype in ("summarize", "save_session", "reset") and audio_task:
                await audio_task

            if mtype == "frame":
                img_b64 = msg.get("image", "")
                t_sec = float(msg.get("t", 0.0))
                async with frame_lock:
                    res = await asyncio.to_thread(processor.process_jpeg_frame, img_b64, t_sec)
                res["video_studio_busy"] = bool(get_active_video_jobs())
                await ws.send_json(res)
            elif mtype == "audio_chunk":
                pcm_b64 = msg.get("pcm_f32_b64", "")
                t_start = float(msg.get("t_start", 0.0))
                t_end = float(msg.get("t_end", t_start + 2.5))
                sr = int(msg.get("sr", 16000))
                asr_prov = msg.get("asr_provider")
                if audio_task is None or audio_task.done():
                    audio_task = asyncio.create_task(transcribe(pcm_b64, t_start, t_end, sr, asr_prov))
            elif mtype == "set_config":
                if msg.get("live_asr_provider"):
                    processor.live_asr_provider = str(msg["live_asr_provider"])
                if msg.get("live_llm_provider"):
                    processor.live_llm_provider = str(msg["live_llm_provider"])
                await ws.send_json({"type": "config_ok"})
            elif mtype == "summarize":
                provider = msg.get("provider") or processor.live_llm_provider
                res = await asyncio.to_thread(
                    processor.build_summary_or_save, False, "", provider
                )
                await ws.send_json(res)
            elif mtype == "save_session":
                title = str(msg.get("title", ""))
                provider = msg.get("provider") or processor.live_llm_provider
                res = await asyncio.to_thread(
                    processor.build_summary_or_save, True, title, provider
                )
                await ws.send_json(res)
            elif mtype == "reset":
                await asyncio.to_thread(processor.reset)
                await ws.send_json({"type": "reset_ok"})
            elif mtype == "ping":
                await ws.send_json({"type": "pong"})
    except WebSocketDisconnect:
        logger.info("Live webcam client disconnected")
    except Exception as exc:
        logger.exception("Live webcam WS error: %s", exc)
        try:
            await ws.send_json({"type": "error", "message": str(exc)})
        except Exception:
            pass
    finally:
        if audio_task and not audio_task.done():
            audio_task.cancel()
            await asyncio.gather(audio_task, return_exceptions=True)
        await asyncio.to_thread(processor.close)
