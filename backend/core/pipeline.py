from __future__ import annotations

import gzip
import json
import logging
import threading
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

from backend.config import RuntimeSettings, SESSIONS_DIR, load_settings
from backend.core.audio_analyzer import (
    AudioAnalysisResult,
    AudioAnalyzer,
    RawUtterance,
    extract_audio_wav,
)
from backend.core.behavioral_engine import run_behavioral_analysis
from backend.core.forensic_fusion import (
    dump_debug_artifacts,
    fuse_and_schedule_events,
    generate_forensic_visual_slices,
    run_concurrent_forensic_verification,
)
from backend.core.llm_reasoner import (
    build_heuristic_report,
    build_unified_01s_timeline,
    generate_deep_report,
    verify_micro_expressions_with_cloud_vlm,
)
from backend.core.micro_expression import detect_micro_expressions_for_person
from backend.core.prompt_profiles import get_prompt_profile
from backend.core.speaker_discovery import (
    ConfirmedSpeakerPrototype,
    build_confirmed_prototypes,
)
from backend.core.track_a_engine import (
    TRACK_A_BLENDSHAPE_KEYS,
    attach_freeze_events_to_micros,
    compute_track_a_baseline,
    detect_track_a_events,
)
from backend.core.tracker import MultiFaceTracker
from backend.core.visual_analyzer import (
    FaceFrameMetrics,
    VisualAnalyzer,
    _evaluate_duchenne,
    crop_face_with_margin,
)
from backend.schemas import (
    AU_LABELS,
    AcousticCue,
    ConfirmedSpeakerGroup,
    EMOTION_LABELS,
    EmotionScores,
    ForensicFinding,
    FrameFaceOverlay,
    FrameOverlaySample,
    InnerMonologueEntry,
    MicroExpressionEvent,
    PersonSummary,
    SessionAnalysisResult,
    SessionMetadata,
    TimelinePoint,
    TrackABaseline,
    TrackAEvent,
    TrackBEvent,
)

logger = logging.getLogger("affectlens.pipeline")


class JobCancelledError(Exception):
    """Raised cleanly when user cancels an in-flight analysis job."""


def get_session_dir(session_id: str) -> Path:
    d = SESSIONS_DIR / session_id
    d.mkdir(parents=True, exist_ok=True)
    return d


def atomic_write(path: Path, text: str) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as fh:
        tmp = Path(fh.name)
        try:
            fh.write(text)
            fh.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def save_metadata(meta: SessionMetadata) -> None:
    atomic_write(get_session_dir(meta.session_id) / "metadata.json", meta.model_dump_json())


def load_metadata(session_id: str) -> Optional[SessionMetadata]:
    p = SESSIONS_DIR / session_id / "metadata.json"
    if not p.exists():
        return None
    meta = SessionMetadata.model_validate_json(p.read_text(encoding="utf-8"))
    if meta.filename:
        src = SESSIONS_DIR / session_id / meta.filename
        meta.has_source_video = src.exists()
        if src.exists() and meta.file_size_mb <= 0:
            meta.file_size_mb = round(src.stat().st_size / (1024 * 1024), 2)
    else:
        meta.has_source_video = False
    return meta


def save_result(result: SessionAnalysisResult) -> None:
    sdir = get_session_dir(result.session_id)
    atomic_write(sdir / "analysis.json", result.model_dump_json())


def load_result(session_id: str) -> Optional[SessionAnalysisResult]:
    p = SESSIONS_DIR / session_id / "analysis.json"
    if not p.exists():
        return None
    return SessionAnalysisResult.model_validate_json(p.read_text(encoding="utf-8"))


def recover_stale_sessions(active_session_ids: set[str]) -> int:
    recovered = 0
    if not SESSIONS_DIR.exists():
        return 0
    for child in SESSIONS_DIR.iterdir():
        if not child.is_dir():
            continue
        meta_path = child / "metadata.json"
        if not meta_path.exists():
            continue
        try:
            meta = SessionMetadata.model_validate_json(meta_path.read_text(encoding="utf-8"))
            if meta.status in ("queued", "processing") and meta.session_id not in active_session_ids:
                meta.status = "interrupted"
                meta.eta_seconds = None
                meta.stage_label = "服务重启或意外退出导致中断（原视频已保留，可免重传重试或删除释放空间）"
                if meta.filename:
                    src = child / meta.filename
                    meta.has_source_video = src.exists()
                    if src.exists():
                        meta.file_size_mb = round(src.stat().st_size / (1024 * 1024), 2)
                save_metadata(meta)
                recovered += 1
        except Exception as exc:
            logger.warning("Failed checking stale session %s: %s", child.name, exc)
    if recovered:
        logger.info("Recovered %d interrupted session(s) from previous run.", recovered)
    return recovered


def list_all_sessions() -> list[SessionMetadata]:
    items: list[SessionMetadata] = []
    if not SESSIONS_DIR.exists():
        return items
    for child in SESSIONS_DIR.iterdir():
        if not child.is_dir():
            continue
        meta_path = child / "metadata.json"
        if meta_path.exists():
            try:
                m = load_metadata(child.name)
                if m is not None:
                    items.append(m)
            except Exception as exc:
                logger.warning("Skipping corrupt metadata %s: %s", meta_path, exc)
    items.sort(key=lambda m: m.created_at, reverse=True)
    return items


def _save_audio_cache(cache_path: Path, res: AudioAnalysisResult) -> None:
    payload = {
        "has_audio": res.has_audio,
        "language": res.language,
        "ser_backend": res.ser_backend,
        "asr_backend": res.asr_backend,
        "inference_devices": res.inference_devices,
        "acoustic_stress_timeline": res.acoustic_stress_timeline,
        "voice_activity_intervals": res.voice_activity_intervals,
        "track_b_multimodal_used": res.track_b_multimodal_used,
        "voiceprint_aligned": res.voiceprint_aligned,
        "track_b_events": [e.model_dump() for e in res.track_b_events],
        "utterances": [
            {
                "index": u.index,
                "start_t": u.start_t,
                "end_t": u.end_t,
                "text": u.text,
                "language": u.language,
                "words": u.words,
                "voice_cluster_id": u.voice_cluster_id,
                "chunk_index": u.chunk_index,
                "acoustic": u.acoustic.model_dump(),
            }
            for u in res.utterances
        ],
    }
    tmp = cache_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    tmp.replace(cache_path)


def _load_audio_cache(cache_path: Path, expected_asr: str) -> Optional[AudioAnalysisResult]:
    if not cache_path.exists():
        return None
    try:
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        cached_backend = str(raw.get("asr_backend", "local_whisper"))
        # Invalidate cache if user explicitly switched ASR provider (e.g. local -> cloud_gemini)
        if expected_asr == "local" and cached_backend != "local_whisper":
            return None
        if expected_asr != "local" and expected_asr not in cached_backend:
            return None
        utts = [
            RawUtterance(
                index=int(u["index"]),
                start_t=float(u["start_t"]),
                end_t=float(u["end_t"]),
                text=str(u["text"]),
                language=str(u.get("language", "zh")),
                words=list(u.get("words", [])),
                voice_cluster_id=u.get("voice_cluster_id"),
                chunk_index=int(u.get("chunk_index", 0)),
                acoustic=AcousticCue(**u.get("acoustic", {})),
            )
            for u in raw.get("utterances", [])
        ]
        tb_events = [TrackBEvent(**e) for e in raw.get("track_b_events", []) if isinstance(e, dict)]
        return AudioAnalysisResult(
            has_audio=bool(raw.get("has_audio", False)),
            language=str(raw.get("language", "zh")),
            utterances=utts,
            acoustic_stress_timeline=[
                (float(a), float(b)) for a, b in raw.get("acoustic_stress_timeline", [])
            ],
            voice_activity_intervals=[
                (float(a), float(b)) for a, b in raw.get("voice_activity_intervals", [])
            ],
            ser_backend=str(raw.get("ser_backend", "prosody")),
            asr_backend=cached_backend,
            inference_devices=raw.get("inference_devices", {}),
            track_b_events=tb_events,
            track_b_multimodal_used=bool(raw.get("track_b_multimodal_used", False)),
            voiceprint_aligned=bool(raw.get("voiceprint_aligned", False)),
        )
    except Exception as exc:
        logger.warning("Ignoring corrupt audio cache %s: %s", cache_path, exc)
        return None


def run_video_pipeline(
    session_id: str,
    video_path: Path,
    title: str,
    settings: Optional[RuntimeSettings] = None,
    provider_override: Optional[str] = None,
    asr_provider_override: Optional[str] = None,
    vision_verify_override: Optional[str] = None,
    analysis_fps_override: Optional[int] = None,
    confirmed_speakers: Optional[list[ConfirmedSpeakerGroup]] = None,
    expected_speaker_count: Optional[int] = None,
    focus_context: str = "",
    progress_cb: Optional[Callable[[float, str, Optional[float]], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> SessionAnalysisResult:
    """
    Full guided multimodal video pipeline supporting:
      - User-confirmed speaker prototypes (eliminates duplicate P1..P6 tracks!)
      - Per-stage Local vs Cloud API switching (ASR / Vision VLM verify / Reasoning LLM)
      - FunASR CAM++ voiceprint diarization + Global Voice x Lip-Motion bijection
    """
    t0 = time.perf_counter()
    cfg = settings or load_settings()
    sdir = get_session_dir(session_id)
    crops_dir = sdir / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)
    file_size_mb = round(video_path.stat().st_size / (1024 * 1024), 2) if video_path.exists() else 0.0

    def _check_cancel() -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError("用户已中止当前分析任务")

    def _report(pct: float, label: str, eta_sec: Optional[float] = None) -> None:
        if progress_cb:
            progress_cb(pct, label, eta_sec)

    # Build user-confirmed speaker prototypes if provided
    confirmed_prototypes: list[ConfirmedSpeakerPrototype] = []
    display_names: dict[str, str] = {}
    if confirmed_speakers:
        confirmed_prototypes = build_confirmed_prototypes(sdir, confirmed_speakers)
        for proto in confirmed_prototypes:
            display_names[proto.person_id] = proto.display_name

    eff_speaker_count = (
        len(confirmed_prototypes)
        if confirmed_prototypes
        else (expected_speaker_count or None)
    )
    eff_asr = (asr_provider_override or cfg.asr_provider or "local").strip()
    eff_vision_verify = (vision_verify_override or cfg.vision_verify_mode or "local").strip()
    active_provider = (provider_override or cfg.llm_provider or "heuristic").strip()
    active_profile = get_prompt_profile(cfg.active_prompt_profile_id)

    _check_cancel()
    _report(3.0, "正在读取视频元信息与提取音轨...", None)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频文件: {video_path.name}")

    native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    if native_fps <= 1.0 or native_fps > 120.0:
        native_fps = 25.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    est_duration = frame_count / native_fps if frame_count > 0 else 0.0

    # Stage 1: Audio, ASR & Voiceprint Speaker Diarization
    _check_cancel()
    audio_cache_path = sdir / "audio_cache.json"
    audio_result = _load_audio_cache(audio_cache_path, eff_asr)
    if audio_result and eff_speaker_count and cfg.enable_voiceprint_diarization:
        voices = {u.voice_cluster_id for u in audio_result.utterances if u.voice_cluster_id}
        if len(voices) != eff_speaker_count and (voices or eff_speaker_count > 1):
            audio_result = None
    if audio_result is not None:
        # If cache predates global CAM++ cross-chunk alignment and >=2 speakers, align in-place (~1.5s)
        if (
            eff_speaker_count
            and eff_speaker_count >= 2
            and cfg.enable_voiceprint_diarization
            and not audio_result.voiceprint_aligned
            and len(audio_result.utterances) >= 2
        ):
            wav_path = sdir / "audio_16k.wav"
            if not wav_path.exists() or wav_path.stat().st_size < 1024:
                wav_path = extract_audio_wav(video_path, wav_path)  # type: ignore[assignment]
            if wav_path and wav_path.exists():
                import librosa

                _report(18.5, f"正在对缓存语音执行 FunASR CAM++ 全局声纹校准（{eff_speaker_count} 人）...", None)
                y_c, sr_c = librosa.load(str(wav_path), sr=16000, mono=True)
                aa_align = AudioAnalyzer(enable_funasr_ser=False, enable_voiceprint=True, settings=cfg)
                is_cc = audio_result.asr_backend in ("cloud_dashscope", "cloud_gemini")
                c_sec = 150.0 if audio_result.asr_backend == "cloud_gemini" else (45.0 if audio_result.track_b_multimodal_used else 120.0)
                if aa_align._cluster_utterance_voiceprints(
                    y_c, sr_c, audio_result.utterances, eff_speaker_count,
                    is_cloud_chunked=is_cc, chunk_sec=c_sec, track_b_events=audio_result.track_b_events,
                ):
                    audio_result.voiceprint_aligned = True
                    _save_audio_cache(audio_cache_path, audio_result)
        _report(19.0, f"已复用断点缓存的语音转写结果（{len(audio_result.utterances)} 条发言）...", None)
    else:
        wav_path = sdir / "audio_16k.wav"
        if not wav_path.exists() or wav_path.stat().st_size < 1024:
            wav_path = extract_audio_wav(video_path, wav_path)  # type: ignore[assignment]
        _check_cancel()
        audio_analyzer = AudioAnalyzer(
            whisper_model_size=cfg.whisper_model,
            enable_funasr_ser=cfg.enable_funasr_ser,
            enable_voiceprint=cfg.enable_voiceprint_diarization,
            asr_provider=eff_asr,
            settings=cfg,
        )
        audio_result = audio_analyzer.analyze_wav(
            wav_path,
            progress_cb=lambda pct, msg: _report(pct, msg, None),
            cancel_event=cancel_event,
            expected_speakers=eff_speaker_count,
            speaker_names=list(display_names.values()),
            video_path=video_path,
            track_b_prompt=active_profile.track_b_prompt,
        )
        _check_cancel()
        _save_audio_cache(audio_cache_path, audio_result)
        del audio_analyzer

    _check_cancel()
    _report(
        20.0,
        f"语音与声纹分析完成（{len(audio_result.utterances)} 条发言 · {audio_result.asr_backend}），初始化视觉高精度引擎...",
        None,
    )

    # Stage 2: High-FPS Visual Extraction (Guided by user-confirmed speakers when provided!)
    req_fps = float(analysis_fps_override or cfg.analysis_fps)
    target_fps = max(5.0, min(req_fps, native_fps))
    sample_stride = max(1, int(round(native_fps / max(1.0, target_fps))))
    effective_fps = native_fps / sample_stride
    emo_cnn_stride = max(1, int(round(effective_fps / 8.0)))
    target_overlay_fps = min(8.0, 6000 / est_duration) if est_duration > 180.0 else 12.0
    overlay_stride = max(1, int(round(effective_fps / target_overlay_fps)),
                         int(np.ceil(est_duration * effective_fps / 6000)))

    tracker = MultiFaceTracker(
        max_faces=eff_speaker_count or cfg.max_faces,
        detect_max_width=960,
        confirmed_prototypes=confirmed_prototypes or None,
        reuse_stable_embeddings=effective_fps >= 20,
    )
    visual = VisualAnalyzer(
        use_emotieff=True,
        emotion_model=cfg.emotion_model,
        neural_au_model=cfg.neural_au_model,
        enable_smirk_3d=cfg.enable_smirk_3d,
    )
    has_neural_vision = (visual.neural_au is not None) or (visual.smirk_3d is not None)
    neural_is_cuda = bool(
        (visual.neural_au is not None and visual.neural_au.device.type == "cuda")
        or (visual.smirk_3d is not None and visual.smirk_3d.device.type == "cuda")
    )
    target_neural_fps = 12.0 if neural_is_cuda else 3.5
    neural_stride = max(1, int(round(effective_fps / target_neural_fps)))
    neural_batch_size = 32 if neural_is_cuda else 16
    neural_batch: list[tuple[FaceFrameMetrics, np.ndarray]] = []
    neural_calibrated_frames = 0

    frames_by_person: dict[str, list[FaceFrameMetrics]] = {}
    last_emo_by_person: dict[str, EmotionScores] = {}
    raw_overlay_samples: list[tuple[float, list[FaceFrameMetrics]]] = []

    frame_idx = 0
    sampled_idx = 0
    last_t = 0.0
    vis_t0 = time.perf_counter()
    try:
        while True:
            if frame_idx % 8 == 0:
                _check_cancel()
            ret, frame_bgr = cap.read()
            if not ret:
                break
            if frame_idx % sample_stride != 0:
                frame_idx += 1
                continue

            t_sec = frame_idx / native_fps
            last_t = t_sec
            detected = tracker.detect_and_track(frame_bgr, t_sec)
            run_cnn = (sampled_idx % emo_cnn_stride == 0)
            is_overlay_frame = (sampled_idx % overlay_stride == 0)
            run_neural_here = has_neural_vision and (sampled_idx % neural_stride == 0)

            frame_metrics_here: list[FaceFrameMetrics] = []
            for det in detected:
                metrics = visual.analyze_face_crop(
                    frame_bgr=frame_bgr,
                    t=t_sec,
                    person_id=det.person_id,
                    bbox_px=det.bbox_px,
                    bbox_norm=det.bbox_norm,
                    run_emotion_cnn=run_cnn,
                    previous_emotions=last_emo_by_person.get(det.person_id),
                    keep_crop=False,
                    extract_dense_mesh=(cfg.save_dense_face_mesh and is_overlay_frame),
                )
                if metrics is None:
                    continue
                last_emo_by_person[det.person_id] = metrics.emotions
                frames_by_person.setdefault(det.person_id, []).append(metrics)
                frame_metrics_here.append(metrics)

                if run_neural_here and metrics.face_quality >= 0.25:
                    n_crop, _ = crop_face_with_margin(frame_bgr, det.bbox_px, margin_ratio=0.25)
                    if n_crop.size > 0 and min(n_crop.shape[:2]) >= 24:
                        neural_batch.append((metrics, cv2.resize(n_crop, (256, 256), interpolation=cv2.INTER_LINEAR)))

                if sampled_idx % 4 == 0:
                    avatar_crop, _ = crop_face_with_margin(frame_bgr, det.bbox_px, margin_ratio=0.25)
                    tracker.update_track_prototype(
                        det.person_id, det.embedding, metrics.face_quality, avatar_crop
                    )

            if len(neural_batch) >= neural_batch_size:
                neural_calibrated_frames += visual.apply_neural_calibration_batch(
                    neural_batch, batch_size=neural_batch_size
                )
                neural_batch.clear()

            for fm in frame_metrics_here:
                # Retain ONLY the compact 22 Track A blendshape keys until Stage 3a completes!
                fm.blendshapes = {k: v for k, v in fm.blendshapes.items() if k in TRACK_A_BLENDSHAPE_KEYS}
                if not is_overlay_frame:
                    fm.landmarks_preview = []
                    fm.dense_mesh_478 = None
            if is_overlay_frame and frame_metrics_here:
                raw_overlay_samples.append((round(t_sec, 3), frame_metrics_here))

            sampled_idx += 1
            frame_idx += 1

            if frame_count > 0 and sampled_idx % 15 == 0:
                frac = min(1.0, frame_idx / float(frame_count))
                pct = 20.0 + 55.0 * frac
                elapsed_vis = max(0.1, time.perf_counter() - vis_t0)
                eta = (elapsed_vis / max(0.01, frac)) * (1.0 - frac) + 6.0 if frac > 0.02 else None
                au_tag = " · 41-AU精测" if visual.neural_au is not None else ""
                sm_tag = "+3D" if visual.smirk_3d is not None else ""
                _report(
                    round(pct, 1),
                    f"正在分析人脸微表情与动作单元 ({t_sec:.1f}s / {est_duration:.1f}s · {effective_fps:.0f}fps{au_tag}{sm_tag})...",
                    round(eta, 1) if eta is not None else None,
                )

        if neural_batch:
            neural_calibrated_frames += visual.apply_neural_calibration_batch(
                neural_batch, batch_size=neural_batch_size
            )
            neural_batch.clear()
    finally:
        cap.release()
        visual_emotion_backend = visual.emotion_backend_label
        visual_neural_au_backend = visual.neural_au_label
        visual_smirk_3d_backend = visual.smirk_3d_label
        visual_emo_device = "cuda" if visual._emotion_cuda else ("onnx" if visual.emotieff else "au")
        visual.close()

    # Smoothly propagate pixel-level OpenGraphAU calibration bias to intermediate frames within 0.45s
    if neural_calibrated_frames > 0:
        for flist in frames_by_person.values():
            last_cal: Optional[FaceFrameMetrics] = None
            for fm in flist:
                if fm.neural_au_calibrated:
                    last_cal = fm
                elif last_cal is not None and (fm.t - last_cal.t) <= 0.45:
                    for k, cv_val in last_cal.aus.items():
                        if k == "AU45":
                            continue
                        fm.aus[k] = round(0.55 * cv_val + 0.45 * float(fm.aus.get(k, 0.0)), 4)
                    fm.asymmetry = round(max(fm.asymmetry, last_cal.asymmetry * 0.85), 4)
                    fm.duchenne = _evaluate_duchenne(fm.aus, fm.blendshapes)
                    fm.neural_au_calibrated = True

    # Save compact gzipped 478-point Face Mesh sidecar (lazy-loaded by VideoCanvasPlayer when user enables 478网格!)
    dense_mesh_available = False
    if cfg.save_dense_face_mesh and raw_overlay_samples:
        mesh_samples = []
        for t_val, f_list in raw_overlay_samples:
            m_faces = []
            for fm in f_list:
                if fm.dense_mesh_478:
                    m_faces.append({"person_id": fm.person_id, "pts": fm.dense_mesh_478})
                fm.dense_mesh_478 = None
            if m_faces:
                mesh_samples.append({"t": t_val, "faces": m_faces})
        if mesh_samples:
            mesh_path = sdir / "face_mesh.json.gz"
            try:
                raw_bytes = json.dumps({"scale": 10000, "samples": mesh_samples}, separators=(",", ":")).encode("utf-8")
                with gzip.open(mesh_path, "wb", compresslevel=6) as gz:
                    gz.write(raw_bytes)
                dense_mesh_available = True
            except Exception as mesh_exc:
                logger.warning("Failed writing face_mesh.json.gz: %s", mesh_exc)

    _check_cancel()
    duration_sec = round(max(est_duration, last_t, 0.5), 2)
    avatars = tracker.save_avatars(crops_dir)

    if len(frames_by_person) > 1 and not confirmed_prototypes:
        min_keep = max(4, int(effective_fps * 0.35))
        filtered = {pid: flist for pid, flist in frames_by_person.items() if len(flist) >= min_keep}
        if filtered:
            frames_by_person = filtered

    # Stage 3: Micro-Expression Spotting + 3-frame strip extraction
    _report(77.0, "正在捕捉 40–550ms 微表情突变与杜兴真假笑...", 8.0)

    cap_crops = cv2.VideoCapture(str(video_path))
    read_frame = _crop_reader(cap_crops, native_fps)
    crop_requests = 0

    def _fetch_crop_at(t_sec: float, bbox_px: tuple[int, int, int, int]) -> Optional[np.ndarray]:
        nonlocal crop_requests
        _check_cancel()
        crop_requests += 1
        if crop_requests % 120 == 0:
            _report(77.0, f"正在提取微表情三帧切片（{crop_requests} 帧）...", None)
        frm = read_frame(t_sec)
        if frm is None:
            return None
        crop, _ = crop_face_with_margin(frm, bbox_px, margin_ratio=0.32)
        return crop

    micro_by_person: dict[str, list[MicroExpressionEvent]] = {}
    all_micros: list[MicroExpressionEvent] = []
    try:
        for pid, flist in frames_by_person.items():
            _check_cancel()
            evs = detect_micro_expressions_for_person(
                person_id=pid,
                frames=flist,
                crops_dir=crops_dir,
                frame_crop_fetcher=_fetch_crop_at,
            )
            micro_by_person[pid] = evs
            all_micros.extend(evs)
    finally:
        cap_crops.release()

    all_micros.sort(key=lambda m: m.onset_t)

    # Stage 3a: Track A personal muscle baselines + weighted spike & abnormal freeze detection
    _check_cancel()
    _report(79.5, "A路 · 正在计算个人情绪肌肉基线并检测异常僵直（Freeze）...", 7.0)
    track_a_baselines: dict[str, TrackABaseline] = {}
    all_track_a_events: list[TrackAEvent] = []
    for pid, flist in frames_by_person.items():
        base = compute_track_a_baseline(pid, flist)
        track_a_baselines[pid] = base
        ta_evs = detect_track_a_events(pid, flist, base, existing_micros=micro_by_person.get(pid, []))
        all_track_a_events.extend(ta_evs)
        micro_by_person[pid] = attach_freeze_events_to_micros(micro_by_person.get(pid, []), ta_evs)
        # Release temporary Track A blendshapes & 50-dim vectors now that Track A is complete
        for fm in flist:
            fm.blendshapes = {}
            fm.smirk_exp_50d = None
    all_micros = sorted(
        [m for evs in micro_by_person.values() for m in evs],
        key=lambda m: m.onset_t,
    )

    # Stage 4: Behavioral Fusion (Global Voiceprint x Lip-Motion ASD + Stress/Cog-Load + Utterance Congruence)
    _check_cancel()
    _report(81.5, "正在联合声纹与唇动归属说话人并计算言行一致性...", 6.0)
    persons, utterances, frame_sc_maps, active_speaker_by_t = run_behavioral_analysis(
        frames_by_person=frames_by_person,
        micro_by_person=micro_by_person,
        audio_result=audio_result,
        duration_sec=duration_sec,
        avatars=avatars,
        total_sampled_frames=max(1, sampled_idx),
        display_names=display_names,
    )

    # Stage 4b: Dual-Track Fusion + 2x3 HD Face Sequence Grid Slicing + Step 3 Async Concurrent Forensic VLM
    _check_cancel()
    primary_pid = persons[0].person_id if persons else "P1"
    fused_candidates = fuse_and_schedule_events(
        track_a_events=all_track_a_events,
        track_b_events=audio_result.track_b_events,
        utterances=utterances,
        duration_sec=duration_sec,
        default_person_id=primary_pid,
        merge_gap_sec=float(cfg.forensic_merge_gap_sec or 1.5),
        max_events_per_min=int(cfg.forensic_max_events_per_min or 7),
    )
    debug_dir = (sdir / "forensic_debug") if cfg.debug_save_artifacts else None
    if fused_candidates:
        _report(
            83.0,
            f"正在流式裁切 {len(fused_candidates)} 组 2×{3 if cfg.forensic_grid_frames == 6 else 4} 高清人脸时序网格图与全景语境帧...",
            5.0,
        )
        generate_forensic_visual_slices(
            video_path=video_path,
            duration_sec=duration_sec,
            candidates=fused_candidates,
            frames_by_person=frames_by_person,
            crops_dir=crops_dir,
            grid_frames=int(cfg.forensic_grid_frames or 6),
            debug_dir=debug_dir,
            cancel_event=cancel_event,
        )

    vlm_detail: dict = {"status": "local_only", "verified_count": 0, "target_count": len(fused_candidates), "actual_model": "仅本地量化"}
    forensic_findings: list[ForensicFinding] = []
    if eff_vision_verify != "local" and fused_candidates:
        _check_cancel()
        vlm_hint = None if eff_vision_verify == "cloud_vlm" else eff_vision_verify
        vlm_label = vlm_hint or active_provider
        _report(
            84.5,
            f"Step 3 · 并发法医精核（{vlm_label}，并发 {cfg.forensic_concurrency}，共 {len(fused_candidates)} 组时序网格）...",
            6.0,
        )
        forensic_findings = run_concurrent_forensic_verification(
            settings=cfg,
            candidates=fused_candidates,
            utterances=utterances,
            micro_expressions=all_micros,
            crops_dir=crops_dir,
            provider_hint=vlm_hint,
            step3_prompt=active_profile.step3_forensic_prompt,
            cancel_event=cancel_event,
            progress_cb=lambda done, tot: _report(
                round(84.5 + 5.5 * (done / max(1, tot)), 1),
                f"Step 3 · 视觉法医时序精核进度：{done}/{tot} 组网格已完成...",
                max(1.0, (tot - done) * 0.8),
            ),
            detail_out=vlm_detail,
        )
        if vlm_detail.get("status") == "ok":
            note_s = f"（{vlm_detail['note']}）" if vlm_detail.get("note") else ""
            _report(
                90.5,
                f"Step 3 视觉法医精核完成：{vlm_detail.get('actual_model')} 已核验 {vlm_detail.get('verified_count')}/{vlm_detail.get('target_count')} 组网格{note_s}",
                3.0,
            )
        elif vlm_detail.get("status") == "failed":
            _report(
                90.5,
                f"⚠️ 云端视觉精核未生效（{vlm_detail.get('error') or '未知原因'}），已保留本地量化与网格切片",
                3.0,
            )
    elif fused_candidates:
        for cand in fused_candidates:
            for me in all_micros:
                if me.person_id == cand.person_id and abs(me.apex_t - cand.timestamp) < 1.6:
                    if cand.grid_crop and not me.grid_crop:
                        me.grid_crop = cand.grid_crop
                    if cand.context_crop and not me.context_crop:
                        me.context_crop = cand.context_crop
                    me.sources = sorted(set(me.sources) | set(cand.sources))
                    break

    frame_overlays: list[FrameOverlaySample] = []
    for t_val, f_list in raw_overlay_samples:
        active_sp = active_speaker_by_t.get(t_val)
        overlays: list[FrameFaceOverlay] = []
        for fm in f_list:
            if fm.person_id not in frames_by_person:
                continue
            st, cg = frame_sc_maps.get(fm.person_id, {}).get(fm.t, (25.0, 25.0))
            top_aus = sorted(
                [(k, round(v, 2)) for k, v in fm.aus.items() if k != "AU45" and v >= 0.18],
                key=lambda kv: kv[1],
                reverse=True,
            )[:4]
            dom_conf = float(fm.emotions.scores.get(fm.emotions.dominant, 0.0))
            overlays.append(
                FrameFaceOverlay(
                    person_id=fm.person_id,
                    bbox=fm.bbox_norm,
                    face_quality=fm.face_quality,
                    is_frontal=fm.is_frontal,
                    is_active_speaker=(fm.person_id == active_sp),
                    dominant_emotion=fm.emotions.dominant,
                    emotion_confidence=round(dom_conf, 3),
                    valence=fm.emotions.valence,
                    arousal=fm.emotions.arousal,
                    duchenne_label=fm.duchenne.label,
                    duchenne_score=fm.duchenne.duchenne_score,
                    gaze=fm.gaze,
                    head_pose=fm.head_pose,
                    top_aus=top_aus,
                    stress_score=st,
                    cognitive_load_score=cg,
                    landmarks_preview=fm.landmarks_preview,
                )
            )
        frame_overlays.append(FrameOverlaySample(t=t_val, faces=overlays))

    # Stage 5: Step 4 Unified 0.1s Timeline Mind-Reading Deep Report + Chronological Inner Monologue Stream
    _check_cancel()
    _report(92.0, f"Step 4 · 正在按 0.1s 统一时间轴生成四层读心报告与实时思绪流（{active_provider} · 方案「{active_profile.name}」）...", 4.0)
    monologue_stream: list[InnerMonologueEntry] = []
    report = generate_deep_report(
        settings=cfg,
        persons=persons,
        utterances=utterances,
        micro_expressions=all_micros,
        duration_sec=duration_sec,
        crops_dir=crops_dir,
        provider_override=active_provider,
        focus_context=focus_context,
        track_a_baselines=track_a_baselines,
        track_b_events=audio_result.track_b_events,
        forensic_findings=forensic_findings,
        prompt_profile_id=active_profile.id,
        monologue_out=monologue_stream,
    )

    if debug_dir is not None:
        try:
            unified_dbg = build_unified_01s_timeline(
                persons=persons,
                utterances=utterances,
                micro_expressions=all_micros,
                track_a_baselines=track_a_baselines,
                track_b_events=audio_result.track_b_events,
                forensic_findings=forensic_findings,
            )
            dump_debug_artifacts(
                debug_dir,
                track_a_baselines,
                all_track_a_events,
                audio_result.track_b_events,
                forensic_findings,
                unified_dbg,
            )
        except Exception as dbg_exc:
            logger.warning("Debug artifact dump skipped: %s", dbg_exc)

    stage1_asr_model = {
        "cloud_dashscope": f"百炼 {cfg.dashscope_asr_model}" + (" (音画双路)" if audio_result.track_b_multimodal_used else ""),
        "cloud_gemini": f"Gemini {cfg.gemini_model}",
        "cloud_openai": f"OpenAI {cfg.openai_asr_model}",
        "local_whisper": f"本地 Whisper {cfg.whisper_model}",
    }.get(audio_result.asr_backend, audio_result.asr_backend)

    _check_cancel()
    elapsed = round(time.perf_counter() - t0, 2)
    result = SessionAnalysisResult(
        session_id=session_id,
        title=title,
        source_type="video",
        filename=video_path.name,
        created_at=datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        duration_sec=duration_sec,
        fps=round(native_fps, 2),
        analysis_fps=round(effective_fps, 2),
        width=width,
        height=height,
        language=audio_result.language,
        primary_person_id=persons[0].person_id if persons else None,
        persons=persons,
        utterances=utterances,
        micro_expressions=all_micros,
        frame_overlays=frame_overlays,
        track_a_baselines=track_a_baselines,
        track_b_events=audio_result.track_b_events,
        forensic_findings=forensic_findings,
        inner_monologue_stream=monologue_stream,
        report=report,
        processing_stats={
            "elapsed_sec": elapsed,
            "sampled_frames": sampled_idx,
            "has_audio": audio_result.has_audio,
            "asr_backend": audio_result.asr_backend,
            "stage1_asr_model": stage1_asr_model,
            "track_b_multimodal": audio_result.track_b_multimodal_used,
            "track_b_event_count": len(audio_result.track_b_events),
            "track_a_freeze_count": sum(1 for e in all_track_a_events if e.event_type == "freeze"),
            "forensic_event_count": len(fused_candidates),
            "monologue_count": len(monologue_stream),
            "prompt_profile_id": active_profile.id,
            "prompt_profile_name": active_profile.name,
            "inference_devices": {
                **audio_result.inference_devices,
                "emotieff": visual_emo_device,
            },
            "emotion_backend": visual_emotion_backend,
            "neural_au_backend": visual_neural_au_backend,
            "smirk_3d_backend": visual_smirk_3d_backend,
            "neural_calibrated_frames": neural_calibrated_frames,
            "dense_mesh_available": dense_mesh_available,
            "ser_backend": audio_result.ser_backend,
            "vision_verify": eff_vision_verify,
            "stage2_vlm_status": vlm_detail.get("status", "local_only"),
            "stage2_vlm_model": vlm_detail.get("actual_model", "仅本地量化"),
            "stage2_vlm_verified_count": vlm_detail.get("verified_count", 0),
            "stage2_vlm_error": vlm_detail.get("error", ""),
            "stage2_vlm_note": vlm_detail.get("note", ""),
            "guided_speakers": bool(confirmed_prototypes),
            "whisper_model": cfg.whisper_model,
        },
    )
    save_result(result)

    meta = SessionMetadata(
        session_id=session_id,
        title=title,
        source_type="video",
        filename=video_path.name,
        created_at=result.created_at,
        status="completed",
        progress=100.0,
        stage_label="分析完成",
        duration_sec=duration_sec,
        person_count=len(persons),
        micro_expression_count=len(all_micros),
        overall_congruence_score=report.overall_congruence_score,
        provider=report.provider,
        file_size_mb=file_size_mb,
        eta_seconds=0.0,
        has_source_video=video_path.exists(),
    )
    save_metadata(meta)
    return result


def reanalyze_session_llm(
    session_id: str,
    provider_override: Optional[str] = None,
    focus_context: str = "",
    prompt_profile_id: Optional[str] = None,
) -> SessionAnalysisResult:
    result = load_result(session_id)
    if result is None:
        raise FileNotFoundError(f"Session {session_id} not found")
    cfg = load_settings()
    crops_dir = get_session_dir(session_id) / "crops"
    active_prof = get_prompt_profile(prompt_profile_id or cfg.active_prompt_profile_id)
    monologue_stream: list[InnerMonologueEntry] = []
    report = generate_deep_report(
        settings=cfg,
        persons=result.persons,
        utterances=result.utterances,
        micro_expressions=result.micro_expressions,
        duration_sec=result.duration_sec,
        crops_dir=crops_dir,
        provider_override=provider_override or cfg.llm_provider,
        focus_context=focus_context,
        track_a_baselines=result.track_a_baselines or None,
        track_b_events=result.track_b_events or None,
        forensic_findings=result.forensic_findings or None,
        prompt_profile_id=active_prof.id,
        monologue_out=monologue_stream,
    )
    result.report = report
    if monologue_stream:
        result.inner_monologue_stream = monologue_stream
    result.processing_stats["prompt_profile_id"] = active_prof.id
    result.processing_stats["prompt_profile_name"] = active_prof.name
    result.processing_stats["monologue_count"] = len(result.inner_monologue_stream)
    save_result(result)

    meta = load_metadata(session_id)
    if meta is not None:
        meta.provider = report.provider
        meta.overall_congruence_score = report.overall_congruence_score
        save_metadata(meta)
    return result


def merge_session_speakers(
    session_id: str,
    groups: list[ConfirmedSpeakerGroup],
    reanalyze_llm: bool = False,
) -> SessionAnalysisResult:
    """
    Post-hoc instant speaker consolidation on an already-analyzed session!
    Merges duplicate tracks (e.g. P1+P2+P6 -> Girl, P3+P4+P5 -> Guy), drops
    unselected noise tracks, merges timelines/micro-expressions/utterances/overlays,
    and optionally regenerates the LLM report — in < 1 second without re-decoding video!
    """
    result = load_result(session_id)
    if result is None:
        raise FileNotFoundError(f"Session {session_id} not found")
    if not groups:
        raise ValueError("至少需要保留 1 位人物分组")

    old_by_id = {p.person_id: p for p in result.persons}
    old_to_new: dict[str, str] = {}
    new_names: dict[str, str] = {}
    valid_groups: list[tuple[str, str, list[str]]] = []

    for idx, grp in enumerate(groups, start=1):
        members = [cid for cid in grp.cluster_ids if cid in old_by_id]
        if not members:
            continue
        new_pid = f"P{len(valid_groups) + 1}"
        dname = grp.display_name.strip() or f"主讲人 {len(valid_groups) + 1}"
        valid_groups.append((new_pid, dname, members))
        new_names[new_pid] = dname
        for old_id in members:
            old_to_new[old_id] = new_pid

    if not valid_groups:
        raise ValueError("未匹配到任何有效的人物 ID")

    # 1. Remap utterances (speaker_id, listener_ids, listener_reactions)
    new_utts = []
    for u in result.utterances:
        mapped_sp = old_to_new.get(u.speaker_id)
        if mapped_sp is None:
            # Reassign orphaned utterance to first confirmed speaker
            mapped_sp = valid_groups[0][0]
        u.speaker_id = mapped_sp
        mapped_listeners = list(
            dict.fromkeys(
                old_to_new[lid]
                for lid in u.listener_ids
                if lid in old_to_new and old_to_new[lid] != mapped_sp
            )
        )
        u.listener_ids = mapped_listeners
        seen_lr: set[str] = set()
        new_lrs = []
        for lr in u.listener_reactions:
            ml = old_to_new.get(lr.person_id)
            if ml and ml != mapped_sp and ml not in seen_lr:
                seen_lr.add(ml)
                lr.person_id = ml
                new_lrs.append(lr)
        u.listener_reactions = new_lrs
        new_utts.append(u)
    result.utterances = new_utts

    # 2. Remap & deduplicate micro-expressions
    kept_micros: list[MicroExpressionEvent] = []
    for ev in result.micro_expressions:
        new_pid = old_to_new.get(ev.person_id)
        if new_pid is None:
            continue
        ev.person_id = new_pid
        kept_micros.append(ev)
    kept_micros.sort(key=lambda e: (e.person_id, e.onset_t))
    dedup_micros: list[MicroExpressionEvent] = []
    for ev in kept_micros:
        if any(
            k.person_id == ev.person_id and abs(k.apex_t - ev.apex_t) < 0.35
            for k in dedup_micros
        ):
            continue
        dedup_micros.append(ev)
    dedup_micros.sort(key=lambda e: e.onset_t)
    result.micro_expressions = dedup_micros

    # 3. Remap frame overlays (deduplicating same new_pid per timestamp, keeping highest quality)
    new_overlays: list[FrameOverlaySample] = []
    for sample in result.frame_overlays:
        best_per_pid: dict[str, FrameFaceOverlay] = {}
        for f in sample.faces:
            npid = old_to_new.get(f.person_id)
            if npid is None:
                continue
            f_copy = f.model_copy(update={"person_id": npid})
            prev = best_per_pid.get(npid)
            if prev is None or f_copy.face_quality > prev.face_quality:
                best_per_pid[npid] = f_copy
        if best_per_pid:
            new_overlays.append(FrameOverlaySample(t=sample.t, faces=list(best_per_pid.values())))
    result.frame_overlays = new_overlays

    # 4. Merge PersonSummary objects & timelines
    new_persons: list[PersonSummary] = []
    for new_pid, dname, members in valid_groups:
        member_objs = [old_by_id[m] for m in members]
        # Merge timelines by timestamp t (averaging overlapping timestamps cleanly)
        pts_by_t: dict[float, list[TimelinePoint]] = {}
        for mo in member_objs:
            for pt in mo.timeline:
                pts_by_t.setdefault(pt.t, []).append(pt)
        merged_tl: list[TimelinePoint] = []
        for t_key in sorted(pts_by_t.keys()):
            bucket = pts_by_t[t_key]
            emos = {
                e: round(float(np.mean([p.emotions.get(e, 0.0) for p in bucket])), 4)
                for e in EMOTION_LABELS
            }
            dom = max(emos, key=emos.get)  # type: ignore[arg-type]
            aus = {
                a: round(float(np.mean([p.aus.get(a, 0.0) for p in bucket])), 4)
                for a in AU_LABELS
            }
            merged_tl.append(
                TimelinePoint(
                    t=t_key,
                    emotions=emos,
                    dominant_emotion=dom,
                    valence=round(float(np.mean([p.valence for p in bucket])), 3),
                    arousal=round(float(np.mean([p.arousal for p in bucket])), 3),
                    stress_score=round(float(np.mean([p.stress_score for p in bucket])), 1),
                    cognitive_load_score=round(float(np.mean([p.cognitive_load_score for p in bucket])), 1),
                    blink_rate_bpm=round(float(np.mean([p.blink_rate_bpm for p in bucket])), 1),
                    gaze_aversion_deg=round(float(np.mean([p.gaze_aversion_deg for p in bucket])), 1),
                    duchenne_score=round(float(np.mean([p.duchenne_score for p in bucket])), 3),
                    aus=aus,
                    is_speaking=any(p.is_speaking for p in bucket),
                )
            )

        best_avatar_src = max(member_objs, key=lambda m: m.appearance_ratio * m.frontal_quality_avg)
        p_utts = [u for u in result.utterances if u.speaker_id == new_pid]
        p_micros = [m for m in result.micro_expressions if m.person_id == new_pid]
        stress_vals = [pt.stress_score for pt in merged_tl] or [25.0]
        cog_vals = [pt.cognitive_load_score for pt in merged_tl] or [25.0]
        cong_vals = [u.congruence_score for u in p_utts]
        dom_emos = {
            e: round(float(np.mean([pt.emotions.get(e, 0.0) for pt in merged_tl])), 4)
            if merged_tl
            else 0.0
            for e in EMOTION_LABELS
        }
        genuine_sum = sum(m.smile_stats.get("genuine", 0) for m in member_objs)
        masked_sum = sum(m.smile_stats.get("polite_masked", 0) for m in member_objs)

        new_persons.append(
            PersonSummary(
                person_id=new_pid,
                display_name=dname,
                avatar_crop=best_avatar_src.avatar_crop,
                appearance_ratio=round(min(1.0, sum(m.appearance_ratio for m in member_objs)), 3),
                speaking_duration_sec=round(sum(max(0.0, u.end_t - u.start_t) for u in p_utts), 2),
                utterance_count=len(p_utts),
                frontal_quality_avg=round(float(np.mean([m.frontal_quality_avg for m in member_objs])), 3),
                dominant_emotions=dom_emos,
                mean_valence=round(float(np.mean([pt.valence for pt in merged_tl])) if merged_tl else 0.0, 3),
                mean_arousal=round(float(np.mean([pt.arousal for pt in merged_tl])) if merged_tl else 0.0, 3),
                mean_stress=round(float(np.mean(stress_vals)), 1),
                peak_stress=round(float(np.max(stress_vals)), 1),
                mean_cognitive_load=round(float(np.mean(cog_vals)), 1),
                peak_cognitive_load=round(float(np.max(cog_vals)), 1),
                mean_congruence=round(float(np.mean(cong_vals)), 1) if cong_vals else best_avatar_src.mean_congruence,
                baseline_blink_bpm=round(float(np.mean([m.baseline_blink_bpm for m in member_objs])), 1),
                smile_stats={
                    "genuine": genuine_sum,
                    "polite_masked": masked_sum,
                    "total": genuine_sum + masked_sum,
                },
                micro_expression_count=len(p_micros),
                timeline=merged_tl,
            )
        )

    result.persons = new_persons
    result.primary_person_id = new_persons[0].person_id if new_persons else None

    # Keep inner_monologue_stream & forensic_findings person_ids aligned with merged speaker IDs
    for entry in result.inner_monologue_stream:
        mapped_mp = old_to_new.get(entry.person_id)
        if mapped_mp:
            entry.person_id = mapped_mp
    for ff in result.forensic_findings:
        mapped_ff = old_to_new.get(ff.person_id)
        if mapped_ff:
            ff.person_id = mapped_ff

    _refresh_speaking_flags(result)
    if reanalyze_llm:
        cfg = load_settings()
        crops_dir = get_session_dir(session_id) / "crops"
        monologue_out: list[InnerMonologueEntry] = []
        result.report = generate_deep_report(
            settings=cfg,
            persons=result.persons,
            utterances=result.utterances,
            micro_expressions=result.micro_expressions,
            duration_sec=result.duration_sec,
            crops_dir=crops_dir,
            provider_override=cfg.llm_provider,
            track_a_baselines=result.track_a_baselines,
            track_b_events=result.track_b_events,
            forensic_findings=result.forensic_findings,
            prompt_profile_id=cfg.active_prompt_profile_id,
            monologue_out=monologue_out,
        )
        if monologue_out:
            result.inner_monologue_stream = monologue_out
    else:
        _mark_report_edited(result)
        # Refresh heuristic overview stats cleanly
        result.report.overall_congruence_score = round(
            float(np.mean([p.mean_congruence for p in new_persons])), 1
        )
        result.report.overall_stress_score = round(
            float(np.mean([p.mean_stress for p in new_persons])), 1
        )
        result.report.overall_cognitive_load = round(
            float(np.mean([p.mean_cognitive_load for p in new_persons])), 1
        )

    save_result(result)
    meta = load_metadata(session_id)
    if meta is not None:
        meta.person_count = len(new_persons)
        meta.micro_expression_count = len(result.micro_expressions)
        meta.overall_congruence_score = result.report.overall_congruence_score
        meta.provider = result.report.provider
        save_metadata(meta)
    return result


def _refresh_speaking_flags(result: SessionAnalysisResult):
    from bisect import bisect_left, bisect_right
    intervals = {}
    for person in result.persons:
        utterances = [u for u in result.utterances if u.speaker_id == person.person_id]
        intervals[person.person_id] = (sorted(u.start_t for u in utterances),
                                       sorted(u.end_t for u in utterances))

    def speaking(pid, t):
        starts, ends = intervals.get(pid, ([], []))
        return bisect_right(starts, t) > bisect_left(ends, t)

    for person in result.persons:
        for pt in person.timeline:
            pt.is_speaking = speaking(person.person_id, pt.t)
    for sample in result.frame_overlays:
        for face in sample.faces:
            face.is_active_speaker = speaking(face.person_id, sample.t)


def _mark_report_edited(result: SessionAnalysisResult):
    summary = build_heuristic_report(result.persons, result.utterances,
                                     result.micro_expressions, result.duration_sec)
    if result.report.provider == "heuristic":
        result.report = summary
    else:
        result.report.overall_congruence_score = summary.overall_congruence_score
    note = "人物归属已修改。逐句视觉评分仍来自原分析，原模型解读可能过时，可重新生成报告。"
    if note not in result.report.communication_insights:
        result.report.communication_insights.insert(0, note)
    result.processing_stats["speaker_edited"] = True


def update_utterance_speaker(
    session_id: str, utt_id: str, new_speaker_id: str
) -> SessionAnalysisResult:
    """1-click manual correction of speaker attribution on any utterance."""
    result = load_result(session_id)
    if result is None:
        raise FileNotFoundError(f"Session {session_id} not found")
    valid_pids = {p.person_id for p in result.persons}
    if new_speaker_id not in valid_pids:
        raise ValueError(f"无效的人物 ID: {new_speaker_id}")

    found = False
    old_speaker_id = ""
    target_utt = None
    for u in result.utterances:
        if u.id == utt_id:
            if u.speaker_id == new_speaker_id:
                return result
            old_speaker_id = u.speaker_id
            u.listener_reactions = [r for r in u.listener_reactions if r.person_id != new_speaker_id]
            u.micro_expression_ids = [m.id for m in result.micro_expressions
                                      if m.person_id == new_speaker_id and u.start_t <= m.apex_t <= u.end_t]
            u.inferred_thought = ""
            u.speaker_id = new_speaker_id
            u.speaker_confidence = 1.0
            u.listener_ids = [pid for pid in valid_pids if pid != new_speaker_id]
            target_utt = u
            found = True
            break
    if not found:
        raise FileNotFoundError(f"Utterance {utt_id} not found")

    # Sync real-time mind-stream entries linked to this utterance so P1/P2 never stay backwards!
    if target_utt is not None and result.inner_monologue_stream:
        for entry in result.inner_monologue_stream:
            if entry.utterance_id == utt_id and entry.person_id == old_speaker_id:
                entry.person_id = new_speaker_id
            elif (
                not entry.utterance_id
                and entry.person_id == old_speaker_id
                and target_utt.start_t - 0.15 <= entry.timestamp <= target_utt.end_t + 0.15
            ):
                entry.person_id = new_speaker_id

    _refresh_speaking_flags(result)
    # Update per-person utterance counts & speaking durations
    for p in result.persons:
        p_utts = [u for u in result.utterances if u.speaker_id == p.person_id]
        p.utterance_count = len(p_utts)
        p.speaking_duration_sec = round(sum(max(0.0, u.end_t - u.start_t) for u in p_utts), 2)
        p.mean_congruence = round(float(np.mean([u.congruence_score for u in p_utts])), 1) if p_utts else 75.0

    _mark_report_edited(result)
    save_result(result)
    meta = load_metadata(session_id)
    if meta:
        meta.overall_congruence_score = result.report.overall_congruence_score
        save_metadata(meta)
    return result


def _estimate_voice_to_person_from_video_lips(
    video_path: Optional[Path],
    result: SessionAnalysisResult,
    voice_clusters: list[str],
    person_ids: list[str],
) -> dict[str, str]:
    """
    Fast (<1.5s) visual lip-oscillation verification on top longest utterances per voice cluster
    using stored frame_overlay bboxes + MediaPipe FaceLandmarker, with fallback to majority vote.
    """
    from bisect import bisect_left
    from scipy.optimize import linear_sum_assignment

    n_v, n_p = len(voice_clusters), len(person_ids)
    # Build fallback vote matrix from current utterance assignments
    vote_mat = np.zeros((n_v, n_p), dtype=np.float64)
    for u in result.utterances:
        if u.voice_cluster_id in voice_clusters and u.speaker_id in person_ids:
            vote_mat[voice_clusters.index(u.voice_cluster_id), person_ids.index(u.speaker_id)] += max(0.2, u.end_t - u.start_t)

    if video_path is None or not video_path.is_file() or not result.frame_overlays:
        r_ind, c_ind = linear_sum_assignment(-vote_mat)
        return {voice_clusters[int(r)]: person_ids[int(c)] for r, c in zip(r_ind, c_ind)}

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        r_ind, c_ind = linear_sum_assignment(-vote_mat)
        return {voice_clusters[int(r)]: person_ids[int(c)] for r, c in zip(r_ind, c_ind)}

    visual = VisualAnalyzer(use_emotieff=False, neural_au_model="off", enable_smirk_3d=False)
    ov_times = [s.t for s in result.frame_overlays]
    lip_mat = np.zeros((n_v, n_p), dtype=np.float64)
    valid_samples = 0
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or result.fps or 25.0)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or result.width or 1)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or result.height or 1)
        # Sample up to 6 cleanest/longest utterances per voice cluster (6 frames each -> ~0.8s total!)
        for vi, vc in enumerate(voice_clusters):
            cands = [
                u for u in result.utterances
                if u.voice_cluster_id == vc
                and (u.end_t - u.start_t) >= 0.9
                and not u.text.strip().startswith(("（", "("))
            ]
            cands.sort(key=lambda x: x.end_t - x.start_t, reverse=True)
            for u in cands[:6]:
                ts = np.linspace(u.start_t + 0.12, max(u.start_t + 0.15, u.end_t - 0.12), 6)
                lips_by_p: dict[str, list[float]] = {pid: [] for pid in person_ids}
                for t_val in ts:
                    idx = bisect_left(ov_times, float(t_val))
                    idx = min(len(ov_times) - 1, max(0, idx))
                    if abs(ov_times[idx] - float(t_val)) > 0.6:
                        continue
                    ov = result.frame_overlays[idx]
                    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, round(float(t_val) * fps)))
                    ok, frm = cap.read()
                    if not ok or frm is None:
                        continue
                    for face in ov.faces:
                        if face.person_id not in lips_by_p:
                            continue
                        bx = (
                            max(0, int(face.bbox.x1 * w)),
                            max(0, int(face.bbox.y1 * h)),
                            min(w, int(face.bbox.x2 * w)),
                            min(h, int(face.bbox.y2 * h)),
                        )
                        fm = visual.analyze_face_crop(
                            frame_bgr=frm,
                            t=float(t_val),
                            person_id=face.person_id,
                            bbox_px=bx,
                            bbox_norm=face.bbox,
                            run_emotion_cnn=False,
                        )
                        if fm is not None:
                            lips_by_p[face.person_id].append(fm.lip_openness)
                energies: dict[str, float] = {}
                for pid, vals in lips_by_p.items():
                    if len(vals) >= 2:
                        arr = np.array(vals, dtype=np.float64)
                        energies[pid] = float(np.mean(np.abs(np.diff(arr))) * 2.5 + np.std(arr) * 2.0 + 0.25 * np.mean(arr))
                if len(energies) >= 2:
                    max_e = max(energies.values()) + 1e-6
                    dur_w = min(3.0, u.end_t - u.start_t)
                    for pi, pid in enumerate(person_ids):
                        lip_mat[vi, pi] += dur_w * (energies.get(pid, 0.0) / max_e)
                    valid_samples += 1
    finally:
        cap.release()
        visual.close()

    score_mat = lip_mat if valid_samples >= n_v else vote_mat
    r_ind, c_ind = linear_sum_assignment(-score_mat)
    return {voice_clusters[int(r)]: person_ids[int(c)] for r, c in zip(r_ind, c_ind)}


def rediarize_session_speakers(
    session_id: str,
    reanalyze_llm: bool = False,
) -> SessionAnalysisResult:
    """
    Re-run global FunASR CAM++ Ward voiceprint clustering + cross-chunk Hungarian alignment
    + visual lip-motion speaker mapping on an already-analyzed multi-speaker session (~2s,
    zero video re-encoding / zero ASR re-call!).
    Fixes swapped P1 <-> P2 across 45s cloud ASR chunks and synchronizes inner_monologue_stream.
    """
    import librosa

    sdir = get_session_dir(session_id)
    result = load_result(session_id)
    if result is None:
        raise FileNotFoundError(f"Session {session_id} not found")
    n_spk = len(result.persons)
    if n_spk < 2 or len(result.utterances) < 2:
        return result

    video_path = (sdir / result.filename) if result.filename else None
    wav_path = sdir / "audio_16k.wav"
    if not wav_path.is_file() or wav_path.stat().st_size < 1024:
        if video_path and video_path.is_file():
            wav_path = extract_audio_wav(video_path, wav_path)  # type: ignore[assignment]
    if not wav_path or not wav_path.is_file():
        raise FileNotFoundError("未找到该会话的音频文件，无法执行声纹重校")

    y, sr = librosa.load(str(wav_path), sr=16000, mono=True)
    cfg = load_settings()

    # Prefer original per-chunk voice_cluster_id from audio_cache.json when available
    cache_path = sdir / "audio_cache.json"
    is_cloud_chunked = str(result.processing_stats.get("asr_backend", "")) in ("cloud_dashscope", "cloud_gemini")
    chunk_sec = 150.0 if result.processing_stats.get("asr_backend") == "cloud_gemini" else (
        45.0 if result.processing_stats.get("track_b_multimodal", True) else 120.0
    )
    orig_vc_by_idx: dict[int, tuple[Optional[str], int]] = {}
    if cache_path.is_file():
        try:
            raw_c = json.loads(cache_path.read_text(encoding="utf-8"))
            is_cloud_chunked = str(raw_c.get("asr_backend", "")) in ("cloud_dashscope", "cloud_gemini")
            chunk_sec = 150.0 if raw_c.get("asr_backend") == "cloud_gemini" else (
                45.0 if raw_c.get("track_b_multimodal_used", True) else 120.0
            )
            for cu in raw_c.get("utterances", []):
                orig_vc_by_idx[int(cu["index"])] = (cu.get("voice_cluster_id"), int(cu.get("chunk_index", 0)))
        except Exception:
            pass

    raw_utts = [
        RawUtterance(
            index=u.index,
            start_t=u.start_t,
            end_t=u.end_t,
            text=u.text,
            language=u.language,
            voice_cluster_id=orig_vc_by_idx.get(u.index, (u.voice_cluster_id, 0))[0],
            chunk_index=orig_vc_by_idx.get(u.index, (u.voice_cluster_id, 0))[1],
        )
        for u in result.utterances
    ]

    aa = AudioAnalyzer(enable_funasr_ser=False, enable_voiceprint=True, settings=cfg)
    ok = aa._cluster_utterance_voiceprints(
        y,
        sr,
        raw_utts,
        n_spk,
        is_cloud_chunked=is_cloud_chunked,
        chunk_sec=chunk_sec,
        track_b_events=result.track_b_events,
    )
    if not ok:
        raise RuntimeError("FunASR CAM++ 声纹模型不可用或有效人声片段不足，未能完成声纹重校")

    for u, ru in zip(result.utterances, raw_utts):
        if ru.voice_cluster_id:
            u.voice_cluster_id = ru.voice_cluster_id

    person_ids = [p.person_id for p in result.persons]
    voice_clusters = sorted({u.voice_cluster_id for u in result.utterances if u.voice_cluster_id})
    vc_to_pid = _estimate_voice_to_person_from_video_lips(video_path, result, voice_clusters, person_ids)

    changed_utts = 0
    utt_old_to_new: dict[str, tuple[str, str]] = {}
    for u in result.utterances:
        if u.voice_cluster_id and u.voice_cluster_id in vc_to_pid:
            new_pid = vc_to_pid[u.voice_cluster_id]
            if u.speaker_id != new_pid:
                utt_old_to_new[u.id] = (u.speaker_id, new_pid)
                u.speaker_id = new_pid
                u.speaker_confidence = 0.92
                u.listener_ids = [pid for pid in person_ids if pid != new_pid]
                u.listener_reactions = [r for r in u.listener_reactions if r.person_id != new_pid]
                u.micro_expression_ids = [
                    m.id for m in result.micro_expressions
                    if m.person_id == new_pid and u.start_t <= m.apex_t <= u.end_t
                ]
                changed_utts += 1

    # Sync existing inner_monologue_stream person_ids to match corrected utterances!
    for entry in result.inner_monologue_stream:
        if entry.utterance_id and entry.utterance_id in utt_old_to_new:
            old_p, new_p = utt_old_to_new[entry.utterance_id]
            if entry.person_id == old_p:
                entry.person_id = new_p

    _refresh_speaking_flags(result)
    for p in result.persons:
        p_utts = [u for u in result.utterances if u.speaker_id == p.person_id]
        p.utterance_count = len(p_utts)
        p.speaking_duration_sec = round(sum(max(0.0, u.end_t - u.start_t) for u in p_utts), 2)
        p.mean_congruence = round(float(np.mean([u.congruence_score for u in p_utts])), 1) if p_utts else 75.0

    result.processing_stats["voiceprint_rediarized"] = True
    result.processing_stats["voiceprint_changed_utterances"] = changed_utts
    result.processing_stats["voiceprint_vc_to_person"] = vc_to_pid

    if reanalyze_llm:
        monologue_out: list[InnerMonologueEntry] = []
        result.report = generate_deep_report(
            settings=cfg,
            persons=result.persons,
            utterances=result.utterances,
            micro_expressions=result.micro_expressions,
            duration_sec=result.duration_sec,
            crops_dir=sdir / "crops",
            provider_override=cfg.llm_provider,
            track_a_baselines=result.track_a_baselines,
            track_b_events=result.track_b_events,
            forensic_findings=result.forensic_findings,
            prompt_profile_id=cfg.active_prompt_profile_id,
            monologue_out=monologue_out,
        )
        if monologue_out:
            result.inner_monologue_stream = monologue_out
    elif changed_utts > 0:
        _mark_report_edited(result)

    save_result(result)
    meta = load_metadata(session_id)
    if meta:
        meta.overall_congruence_score = result.report.overall_congruence_score
        save_metadata(meta)
    return result


def _crop_reader(cap, fps):
    """Match the detector's frame_index / fps timestamps, decoding nearby frames once."""
    index = -1
    frame = None

    def read(t_sec):
        nonlocal index, frame
        if not cap.isOpened():
            return None
        target = max(0, round(t_sec * fps))
        if index == target and frame is not None:
            return frame
        # Onset, apex and offset are usually only a few frames apart.
        if (index >= 0 or cap.get(cv2.CAP_PROP_POS_FRAMES) == 0) and index < target <= index + 16:
            for _ in range(target - index - 1):
                if not cap.grab():
                    break
            else:
                ok, frame = cap.read()
                if ok:
                    index = target
                    return frame
        index, frame = -1, None
        if not cap.set(cv2.CAP_PROP_POS_FRAMES, target):
            if not cap.set(cv2.CAP_PROP_POS_MSEC, target * 1000 / fps):
                return None
        ok, frame = cap.read()
        if ok:
            index = target
            return frame
        return None

    return read
