from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

from backend.core.visual_analyzer import FaceFrameMetrics
from backend.schemas import MicroExpressionEvent


@dataclass(frozen=True)
class MicroChannelSpec:
    category: str
    label_zh: str
    primary_aus: tuple[str, ...]
    weights: dict[str, float]
    speech_sensitive: bool
    z_threshold: float
    min_delta: float
    description: str


MICRO_CHANNELS: list[MicroChannelSpec] = [
    MicroChannelSpec(
        category="micro_disgust",
        label_zh="微厌恶 / 排斥反应",
        primary_aus=("AU9", "AU10"),
        weights={"AU9": 0.70, "AU10": 0.30},
        speech_sensitive=False,
        z_threshold=2.7,
        min_delta=0.16,
        description="鼻翼瞬时抽皱与上唇轻提（AU9/AU10），常见于潜意识反感、排斥或对当前话题的不认同。",
    ),
    MicroChannelSpec(
        category="micro_contempt",
        label_zh="微轻蔑 / 不对称冷笑",
        primary_aus=("AU14", "AU12"),
        weights={"AU14": 0.75, "asymmetry": 0.25},
        speech_sensitive=False,
        z_threshold=2.7,
        min_delta=0.16,
        description="单侧嘴角瞬时拉紧或微扬（AU14 不对称），常见于轻视、优越感、怀疑或隐秘的得意（Duping Delight）。",
    ),
    MicroChannelSpec(
        category="micro_suppression",
        label_zh="微压抑 / 抿嘴克制",
        primary_aus=("AU23_24", "AU17"),
        weights={"AU23_24": 0.80, "AU17": 0.20},
        speech_sensitive=False,  # Lip press actively suppresses speech, doesn't come from jaw opening
        z_threshold=2.6,
        min_delta=0.17,
        description="双唇瞬时紧抿或内卷（AU23/AU24），常见于克制真实想法、隐瞒未说出口的话或内在压力上升。",
    ),
    MicroChannelSpec(
        category="micro_worry",
        label_zh="微担忧 / 紧张警觉",
        primary_aus=("AU1", "AU4", "AU5"),
        weights={"AU1": 0.45, "AU4": 0.30, "AU5": 0.25},
        speech_sensitive=False,
        z_threshold=2.7,
        min_delta=0.17,
        description="内眉瞬时上挑并微聚或眼睑微睁（AU1+AU4/AU5），常见于短暂焦虑、担心被看穿或突发警觉。",
    ),
    MicroChannelSpec(
        category="micro_anger",
        label_zh="微怒 / 防御紧绷",
        primary_aus=("AU4", "AU7", "AU23_24"),
        weights={"AU4": 0.45, "AU7": 0.30, "AU23_24": 0.25},
        speech_sensitive=False,
        z_threshold=2.8,
        min_delta=0.18,
        description="眉心骤降、眼轮匝肌收紧与嘴唇绷紧（AU4+AU7+AU23），反映瞬时恼怒、防御或对问题产生抵触。",
    ),
    MicroChannelSpec(
        category="micro_sadness",
        label_zh="微悲伤 / 失落泄露",
        primary_aus=("AU1", "AU15"),
        weights={"AU1": 0.40, "AU15": 0.60},
        speech_sensitive=True,
        z_threshold=2.9,
        min_delta=0.18,
        description="内眉轻抬与嘴角短暂下拉（AU1+AU15），常在试图保持镇定或积极表达时短暂泄露遗憾与无力感。",
    ),
]


def _channel_score(frame: FaceFrameMetrics, spec: MicroChannelSpec) -> float:
    total = 0.0
    for key, w in spec.weights.items():
        if key == "asymmetry":
            total += w * frame.asymmetry
        else:
            total += w * frame.aus.get(key, 0.0)
    return float(total)


def _rolling_median_mad(values: np.ndarray, half_win: int) -> tuple[np.ndarray, np.ndarray]:
    n = len(values)
    medians = np.zeros(n, dtype=np.float64)
    mads = np.zeros(n, dtype=np.float64)
    # Vectorize interior windows in bounded batches. Edges retain the
    # original asymmetric windows, without padding or shifted medians.
    width = 2 * half_win + 1
    if n >= width:
        windows = np.lib.stride_tricks.sliding_window_view(values, width)
        for start in range(0, len(windows), 2048):
            batch = windows[start:start + 2048]
            med = np.median(batch, axis=1)
            region = slice(start + half_win, start + half_win + len(batch))
            medians[region] = med
            mads[region] = np.maximum(0.035, np.median(np.abs(batch - med[:, None]), axis=1) * 1.4826)
    for i in range(min(n, 2 * half_win)):
        if i >= half_win and n >= width:
            i += n - 2 * half_win
        seg = values[max(0, i - half_win):i + half_win + 1]
        medians[i] = np.median(seg)
        mads[i] = max(0.035, float(np.median(np.abs(seg - medians[i]))) * 1.4826)
    return medians, mads


def detect_micro_expressions_for_person(
    person_id: str,
    frames: list[FaceFrameMetrics],
    crops_dir: Optional[Path] = None,
    frame_crop_fetcher: Optional[Callable[[float, tuple[int, int, int, int]], Optional[np.ndarray]]] = None,
    event_prefix: str = "ME",
) -> list[MicroExpressionEvent]:
    """
    Offline two-pass micro-expression spotting (40ms - 550ms) with:
      1. Subject-specific 6s rolling median/MAD adaptive baseline
      2. Speech-articulation gating (prevents talking jaw motion from causing false positives)
      3. Non-Duchenne / Masked Smile event spotting
      4. Onset -> Apex -> Offset boundary extraction & optional 3-frame strip crop saving
    """
    if len(frames) < 6:
        return []

    times = np.array([f.t for f in frames], dtype=np.float64)
    dt_med = float(np.median(np.diff(times))) if len(times) > 1 else 0.04
    eff_fps = 1.0 / max(dt_med, 0.02)
    half_win = max(6, int(round(3.0 * eff_fps)))  # +/- 3s = 6s rolling baseline

    # Compute speech articulation activity (high-frequency lip/jaw oscillation)
    lip_vals = np.array([f.lip_openness for f in frames], dtype=np.float64)
    lip_vel = np.abs(np.diff(lip_vals, prepend=lip_vals[0])) / max(dt_med, 0.02)
    # Rolling 0.35s mean lip velocity
    lip_win = min(len(frames), max(2, int(round(0.35 * eff_fps))))
    kernel = np.ones(lip_win) / lip_win
    articulation_energy = np.convolve(lip_vel, kernel, mode="same")

    raw_events: list[tuple[float, MicroExpressionEvent, int, int, int]] = []

    for spec in MICRO_CHANNELS:
        series = np.array([_channel_score(f, spec) for f in frames], dtype=np.float64)
        medians, mads = _rolling_median_mad(series, half_win)
        deltas = series - medians
        z_scores = deltas / mads

        # Apply speech-articulation gating for lower-face speech-sensitive channels
        if spec.speech_sensitive:
            gate = np.where(articulation_energy > 0.65, 0.62, 1.0)
            z_scores = z_scores * gate

        # Find contiguous above-onset islands around peaks
        active_mask = (z_scores >= 1.4) & (deltas >= spec.min_delta * 0.45)
        n = len(frames)
        i = 0
        while i < n:
            if not active_mask[i]:
                i += 1
                continue
            start_idx = i
            while i < n and active_mask[i] and (i == start_idx or times[i] - times[i - 1] <= 0.25):
                i += 1
            end_idx = i - 1

            seg_z = z_scores[start_idx : end_idx + 1]
            apex_rel = int(np.argmax(seg_z))
            apex_idx = start_idx + apex_rel
            peak_z = float(z_scores[apex_idx])
            peak_delta = float(deltas[apex_idx])

            if peak_z < spec.z_threshold or peak_delta < spec.min_delta:
                continue
            if frames[apex_idx].face_quality < 0.35:
                continue

            # Refine onset & offset around apex where signal drops below 35% of peak delta
            onset_idx = apex_idx
            while onset_idx > start_idx and deltas[onset_idx - 1] >= peak_delta * 0.30:
                if times[onset_idx] - times[onset_idx - 1] > 0.25:
                    break
                onset_idx -= 1
            if onset_idx > 0 and times[onset_idx] - times[onset_idx - 1] <= 0.15:
                onset_idx = max(0, onset_idx - 1)

            offset_idx = apex_idx
            while offset_idx < end_idx and deltas[offset_idx + 1] >= peak_delta * 0.30:
                if times[offset_idx + 1] - times[offset_idx] > 0.25:
                    break
                offset_idx += 1
            if offset_idx < n - 1 and times[offset_idx + 1] - times[offset_idx] <= 0.15:
                offset_idx = min(n - 1, offset_idx + 1)

            onset_t = float(times[onset_idx])
            apex_t = float(times[apex_idx])
            offset_t = float(times[offset_idx])
            duration_ms = int(round((offset_t - onset_t) * 1000))

            # True micro-expression duration window: 40ms to 550ms (allow up to 600ms at lower FPS)
            min_ms = 40
            max_ms = 550 if eff_fps >= 18 else 650
            if duration_ms < min_ms or duration_ms > max_ms:
                continue

            au_deltas = {
                au: round(
                    max(
                        0.0,
                        frames[apex_idx].aus.get(au, 0.0)
                        - float(np.median([frames[k].aus.get(au, 0.0) for k in range(max(0, apex_idx - half_win), min(n, apex_idx + half_win))])),
                    ),
                    3,
                )
                for au in spec.primary_aus
            }
            ev = MicroExpressionEvent(
                id="",
                person_id=person_id,
                category=spec.category,
                label_zh=spec.label_zh,
                onset_t=round(onset_t, 3),
                apex_t=round(apex_t, 3),
                offset_t=round(offset_t, 3),
                duration_ms=duration_ms,
                peak_z_score=round(peak_z, 2),
                primary_aus=list(spec.primary_aus),
                au_deltas=au_deltas,
                intensity=round(float(np.clip(peak_delta * 2.2, 0.15, 1.0)), 3),
                description=spec.description,
            )
            raw_events.append((peak_z, ev, onset_idx, apex_idx, offset_idx))

    # Also spot prominent Masked / Non-Duchenne Smiles (lasting 0.35s - 2.5s)
    masked_mask = [f.duchenne.label == "polite_masked" and f.face_quality >= 0.45 for f in frames]
    i = 0
    n = len(frames)
    while i < n:
        if not masked_mask[i]:
            i += 1
            continue
        s_idx = i
        while i < n and masked_mask[i] and (i == s_idx or times[i] - times[i - 1] <= 0.25):
            i += 1
        e_idx = i - 1
        dur_ms = int(round((times[e_idx] - times[s_idx]) * 1000))
        if 300 <= dur_ms <= 3500:
            apex_idx = s_idx + int(np.argmax([frames[k].aus["AU12"] for k in range(s_idx, e_idx + 1)]))
            au12_val = frames[apex_idx].aus["AU12"]
            au6_val = frames[apex_idx].aus["AU6"]
            if au12_val >= 0.40 and au6_val <= 0.18:
                ev = MicroExpressionEvent(
                    id="",
                    person_id=person_id,
                    category="masked_smile",
                    label_zh="礼貌性 / 掩饰微笑（非杜兴微笑）",
                    onset_t=round(float(times[s_idx]), 3),
                    apex_t=round(float(times[apex_idx]), 3),
                    offset_t=round(float(times[e_idx]), 3),
                    duration_ms=dur_ms,
                    peak_z_score=round(2.5 + au12_val * 2.0, 2),
                    primary_aus=["AU12", "AU6"],
                    au_deltas={"AU12": round(au12_val, 3), "AU6": round(au6_val, 3)},
                    intensity=round(float(np.clip(au12_val, 0.2, 1.0)), 3),
                    description="嘴角明显上扬（AU12）但眼周颧大肌/眼轮匝肌几乎未联动（AU6 偏低），多见于社交礼貌、缓解尴尬或掩饰真实情绪。",
                )
                raw_events.append((ev.peak_z_score - 0.3, ev, s_idx, apex_idx, e_idx))

    # Non-maximum suppression: keep strongest event within +/- 0.45s overlap
    raw_events.sort(key=lambda item: item[0], reverse=True)
    kept: list[tuple[MicroExpressionEvent, int, int, int]] = []
    for _, ev, on_i, ap_i, off_i in raw_events:
        if any(abs(ev.apex_t - k[0].apex_t) < 0.45 for k in kept):
            continue
        kept.append((ev, on_i, ap_i, off_i))

    kept.sort(key=lambda item: item[0].onset_t)

    final_events: list[MicroExpressionEvent] = []
    if crops_dir is not None:
        crops_dir.mkdir(parents=True, exist_ok=True)

    for idx, (ev, on_i, ap_i, off_i) in enumerate(kept, start=1):
        ev.id = f"{event_prefix}_{person_id}_{idx:02d}"
        if crops_dir is not None:
            for tag, f_idx in (("onset", on_i), ("apex", ap_i), ("offset", off_i)):
                crop = frames[f_idx].crop_bgr
                if crop is None and frame_crop_fetcher is not None:
                    crop = frame_crop_fetcher(frames[f_idx].t, frames[f_idx].bbox_px)
                if crop is not None and crop.size > 0:
                    fname = f"{ev.id}_{tag}.jpg"
                    resized = cv2.resize(crop, (240, 240), interpolation=cv2.INTER_AREA)
                    if cv2.imwrite(str(crops_dir / fname), resized, [int(cv2.IMWRITE_JPEG_QUALITY), 88]):
                        setattr(ev, f"{tag}_crop", fname)
        final_events.append(ev)

    return final_events


class StreamingMicroExpressionTracker:
    """Causal real-time micro-expression & masked-smile spotter for Live Webcam mode."""

    def __init__(self, window_sec: float = 6.0, cooldown_sec: float = 1.6) -> None:
        self.window_sec = window_sec
        self.cooldown_sec = cooldown_sec
        self._history: dict[str, deque[FaceFrameMetrics]] = {}
        self._last_alert_t: dict[tuple[str, str], float] = {}
        self._counter = 0

    def push(self, frame: FaceFrameMetrics) -> Optional[MicroExpressionEvent]:
        pid = frame.person_id
        buf = self._history.setdefault(pid, deque())
        buf.append(frame)
        while buf and frame.t - buf[0].t > self.window_sec:
            buf.popleft()

        if len(buf) < 12 or frame.face_quality < 0.40:
            return None

        # Speech articulation check over last 4 frames
        recent = list(buf)[-5:]
        lip_vel = float(np.mean(np.abs(np.diff([f.lip_openness for f in recent])))) / max(
            0.03, (recent[-1].t - recent[0].t) / max(1, len(recent) - 1)
        )

        best_ev: Optional[MicroExpressionEvent] = None
        best_z = 0.0
        hist_list = list(buf)[:-2]

        for spec in MICRO_CHANNELS:
            last_t = self._last_alert_t.get((pid, spec.category), -99.0)
            if frame.t - last_t < self.cooldown_sec:
                continue
            hist_vals = np.array([_channel_score(f, spec) for f in hist_list], dtype=np.float64)
            med = float(np.median(hist_vals))
            mad = max(float(np.median(np.abs(hist_vals - med))) * 1.4826, 0.04)
            cur = _channel_score(frame, spec)
            delta = cur - med
            z = delta / mad
            if spec.speech_sensitive and lip_vel > 0.65:
                z *= 0.60

            if z >= spec.z_threshold + 0.25 and delta >= spec.min_delta and z > best_z:
                best_z = z
                self._counter += 1
                best_ev = MicroExpressionEvent(
                    id=f"LIVE_ME_{self._counter:03d}",
                    person_id=pid,
                    category=spec.category,
                    label_zh=spec.label_zh,
                    onset_t=round(max(0.0, frame.t - 0.16), 3),
                    apex_t=round(frame.t, 3),
                    offset_t=round(frame.t + 0.14, 3),
                    duration_ms=300,
                    peak_z_score=round(z, 2),
                    primary_aus=list(spec.primary_aus),
                    au_deltas={au: round(frame.aus.get(au, 0.0), 3) for au in spec.primary_aus},
                    intensity=round(float(np.clip(delta * 2.2, 0.2, 1.0)), 3),
                    description=spec.description,
                )

        if best_ev is not None:
            self._last_alert_t[(pid, best_ev.category)] = frame.t
            return best_ev

        # Also check live masked smile
        if frame.duchenne.label == "polite_masked" and frame.aus["AU12"] >= 0.44:
            last_t = self._last_alert_t.get((pid, "masked_smile"), -99.0)
            if frame.t - last_t >= 3.0:
                self._last_alert_t[(pid, "masked_smile")] = frame.t
                self._counter += 1
                return MicroExpressionEvent(
                    id=f"LIVE_ME_{self._counter:03d}",
                    person_id=pid,
                    category="masked_smile",
                    label_zh="礼貌性 / 掩饰微笑（非杜兴微笑）",
                    onset_t=round(max(0.0, frame.t - 0.2), 3),
                    apex_t=round(frame.t, 3),
                    offset_t=round(frame.t + 0.2, 3),
                    duration_ms=400,
                    peak_z_score=3.0,
                    primary_aus=["AU12", "AU6"],
                    au_deltas={"AU12": round(frame.aus["AU12"], 3), "AU6": round(frame.aus["AU6"], 3)},
                    intensity=round(frame.aus["AU12"], 3),
                    description="嘴角上扬但眼周肌群（AU6）未同步激活，可能为社交礼貌笑或情绪掩饰。",
                )

        return None
