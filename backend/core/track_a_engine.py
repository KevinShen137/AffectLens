from __future__ import annotations

from typing import Any

import numpy as np

from backend.core.micro_expression import _rolling_median_mad
from backend.core.visual_analyzer import FaceFrameMetrics
from backend.schemas import MicroExpressionEvent, TrackABaseline, TrackAEvent

# Articulation muscles heavily driven by normal speaking — deliberately downweighted
ARTICULATION_CHANNELS: tuple[str, ...] = (
    "jawOpen",
    "mouthFunnel",
    "mouthPucker",
    "jawLeft",
    "jawRight",
)

# Weighted core emotional & micro-expression channels: (channel_key, weight, is_upper, label_zh)
CORE_EMOTION_CHANNELS: tuple[tuple[str, float, bool, str], ...] = (
    # Upper face (impervious to speech articulation -> highest weight)
    ("browInnerUp", 1.40, True, "内眉上挑(AU1·担忧/悲伤)"),
    ("browDownLeft", 1.35, True, "左眉下压(AU4·皱眉/防御)"),
    ("browDownRight", 1.35, True, "右眉下压(AU4·皱眉/防御)"),
    ("eyeSquintLeft", 1.30, True, "左眼紧绷(AU7·怀疑/戒备)"),
    ("eyeSquintRight", 1.30, True, "右眼紧绷(AU7·怀疑/戒备)"),
    ("eyeWideLeft", 1.25, True, "左眼骤睁(AU5·警觉/惊讶)"),
    ("eyeWideRight", 1.25, True, "右眼骤睁(AU5·警觉/惊讶)"),
    ("gazeShiftRate", 1.30, True, "视线骤移(回避/检索)"),
    ("blinkBurst", 1.20, True, "眨眼骤增(紧张/负荷)"),
    # Mid & lower face asymmetric / suppression channels (strong non-speech cues)
    ("noseSneerLeft", 1.35, False, "左鼻翼抽皱(AU9·厌恶/排斥)"),
    ("noseSneerRight", 1.35, False, "右鼻翼抽皱(AU9·厌恶/排斥)"),
    ("smileAsymmetry", 1.35, False, "嘴角不对称(AU14·轻蔑/冷笑)"),
    ("mouthPressLeft", 1.30, False, "左唇紧抿(AU24·压抑克制)"),
    ("mouthPressRight", 1.30, False, "右唇紧抿(AU24·压抑克制)"),
    ("mouthFrownLeft", 1.15, False, "左嘴角下拉(AU15·失落/不悦)"),
    ("mouthFrownRight", 1.15, False, "右嘴角下拉(AU15·失落/不悦)"),
    ("mouthDimpleLeft", 1.25, False, "左酒窝收紧(AU14·不屑/克制)"),
    ("mouthDimpleRight", 1.25, False, "右酒窝收紧(AU14·不屑/克制)"),
    ("mouthShrugLower", 1.20, False, "下巴抬升(AU17·怀疑/勉强)"),
    # Optional 3D expression velocity channel (populated when SMIRK CVPR 2024 3D encoder is active)
    ("smirk3dVelocity", 1.35, True, "3D表情微动突变(SMIRK 50维FLAME)"),
)

_CHANNEL_LABELS: dict[str, str] = {k: lbl for k, _, _, lbl in CORE_EMOTION_CHANNELS}

# Compact set of MediaPipe blendshape keys required by Track A (all other 30+ keys can be pruned early)
TRACK_A_BLENDSHAPE_KEYS: frozenset[str] = frozenset(
    list(ARTICULATION_CHANNELS)
    + [
        "browInnerUp", "browDownLeft", "browDownRight",
        "eyeSquintLeft", "eyeSquintRight", "eyeWideLeft", "eyeWideRight",
        "noseSneerLeft", "noseSneerRight",
        "mouthSmileLeft", "mouthSmileRight",
        "mouthPressLeft", "mouthPressRight",
        "mouthFrownLeft", "mouthFrownRight",
        "mouthDimpleLeft", "mouthDimpleRight",
        "mouthShrugLower",
    ]
)

# Map Track A channel key -> canonical calibrated AU key (used when neural AU calibration is active)
_CHANNEL_TO_CALIBRATED_AU: dict[str, str] = {
    "browInnerUp": "AU1",
    "browDownLeft": "AU4",
    "browDownRight": "AU4",
    "eyeSquintLeft": "AU7",
    "eyeSquintRight": "AU7",
    "eyeWideLeft": "AU5",
    "eyeWideRight": "AU5",
    "noseSneerLeft": "AU9",
    "noseSneerRight": "AU9",
    "mouthPressLeft": "AU23_24",
    "mouthPressRight": "AU23_24",
    "mouthFrownLeft": "AU15",
    "mouthFrownRight": "AU15",
    "mouthDimpleLeft": "AU14",
    "mouthDimpleRight": "AU14",
    "mouthShrugLower": "AU17",
}


def _extract_channel_matrix(frames: list[FaceFrameMetrics]) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """
    Build per-frame arrays for all core emotion channels, speech articulation energy,
    and head-pose angular velocity (deg/s).
    """
    n = len(frames)
    times = np.array([f.t for f in frames], dtype=np.float64)
    dt = np.diff(times, prepend=times[0] - 0.04)
    dt = np.clip(dt, 0.015, 0.5)
    dt_med = float(np.median(dt)) if n > 1 else 0.04
    eff_fps = 1.0 / max(dt_med, 0.02)

    # Head angular velocity (deg/s)
    yaws = np.array([f.head_pose.yaw for f in frames], dtype=np.float64)
    pitches = np.array([f.head_pose.pitch for f in frames], dtype=np.float64)
    rolls = np.array([f.head_pose.roll for f in frames], dtype=np.float64)
    dy = np.diff(yaws, prepend=yaws[0])
    dp = np.diff(pitches, prepend=pitches[0])
    dr = np.diff(rolls, prepend=rolls[0])
    # Mask discontinuities across tracking gaps (>0.35s)
    gap_mask = np.diff(times, prepend=times[0]) > 0.35
    head_vel = np.sqrt(dy * dy + dp * dp + dr * dr) / dt
    head_vel[gap_mask] = 0.0

    # Gaze sudden shift rate (normalized 0..1 scale)
    gx = np.array([f.gaze.x for f in frames], dtype=np.float64)
    gy = np.array([f.gaze.y for f in frames], dtype=np.float64)
    dg = np.sqrt(np.diff(gx, prepend=gx[0]) ** 2 + np.diff(gy, prepend=gy[0]) ** 2) / dt
    dg[gap_mask] = 0.0
    gaze_shift = np.clip(dg / 4.5, 0.0, 1.0)

    # Local blink burst rate (blinks per second in 1.2s rolling window, normalized)
    blink_edges = np.zeros(n, dtype=np.float64)
    for i in range(n):
        if frames[i].blink and (i == 0 or not frames[i - 1].blink):
            blink_edges[i] = 1.0
    b_win = min(n, max(3, int(round(1.2 * eff_fps))))
    blink_burst = np.convolve(blink_edges, np.ones(b_win), mode="same") / max(0.5, b_win / eff_fps)
    blink_burst = np.clip(blink_burst / 2.2, 0.0, 1.0)

    # Pure speech articulation velocity (used to downweight lower-face mouth motion during active speech)
    art_series = np.zeros(n, dtype=np.float64)
    for ch in ARTICULATION_CHANNELS:
        vals = np.array([float(f.blendshapes.get(ch, 0.0)) for f in frames], dtype=np.float64)
        art_series += np.abs(np.diff(vals, prepend=vals[0])) / dt
    art_series[gap_mask] = 0.0
    art_win = min(n, max(2, int(round(0.35 * eff_fps))))
    articulation_energy = np.convolve(art_series / len(ARTICULATION_CHANNELS), np.ones(art_win) / art_win, mode="same")

    # SMIRK 3D 50-dim expression burst relative to subject's rolling local 3D resting expression!
    # Robust to both sparse (3.5-12fps) and dense (25fps) SMIRK sampling while eliminating static face bias.
    smirk_burst = np.zeros(n, dtype=np.float64)
    smirk_indices = [i for i, f in enumerate(frames) if f.smirk_exp_50d is not None]
    if len(smirk_indices) >= 3:
        mat_sm = np.array([frames[i].smirk_exp_50d for i in smirk_indices], dtype=np.float64)  # (M, 50)
        # Carry nearest SMIRK vector within 0.45s to full frame timeline
        full_sm = np.zeros((n, 50), dtype=np.float64)
        valid_sm = np.zeros(n, dtype=bool)
        ptr = 0
        for i in range(n):
            while ptr + 1 < len(smirk_indices) and abs(times[smirk_indices[ptr + 1]] - times[i]) <= abs(times[smirk_indices[ptr]] - times[i]):
                ptr += 1
            if abs(times[smirk_indices[ptr]] - times[i]) <= 0.45:
                full_sm[i] = mat_sm[ptr]
                valid_sm[i] = True
        if np.any(valid_sm):
            # Rolling local baseline over ~2.5s window via median of valid vectors
            sm_half = max(3, int(round(1.5 * eff_fps)))
            for i in range(n):
                if not valid_sm[i]:
                    continue
                lo = max(0, i - sm_half)
                hi = min(n, i + sm_half + 1)
                win_vecs = full_sm[lo:hi][valid_sm[lo:hi]]
                if len(win_vecs) >= 3:
                    ref_vec = np.median(win_vecs, axis=0)
                    disp = float(np.linalg.norm(full_sm[i] - ref_vec))
                    smirk_burst[i] = float(np.clip(disp / 12.0, 0.0, 1.0))

    series_map: dict[str, np.ndarray] = {}
    for key, _, _, _ in CORE_EMOTION_CHANNELS:
        if key == "gazeShiftRate":
            series_map[key] = gaze_shift
        elif key == "blinkBurst":
            series_map[key] = blink_burst
        elif key == "smirk3dVelocity":
            series_map[key] = smirk_burst
        elif key == "smileAsymmetry":
            vals = []
            for f in frames:
                bs_asym = abs(
                    float(f.blendshapes.get("mouthSmileLeft", 0.0))
                    - float(f.blendshapes.get("mouthSmileRight", 0.0))
                )
                if f.neural_au_calibrated:
                    vals.append(max(bs_asym, float(f.asymmetry)))
                else:
                    vals.append(bs_asym if bs_asym > 0.0 else float(f.asymmetry))
            series_map[key] = np.array(vals, dtype=np.float64)
        else:
            au_key = _CHANNEL_TO_CALIBRATED_AU.get(key)
            vals = []
            for f in frames:
                bs_v = float(f.blendshapes.get(key, 0.0))
                if f.neural_au_calibrated and au_key:
                    au_v = float(f.aus.get(au_key, bs_v))
                    # When OpenGraphAU pixel-level AU ran, trust calibrated AU (65%) + MediaPipe BS (35%)
                    vals.append(0.65 * au_v + 0.35 * bs_v if bs_v > 0.0 else au_v)
                elif bs_v > 0.0:
                    vals.append(bs_v)
                elif au_key:
                    vals.append(float(f.aus.get(au_key, 0.0)))
                else:
                    vals.append(0.0)
            series_map[key] = np.array(vals, dtype=np.float64)

    return times, series_map, articulation_energy, head_vel


def compute_track_a_baseline(person_id: str, frames: list[FaceFrameMetrics]) -> TrackABaseline:
    """
    Compute subject-specific global personal baseline across the whole video:
      - Mean / std / P10 / P90 of core emotional muscle channels
      - Average blink rate (blinks/min)
      - Gaze aversion ratio
      - Natural smile/mouth asymmetry baseline
      - Head micro-motion baseline (deg/s)
      - Muscle variance P10 & median (used for abnormal freeze detection)
    """
    if len(frames) < 4:
        return TrackABaseline(person_id=person_id, frame_count=len(frames))

    times, series_map, _, head_vel = _extract_channel_matrix(frames)
    qual = np.array([f.face_quality for f in frames], dtype=np.float64)
    valid = qual >= 0.30
    if not np.any(valid):
        valid = np.ones(len(frames), dtype=bool)

    muscle_stats: dict[str, dict[str, float]] = {}
    for key, _, _, _ in CORE_EMOTION_CHANNELS:
        arr = series_map[key][valid]
        muscle_stats[key] = {
            "mean": round(float(np.mean(arr)), 4),
            "std": round(float(np.std(arr)), 4),
            "p10": round(float(np.percentile(arr, 10)), 4),
            "p90": round(float(np.percentile(arr, 90)), 4),
        }

    # Blink rate (edge-triggered across observed continuous duration)
    blinks = sum(
        1 for i, f in enumerate(frames) if f.blink and (i == 0 or not frames[i - 1].blink)
    )
    diffs = np.diff(times)
    observed_sec = float(np.sum(diffs[diffs <= 1.0])) if len(diffs) else 0.0
    observed_sec = max(observed_sec, 1.0)
    avg_blink_bpm = round(float(np.clip(blinks / observed_sec * 60.0, 2.0, 60.0)), 1)

    gaze_averted = [f.gaze.aversion_deg >= 14.0 for f, ok in zip(frames, valid) if ok]
    gaze_aversion_ratio = round(float(np.mean(gaze_averted)), 3) if gaze_averted else 0.0

    natural_asym = round(float(np.median(series_map["smileAsymmetry"][valid])), 4)
    head_base = round(float(np.median(head_vel[valid])), 2)

    # Local 0.6s sliding muscle variance distribution for freeze baseline
    dt_med = float(np.median(np.clip(np.diff(times), 0.015, 0.5))) if len(times) > 1 else 0.04
    eff_fps = 1.0 / max(dt_med, 0.02)
    win = max(4, int(round(0.6 * eff_fps)))
    var_series = _local_emotion_variance(series_map, win)
    valid_vars = var_series[valid]
    var_p10 = round(float(np.percentile(valid_vars, 10)), 6) if len(valid_vars) else 0.0
    var_med = round(float(np.median(valid_vars)), 6) if len(valid_vars) else 0.0

    return TrackABaseline(
        person_id=person_id,
        frame_count=len(frames),
        avg_blink_bpm=avg_blink_bpm,
        gaze_aversion_ratio=gaze_aversion_ratio,
        natural_asymmetry=natural_asym,
        head_motion_baseline_dps=head_base,
        muscle_variance_p10=var_p10,
        muscle_variance_median=var_med,
        muscle_stats=muscle_stats,
    )


def _local_emotion_variance(series_map: dict[str, np.ndarray], win: int) -> np.ndarray:
    """Mean sliding variance across core facial emotion channels (excluding blink/gaze derivatives)."""
    muscle_keys = [
        k for k, _, _, _ in CORE_EMOTION_CHANNELS if k not in ("gazeShiftRate", "blinkBurst", "smirk3dVelocity")
    ]
    n = len(next(iter(series_map.values())))
    if n < win:
        return np.zeros(n, dtype=np.float64)
    mat = np.stack([series_map[k] for k in muscle_keys], axis=1)  # (N, C)
    kernel = np.ones(win, dtype=np.float64) / win
    total_var = np.zeros(n, dtype=np.float64)
    for c in range(mat.shape[1]):
        col = mat[:, c]
        mean1 = np.convolve(col, kernel, mode="same")
        mean2 = np.convolve(col * col, kernel, mode="same")
        total_var += np.maximum(0.0, mean2 - mean1 * mean1)
    return total_var / max(1, mat.shape[1])


def detect_track_a_events(
    person_id: str,
    frames: list[FaceFrameMetrics],
    baseline: TrackABaseline,
    existing_micros: list[MicroExpressionEvent] | None = None,
) -> list[TrackAEvent]:
    """
    Track A dual anomaly detector:
      1. `spike` (0.08s - 0.55s): micro-expression / muscle burst relative to BOTH
         local sliding MAD baseline and global personal baseline, with strong
         downweighting of pure speech-articulation muscles.
      2. `freeze` (>= 1.0s): abnormal emotional freeze / masking stillness where
         local muscle variance drops below personal P10 and head micro-motion freezes.
    """
    n = len(frames)
    if n < 8:
        return []

    times, series_map, art_energy, head_vel = _extract_channel_matrix(frames)
    dt_med = float(np.median(np.clip(np.diff(times), 0.015, 0.5))) if n > 1 else 0.04
    eff_fps = 1.0 / max(dt_med, 0.02)
    half_win = max(6, int(round(3.0 * eff_fps)))
    qual = np.array([f.face_quality for f in frames], dtype=np.float64)

    # 1) SPIKE DETECTION (per-channel multi-baseline Z-score with articulation damping -> NMS)
    # Scanning per channel ensures a crisp 200ms micro-disgust on noseSneer is NEVER masked by
    # a sustained 1.5s brow raise on another muscle!
    per_ch_z: dict[str, np.ndarray] = {}
    art_damp = np.where(art_energy > 0.75, 0.58, np.where(art_energy > 0.45, 0.78, 1.0))

    for key, weight, is_upper, _ in CORE_EMOTION_CHANNELS:
        arr = series_map[key]
        med, mad = _rolling_median_mad(arr, half_win)
        local_z = np.maximum(0.0, (arr - med) / np.maximum(mad, 0.032))

        st = baseline.muscle_stats.get(key) or {"mean": 0.0, "std": 0.05}
        glob_z = np.maximum(0.0, (arr - st["mean"]) / max(st["std"], 0.04))

        # Blend local burst (65%) + global personal deviation (35%)
        comb_z = 0.65 * local_z + 0.35 * glob_z
        if not is_upper:
            # Downweight lower/mid face channels during heavy speech articulation
            comb_z = comb_z * art_damp
        per_ch_z[key] = comb_z

    raw_spikes: list[TrackAEvent] = []
    max_ms = 560 if eff_fps >= 18 else 680

    for key, weight, _, _ in CORE_EMOTION_CHANNELS:
        ch_z = per_ch_z[key]
        w_z = ch_z * weight
        active = (w_z >= 2.2) & (qual >= 0.35)
        i = 0
        while i < n:
            if not active[i]:
                i += 1
                continue
            s_idx = i
            while i < n and active[i] and (i == s_idx or times[i] - times[i - 1] <= 0.25):
                i += 1
            e_idx = i - 1
            apex_idx = s_idx + int(np.argmax(w_z[s_idx : e_idx + 1]))
            peak_score = float(w_z[apex_idx])
            if peak_score < 3.1:
                continue

            # Refine onset / offset on THIS channel around apex at 35% of peak
            thresh = peak_score * 0.35
            on_i = apex_idx
            while on_i > s_idx and w_z[on_i - 1] >= thresh and times[on_i] - times[on_i - 1] <= 0.22:
                on_i -= 1
            off_i = apex_idx
            while off_i < e_idx and w_z[off_i + 1] >= thresh and times[off_i + 1] - times[off_i] <= 0.22:
                off_i += 1

            dur_ms = int(round((times[off_i] - times[on_i]) * 1000))
            if dur_ms < 75 or dur_ms > max_ms:
                continue

            # Collect Top-3 most deviated channels at this apex timestamp
            ch_scores = []
            for ck, cw, _, clbl in CORE_EMOTION_CHANNELS:
                zv = float(per_ch_z[ck][apex_idx])
                if zv >= 1.4:
                    st = baseline.muscle_stats.get(ck) or {"mean": 0.0, "std": 0.05}
                    ch_scores.append(
                        {
                            "channel": ck,
                            "label_zh": clbl,
                            "z_score": round(zv, 2),
                            "value": round(float(series_map[ck][apex_idx]), 3),
                            "baseline_mean": round(float(st["mean"]), 3),
                        }
                    )
            ch_scores.sort(key=lambda x: x["z_score"], reverse=True)
            top3 = ch_scores[:3]
            if not top3:
                continue

            # Slight boost when multiple independent channels co-activate at apex
            co_boost = 0.35 if len(top3) >= 2 and top3[1]["z_score"] >= 2.2 else 0.0
            primary_lbl = top3[0]["label_zh"].split("(")[0]
            desc = "、".join(f"{c['label_zh']}({c['z_score']:.1f}σ)" for c in top3)
            raw_spikes.append(
                TrackAEvent(
                    event_id="",
                    person_id=person_id,
                    event_type="spike",
                    timestamp=round(float(times[apex_idx]), 3),
                    start_time=round(float(times[on_i]), 3),
                    end_time=round(float(times[off_i]), 3),
                    duration_ms=dur_ms,
                    anomaly_score=round(peak_score + co_boost, 2),
                    label_zh=f"微表情突变 · {primary_lbl}",
                    top_channels=top3,
                    description=f"瞬时偏离个人基线：{desc}",
                )
            )

    # Also bridge any existing high-confidence micro-expressions (e.g. masked_smile) into TrackAEvent
    if existing_micros:
        for me in existing_micros:
            if me.person_id != person_id:
                continue
            if any(abs(ev.timestamp - me.apex_t) < 0.6 for ev in raw_spikes):
                continue
            raw_spikes.append(
                TrackAEvent(
                    event_id="",
                    person_id=person_id,
                    event_type="spike",
                    timestamp=round(me.apex_t, 3),
                    start_time=round(me.onset_t, 3),
                    end_time=round(me.offset_t, 3),
                    duration_ms=me.duration_ms,
                    anomaly_score=round(me.peak_z_score, 2),
                    label_zh=me.label_zh,
                    top_channels=[
                        {"channel": au, "label_zh": au, "z_score": round(me.peak_z_score, 2), "delta": val}
                        for au, val in list(me.au_deltas.items())[:3]
                    ],
                    description=me.description,
                )
            )

    # NMS on spikes within +/- 0.65s
    raw_spikes.sort(key=lambda e: e.anomaly_score, reverse=True)
    kept_spikes: list[TrackAEvent] = []
    for ev in raw_spikes:
        if any(abs(ev.timestamp - k.timestamp) < 0.65 for k in kept_spikes):
            continue
        kept_spikes.append(ev)

    # 2) FREEZE DETECTION (abnormal >= 1.0s stillness below personal P10 variance)
    kept_freezes: list[TrackAEvent] = []
    win = max(4, int(round(0.6 * eff_fps)))
    var_series = _local_emotion_variance(series_map, win)
    head_smooth = np.convolve(head_vel, np.ones(win) / win, mode="same")

    # Only detect freezes when the person actually exhibits normal facial expressiveness overall
    if baseline.muscle_variance_median >= 1.2e-4 and baseline.frame_count >= int(eff_fps * 3.0):
        var_thresh = max(baseline.muscle_variance_p10 * 1.15, baseline.muscle_variance_median * 0.22)
        head_p25 = float(np.percentile(head_smooth[qual >= 0.35], 25)) if np.any(qual >= 0.35) else 2.0
        head_thresh = max(1.8, min(head_p25 * 1.35, baseline.head_motion_baseline_dps * 0.65 + 1.2))

        freeze_mask = (var_series <= var_thresh) & (head_smooth <= head_thresh) & (qual >= 0.45)
        i = 0
        while i < n:
            if not freeze_mask[i]:
                i += 1
                continue
            s_idx = i
            while i < n and freeze_mask[i] and (i == s_idx or times[i] - times[i - 1] <= 0.35):
                i += 1
            e_idx = i - 1
            dur_s = float(times[e_idx] - times[s_idx])
            if 1.0 <= dur_s <= 14.0:
                seg_var = float(np.mean(var_series[s_idx : e_idx + 1]))
                seg_head = float(np.mean(head_smooth[s_idx : e_idx + 1]))
                var_ratio = seg_var / max(baseline.muscle_variance_median, 1e-6)
                head_ratio = seg_head / max(baseline.head_motion_baseline_dps, 0.5)
                # Deeper stillness & longer hold (up to 4s) -> stronger anomaly score
                stillness_strength = np.clip((1.0 - var_ratio) * 2.8 + min(dur_s, 4.0) * 0.42, 2.5, 5.8)
                mid_t = round(float(0.5 * (times[s_idx] + times[e_idx])), 3)
                top_freeze: list[dict[str, Any]] = [
                    {
                        "channel": "emotionMuscleVariance",
                        "label_zh": "面部情绪肌肉方差骤降",
                        "z_score": round(float(stillness_strength), 2),
                        "ratio_to_baseline": round(var_ratio, 3),
                    },
                    {
                        "channel": "headMicroMotion",
                        "label_zh": "头部微动冻结",
                        "z_score": round(float(max(1.5, (1.0 - min(head_ratio, 1.0)) * 3.5)), 2),
                        "dps": round(seg_head, 2),
                    },
                ]
                kept_freezes.append(
                    TrackAEvent(
                        event_id="",
                        person_id=person_id,
                        event_type="freeze",
                        timestamp=mid_t,
                        start_time=round(float(times[s_idx]), 3),
                        end_time=round(float(times[e_idx]), 3),
                        duration_ms=int(round(dur_s * 1000)),
                        anomaly_score=round(float(stillness_strength), 2),
                        label_zh=f"异常僵直 / 情绪冻结 ({dur_s:.1f}s)",
                        top_channels=top_freeze,
                        description=(
                            f"持续 {dur_s:.1f}s 面部肌肉方差跌至个人常态的 {int(var_ratio * 100)}%"
                            f"（头部微动 {seg_head:.1f}°/s），疑似强装镇定、瞬间定住或刻意控制表情。"
                        ),
                    )
                )

    all_events = sorted(kept_spikes + kept_freezes, key=lambda e: e.start_time)
    for idx, ev in enumerate(all_events, start=1):
        ev.event_id = f"TA_{person_id}_{idx:03d}"
    return all_events


def attach_freeze_events_to_micros(
    micros: list[MicroExpressionEvent],
    track_a_events: list[TrackAEvent],
) -> list[MicroExpressionEvent]:
    """Promote detected abnormal `freeze` events into MicroExpressionEvent entries so they
    appear cleanly in the timeline, MicroExpressionTab, and forensic grid pipeline."""
    existing = list(micros)
    freeze_idx = 0
    for ev in track_a_events:
        if ev.event_type != "freeze":
            continue
        freeze_idx += 1
        existing.append(
            MicroExpressionEvent(
                id=f"FRZ_{ev.person_id}_{freeze_idx:02d}",
                person_id=ev.person_id,
                category="micro_freeze",
                label_zh=ev.label_zh,
                onset_t=ev.start_time,
                apex_t=ev.timestamp,
                offset_t=ev.end_time,
                duration_ms=ev.duration_ms,
                peak_z_score=ev.anomaly_score,
                primary_aus=["FREEZE"],
                au_deltas={"var_ratio": ev.top_channels[0].get("ratio_to_baseline", 0.1) if ev.top_channels else 0.1},
                intensity=round(float(np.clip(ev.anomaly_score / 5.5, 0.35, 1.0)), 3),
                description=ev.description,
                event_type="freeze",
                sources=["track_a"],
                top_channels=ev.top_channels,
            )
        )
    existing.sort(key=lambda m: m.onset_t)
    return existing
