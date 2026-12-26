from __future__ import annotations

from bisect import bisect_left, bisect_right
from operator import attrgetter

import re
from collections import Counter
from typing import Optional

import numpy as np
from scipy.optimize import linear_sum_assignment

from backend.core.audio_analyzer import AudioAnalysisResult, RawUtterance
from backend.core.visual_analyzer import FaceFrameMetrics
from backend.schemas import (
    AU_LABELS,
    EMOTION_LABELS,
    ListenerReaction,
    MicroExpressionEvent,
    PersonSummary,
    TimelinePoint,
    UtteranceAnalysis,
)

# Chinese & English psycholinguistic lexicons for text sentiment & stance cues
_POSITIVE_WORDS = [
    "开心", "開心", "高兴", "高興", "满意", "滿意", "喜欢", "喜歡", "很好", "不错", "不錯",
    "非常棒", "期待", "放心", "顺利", "順利", "成功", "信任", "同意", "支持", "感谢", "感謝",
    "happy", "glad", "great", "good", "awesome", "love", "excited", "confident", "agree", "satisfied", "wonderful", "fine",
]
_NEGATIVE_WORDS = [
    "难过", "難過", "生气", "生氣", "愤怒", "憤怒", "担心", "擔心", "害怕", "焦虑", "焦慮",
    "失望", "讨厌", "討厭", "糟糕", "困难", "困難", "失败", "失敗", "后悔", "後悔", "压力", "壓力",
    "不满", "不滿", "委屈",
    "sad", "angry", "worried", "afraid", "anxious", "disappointed", "hate", "terrible", "bad", "failed", "regret", "stress", "upset",
]
_AFFIRMATIVE_CUES = [
    "是的", "对的", "對的", "没错", "沒錯", "当然", "當然", "绝对", "絕對", "完全", "确定", "確定",
    "肯定的", "没问题", "沒問題", "一定", "确实", "確實",
    "yes", "definitely", "absolutely", "certainly", "of course", "for sure", "exactly", "agree", "true",
]
_DENIAL_CUES = [
    "没有", "沒有", "不是", "从来没", "從來沒", "绝不", "絕不", "根本没", "根本沒",
    "不可能", "没做", "沒做", "不知道", "没关系", "沒關係", "不觉得", "不覺得",
    "no", "never", "didn't", "don't", "not true", "wasn't", "nothing", "impossible", "deny",
]
_HEDGING_CUES = [
    "可能", "大概", "也许", "也許", "应该吧", "應該吧", "好像", "似乎", "记不太清", "記不太清",
    "不太确定", "不太確定", "差不多", "基本上",
    "maybe", "perhaps", "probably", "i guess", "i suppose", "kind of", "sort of", "not sure", "roughly",
]
_HONESTY_PROTEST_CUES = [
    "说实话", "說實話", "老实说", "老實說", "老实讲", "老實講", "坦白说", "坦白說",
    "我发誓", "我發誓", "绝对真实", "絕對真實", "真心的", "不骗你", "不騙你", "实话实说", "實話實說",
    "honestly", "to be honest", "trust me", "believe me", "i swear", "frankly", "truthfully",
]
_DISTANCING_CUES = [
    "那个人", "那個人", "那件事", "那个东西", "那個東西", "他们说", "他們說", "反正", "总之", "總之", "随便吧", "隨便吧",
    "that person", "that thing", "they say", "whatever", "anyway",
]

_EMO_ZH = {
    "anger": "愤怒",
    "contempt": "轻蔑",
    "disgust": "厌恶",
    "fear": "恐惧/紧张",
    "happiness": "愉悦/开心",
    "neutral": "平静/中性",
    "sadness": "悲伤/低落",
    "surprise": "惊讶",
}


def analyze_text_linguistics(text: str) -> tuple[str, str, list[str]]:
    """
    Returns (sentiment, stance, linguistic_cues):
      sentiment: positive | negative | neutral | mixed
      stance: affirmative | denial | neutral
    """
    lower = text.lower()
    pos_hits = sum(1 for w in _POSITIVE_WORDS if w in lower)
    neg_hits = sum(1 for w in _NEGATIVE_WORDS if w in lower)

    if pos_hits > 0 and neg_hits > 0:
        sentiment = "mixed"
    elif pos_hits > neg_hits:
        sentiment = "positive"
    elif neg_hits > pos_hits:
        sentiment = "negative"
    else:
        sentiment = "neutral"

    aff_hits = sum(1 for w in _AFFIRMATIVE_CUES if w in lower)
    den_hits = sum(1 for w in _DENIAL_CUES if w in lower)
    if den_hits > aff_hits:
        stance = "denial"
    elif aff_hits > 0:
        stance = "affirmative"
    else:
        stance = "neutral"

    cues: list[str] = []
    if any(w in lower for w in _HEDGING_CUES):
        cues.append("模糊限定/不确定措辞")
    if any(w in lower for w in _HONESTY_PROTEST_CUES):
        cues.append("强调真实性措辞（如“说实话/honestly”）")
    if any(w in lower for w in _DISTANCING_CUES):
        cues.append("心理距离感指代")
    if den_hits >= 2:
        cues.append("密集否定表述")
    # Self-repair / repetition check (e.g., "我…我" or repeated short word)
    if re.search(r"([\u4e00-\u9fff]{1,2})[，,、\s]+\1", text) or re.search(
        r"\b(\w+)\s+\1\b", lower
    ):
        cues.append("语流重复/自我修正")

    return sentiment, stance, cues


def detect_head_gesture(frames: list[FaceFrameMetrics]) -> str:
    """Classify dominant head gesture during an utterance from yaw/pitch trajectories."""
    if len(frames) < 4:
        return "none"
    yaws = np.array([f.head_pose.yaw for f in frames], dtype=np.float64)
    pitches = np.array([f.head_pose.pitch for f in frames], dtype=np.float64)
    rolls = np.array([f.head_pose.roll for f in frames], dtype=np.float64)

    yaw_range = float(np.ptp(yaws))
    pitch_range = float(np.ptp(pitches))
    yaw_vel = np.diff(yaws)
    pitch_vel = np.diff(pitches)
    yaw_reversals = int(np.sum(np.diff(np.sign(yaw_vel[np.abs(yaw_vel) > 0.35])) != 0))
    pitch_reversals = int(np.sum(np.diff(np.sign(pitch_vel[np.abs(pitch_vel) > 0.35])) != 0))

    if yaw_range >= 7.5 and yaw_reversals >= 1 and yaw_range > pitch_range * 1.15:
        return "shake"
    if pitch_range >= 6.5 and pitch_reversals >= 1 and pitch_range >= yaw_range * 0.9:
        return "nod"
    if float(np.mean(np.abs(rolls))) >= 10.0 and max(yaw_range, pitch_range) < 8.0:
        return "tilt"
    if yaw_range < 2.2 and pitch_range < 2.2:
        return "still"
    return "none"


def _interpolate_audio_stress(t: float, audio_stress: list[tuple[float, float]]) -> float:
    if not audio_stress:
        return 0.0
    idx = int(round(t / 0.5))
    idx = max(0, min(len(audio_stress) - 1, idx))
    return audio_stress[idx][1]


def _compute_person_frame_metrics_series(
    frames: list[FaceFrameMetrics],
    audio_stress: list[tuple[float, float]],
    speaking_intervals: list[tuple[float, float]],
    duration_sec: float,
) -> tuple[list[TimelinePoint], dict[float, tuple[float, float]], float]:
    """
    Compute 2Hz continuous TimelinePoints (emotions, valence/arousal, stress,
    cognitive load, blink rate, gaze aversion, AUs) for one tracked person,
    plus a map of frame timestamp -> (stress, cognitive_load) for HUD overlays.
    """
    if not frames:
        return [], {}, 15.0

    times = np.array([f.t for f in frames], dtype=np.float64)
    n = len(frames)

    # 1. Detect discrete blink events (rising edge of AU45 >= 0.52)
    blink_times: list[float] = []
    in_blink = False
    for f in frames:
        if f.blink and not in_blink:
            blink_times.append(f.t)
            in_blink = True
        elif not f.blink:
            in_blink = False

    observed_span = max(2.0, float(times[-1] - times[0]))
    baseline_blink_bpm = float(np.clip((len(blink_times) / observed_span) * 60.0, 6.0, 35.0))
    if observed_span < 5.0:
        baseline_blink_bpm = 16.0  # neutral physiological prior on very short clips

    # 2. Subject-specific facial tension & gaze baselines
    tension_raw = np.array(
        [
            0.32 * f.aus["AU4"]
            + 0.22 * f.aus["AU7"]
            + 0.30 * f.aus["AU23_24"]
            + 0.16 * f.aus["AU20"]
            for f in frames
        ],
        dtype=np.float64,
    )
    gaze_raw = np.array([f.gaze.aversion_deg for f in frames], dtype=np.float64)
    base_tension = float(np.median(tension_raw))
    base_gaze = float(np.median(gaze_raw))

    def _is_speaking_at(t_val: float) -> bool:
        return any(s <= t_val <= e for s, e in speaking_intervals)

    def _blink_bpm_in(t0: float, t1: float) -> float:
        span = max(0.8, t1 - t0)
        cnt = bisect_right(blink_times, t1) - bisect_left(blink_times, t0)
        return (cnt / span) * 60.0

    # 3. Build 2Hz timeline grid across [0, duration_sec]
    step = 0.5
    grid_times = np.arange(0.0, max(step, duration_sec) + 1e-6, step)
    timeline: list[TimelinePoint] = []

    raw_stress_arr: list[float] = []
    raw_cog_arr: list[float] = []

    for gt in grid_times:
        # Gather frames within [gt - 0.35, gt + 0.35]
        idx_lo = int(np.searchsorted(times, gt - 0.35, side="left"))
        idx_hi = int(np.searchsorted(times, gt + 0.35, side="right"))
        window = frames[idx_lo:idx_hi]
        if not window:
            # Find nearest frame if within 0.8s, else skip or hold neutral
            nearest_idx = min(n - 1, max(0, int(np.searchsorted(times, gt))))
            if abs(times[nearest_idx] - gt) > 1.2:
                continue
            window = [frames[nearest_idx]]

        emo_avg = {
            e: round(float(np.mean([f.emotions.scores.get(e, 0.0) for f in window])), 4)
            for e in EMOTION_LABELS
        }
        dom_emo = max(emo_avg, key=emo_avg.get)  # type: ignore[arg-type]
        val_avg = float(np.mean([f.emotions.valence for f in window]))
        aro_avg = float(np.mean([f.emotions.arousal for f in window]))
        aus_avg = {
            au: round(float(np.mean([f.aus.get(au, 0.0) for f in window])), 4)
            for au in AU_LABELS
        }
        gaze_avg = float(np.mean([f.gaze.aversion_deg for f in window]))
        duchenne_avg = float(np.mean([f.duchenne.duchenne_score for f in window]))

        # Local blink rate (8s centered window) and suppression->rebound pattern
        local_bpm = _blink_bpm_in(max(0.0, gt - 4.0), min(duration_sec, gt + 4.0))
        prev_bpm = _blink_bpm_in(max(0.0, gt - 3.5), gt)
        next_bpm = _blink_bpm_in(gt, min(duration_sec, gt + 2.5))

        tension_val = float(
            0.32 * aus_avg["AU4"]
            + 0.22 * aus_avg["AU7"]
            + 0.30 * aus_avg["AU23_24"]
            + 0.16 * aus_avg["AU20"]
        )
        tension_excess = max(0.0, tension_val - base_tension)
        neg_arousal = max(0.0, -val_avg) * (0.45 + 0.55 * max(0.0, aro_avg + 0.2))
        gaze_excess = max(0.0, (gaze_avg - max(12.0, base_gaze)) / 30.0)
        blink_surge = max(0.0, (local_bpm - baseline_blink_bpm) / 22.0)
        audio_st = _interpolate_audio_stress(float(gt), audio_stress) if _is_speaking_at(float(gt)) else 0.0

        # Stress & Anxiety Index (0-100)
        stress_01 = (
            0.12
            + 0.95 * tension_excess
            + 0.38 * tension_val
            + 0.42 * neg_arousal
            + 0.24 * min(1.0, gaze_excess)
            + 0.20 * min(1.0, blink_surge)
            + 0.28 * audio_st
        )
        stress_score = float(np.clip(stress_01 * 100.0, 4.0, 98.0))

        # Cognitive Load Index (0-100)
        # Psychophysiology: brow concentration (AU4), gaze aversion while speaking,
        # blink suppression during thought followed by rebound burst, head stillness
        yaws = [f.head_pose.yaw for f in window]
        pitches = [f.head_pose.pitch for f in window]
        head_stillness = 1.0 if (len(window) >= 3 and (np.ptp(yaws) + np.ptp(pitches)) < 1.6) else 0.0
        blink_suppression = 1.0 if (prev_bpm < baseline_blink_bpm * 0.55 and _is_speaking_at(float(gt))) else 0.0
        blink_rebound = 1.0 if (prev_bpm < baseline_blink_bpm * 0.65 and next_bpm > baseline_blink_bpm * 1.35) else 0.0
        speaking_now = _is_speaking_at(float(gt))

        cog_01 = (
            0.14
            + 0.48 * aus_avg["AU4"]
            + 0.30 * min(1.0, max(0.0, (gaze_avg - 14.0) / 28.0)) * (1.2 if speaking_now else 0.7)
            + 0.22 * blink_suppression
            + 0.24 * blink_rebound
            + 0.14 * head_stillness * (1.0 if speaking_now else 0.4)
            + 0.22 * aus_avg["AU23_24"]
        )
        cog_score = float(np.clip(cog_01 * 100.0, 5.0, 98.0))

        raw_stress_arr.append(stress_score)
        raw_cog_arr.append(cog_score)

        timeline.append(
            TimelinePoint(
                t=round(float(gt), 2),
                emotions=emo_avg,
                dominant_emotion=dom_emo,
                valence=round(val_avg, 3),
                arousal=round(aro_avg, 3),
                stress_score=round(stress_score, 1),
                cognitive_load_score=round(cog_score, 1),
                blink_rate_bpm=round(local_bpm, 1),
                gaze_aversion_deg=round(gaze_avg, 1),
                duchenne_score=round(duchenne_avg, 3),
                aus=aus_avg,
                is_speaking=speaking_now,
            )
        )

    # Gentle temporal smoothing (alpha=0.55) so curves are readable without erasing peaks
    if len(timeline) >= 3:
        s_smooth = raw_stress_arr[0]
        c_smooth = raw_cog_arr[0]
        for idx, pt in enumerate(timeline):
            s_smooth = 0.58 * raw_stress_arr[idx] + 0.42 * s_smooth
            c_smooth = 0.58 * raw_cog_arr[idx] + 0.42 * c_smooth
            pt.stress_score = round(s_smooth, 1)
            pt.cognitive_load_score = round(c_smooth, 1)

    # Map back to frame timestamps for HUD display
    t_grid = np.array([p.t for p in timeline], dtype=np.float64)
    frame_sc_map: dict[float, tuple[float, float]] = {}
    if len(timeline) > 0:
        for f in frames:
            pos = int(np.searchsorted(t_grid, f.t))
            pos = min(len(timeline) - 1, max(0, pos))
            frame_sc_map[f.t] = (timeline[pos].stress_score, timeline[pos].cognitive_load_score)

    return timeline, frame_sc_map, round(baseline_blink_bpm, 1)


def _compose_heuristic_thought(
    utt: UtteranceAnalysis,
    stance: str,
    micro_events: list[MicroExpressionEvent],
) -> str:
    parts: list[str] = []
    dom_zh = _EMO_ZH.get(utt.dominant_face_emotion, utt.dominant_face_emotion)

    if utt.credibility_cue_level == "notable_incongruence":
        parts.append(
            f"表达该句时出现较明显的言行反差（面部偏{dom_zh}），内心可能存在保留意见、顾虑或尚未说出口的真实态度。"
        )
    elif utt.credibility_cue_level == "moderate_cues":
        parts.append(
            f"陈述整体尚可，但伴随一定的心理紧绷或自我审查痕迹（面部主导{dom_zh}），在组织措辞或控制表情上投入了额外精力。"
        )
    else:
        parts.append(
            f"语言内容、语调与面部表情（{dom_zh}）保持较高一致性，当前表述显得自然且心理阻力较低。"
        )

    if micro_events:
        labels = "、".join(dict.fromkeys(ev.label_zh for ev in micro_events))
        parts.append(f"句间捕捉到瞬时「{labels}」，提示潜意识情绪短暂外溢。")
    if utt.cognitive_load_score >= 62:
        parts.append("认知负荷偏高，可能正在实时权衡措辞、回忆细节或回避敏感点。")
    elif utt.stress_score >= 62:
        parts.append("紧张度显著高于个人基线，话题本身或当前场景触发了防御/压力反应。")
    if utt.duchenne_label == "genuine_duchenne" and utt.text_sentiment == "positive":
        parts.append("伴随眼周联动的杜兴真笑，正向情绪较为真诚。")
    elif utt.duchenne_label == "polite_masked":
        parts.append("微笑缺乏眼轮匝肌参与（非杜兴微笑），更接近社交礼貌或情绪遮掩。")
    if stance == "affirmative" and utt.head_gesture == "shake":
        parts.append("口头肯定同时出现轻微摇头，可能内心并不完全认同或存有隐忧。")
    elif stance == "denial" and utt.head_gesture == "nod":
        parts.append("口头否认同时伴随轻微点头，建议结合上下文进一步核实。")

    return "".join(parts)


def run_behavioral_analysis(
    frames_by_person: dict[str, list[FaceFrameMetrics]],
    micro_by_person: dict[str, list[MicroExpressionEvent]],
    audio_result: AudioAnalysisResult,
    duration_sec: float,
    avatars: dict[str, str],
    total_sampled_frames: int,
    display_names: Optional[dict[str, str]] = None,
) -> tuple[
    list[PersonSummary],
    list[UtteranceAnalysis],
    dict[str, dict[float, tuple[float, float]]],
    dict[float, str],
]:
    """
    Core multimodal fusion engine:
      1. Joint Voiceprint-Cluster x Lip-Motion Global Active Speaker Attribution
      2. Per-person continuous 2Hz Stress, Cognitive Load, Emotion & AU timelines
      3. Utterance-by-utterance Verbal-Nonverbal Congruence & Credibility Cue scoring
      4. Per-person summary statistics
    """
    person_ids = sorted(
        frames_by_person.keys(),
        key=lambda pid: len(frames_by_person[pid]),
        reverse=True,
    )

    # 1. Compute per-utterance lip-motion energy matrix across all tracked persons
    def frames_in(pid, start, end):
        frames = frames_by_person.get(pid, [])
        return frames[bisect_left(frames, start, key=attrgetter("t")):
                      bisect_right(frames, end, key=attrgetter("t"))]

    per_utt_energies: list[tuple[dict[str, float], list[str]]] = []
    for raw_u in audio_result.utterances:
        energies: dict[str, float] = {}
        visible_pids: list[str] = []
        for pid in person_ids:
            seg_frames = frames_in(pid, raw_u.start_t - 0.1, raw_u.end_t + 0.1)
            if not seg_frames:
                continue
            visible_pids.append(pid)
            lips = np.array([f.lip_openness for f in seg_frames], dtype=np.float64)
            ts = np.array([f.t for f in seg_frames], dtype=np.float64)
            if len(lips) >= 2:
                dts = np.maximum(0.02, np.diff(ts))
                # Articulation velocity (oscillation) matters most; sustained wide-open mouth (laughing) has lower std/vel ratio
                vel = float(np.mean(np.abs(np.diff(lips)) / dts))
                std_lip = float(np.std(lips))
                mean_lip = float(np.mean(lips))
                energy = 0.62 * vel + 0.30 * std_lip * 4.0 + 0.08 * mean_lip
            else:
                energy = float(lips[0]) * 0.4
            vis_weight = min(1.0, len(seg_frames) / max(1.0, (raw_u.end_t - raw_u.start_t) * 8.0))
            qual_weight = float(np.mean([f.face_quality for f in seg_frames]))
            energies[pid] = energy * (0.5 + 0.5 * vis_weight) * (0.6 + 0.4 * qual_weight)
        per_utt_energies.append((energies, visible_pids))

    # 1b. Global Voice-Cluster -> Visual-Person optimal 1-to-1 alignment!
    #     Normalize each person's lip oscillation relative to their own resting baseline
    #     so a smiling/laughing listener never steals a calm speaker's global voice cluster!
    voice_clusters = sorted(
        {u.voice_cluster_id for u in audio_result.utterances if u.voice_cluster_id}
    )
    voice_to_person: dict[str, str] = {}
    if len(voice_clusters) >= 2 and len(person_ids) >= 2:
        n_v = len(voice_clusters)
        n_p = len(person_ids)
        # Per-person lip energy baseline across all utterances
        person_e_stats: dict[str, tuple[float, float]] = {}
        for pid in person_ids:
            vals = [e.get(pid, 0.0) for e, _ in per_utt_energies if pid in e]
            if len(vals) >= 4:
                med = float(np.median(vals))
                mad = float(np.median(np.abs(np.array(vals) - med))) * 1.4826
                person_e_stats[pid] = (med, max(mad, 0.04))
            else:
                person_e_stats[pid] = (0.0, 0.1)

        corr_mat = np.zeros((n_v, n_p), dtype=np.float64)
        for u, (energies, _) in zip(audio_result.utterances, per_utt_energies):
            if not u.voice_cluster_id or not energies:
                continue
            dur = max(0.1, u.end_t - u.start_t)
            if u.text.strip().startswith(("（", "(")):
                continue
            vi = voice_clusters.index(u.voice_cluster_id)
            max_e = max(energies.values()) + 1e-6
            # Blend raw lip-energy share (50%) + baseline-normalized lip-burst advantage (50%)
            z_scores = {}
            for pid in person_ids:
                if pid in energies:
                    med, scale = person_e_stats[pid]
                    z_scores[pid] = max(0.0, (energies[pid] - med) / scale)
            max_z = max(z_scores.values(), default=0.0) + 1e-6
            w_dur = min(2.0, dur)
            for pi, pid in enumerate(person_ids):
                raw_share = energies.get(pid, 0.0) / max_e
                z_share = z_scores.get(pid, 0.0) / max_z if max_z > 0.15 else raw_share
                corr_mat[vi, pi] += w_dur * (0.50 * raw_share + 0.50 * z_share)
        r_ind, c_ind = linear_sum_assignment(-corr_mat)
        for r_i, c_i in zip(r_ind, c_ind):
            voice_to_person[voice_clusters[int(r_i)]] = person_ids[int(c_i)]

    speaking_intervals_by_person: dict[str, list[tuple[float, float]]] = {
        pid: [] for pid in person_ids
    }
    utt_assignments: list[tuple[RawUtterance, str, float, list[str]]] = []
    active_speaker_intervals: list[tuple[float, float, str]] = []

    for raw_u, (energies, visible_pids) in zip(audio_result.utterances, per_utt_energies):
        best_pid = person_ids[0] if person_ids else "P1"
        conf = 0.55

        if raw_u.voice_cluster_id and raw_u.voice_cluster_id in voice_to_person:
            # Trust global voiceprint-aligned person!
            best_pid = voice_to_person[raw_u.voice_cluster_id]
            if energies:
                total_e = sum(energies.values()) + 1e-6
                lip_share = energies.get(best_pid, 0.0) / total_e
                conf = round(float(np.clip(0.74 + 0.24 * lip_share, 0.72, 0.98)), 2)
            else:
                conf = 0.82
        elif energies:
            best_pid = max(energies, key=energies.get)  # type: ignore[arg-type]
            if len(energies) >= 2:
                sorted_e = sorted(energies.values(), reverse=True)
                conf = round(float(np.clip(sorted_e[0] / (sorted_e[0] + sorted_e[1] + 1e-6), 0.5, 0.96)), 2)
            else:
                conf = 0.95

        listeners = [pid for pid in visible_pids if pid != best_pid]
        if best_pid in speaking_intervals_by_person:
            speaking_intervals_by_person[best_pid].append((raw_u.start_t, raw_u.end_t))
        active_speaker_intervals.append((raw_u.start_t, raw_u.end_t, best_pid))
        utt_assignments.append((raw_u, best_pid, conf, listeners))

    # Map frame timestamp -> active speaker id for overlay highlighting
    active_speaker_by_t: dict[float, str] = {}
    # Visit only frames inside a turn. Preserve the earlier speaker on overlap.
    for s_t, e_t, sp_id in active_speaker_intervals:
        for pid in person_ids:
            for f in frames_in(pid, s_t, e_t):
                active_speaker_by_t.setdefault(f.t, sp_id)

    # 2. Build 2Hz continuous timelines per person
    timelines_by_person: dict[str, list[TimelinePoint]] = {}
    frame_sc_maps: dict[str, dict[float, tuple[float, float]]] = {}
    blink_bpm_by_person: dict[str, float] = {}

    for pid in person_ids:
        tl, sc_map, base_bpm = _compute_person_frame_metrics_series(
            frames=frames_by_person[pid],
            audio_stress=audio_result.acoustic_stress_timeline,
            speaking_intervals=speaking_intervals_by_person.get(pid, []),
            duration_sec=duration_sec,
        )
        timelines_by_person[pid] = tl
        frame_sc_maps[pid] = sc_map
        blink_bpm_by_person[pid] = base_bpm

    # 3. Utterance-by-Utterance Verbal-Nonverbal Congruence & Credibility Cue Analysis
    utterances_out: list[UtteranceAnalysis] = []

    for raw_u, speaker_id, sp_conf, listeners in utt_assignments:
        utt_id = f"UTT_{raw_u.index:03d}"
        text_sentiment, stance, ling_cues = analyze_text_linguistics(raw_u.text)

        sp_frames = frames_in(speaker_id, raw_u.start_t - 0.5, raw_u.end_t + 0.8)
        during_frames = [
            f for f in sp_frames if raw_u.start_t <= f.t <= raw_u.end_t
        ] or sp_frames

        if during_frames:
            emo_counts = Counter(f.emotions.dominant for f in during_frames)
            dom_face_emo = emo_counts.most_common(1)[0][0]
            mean_val = round(float(np.mean([f.emotions.valence for f in during_frames])), 3)
            mean_aro = round(float(np.mean([f.emotions.arousal for f in during_frames])), 3)
            mean_gaze = float(np.mean([f.gaze.aversion_deg for f in during_frames]))
            head_gesture = detect_head_gesture(during_frames)

            # Determine dominant smile authenticity during utterance
            d_labels = [f.duchenne.label for f in during_frames if f.duchenne.is_smiling]
            if d_labels:
                if d_labels.count("polite_masked") >= max(2, len(d_labels) * 0.45):
                    duchenne_label = "polite_masked"
                elif d_labels.count("genuine_duchenne") >= len(d_labels) * 0.45:
                    duchenne_label = "genuine_duchenne"
                else:
                    duchenne_label = "ambiguous"
            else:
                duchenne_label = "none"

            sc_vals = [
                frame_sc_maps.get(speaker_id, {}).get(f.t, (28.0, 25.0))
                for f in during_frames
            ]
            utt_stress = round(float(np.mean([v[0] for v in sc_vals])), 1)
            utt_cog = round(float(np.mean([v[1] for v in sc_vals])), 1)
        else:
            dom_face_emo = "neutral"
            mean_val = 0.0
            mean_aro = 0.0
            mean_gaze = 0.0
            head_gesture = "none"
            duchenne_label = "none"
            utt_stress = 25.0
            utt_cog = 25.0

        # Boost utterance cognitive load with actual linguistic/acoustic hesitation!
        hes_boost = 0.0
        if raw_u.acoustic.pre_pause_sec >= 1.1:
            hes_boost += min(16.0, (raw_u.acoustic.pre_pause_sec - 0.8) * 9.0)
        if raw_u.acoustic.internal_hesitation_ratio >= 0.14:
            hes_boost += min(18.0, raw_u.acoustic.internal_hesitation_ratio * 60.0)
        if raw_u.acoustic.speech_rate_zscore <= -1.0:
            hes_boost += min(12.0, abs(raw_u.acoustic.speech_rate_zscore) * 7.0)
        if raw_u.acoustic.filler_words:
            hes_boost += min(10.0, len(raw_u.acoustic.filler_words) * 4.5)
        utt_cog = round(float(np.clip(utt_cog + hes_boost, 5.0, 98.0)), 1)

        if raw_u.acoustic.pitch_zscore >= 1.2:
            utt_stress = round(
                float(np.clip(utt_stress + min(14.0, raw_u.acoustic.pitch_zscore * 6.5), 5.0, 98.0)),
                1,
            )

        # Link micro-expressions falling within [start_t - 0.5, end_t + 0.8]
        matched_micros: list[MicroExpressionEvent] = []
        for ev in micro_by_person.get(speaker_id, []):
            if raw_u.start_t - 0.5 <= ev.apex_t <= raw_u.end_t + 0.8:
                matched_micros.append(ev)
                if ev.during_utterance_id is None:
                    ev.during_utterance_id = utt_id

        # Compute Evidence-Backed Verbal-Nonverbal Congruence Score (0-100)
        congruence = 84.0
        evidence_tags: list[str] = []

        # (a) Text sentiment vs Facial valence/emotion mismatch
        if text_sentiment == "positive" and (
            mean_val < -0.15 or dom_face_emo in ("anger", "disgust", "contempt", "sadness", "fear")
        ):
            congruence -= 20.0
            evidence_tags.append(
                f"语义积极但面部效价偏负（主导{_EMO_ZH.get(dom_face_emo, dom_face_emo)}，Valence={mean_val:+.2f}）"
            )
        elif text_sentiment == "negative" and dom_face_emo == "happiness" and duchenne_label != "genuine_duchenne":
            congruence -= 14.0
            evidence_tags.append("口头表达负面内容但面部出现掩饰性微笑")
        elif text_sentiment == "positive" and duchenne_label == "genuine_duchenne":
            congruence += 7.0
            evidence_tags.append("积极表述与杜兴真笑高度一致")

        # (b) Head gesture contradiction
        if stance == "affirmative" and head_gesture == "shake":
            congruence -= 20.0
            evidence_tags.append("言行矛盾：口头肯定表述时伴随水平微摇头")
        elif stance == "denial" and head_gesture == "nod":
            congruence -= 18.0
            evidence_tags.append("言行矛盾：口头否定表述时伴随轻微点头")
        elif stance == "affirmative" and head_gesture == "nod":
            congruence += 5.0
            evidence_tags.append("肯定措辞与点头动作协调一致")

        # (c) Micro-expression emotional leakage
        for ev in matched_micros:
            if ev.category == "masked_smile":
                congruence -= 10.0
                evidence_tags.append(f"{ev.apex_t:.1f}s 出现礼貌/掩饰微笑（AU12高但AU6弱）")
            else:
                penalty = 15.0 if ev.category in ("micro_contempt", "micro_disgust", "micro_suppression") else 11.0
                congruence -= penalty
                evidence_tags.append(
                    f"{ev.apex_t:.1f}s 捕捉到「{ev.label_zh}」（{ev.duration_ms}ms, Z={ev.peak_z_score}）"
                )

        # (d) Gaze aversion & acoustic stress/hesitation cues
        if mean_gaze >= 23.0:
            congruence -= 7.0
            evidence_tags.append(f"说话时视线偏离中心 {mean_gaze:.0f}°")
        if raw_u.acoustic.pre_pause_sec >= 1.2:
            congruence -= 6.0
            evidence_tags.append(f"语前停顿延迟 {raw_u.acoustic.pre_pause_sec:.2f}s")
        if raw_u.acoustic.internal_hesitation_ratio >= 0.16:
            congruence -= 7.0
            evidence_tags.append(
                f"句内停顿犹豫占比 {int(raw_u.acoustic.internal_hesitation_ratio * 100)}%"
            )
        if raw_u.acoustic.pitch_zscore >= 1.5:
            congruence -= 7.0
            evidence_tags.append(f"声音基频显著上扬（Z={raw_u.acoustic.pitch_zscore:+.1f}）")
        if raw_u.acoustic.filler_words:
            congruence -= min(6.0, len(raw_u.acoustic.filler_words) * 2.5)
            evidence_tags.append(f"填充词/犹豫词：{', '.join(raw_u.acoustic.filler_words[:3])}")
        if ling_cues:
            congruence -= min(9.0, len(ling_cues) * 4.0)
            evidence_tags.extend(ling_cues)

        if duchenne_label == "polite_masked" and not any("掩饰微笑" in t for t in evidence_tags):
            congruence -= 8.0
            evidence_tags.append("礼貌性微笑（缺乏眼轮匝肌 AU6 联动）")

        if not evidence_tags:
            evidence_tags.append("文本、声调与面部信号基本协调")

        congruence = round(float(np.clip(congruence, 15.0, 98.0)), 1)
        if congruence >= 72.0:
            cue_level = "high_congruence"
        elif congruence >= 52.0:
            cue_level = "moderate_cues"
        else:
            cue_level = "notable_incongruence"

        # (e) Listener reactions during this utterance (multi-speaker high value!)
        listener_reactions: list[ListenerReaction] = []
        for lid in listeners:
            l_frames = frames_in(lid, raw_u.start_t, raw_u.end_t + 0.5)
            if not l_frames:
                continue
            l_dom = Counter(f.emotions.dominant for f in l_frames).most_common(1)[0][0]
            l_val = round(float(np.mean([f.emotions.valence for f in l_frames])), 2)
            l_micros = [
                ev for ev in micro_by_person.get(lid, [])
                if raw_u.start_t <= ev.apex_t <= raw_u.end_t + 0.6
            ]
            if l_dom != "neutral" or l_micros:
                note = f"聆听时面部偏{_EMO_ZH.get(l_dom, l_dom)}"
                if l_micros:
                    note += f"，并闪现「{l_micros[0].label_zh}」"
                listener_reactions.append(
                    ListenerReaction(
                        person_id=lid,
                        dominant_emotion=l_dom,
                        valence=l_val,
                        note=note,
                    )
                )

        utt_obj = UtteranceAnalysis(
            id=utt_id,
            index=raw_u.index,
            start_t=raw_u.start_t,
            end_t=raw_u.end_t,
            text=raw_u.text,
            language=raw_u.language,
            speaker_id=speaker_id,
            speaker_confidence=sp_conf,
            voice_cluster_id=raw_u.voice_cluster_id,
            listener_ids=listeners,
            text_sentiment=text_sentiment,  # type: ignore[arg-type]
            linguistic_cues=ling_cues,
            acoustic=raw_u.acoustic,
            dominant_face_emotion=dom_face_emo,
            mean_valence=mean_val,
            mean_arousal=mean_aro,
            head_gesture=head_gesture,  # type: ignore[arg-type]
            duchenne_label=duchenne_label,
            micro_expression_ids=[ev.id for ev in matched_micros],
            stress_score=utt_stress,
            cognitive_load_score=utt_cog,
            congruence_score=congruence,
            credibility_cue_level=cue_level,  # type: ignore[arg-type]
            evidence_tags=evidence_tags[:8],
            listener_reactions=listener_reactions,
        )
        utt_obj.inferred_thought = _compose_heuristic_thought(utt_obj, stance, matched_micros)
        utterances_out.append(utt_obj)

    # 4. Aggregate PersonSummary for each tracked person
    persons_out: list[PersonSummary] = []
    for idx, pid in enumerate(person_ids, start=1):
        p_frames = frames_by_person[pid]
        p_tl = timelines_by_person.get(pid, [])
        p_utts = [u for u in utterances_out if u.speaker_id == pid]
        p_micros = micro_by_person.get(pid, [])

        dom_emotions = {
            e: round(float(np.mean([f.emotions.scores.get(e, 0.0) for f in p_frames])), 4)
            for e in EMOTION_LABELS
        }

        # Count distinct smile episodes (genuine vs polite_masked)
        genuine_eps = 0
        masked_eps = 0
        in_smile = False
        cur_labels: list[str] = []
        for f in p_frames:
            if f.duchenne.is_smiling:
                in_smile = True
                cur_labels.append(f.duchenne.label)
            elif in_smile:
                if len(cur_labels) >= 4:
                    if cur_labels.count("genuine_duchenne") >= cur_labels.count("polite_masked"):
                        genuine_eps += 1
                    else:
                        masked_eps += 1
                in_smile = False
                cur_labels = []
        if in_smile and len(cur_labels) >= 4:
            if cur_labels.count("genuine_duchenne") >= cur_labels.count("polite_masked"):
                genuine_eps += 1
            else:
                masked_eps += 1

        stress_vals = [p.stress_score for p in p_tl] or [25.0]
        cog_vals = [p.cognitive_load_score for p in p_tl] or [25.0]
        cong_vals = [u.congruence_score for u in p_utts]
        mean_cong = (
            round(float(np.mean(cong_vals)), 1)
            if cong_vals
            else round(float(np.clip(86.0 - len(p_micros) * 4.5 - float(np.mean(stress_vals)) * 0.2, 40.0, 92.0)), 1)
        )

        speaking_sec = round(
            sum(max(0.0, u.end_t - u.start_t) for u in p_utts), 2
        )

        custom_name = (display_names or {}).get(pid, "").strip()
        persons_out.append(
            PersonSummary(
                person_id=pid,
                display_name=custom_name or (f"人物 {idx} ({pid})" if len(person_ids) > 1 else f"主讲人 ({pid})"),
                avatar_crop=avatars.get(pid),
                appearance_ratio=round(min(1.0, len(p_frames) / max(1, total_sampled_frames)), 3),
                speaking_duration_sec=speaking_sec,
                utterance_count=len(p_utts),
                frontal_quality_avg=round(float(np.mean([f.face_quality for f in p_frames])), 3),
                dominant_emotions=dom_emotions,
                mean_valence=round(float(np.mean([f.emotions.valence for f in p_frames])), 3),
                mean_arousal=round(float(np.mean([f.emotions.arousal for f in p_frames])), 3),
                mean_stress=round(float(np.mean(stress_vals)), 1),
                peak_stress=round(float(np.max(stress_vals)), 1),
                mean_cognitive_load=round(float(np.mean(cog_vals)), 1),
                peak_cognitive_load=round(float(np.max(cog_vals)), 1),
                mean_congruence=mean_cong,
                baseline_blink_bpm=blink_bpm_by_person.get(pid, 15.0),
                smile_stats={
                    "genuine": genuine_eps,
                    "polite_masked": masked_eps,
                    "total": genuine_eps + masked_eps,
                },
                micro_expression_count=len(p_micros),
                timeline=p_tl,
            )
        )

    return persons_out, utterances_out, frame_sc_maps, active_speaker_by_t
