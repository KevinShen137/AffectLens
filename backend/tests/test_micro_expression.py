from __future__ import annotations

import math

from backend.core.micro_expression import (
    StreamingMicroExpressionTracker,
    detect_micro_expressions_for_person,
)
from backend.core.visual_analyzer import FaceFrameMetrics, _evaluate_duchenne
from backend.schemas import (
    AU_LABELS,
    BBox,
    EMOTION_LABELS,
    EmotionScores,
    GazeVector,
    HeadPose,
)


def _make_frame(
    t: float,
    person_id: str = "P1",
    au_overrides: dict[str, float] | None = None,
    bs_overrides: dict[str, float] | None = None,
    lip_openness: float = 0.05,
    asymmetry: float = 0.02,
    valence: float = 0.0,
    arousal: float = 0.0,
    dominant: str = "neutral",
    yaw: float = 0.0,
    pitch: float = 0.0,
) -> FaceFrameMetrics:
    aus = {k: 0.04 for k in AU_LABELS}
    if au_overrides:
        aus.update(au_overrides)
    bs = {
        "mouthSmileLeft": aus["AU12"],
        "mouthSmileRight": aus["AU12"],
        "cheekSquintLeft": aus["AU6"],
        "cheekSquintRight": aus["AU6"],
        "jawOpen": lip_openness,
    }
    if bs_overrides:
        bs.update(bs_overrides)

    emo_scores = {e: 0.02 for e in EMOTION_LABELS}
    emo_scores[dominant] = 0.86
    duchenne = _evaluate_duchenne(aus, bs)
    return FaceFrameMetrics(
        t=round(t, 4),
        person_id=person_id,
        bbox_norm=BBox(x1=0.2, y1=0.1, x2=0.7, y2=0.8),
        bbox_px=(120, 60, 420, 400),
        face_quality=0.88,
        is_frontal=True,
        emotions=EmotionScores(
            scores=emo_scores,
            dominant=dominant,
            valence=valence,
            arousal=arousal,
        ),
        aus=aus,
        blendshapes=bs,
        asymmetry=asymmetry,
        lip_openness=lip_openness,
        head_pose=HeadPose(yaw=yaw, pitch=pitch, roll=0.0),
        gaze=GazeVector(x=0.0, y=0.0, aversion_deg=4.0),
        duchenne=duchenne,
        blink=aus["AU45"] >= 0.52,
        landmarks_preview=[],
    )


def test_spots_200ms_micro_disgust_and_micro_suppression() -> None:
    # 6 seconds at 25 FPS = 150 frames
    fps = 25.0
    frames: list[FaceFrameMetrics] = []
    for i in range(150):
        t = i / fps
        overrides: dict[str, float] = {}
        # Inject 200ms (5 frames) micro-disgust around t=2.0s
        if 48 <= i <= 52:
            shape = math.sin(math.pi * (i - 47) / 6.0)
            overrides["AU9"] = 0.04 + 0.55 * shape
            overrides["AU10"] = 0.04 + 0.35 * shape
        # Inject 240ms (6 frames) micro-suppression (lip press) around t=4.2s
        if 102 <= i <= 107:
            shape = math.sin(math.pi * (i - 101) / 7.0)
            overrides["AU23_24"] = 0.04 + 0.62 * shape
        frames.append(_make_frame(t, au_overrides=overrides))

    events = detect_micro_expressions_for_person("P1", frames)
    cats = [e.category for e in events]
    assert "micro_disgust" in cats
    assert "micro_suppression" in cats
    for e in events:
        assert 40 <= e.duration_ms <= 550
        assert e.peak_z_score >= 2.6


def test_speech_articulation_gating_prevents_false_sadness_from_talking() -> None:
    fps = 25.0
    frames: list[FaceFrameMetrics] = []
    for i in range(150):
        t = i / fps
        # Rapid talking jaw oscillation
        jaw = 0.15 + 0.32 * abs(math.sin(t * 14.0))
        # Small speech-induced mouth corner jitter (AU15)
        au15 = 0.05 + (0.16 if 50 <= i <= 53 else 0.0)
        frames.append(_make_frame(t, au_overrides={"AU15": au15}, lip_openness=jaw))

    events = detect_micro_expressions_for_person("P1", frames)
    assert all(e.category != "micro_sadness" for e in events)


def test_duchenne_vs_polite_masked_smile_distinction() -> None:
    genuine = _evaluate_duchenne(
        {"AU12": 0.68, "AU6": 0.58, "AU4": 0.04, "AU7": 0.15},
        {"mouthSmileLeft": 0.67, "mouthSmileRight": 0.69},
    )
    assert genuine.is_smiling is True
    assert genuine.label == "genuine_duchenne"
    assert genuine.duchenne_score >= 0.55

    masked = _evaluate_duchenne(
        {"AU12": 0.56, "AU6": 0.06, "AU4": 0.12, "AU7": 0.25},
        {"mouthSmileLeft": 0.68, "mouthSmileRight": 0.44},
    )
    assert masked.is_smiling is True
    assert masked.label == "polite_masked"
    assert masked.duchenne_score <= 0.30

    # Sequence with a 0.7s polite masked smile should be spotted
    fps = 25.0
    frames = []
    for i in range(125):
        t = i / fps
        if 40 <= i <= 58:
            frames.append(
                _make_frame(
                    t,
                    au_overrides={"AU12": 0.55, "AU6": 0.05},
                    bs_overrides={"mouthSmileLeft": 0.62, "mouthSmileRight": 0.48},
                )
            )
        else:
            frames.append(_make_frame(t))
    events = detect_micro_expressions_for_person("P1", frames)
    assert any(e.category == "masked_smile" for e in events)


def test_streaming_micro_expression_tracker_triggers_on_spike() -> None:
    tracker = StreamingMicroExpressionTracker(window_sec=5.0, cooldown_sec=1.0)
    triggered = []
    for i in range(45):
        t = i * 0.08
        ov = {"AU9": 0.58, "AU10": 0.42} if i == 30 else {}
        ev = tracker.push(_make_frame(t, au_overrides=ov))
        if ev is not None:
            triggered.append(ev)
    assert len(triggered) == 1
    assert triggered[0].category == "micro_disgust"

def test_fps_boundaries_and_tracking_gap():
    for fps in (10, 15, 25):
        frames = [_make_frame(t=i/fps, au_overrides={"AU9": 0.65, "AU10": 0.45}
                              if 2 <= i/fps < 2.2 else {}) for i in range(fps*6)]
        events = detect_micro_expressions_for_person("P1", frames)
        assert any(e.category == "micro_disgust" for e in events)
        for frame in frames:
            if frame.t >= 2.1:
                frame.t += 1.0
        assert all(e.offset_t - e.onset_t < 0.7 for e in detect_micro_expressions_for_person("P1", frames))
