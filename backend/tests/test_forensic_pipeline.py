from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from backend.config import RuntimeSettings
from backend.core import forensic_fusion, llm_reasoner, prompt_profiles
from backend.core.audio_analyzer import _parse_dashscope_chunk_json
from backend.core.track_a_engine import (
    attach_freeze_events_to_micros,
    compute_track_a_baseline,
    detect_track_a_events,
)
from backend.core.visual_analyzer import FaceFrameMetrics
from backend.main import app
from backend.schemas import (
    AcousticCue,
    BBox,
    DeepReport,
    DuchenneState,
    EmotionScores,
    GazeVector,
    HeadPose,
    InnerMonologueEntry,
    MicroExpressionEvent,
    PromptProfile,
    TrackAEvent,
    TrackBEvent,
    UtteranceAnalysis,
)


def _make_frame(t: float, bs: dict[str, float], yaw: float = 0.0, blink: bool = False) -> FaceFrameMetrics:
    return FaceFrameMetrics(
        t=t,
        person_id="P1",
        bbox_norm=BBox(x1=0.25, y1=0.2, x2=0.75, y2=0.8),
        bbox_px=(160, 72, 480, 288),
        face_quality=0.9,
        is_frontal=True,
        emotions=EmotionScores(scores={"neutral": 0.9}, dominant="neutral"),
        aus={"AU4": bs.get("browDownLeft", 0.0), "AU9": bs.get("noseSneerLeft", 0.0), "AU12": 0.05},
        blendshapes=bs,
        asymmetry=abs(bs.get("mouthSmileLeft", 0.0) - bs.get("mouthSmileRight", 0.0)),
        lip_openness=bs.get("jawOpen", 0.0),
        head_pose=HeadPose(yaw=yaw, pitch=0.0, roll=0.0),
        gaze=GazeVector(x=0.0, y=0.0, aversion_deg=4.0),
        duchenne=DuchenneState(),
        blink=blink,
        landmarks_preview=[],
    )


def test_track_a_baseline_spike_and_freeze():
    # 12 seconds @ 25 FPS = 300 frames: expressive natural oscillation,
    # a crisp 200ms micro-disgust spike at t=3.0s, and a 2.4s abnormal freeze at t=7.0..9.4s
    frames: list[FaceFrameMetrics] = []
    for i in range(300):
        t = round(i / 25.0, 3)
        frozen = 7.0 <= t <= 9.4
        if frozen:
            bs = {
                "browInnerUp": 0.08,
                "browDownLeft": 0.06,
                "browDownRight": 0.06,
                "noseSneerLeft": 0.04,
                "noseSneerRight": 0.04,
                "mouthSmileLeft": 0.05,
                "mouthSmileRight": 0.05,
                "mouthPressLeft": 0.05,
                "jawOpen": 0.02,
            }
            yaw = 0.0
        else:
            w1 = 0.14 + 0.11 * math.sin(2.5 * t)
            w2 = 0.12 + 0.09 * math.cos(3.7 * t)
            bs = {
                "browInnerUp": w1,
                "browDownLeft": w2,
                "browDownRight": w2,
                "noseSneerLeft": 0.05 + 0.03 * abs(math.sin(2 * t)),
                "noseSneerRight": 0.05 + 0.03 * abs(math.sin(2 * t)),
                "mouthSmileLeft": 0.15 + 0.08 * math.sin(1.9 * t),
                "mouthSmileRight": 0.14 + 0.08 * math.sin(1.9 * t),
                "mouthPressLeft": 0.08 + 0.05 * abs(math.cos(2.8 * t)),
                "jawOpen": 0.35 * abs(math.sin(6.0 * t)),  # normal talking oscillation
            }
            yaw = 8.0 * math.sin(1.7 * t)

        # Inject a 200ms upper+mid-face micro-disgust spike around t=3.0s
        if 2.92 <= t <= 3.12:
            bs["noseSneerLeft"] = 0.78
            bs["noseSneerRight"] = 0.74
            bs["browDownLeft"] = 0.65
        frames.append(_make_frame(t, bs, yaw=yaw, blink=(i % 75 == 0)))

    base = compute_track_a_baseline("P1", frames)
    assert base.frame_count == 300
    assert base.muscle_variance_median > base.muscle_variance_p10
    assert "noseSneerLeft" in base.muscle_stats

    events = detect_track_a_events("P1", frames, base)
    spikes = [e for e in events if e.event_type == "spike"]
    freezes = [e for e in events if e.event_type == "freeze"]
    assert any(abs(s.timestamp - 3.0) < 0.3 for s in spikes)
    assert any(6.5 <= f.timestamp <= 9.8 and f.duration_ms >= 1000 for f in freezes)

    promoted = attach_freeze_events_to_micros([], events)
    assert any(m.event_type == "freeze" and m.category == "micro_freeze" for m in promoted)


def test_track_b_dual_json_parser():
    raw = json.dumps(
        {
            "utterances": [{"start": 0.0, "end": 2.0, "speaker": "V1", "text": "没有啊"}],
            "track_b_events": [
                {
                    "t": 1.2,
                    "start": 0.9,
                    "end": 1.6,
                    "category": "body_language",
                    "cue_type": "摸鼻摸脖子",
                    "description": "说完立刻抬手摸了一下鼻翼",
                    "severity": 1.4,
                }
            ],
        },
        ensure_ascii=False,
    )
    utts, tb = _parse_dashscope_chunk_json(raw)
    assert len(utts) == 1 and utts[0]["text"] == "没有啊"
    assert len(tb) == 1 and tb[0]["cue_type"] == "摸鼻摸脖子"

    # Legacy JSON array stays supported
    utts2, tb2 = _parse_dashscope_chunk_json('[{"start":0,"end":1,"text":"你好"}]')
    assert len(utts2) == 1 and tb2 == []


def test_fusion_multispeaker_grid_slicing_and_concurrent_forensic_vlm(tmp_path, monkeypatch):
    # Create a tiny real synthetic MP4 (3s @ 10 FPS) for streaming seek slicing
    vid_path = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (640, 360))
    for i in range(30):
        frame = np.full((360, 640, 3), (30 + i * 4, 40, 60), dtype=np.uint8)
        writer.write(frame)
    writer.release()

    # Dual-speaker scenario: P1 has Track A + Track B hit at t=1.5s; listener P2 ALSO has Track A at t=1.6s!
    ta = [
        TrackAEvent(
            event_id="TA_P1_1",
            person_id="P1",
            event_type="spike",
            timestamp=1.5,
            start_time=1.4,
            end_time=1.6,
            duration_ms=200,
            anomaly_score=4.5,
            label_zh="微厌恶",
        ),
        TrackAEvent(
            event_id="TA_P2_1",
            person_id="P2",
            event_type="freeze",
            timestamp=1.6,
            start_time=1.1,
            end_time=2.3,
            duration_ms=1200,
            anomaly_score=4.1,
            label_zh="异常僵直",
        ),
    ]
    tb = [
        TrackBEvent(
            event_id="TB_1",
            timestamp=1.8,
            start_time=1.5,
            end_time=2.1,
            category="body_language",
            cue_type="摸脖子",
            description="右手轻触颈侧",
            severity=1.5,
            speaker_hint="V1",
        )
    ]
    utts = [
        UtteranceAnalysis(
            id="UTT_001",
            index=1,
            start_t=1.0,
            end_t=2.4,
            text="我其实完全不在意",
            speaker_id="P1",
            voice_cluster_id="V1",
            acoustic=AcousticCue(),
        )
    ]

    fused = forensic_fusion.fuse_and_schedule_events(
        ta, tb, utts, duration_sec=3.0, merge_gap_sec=1.5, max_events_per_min=8
    )
    # P1 merged Track A + Track B into dual-source; listener P2 preserved independently!
    assert len(fused) == 2
    p1_c = next(c for c in fused if c.person_id == "P1")
    p2_c = next(c for c in fused if c.person_id == "P2")
    assert set(p1_c.sources) == {"track_a", "track_b"}
    assert p2_c.sources == ["track_a"] and p2_c.event_type == "freeze"

    crops_dir = tmp_path / "crops"
    dbg_dir = tmp_path / "debug"
    frames_map = {
        "P1": [_make_frame(i / 10.0, {}) for i in range(30)],
        "P2": [_make_frame(i / 10.0, {}) for i in range(30)],
    }
    forensic_fusion.generate_forensic_visual_slices(
        vid_path, 3.0, fused, frames_map, crops_dir, grid_frames=6, debug_dir=dbg_dir
    )
    assert p1_c.grid_crop and (crops_dir / p1_c.grid_crop).exists()
    assert p1_c.context_crop and (crops_dir / p1_c.context_crop).exists()
    grid_img = cv2.imread(str(crops_dir / p1_c.grid_crop))
    assert grid_img is not None and grid_img.shape[:2] == (642, 964)  # 2x3 of 320x320 + 2px seams

    # Mock concurrent forensic VLM: P1 succeeds, P2 raises (verify fault isolation!)
    def fake_single(settings, provider, prompt, imgs):
        if "P2" in prompt:
            raise RuntimeError("transient error")
        return (
            {
                "frame_sequence_notes": "#2 鼻翼瞬时抽皱，#4 抿嘴，#5 礼貌假笑覆盖",
                "expression_transition": "微厌恶 → 礼貌假笑覆盖",
                "smile_authenticity": "礼貌假笑",
                "speech_artifact_ruled_out": True,
                "body_context_note": "右手轻触颈侧",
                "facs_aus_observed": ["AU9", "AU24", "AU12"],
                "confidence": "high",
            },
            "qwen4-max",
        )

    monkeypatch.setattr(forensic_fusion, "_call_forensic_single_sync", fake_single)
    micros = [
        MicroExpressionEvent(
            id="ME_1",
            person_id="P1",
            category="micro_disgust",
            label_zh="微厌恶",
            onset_t=1.4,
            apex_t=1.5,
            offset_t=1.6,
            duration_ms=200,
            peak_z_score=4.5,
            primary_aus=["AU9"],
            intensity=0.7,
            description="test",
        )
    ]
    detail = {}
    findings = forensic_fusion.run_concurrent_forensic_verification(
        RuntimeSettings(dashscope_api_key="sk-ws-test", vision_verify_mode="dashscope"),
        fused,
        utts,
        micros,
        crops_dir,
        provider_hint="dashscope",
        detail_out=detail,
    )
    assert detail["status"] == "ok" and detail["verified_count"] == 1
    assert len(findings) == 2
    assert micros[0].grid_crop == p1_c.grid_crop
    assert micros[0].cloud_vlm_note and "微厌恶 → 礼貌假笑覆盖" in micros[0].cloud_vlm_note


def test_prompt_profiles_crud_and_share_code(tmp_path, monkeypatch):
    monkeypatch.setattr(prompt_profiles, "PROMPT_PROFILES_FILE", tmp_path / "profiles.json")
    monkeypatch.setattr("backend.config.SETTINGS_FILE", tmp_path / "settings.json")

    client = TestClient(app)
    r = client.get("/api/settings/prompts")
    assert r.status_code == 200
    assert len(r.json()["profiles"]) >= 5

    custom = PromptProfile(
        id="",
        name="我的专属读心准星",
        description="测试方案",
        track_b_prompt="track b custom",
        step3_forensic_prompt="step3 custom",
        step4_mind_reader_prompt="step4 custom mind reader",
    )
    sres = client.post("/api/settings/prompts", json={"profile": custom.model_dump(), "activate": True})
    assert sres.status_code == 200
    saved_id = sres.json()["saved"]["id"]
    assert sres.json()["active_profile_id"] == saved_id

    # Share code export -> import roundtrip
    code_res = client.get(f"/api/settings/prompts/{saved_id}/share-code")
    assert code_res.status_code == 200
    code = code_res.json()["code"]
    assert code.startswith("AFL-")

    imp_res = client.post("/api/settings/prompts/import-code", json={"code": code, "activate": False})
    assert imp_res.status_code == 200
    assert imp_res.json()["saved"]["step4_mind_reader_prompt"] == "step4 custom mind reader"

    # Delete custom profile cleanly resets active to default
    del_res = client.delete(f"/api/settings/prompts/{saved_id}")
    assert del_res.status_code == 200
    assert del_res.json()["active_profile_id"] == "mind_reader_pro"


def test_step4_merges_4layer_report_and_chronological_mind_stream():
    utts = [
        UtteranceAnalysis(
            id="UTT_001", index=1, start_t=1.0, end_t=3.5, text="我真不介意", speaker_id="P1", acoustic=AcousticCue()
        )
    ]
    parsed = {
        "emotional_arc_summary": "表面温和，实则紧绷。",
        "inner_monologue_summary": "嘴上说不介意，心里早就暗暗记账。",
        "inferred_thoughts_and_subtext": [
            {"title": "口是心非", "detail": "嘴角假笑掩盖排斥", "timestamps": [2.0], "confidence": "high"}
        ],
        "defense_mechanisms_and_needs": [
            {"title": "礼貌回避防御", "detail": "用假笑避免正面冲突，真实诉求是保住体面", "timestamps": [2.2], "confidence": "high"}
        ],
        "inner_monologue_stream": [
            {
                "person_id": "P1",
                "timestamp": 2.0,
                "start_t": 1.0,
                "end_t": 3.5,
                "utterance_id": "UTT_001",
                "psychological_shift": "假笑遮掩",
                "trigger_cue": "鼻翼微厌恶0.2s→礼貌笑覆盖",
                "inner_thought": "其实很不爽，但当着镜头不好翻脸，先说不介意糊弄过去。",
                "confidence": "high",
            }
        ],
        "utterance_thoughts": {"UTT_001": "嘴上说不介意，心里极度排斥"},
    }
    stream: list[InnerMonologueEntry] = []
    rep = llm_reasoner._merge_llm_json_into_report(
        DeepReport(), parsed, "deepseek", "deepseek-v4-pro", utts, monologue_out=stream
    )
    assert rep.inner_monologue_summary.startswith("嘴上说不介意")
    assert len(rep.defense_mechanisms_and_needs) == 1
    assert utts[0].inferred_thought == "嘴上说不介意，心里极度排斥"
    assert len(stream) == 1 and stream[0].id == "M01" and stream[0].psychological_shift == "假笑遮掩"
