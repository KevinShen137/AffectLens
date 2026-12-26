from __future__ import annotations

import gzip
import json
import tarfile
import time
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from fastapi.testclient import TestClient

from backend.core.colab_runner import COLAB_HUNTER, COLAB_POOL, ColabA100Hunter
from backend.core.colab_worker import safe_extract
from backend.core.model_manager import get_model_path
from backend.core.neural_au import (
    OPENGRAPHAU_41_NAMES,
    OpenGraphAUDetector,
    Smirk3DExpressionDetector,
    _OpenGraphAUNet,
    calibrate_aus_with_neural,
)
from backend.core.track_a_engine import compute_track_a_baseline, detect_track_a_events
from backend.core.visual_analyzer import FaceFrameMetrics
from backend.schemas import BBox, DuchenneState, EmotionScores, GazeVector, HeadPose


def test_opengraphau_all_three_arches_forward_41_aus():
    x = torch.randn(1, 3, 224, 224)
    for arch in ("swin_tiny_stage2", "resnet50_stage2", "swin_base_stage1"):
        net = _OpenGraphAUNet(arch).eval()
        with torch.inference_mode():
            out = net(x)
        assert out.shape == (1, 41), f"{arch} expected (1, 41), got {out.shape}"
    assert len(OPENGRAPHAU_41_NAMES) == 41


def test_calibrate_aus_with_neural_upgrades_duchenne_au6_and_asymmetry():
    mp_aus = {
        "AU1": 0.1, "AU2": 0.1, "AU4": 0.05, "AU5": 0.05,
        "AU6": 0.02, "AU7": 0.1, "AU9": 0.05, "AU10": 0.1,
        "AU12": 0.80, "AU14": 0.1, "AU15": 0.05, "AU17": 0.05,
        "AU20": 0.05, "AU23_24": 0.05, "AU45": 0.60,
    }
    neural_aus = {
        "AU6": 0.78, "AU12": 0.90, "AU23": 0.12, "AU24": 0.64,
        "AUL14": 0.58, "AUR14": 0.08, "AU32": 0.42,
    }
    cal, asym, extra = calibrate_aus_with_neural(mp_aus, neural_aus, mp_asymmetry=0.05)
    # Pixel-verified AU6 should strongly lift MediaPipe's near-zero geometric AU6
    assert cal["AU6"] > 0.65
    # Blink AU45 must remain untouched from MediaPipe
    assert cal["AU45"] == 0.60
    # Lip press AU24 must lift AU23_24
    assert cal["AU23_24"] > 0.50
    # Unilateral AUL14 vs AUR14 must lift pixel asymmetry
    assert asym > 0.50
    assert extra["AU32"] == 0.42


def test_track_a_detects_smirk_3d_expression_velocity_spike():
    frames: list[FaceFrameMetrics] = []
    fps = 25.0
    for i in range(150):
        t = i / fps
        exp = [0.0] * 50
        # Inject crisp 200ms 3D expression burst around t=3.0s even with zero 2D blendshapes!
        if 73 <= i <= 78:
            exp[0] = 6.5
            exp[3] = -5.2
            exp[7] = 4.8
        frames.append(
            FaceFrameMetrics(
                t=t,
                person_id="P1",
                bbox_norm=BBox(x1=0.1, y1=0.1, x2=0.5, y2=0.5),
                bbox_px=(10, 10, 110, 110),
                face_quality=0.9,
                is_frontal=True,
                emotions=EmotionScores(),
                aus={"AU1": 0.05, "AU4": 0.05, "AU6": 0.05, "AU12": 0.05, "AU45": 0.0},
                blendshapes={},
                asymmetry=0.0,
                lip_openness=0.0,
                head_pose=HeadPose(),
                gaze=GazeVector(),
                duchenne=DuchenneState(),
                blink=False,
                landmarks_preview=[],
                smirk_exp_50d=exp,
            )
        )
    base = compute_track_a_baseline("P1", frames)
    evs = detect_track_a_events("P1", frames, base)
    smirk_spikes = [
        e for e in evs
        if e.event_type == "spike" and any(ch.get("channel") == "smirk3dVelocity" for ch in e.top_channels)
    ]
    assert smirk_spikes, f"Expected SMIRK 3D velocity spike near 3.0s, got {evs}"
    assert any(abs(e.timestamp - 3.0) <= 0.45 for e in smirk_spikes)


def test_real_opengraphau_and_smirk_checkpoints_if_cached():
    og_path = get_model_path("opengraphau_swin_tiny_stage2.pth")
    sm_path = get_model_path("smirk_em1.pt")
    dummy_bgr = np.full((256, 256, 3), 120, dtype=np.uint8)
    if og_path.exists() and og_path.stat().st_size > 1_000_000:
        og = OpenGraphAUDetector("swin_tiny_stage2", auto_download=False)
        res = og.predict_crop(dummy_bgr)
        assert len(res) == 41
        assert all(0.0 <= v <= 1.0 for v in res.values())
    if sm_path.exists() and sm_path.stat().st_size > 1_000_000:
        sm = Smirk3DExpressionDetector(auto_download=False)
        pred = sm.predict_crop(dummy_bgr)
        assert pred is not None
        assert len(pred.expression_50d) == 50
        assert 0.0 <= pred.exp_intensity <= 1.0


def test_safe_extract_allows_face_mesh_sidecar(tmp_path: Path):
    arc = tmp_path / "out.tar.gz"
    mesh_file = tmp_path / "face_mesh.json.gz"
    mesh_file.write_bytes(gzip.compress(b'{"scale":10000,"samples":[]}'))
    with tarfile.open(arc, "w:gz") as tf:
        tf.add(mesh_file, arcname="face_mesh.json.gz")
    dest = tmp_path / "extracted"
    dest.mkdir()
    safe_extract(arc, dest, output=True)
    assert (dest / "face_mesh.json.gz").is_file()


def test_colab_hunter_retries_only_a100_and_adopts_into_pool(monkeypatch, tmp_path: Path):
    import backend.core.colab_runner as cr

    monkeypatch.setattr(cr, "_PENDING_DIR", tmp_path / "pending")
    monkeypatch.setattr(cr, "find_colab_bin", lambda: "/usr/local/bin/colab")
    monkeypatch.setattr(
        cr,
        "get_colab_status",
        lambda cfg=None: {"installed": True, "authenticated": True, "login_command": "colab usage"},
    )

    calls: list[list[str]] = []

    def fake_run_colab(args, timeout=60.0, cancel_event=None):
        calls.append(list(args))
        if args[0] == "new":
            # Ensure we NEVER downgrade to T4 or L4!
            assert "--gpu" in args
            gpu = args[args.index("--gpu") + 1]
            assert gpu == "A100", f"Hunter must never request {gpu}"
            # First attempt (High-RAM) refused, second (standard A100 in same round) succeeds!
            if len([c for c in calls if c[0] == "new"]) == 1:
                return 1, "", "Error: allocation refused"
            return 0, "Created session", ""
        if args[0] == "stop":
            return 0, "Stopped", ""
        return 0, "", ""

    monkeypatch.setattr(cr, "_run_colab", fake_run_colab)
    # Reset pool cleanly for test
    COLAB_POOL.clear_after_external_stop("test init")

    hunter = ColabA100Hunter()
    snap = hunter.start(target_tier="A100", high_mem=True, interval_sec=10, auto_prewarm=False)
    assert snap["state"] in ("hunting", "acquired")

    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        snap = hunter.get_snapshot()
        if snap["state"] == "acquired":
            break
        time.sleep(0.05)

    assert snap["state"] == "acquired", f"Unexpected hunter state: {snap}"
    assert snap["acquired_tier"] == "A100"
    assert COLAB_POOL.state == "idle_warm"
    assert COLAB_POOL.gpu_tier == "A100"
    assert COLAB_POOL.session_name == snap["acquired_session_name"]

    # Clean up test pool state
    COLAB_POOL.clear_after_external_stop("test cleanup")


def test_face_mesh_and_hunter_api_routes(tmp_path: Path, monkeypatch):
    from backend.main import app
    import backend.api.routes_analysis as ra

    monkeypatch.setattr(ra, "SESSIONS_DIR", tmp_path)
    sdir = tmp_path / "mesh_test_sess"
    sdir.mkdir()
    payload = {"scale": 10000, "samples": [{"t": 0.5, "faces": [{"person_id": "P1", "pts": [100, 200] * 478}]}]}
    with gzip.open(sdir / "face_mesh.json.gz", "wb") as gz:
        gz.write(json.dumps(payload).encode("utf-8"))

    client = TestClient(app)
    r_mesh = client.get("/api/sessions/mesh_test_sess/face-mesh")
    assert r_mesh.status_code == 200
    assert r_mesh.json()["scale"] == 10000
    assert len(r_mesh.json()["samples"][0]["faces"][0]["pts"]) == 956

    r_miss = client.get("/api/sessions/nonexistent_sess/face-mesh")
    assert r_miss.status_code == 404

    r_hunt = client.get("/api/colab/hunter")
    assert r_hunt.status_code == 200
    assert "state" in r_hunt.json()

    r_stop = client.post("/api/colab/hunter/stop")
    assert r_stop.status_code == 200
    COLAB_HUNTER.stop()


def test_html_replay_exporter_builds_safe_offline_file(tmp_path: Path, monkeypatch):
    from backend.main import app
    import backend.core.html_exporter as he
    import backend.core.pipeline as pl
    import backend.api.routes_analysis as ra
    from backend.schemas import (
        AcousticCue,
        CredibilityAssessment,
        DeepReport,
        InnerMonologueEntry,
        PersonSummary,
        SessionAnalysisResult,
        UtteranceAnalysis,
    )

    monkeypatch.setattr(he, "SESSIONS_DIR", tmp_path)
    monkeypatch.setattr(pl, "SESSIONS_DIR", tmp_path)
    monkeypatch.setattr(ra, "SESSIONS_DIR", tmp_path)

    sid = "html_exp_test"
    sdir = tmp_path / sid
    (sdir / "crops").mkdir(parents=True)

    # Inject a deliberate </script><img onerror=alert(1)> payload to verify XSS-safe escaping!
    evil_title = '测试</script><img src=x onerror=alert(1)>回放'
    res = SessionAnalysisResult(
        session_id=sid,
        title=evil_title,
        source_type="video",
        filename="",
        created_at="2026-12-26T16:00:00+08:00",
        duration_sec=12.0,
        fps=25.0,
        analysis_fps=15.0,
        width=720,
        height=1280,
        language="zh",
        primary_person_id="P1",
        persons=[PersonSummary(person_id="P1", display_name="主讲人 1", utterance_count=1)],
        utterances=[
            UtteranceAnalysis(
                id="UTT_001",
                index=0,
                start_t=1.0,
                end_t=4.0,
                text="测试发言</script>",
                language="zh",
                speaker_id="P1",
                acoustic=AcousticCue(),
                inferred_thought="内心独白",
            )
        ],
        micro_expressions=[],
        frame_overlays=[],
        inner_monologue_stream=[
            InnerMonologueEntry(
                id="M01",
                person_id="P1",
                timestamp=2.0,
                start_t=1.0,
                end_t=4.0,
                utterance_id="UTT_001",
                inner_thought="我得保持冷静",
                trigger_cue="抿嘴",
                psychological_shift="情绪压抑",
                confidence="high",
            )
        ],
        report=DeepReport(
            provider="dashscope",
            model_name="qwen4-max",
            generated_at="2026-12-26T16:00:00+08:00",
            disclaimer="仅供参考",
            overall_congruence_score=74.0,
            overall_stress_score=38.0,
            overall_cognitive_load=45.0,
            emotional_arc_summary="整体克制",
            inner_monologue_summary="核心读心总括",
            credibility_cue_assessment=CredibilityAssessment(summary="基本一致"),
        ),
    )
    (sdir / "analysis.json").write_text(res.model_dump_json(), encoding="utf-8")

    client = TestClient(app)
    r = client.get(f"/api/sessions/{sid}/export-html?quality=none")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]
    assert "filename*=UTF-8''" in r.headers["content-disposition"]
    body = r.text
    assert 'id="affectlens-data"' in body
    assert 'id="affectlens-crops"' in body
    # Ensure raw </script> inside JSON/title was safely escaped so it cannot break script tag
    assert "测试</script>" not in body
    assert "测试<\\/script>" in body


def test_campp_ward_aligns_swapped_cloud_chunks_and_resists_outliers(monkeypatch):
    """
    Simulate the exact real-world bug:
      - Chunk 0 (0-45s): cloud ASR labeled Male=V1, Female=V2
      - Chunk 1 (45-90s): cloud ASR swapped labels (Female=V1, Male=V2)
      - Plus 2 noisy outlier cough/sigh segments that previously broke average linkage!
    Verify Ward + Spherical K-Means + Hungarian cross-chunk alignment un-swaps Chunk 0 vs Chunk 1
    with 100% consistency across all utterances and Track B speaker_hints!
    """
    from backend.core.audio_analyzer import AudioAnalyzer, RawUtterance
    from backend.schemas import TrackBEvent

    rng = np.random.default_rng(42)
    male_proto = np.zeros(192, dtype=np.float64); male_proto[:48] = 1.0
    male_proto /= np.linalg.norm(male_proto)
    female_proto = np.zeros(192, dtype=np.float64); female_proto[48:96] = 1.0
    female_proto /= np.linalg.norm(female_proto)
    outlier_proto = np.zeros(192, dtype=np.float64); outlier_proto[144:] = 1.0
    outlier_proto /= np.linalg.norm(outlier_proto)

    # True ground-truth speakers & chunk-swapped cloud labels
    spec = [
        # (start, end, chunk, cloud_label, true_proto, text)
        (0.0, 3.0, 0, "V1", male_proto, "不能真诚一点吗"),
        (3.5, 6.5, 0, "V2", female_proto, "你怎么知道我是乐清的"),
        (7.0, 10.0, 0, "V1", male_proto, "我猜的嘛"),
        (11.0, 14.5, 0, "V2", female_proto, "直播间只说温州"),
        (15.0, 15.8, 0, "V1", outlier_proto, "（咳嗽）"),
        # Chunk 1: cloud ASR SWAPPED V1 <-> V2!
        (46.0, 49.0, 1, "V1", female_proto, "小甘看上我姐姐了"),
        (50.0, 53.5, 1, "V2", male_proto, "你是不是喜欢我"),
        (54.0, 57.0, 1, "V1", female_proto, "你会喜欢我吗"),
        (58.0, 61.5, 1, "V2", male_proto, "没有然后了"),
        (62.0, 62.6, 1, "V2", outlier_proto, "（叹气）"),
    ]

    utts = [
        RawUtterance(index=i + 1, start_t=s, end_t=e, text=txt, language="zh", voice_cluster_id=cl, chunk_index=ci)
        for i, (s, e, ci, cl, _, txt) in enumerate(spec)
    ]
    tb_events = [
        TrackBEvent(event_id="TB_1", timestamp=5.0, start_time=4.5, end_time=5.5, category="paralinguistic", cue_type="语速突变", description="chunk0 female", speaker_hint="V2"),
        TrackBEvent(event_id="TB_2", timestamp=48.0, start_time=47.5, end_time=48.5, category="paralinguistic", cue_type="语速突变", description="chunk1 female", speaker_hint="V1"),
    ]

    # Map audio slice length/marker -> deterministic synthetic CAM++ embedding
    sr = 16000
    y = np.zeros(int(70 * sr), dtype=np.float32)
    for i, (s, e, _, _, _, _) in enumerate(spec):
        y[int(s * sr):int(e * sr)] = float(i + 1)

    aa = AudioAnalyzer(enable_voiceprint=True, enable_funasr_ser=False)
    monkeypatch.setattr(aa, "_get_campp", lambda: object())

    def fake_gen(kind, input=None, **kwargs):
        idx = int(round(float(np.median(input)))) - 1
        proto = spec[idx][4]
        vec = proto + rng.normal(0, 0.04, size=192)
        return [{"spk_embedding": torch.tensor(vec, dtype=torch.float32)}]

    monkeypatch.setattr(aa, "_speech_generate", fake_gen)

    ok = aa._cluster_utterance_voiceprints(
        y, sr, utts, expected_speakers=2, is_cloud_chunked=True, chunk_sec=45.0, track_b_events=tb_events
    )
    assert ok is True

    # All true male turns (0, 2, 6, 8) must share ONE global cluster, and all true female turns (1, 3, 5, 7) the OTHER!
    male_clusters = {utts[i].voice_cluster_id for i in (0, 2, 6, 8)}
    female_clusters = {utts[i].voice_cluster_id for i in (1, 3, 5, 7)}
    assert len(male_clusters) == 1
    assert len(female_clusters) == 1
    assert male_clusters != female_clusters
    # Track B female cues across Chunk 0 (V2) and Chunk 1 (V1) must now share the SAME global cluster!
    assert tb_events[0].speaker_hint == tb_events[1].speaker_hint == next(iter(female_clusters))


def test_update_utterance_speaker_syncs_inner_monologue_stream(tmp_path: Path, monkeypatch):
    import backend.core.pipeline as pl
    from backend.schemas import (
        AcousticCue,
        CredibilityAssessment,
        DeepReport,
        InnerMonologueEntry,
        PersonSummary,
        SessionAnalysisResult,
        UtteranceAnalysis,
    )

    monkeypatch.setattr(pl, "SESSIONS_DIR", tmp_path)
    sid = "sync_mind_test"
    (tmp_path / sid).mkdir()
    res = SessionAnalysisResult(
        session_id=sid,
        title="test",
        source_type="video",
        filename="",
        created_at="2026-12-26T17:00:00+08:00",
        duration_sec=10.0,
        fps=25.0,
        analysis_fps=15.0,
        width=720,
        height=1280,
        language="zh",
        primary_person_id="P1",
        persons=[
            PersonSummary(person_id="P1", display_name="主讲人 1", utterance_count=1),
            PersonSummary(person_id="P2", display_name="主讲人 2", utterance_count=0),
        ],
        utterances=[
            UtteranceAnalysis(
                id="UTT_001", index=1, start_t=0.0, end_t=3.0, text="我们真诚一点",
                language="zh", speaker_id="P1", acoustic=AcousticCue(),
            )
        ],
        micro_expressions=[],
        frame_overlays=[],
        inner_monologue_stream=[
            InnerMonologueEntry(
                id="M01", person_id="P1", timestamp=1.5, start_t=0.0, end_t=3.0,
                utterance_id="UTT_001", inner_thought="测试思绪", trigger_cue="线索",
                psychological_shift="心理试探", confidence="high",
            )
        ],
        report=DeepReport(
            provider="heuristic", model_name="local", generated_at="2026-12-26T17:00:00+08:00",
            disclaimer="", overall_congruence_score=75.0, overall_stress_score=30.0,
            overall_cognitive_load=30.0, emotional_arc_summary="",
            credibility_cue_assessment=CredibilityAssessment(summary=""),
        ),
    )
    pl.save_result(res)

    updated = pl.update_utterance_speaker(sid, "UTT_001", "P2")
    assert updated.utterances[0].speaker_id == "P2"
    assert updated.inner_monologue_stream[0].person_id == "P2"


