from __future__ import annotations

import base64

import cv2
import numpy as np
from fastapi.testclient import TestClient

from backend.main import app


def test_health_and_settings_api() -> None:
    client = TestClient(app)

    res = client.get("/api/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"

    sres = client.get("/api/settings")
    assert sres.status_code == 200
    body = sres.json()
    assert "settings" in body
    assert "models_ready" in body
    assert "local_capabilities" in body
    # Ensure none of the 6 secret keys are ever leaked raw
    for secret in (
        "gemini_api_key",
        "dashscope_api_key",
        "doubao_api_key",
        "zhipu_api_key",
        "deepseek_api_key",
        "openai_api_key",
    ):
        assert secret not in body["settings"]
        assert f"{secret}_set" in body["settings"]
        assert f"{secret}_masked" in body["settings"]

    for prov in ("gemini", "dashscope", "doubao", "zhipu", "deepseek", "openai"):
        rres = client.get(f"/api/settings/reveal-key?provider={prov}")
        assert rres.status_code == 200
        assert rres.json()["provider"] == prov

    bad_rres = client.get("/api/settings/reveal-key?provider=unknown")
    assert bad_rres.status_code == 422

    tres = client.post("/api/settings/test", json={"provider": "heuristic"})
    assert tres.status_code == 200
    assert tres.json()["ok"] is True


def test_post_hoc_merge_speakers_and_fix_utterance() -> None:
    import shutil
    from backend.config import SESSIONS_DIR
    from backend.core.pipeline import save_metadata, save_result
    from backend.schemas import (
        AcousticCue,
        BBox,
        CredibilityAssessment,
        DeepReport,
        FrameFaceOverlay,
        FrameOverlaySample,
        MicroExpressionEvent,
        PersonSummary,
        SessionAnalysisResult,
        SessionMetadata,
        TimelinePoint,
        UtteranceAnalysis,
    )

    sid = "test_merge_001"
    sdir = SESSIONS_DIR / sid
    try:
        persons = [
            PersonSummary(
                person_id=pid,
                display_name=f"人物 ({pid})",
                utterance_count=1 if pid in ("P1", "P2") else 0,
                speaking_duration_sec=2.0 if pid in ("P1", "P2") else 0.0,
                appearance_ratio=0.5,
                frontal_quality_avg=0.8,
                dominant_emotions={"happiness": 0.6, "neutral": 0.4},
                timeline=[TimelinePoint(t=float(i), dominant_emotion="happiness") for i in range(4)],
            )
            for pid in ("P1", "P2", "P3", "P4")
        ]
        utts = [
            UtteranceAnalysis(
                id="U1",
                index=1,
                start_t=0.0,
                end_t=2.0,
                text="你好啊",
                speaker_id="P1",
                listener_ids=["P2", "P3", "P4"],
                acoustic=AcousticCue(),
            ),
            UtteranceAnalysis(
                id="U2",
                index=2,
                start_t=2.2,
                end_t=4.0,
                text="我很好",
                speaker_id="P3",
                listener_ids=["P1", "P2", "P4"],
                acoustic=AcousticCue(),
            ),
        ]
        micros = [
            MicroExpressionEvent(
                id="ME1",
                person_id="P4",
                category="micro_contempt",
                label_zh="微轻蔑",
                onset_t=1.0,
                apex_t=1.1,
                offset_t=1.2,
                duration_ms=200,
                peak_z_score=3.2,
                primary_aus=["AU14"],
                intensity=0.5,
                description="短暂不对称嘴角收紧",
            )
        ]
        overlays = [
            FrameOverlaySample(
                t=1.0,
                faces=[
                    FrameFaceOverlay(
                        person_id="P1",
                        bbox=BBox(x1=0, y1=0, x2=100, y2=100),
                        face_quality=0.9,
                        is_frontal=True,
                    ),
                    FrameFaceOverlay(
                        person_id="P3",
                        bbox=BBox(x1=120, y1=0, x2=220, y2=100),
                        face_quality=0.85,
                        is_frontal=True,
                    ),
                    FrameFaceOverlay(
                        person_id="P4",
                        bbox=BBox(x1=240, y1=0, x2=300, y2=100),
                        face_quality=0.5,
                        is_frontal=False,
                    ),
                ],
            )
        ]
        res_obj = SessionAnalysisResult(
            session_id=sid,
            title="Merge Test",
            filename="source.mp4",
            created_at="2026-12-25T20:00:00+08:00",
            duration_sec=5.0,
            fps=25.0,
            analysis_fps=25,
            width=1080,
            height=2348,
            persons=persons,
            utterances=utts,
            micro_expressions=micros,
            frame_overlays=overlays,
            report=DeepReport(
                provider="heuristic",
                model_name="test",
                generated_at="2026-12-25T20:00:00+08:00",
                credibility_cue_assessment=CredibilityAssessment(summary="测试总结"),
            ),
        )
        save_result(res_obj)
        save_metadata(
            SessionMetadata(
                session_id=sid,
                title="Merge Test",
                filename="source.mp4",
                created_at="2026-12-25T20:00:00+08:00",
                status="completed",
                progress=100.0,
                duration_sec=5.0,
                person_count=4,
            )
        )

        client = TestClient(app)
        # Merge (P1+P2 -> 左边女生) and (P3 -> 右边男生), drop P4!
        mres = client.post(
            f"/api/sessions/{sid}/merge-speakers",
            json={
                "groups": [
                    {"display_name": "左边女生", "cluster_ids": ["P1", "P2"]},
                    {"display_name": "右边男生", "cluster_ids": ["P3"]},
                ],
                "reanalyze_llm": False,
            },
        )
        assert mres.status_code == 200
        merged = mres.json()
        assert len(merged["persons"]) == 2
        assert [p["display_name"] for p in merged["persons"]] == ["左边女生", "右边男生"]
        assert merged["utterances"][0]["speaker_id"] == "P1"
        assert merged["utterances"][1]["speaker_id"] == "P2"
        # P4 was dropped -> its micro-expression and overlay should be dropped cleanly
        assert len(merged["micro_expressions"]) == 0
        assert len(merged["frame_overlays"][0]["faces"]) == 2

        # Fix utterance U2 speaker from P2 -> P1 in 1 click
        pres = client.patch(
            f"/api/sessions/{sid}/utterances/U2",
            json={"speaker_id": "P1"},
        )
        assert pres.status_code == 200
        patched = pres.json()
        assert patched["utterances"][1]["speaker_id"] == "P1"
        p1_summary = next(p for p in patched["persons"] if p["person_id"] == "P1")
        p2_summary = next(p for p in patched["persons"] if p["person_id"] == "P2")
        assert p1_summary["utterance_count"] == 2
        assert p2_summary["utterance_count"] == 0
        assert p1_summary["timeline"][3]["is_speaking"]
        assert not p2_summary["timeline"][3]["is_speaking"]
        assert patched["frame_overlays"][0]["faces"][0]["is_active_speaker"]
        assert patched["processing_stats"]["speaker_edited"]
    finally:
        if sdir.exists():
            shutil.rmtree(sdir, ignore_errors=True)


def test_stale_session_recovery_and_cancel() -> None:
    import shutil
    from backend.config import SESSIONS_DIR
    from backend.core.pipeline import load_metadata, recover_stale_sessions, save_metadata
    from backend.schemas import SessionMetadata

    sid = "test_stale_001"
    sdir = SESSIONS_DIR / sid
    try:
        save_metadata(
            SessionMetadata(
                session_id=sid,
                title="Interrupted Test",
                filename="source.mp4",
                created_at="2026-12-25T20:00:00+08:00",
                status="processing",
                progress=42.0,
                stage_label="processing...",
            )
        )
        recovered = recover_stale_sessions(set())
        assert recovered >= 1
        meta = load_metadata(sid)
        assert meta is not None
        assert meta.status == "interrupted"

        client = TestClient(app)
        cres = client.post(f"/api/sessions/{sid}/cancel?cleanup_files=true")
        assert cres.status_code == 200
        assert cres.json()["status"] == "cancelled"
        assert not sdir.exists()
    finally:
        if sdir.exists():
            shutil.rmtree(sdir, ignore_errors=True)


def test_live_websocket_roundtrip() -> None:
    client = TestClient(app)
    dummy_img = np.full((240, 320, 3), 42, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", dummy_img)
    assert ok
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")

    with client.websocket_connect("/ws/live") as ws:
        ready = ws.receive_json()
        assert ready["type"] == "ready"

        ws.send_json({"type": "ping"})
        assert ws.receive_json()["type"] == "pong"

        ws.send_json({"type": "frame", "t": 0.5, "image": f"data:image/jpeg;base64,{b64}"})
        fres = ws.receive_json()
        assert fres["type"] == "frame_result"
        assert "latency_ms" in fres
        assert isinstance(fres["faces"], list)

        ws.send_json({"type": "summarize", "provider": "heuristic"})
        sres = ws.receive_json()
        assert sres["type"] == "summary_result"
        assert "report" in sres


def test_colab_status_vlm_picker_zero_waste_and_gdrive_backup(tmp_path, monkeypatch) -> None:
    import shutil
    from backend.config import RuntimeSettings, SESSIONS_DIR
    from backend.core import colab_runner
    from backend.core.colab_worker import pick_colab_vlm
    from backend.core.pipeline import save_metadata, save_result
    from backend.schemas import (
        CredibilityAssessment,
        DeepReport,
        SessionAnalysisResult,
        SessionMetadata,
    )

    # 1. Verify Colab VRAM auto-matching
    assert pick_colab_vlm("auto", 80.0) == ("Qwen/Qwen2.5-VL-32B-Instruct", "bf16")
    assert pick_colab_vlm("auto", 40.0) == ("Qwen/Qwen2.5-VL-32B-Instruct", "4bit")
    assert pick_colab_vlm("auto", 24.0) == ("Qwen/Qwen2.5-VL-7B-Instruct", "bf16")
    assert pick_colab_vlm("auto", 16.0) == ("Qwen/Qwen2.5-VL-7B-Instruct", "4bit")

    # 2. Verify /api/colab/status is non-blocking
    client = TestClient(app)
    st_res = client.get("/api/colab/status")
    assert st_res.status_code == 200
    st = st_res.json()
    assert "installed" in st and "authenticated" in st and "gdrive_ready" in st

    # 3. Verify zero-waste GPU release guarantee even when upload fails!
    stopped_names: list[str] = []
    monkeypatch.setattr(colab_runner, "find_colab_bin", lambda: "/usr/bin/true")
    monkeypatch.setattr(colab_runner, "get_colab_status", lambda cfg=None: {"authenticated": True})

    def _fake_run(args, timeout=60.0):
        if args[0] == "new":
            return 0, "ok", ""
        if args[0] == "upload":
            return 1, "", "simulated upload network failure"
        return 0, "", ""

    monkeypatch.setattr(colab_runner, "_run_colab", _fake_run)
    monkeypatch.setattr(colab_runner, "stop_colab_session", lambda name, retries=3: stopped_names.append(name) or True)

    fake_vid = tmp_path / "source.mp4"
    fake_vid.write_bytes(b"fake_video_bytes")
    sid = "test_colab_zw"
    sdir = SESSIONS_DIR / sid
    try:
        try:
            colab_runner.run_colab_video_pipeline(
                session_id=sid,
                video_path=fake_vid,
                title="Zero Waste Test",
                settings=RuntimeSettings(colab_auto_stop=True, gdrive_auto_backup=False),
            )
            assert False, "Expected upload error"
        except RuntimeError as exc:
            assert "至 Colab 失败" in str(exc)
        # GPU MUST have been released in finally!
        assert len(stopped_names) == 1
        assert stopped_names[0].startswith("affectlens_")

        # 4. Verify Google Drive backup + attach-recording API
        res_obj = SessionAnalysisResult(
            session_id=sid,
            title="Cloud Backup Test",
            source_type="webcam",
            filename="",
            created_at="2026-12-26T00:00:00+08:00",
            duration_sec=4.0,
            fps=10.0,
            analysis_fps=10.0,
            width=640,
            height=480,
            report=DeepReport(
                provider="heuristic",
                model_name="test",
                generated_at="2026-12-26T00:00:00+08:00",
                credibility_cue_assessment=CredibilityAssessment(summary="测试"),
            ),
        )
        save_result(res_obj)
        save_metadata(
            SessionMetadata(
                session_id=sid,
                title="Cloud Backup Test",
                source_type="webcam",
                filename="",
                created_at="2026-12-26T00:00:00+08:00",
                status="completed",
                progress=100.0,
            )
        )

        # Attach recorded webcam video
        att = client.post(
            f"/api/sessions/{sid}/attach-recording",
            files={"file": ("webcam.webm", b"webmdata1234", "video/webm")},
        )
        assert att.status_code == 200
        assert att.json()["filename"] == "source.webm"
        assert att.json()["has_source_video"] is True

        # Backup to simulated Google Drive archive dir
        drive_dest = colab_runner.backup_session_to_gdrive(
            sid,
            res_obj,
            RuntimeSettings(gdrive_backup_dir=str(tmp_path / "gdrive_archive")),
        )
        assert drive_dest is not None
        assert (tmp_path / "gdrive_archive").exists()
        assert (colab_runner.Path(drive_dest) / "分析报告.md").exists()
        assert (colab_runner.Path(drive_dest) / "analysis.json").exists()
    finally:
        if sdir.exists():
            shutil.rmtree(sdir, ignore_errors=True)
