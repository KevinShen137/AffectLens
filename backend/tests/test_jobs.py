from __future__ import annotations

import base64
import json
import threading
from concurrent.futures import ThreadPoolExecutor

from fastapi.testclient import TestClient

from backend import config
from backend.api import routes_analysis as jobs
from backend.api import ws_live
from backend.core import pipeline
from backend.main import app
from backend.schemas import SessionMetadata


def session(sid="abc"):
    sdir = pipeline.get_session_dir(sid)
    (sdir / "source.mp4").write_bytes(b"dummy")
    pipeline.save_metadata(SessionMetadata(session_id=sid, title="t", filename="source.mp4",
                                           created_at="now", status="failed"))
    return sdir


def test_legacy_retry_requires_confirmation_before_billing(monkeypatch):
    sdir = session()
    (sdir / "discovery.json").write_text("{}")
    (sdir / "discovery_clusters.json").write_text("{}")
    monkeypatch.setattr(jobs._EXECUTOR, "submit", lambda *a, **kw: (_ for _ in ()).throw(AssertionError()))
    res = TestClient(app).post("/api/sessions/abc/retry", json={"compute_target": "colab"})
    assert res.status_code == 200 and res.json()["status"] == "awaiting_confirmation"
    assert jobs.get_active_video_jobs() == []


def test_retry_reuses_people_focus_and_throttles_status(monkeypatch):
    sdir = session()
    groups = [dict(display_name="A", cluster_ids=["C1"]), dict(display_name="B", cluster_ids=["C2"])]
    (sdir / "confirmed_speakers.json").write_text(json.dumps(dict(confirmed_speakers=groups, focus_context="hello")))
    writes = []
    active = []
    def run(**opts):
        active.append(opts)
        for i in range(100):
            opts["progress_cb"](i/2, f"step {i}", 3.0)
        raise RuntimeError("mock failure")
    def persist(meta):
        writes.append(meta.status)
        pipeline.save_metadata(meta)
    def immediate(fn, *args, **kwargs):
        fn(*args, **kwargs)
    monkeypatch.setattr(jobs, "save_metadata", persist)
    monkeypatch.setattr(jobs, "run_video_pipeline", run)
    monkeypatch.setattr(jobs._EXECUTOR, "submit", immediate)
    client = TestClient(app)
    assert client.post("/api/sessions/abc/retry", json={}).status_code == 200
    assert active[0]["expected_speaker_count"] == 2 and active[0]["focus_context"] == "hello"
    assert active[0]["confirmed_speakers"][1].cluster_ids == ["C2"]
    assert writes == ["queued", "processing", "failed"]
    res = client.get("/api/sessions/abc/progress")
    assert "retry: " in res.text and "mock failure" in res.text
    status = client.get("/api/sessions/abc/status").json()
    assert len(status["recent_logs"]) == 40 and status["progress"] == 49.5
    assert not jobs.get_active_video_jobs()


def test_duplicate_start_and_cancel_keep_reservation(monkeypatch):
    session()
    client = TestClient(app)
    captured = []
    monkeypatch.setattr(jobs._EXECUTOR, "submit", lambda fn,*a,**kw: captured.append((fn,a,kw)))
    start = "/api/sessions/abc/start"
    assert client.post(start, json={"expected_speaker_count":2}).status_code == 200
    assert client.post(start, json={}).status_code == 409
    client.post("/api/sessions/abc/cancel")
    assert client.post("/api/sessions/abc/retry", json={}).status_code == 409
    fn, args, kwargs = captured[0]
    fn(*args, **kwargs)
    assert client.get("/api/sessions/abc/status").json()["status"] == "cancelled"
    assert not jobs.get_active_video_jobs()


def test_snapshot_and_atomic_writers():
    session()
    meta = pipeline.load_metadata("abc")
    jobs._publish(meta)
    try:
        jobs._snapshot("abc").recent_logs.append("outside")
        assert not jobs._snapshot("abc").recent_logs
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(pipeline.save_metadata, [meta] * 80))
        assert pipeline.load_metadata("abc").title == "t"
    finally:
        with jobs._JOBS_LOCK:
            jobs._LIVE_JOBS.pop("abc")


def test_api_guardrails_and_recording(tmp_path):
    sdir = session()
    client = TestClient(app)
    assert client.post("/api/sessions/abc/start", json={"expected_speaker_count":-5}).status_code == 422
    assert client.get("/api/sessions/%2E%2E/status").status_code == 400
    assert client.post("/api/sessions/abc/attach-recording", files={"file":("x.mp4",b"overwrite")}).status_code == 400
    assert (sdir/"source.mp4").read_bytes() == b"dummy"
    assert client.post("/api/sessions/prepare", files={"file":("x.mp4", b"")}).status_code == 400
    assert client.put("/api/settings", json={"analysis_fps": 400}).status_code == 422
    assert not config.SETTINGS_FILE.exists()
    assert client.get("/api/settings/reveal-key?provider=openai", headers={"Origin": "https://example.invalid"}).status_code == 403


def test_ws_slow_audio_does_not_block_ping(monkeypatch):
    gate = threading.Event()
    started = threading.Event()
    def delayed(*args):
        started.set()
        gate.wait(4)
        return "", None
    monkeypatch.setattr(ws_live.LiveSessionProcessor, "decode_audio_chunk", delayed)
    with TestClient(app).websocket_connect("/ws/live") as ws:
        assert ws.receive_json()["type"] == "ready"
        ws.send_json({"type":"audio_chunk", "pcm_f32_b64":base64.b64encode(bytes(160)).decode()})
        assert started.wait(2)
        ws.send_json({"type":"ping"})
        try:
            assert ws.receive_json()["type"] == "pong"
        finally:
            gate.set()
        assert ws.receive_json()["type"] == "audio_ready"


def test_bad_settings_cannot_be_overwritten_by_partial_update():
    old = '{"gemini_api_key":"synthetic-test-key","analysis_fps":999}'
    config.SETTINGS_FILE.write_text(old)
    response = TestClient(app).put("/api/settings", json={"live_fps": 5})
    assert response.status_code == 409
    assert "synthetic-test-key" not in response.text
    assert config.SETTINGS_FILE.read_text() == old


def test_video_range_and_optional_h264_fallback():
    sdir = session()
    client = TestClient(app)
    url = "/api/sessions/abc/media/video"
    assert client.get(url + "?proxy=true").status_code == 404
    (sdir / "colab_proxy_25fps.mp4").write_bytes(b"h264")
    assert client.get(url).content == b"dummy"
    part = client.get(url + "?proxy=true", headers={"Range": "bytes=0-1"})
    assert part.status_code == 206 and part.content == b"h2"


def test_start_with_confirmation_then_retry_uses_same_count(monkeypatch):
    sdir = session()
    calls = []

    def capture(meta, *args, **opts):
        calls.append(args)

    monkeypatch.setattr(jobs, "_submit", capture)
    client = TestClient(app)
    groups = [dict(display_name="A", cluster_ids=["C1"]), dict(display_name="B", cluster_ids=["C2"])]
    assert client.post("/api/sessions/abc/start", json={"confirmed_speakers": groups}).status_code == 200
    assert (sdir / "confirmed_speakers.json").is_file()
    assert client.post("/api/sessions/abc/retry", json={}).status_code == 200
    assert len(calls) == 2
    assert calls[0][7:9] == calls[1][7:9]
    assert calls[1][8] == 2
