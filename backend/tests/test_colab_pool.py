from __future__ import annotations

import json
import shutil
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from backend.api import routes_analysis
from backend.config import RuntimeSettings, SESSIONS_DIR, load_settings
from backend.core import colab_runner as runner
from backend.core.pipeline import save_metadata
from backend.main import app
from backend.schemas import (
    CredibilityAssessment,
    DeepReport,
    SessionAnalysisResult,
    SessionMetadata,
)


def _dummy_result(sid: str, title: str = "test") -> SessionAnalysisResult:
    return SessionAnalysisResult(
        session_id=sid,
        title=title,
        filename="source.mp4",
        created_at="2026-12-26T00:00:00+08:00",
        duration_sec=5.0,
        fps=25.0,
        analysis_fps=25,
        width=640,
        height=360,
        persons=[],
        utterances=[],
        micro_expressions=[],
        frame_overlays=[],
        report=DeepReport(
            provider="heuristic",
            model_name="test",
            generated_at="2026-12-26T00:00:00+08:00",
            credibility_cue_assessment=CredibilityAssessment(summary="ok"),
        ),
    )


@pytest.fixture(autouse=True)
def _reset_pool():
    """Keep COLAB_POOL isolated between tests."""
    pool = runner.COLAB_POOL
    orig_counter = pool._queue_count_fn
    pool.clear_after_external_stop("reset")
    pool.clients.clear()
    pool.had_clients = False
    pool.all_clients_closed_since = None
    pool.last_notice = ""
    yield
    pool.clear_after_external_stop("reset")
    pool.clients.clear()
    pool.had_clients = False
    pool.all_clients_closed_since = None
    pool.last_notice = ""
    pool.bind_queue_counter(orig_counter)


def test_never_falls_back_to_t4_and_auto_falls_back_to_local(tmp_path, monkeypatch):
    """When A100 is unavailable, never try T4/L4; _run_job_sync falls back seamlessly to local Mac."""
    tiers_attempted: list[str] = []
    monkeypatch.setattr(runner, "find_colab_bin", lambda: "fake")
    monkeypatch.setattr(runner, "get_colab_status", lambda cfg: {"authenticated": True, "active_sessions": []})
    monkeypatch.setattr(runner, "_prepare_colab_proxy_video", lambda *a: (tmp_path / "proxy.mp4", 640, 360, 25.0))
    (tmp_path / "proxy.mp4").write_bytes(b"0" * 1024)

    def fake_colab(args, **kw):
        if args[0] == "new":
            gpu_idx = args.index("--gpu") + 1
            tiers_attempted.append(args[gpu_idx])
            return 1, "", "Backend rejected accelerator A100"
        return 0, "", ""

    monkeypatch.setattr(runner, "_run_colab", fake_colab)
    monkeypatch.setattr(runner, "stop_colab_session", lambda name, retries=3: True)

    with pytest.raises(runner.ColabGPUUnavailableError):
        runner.run_colab_video_pipeline(
            "t_no_t4",
            tmp_path / "proxy.mp4",
            "No T4 Test",
            settings=RuntimeSettings(colab_gpu_tier="A100", colab_high_mem=False),
            keep_alive=True,
        )
    assert tiers_attempted == ["A100"]
    assert "T4" not in tiers_attempted
    assert "L4" not in tiers_attempted
    assert runner.COLAB_POOL.state == "offline"

    # Now verify _run_job_sync automatically falls back to local run_video_pipeline!
    sid = "test_fb_local_01"
    sdir = SESSIONS_DIR / sid
    local_called: list[str] = []
    try:
        sdir.mkdir(parents=True, exist_ok=True)
        vid = sdir / "source.mp4"
        vid.write_bytes(b"fake")
        meta = SessionMetadata(
            session_id=sid,
            title="Fallback Test",
            filename="source.mp4",
            created_at="2026-12-26T00:00:00+08:00",
            status="queued",
            progress=0.0,
            provider="colab_gpu",
        )
        save_metadata(meta)
        routes_analysis._LIVE_JOBS[sid] = meta

        monkeypatch.setattr(
            routes_analysis,
            "load_settings",
            lambda: RuntimeSettings(
                compute_target="colab",
                colab_gpu_tier="A100",
                colab_fallback_to_local=True,
                gdrive_auto_backup=False,
                llm_provider="heuristic",
            ),
        )
        monkeypatch.setattr(
            routes_analysis,
            "run_colab_video_pipeline",
            lambda **kw: (_ for _ in ()).throw(runner.ColabGPUUnavailableError("A100 无库存")),
        )

        def fake_local(**kw):
            local_called.append(kw["session_id"])
            res = _dummy_result(sid, "Fallback Test")
            save_metadata(
                SessionMetadata(
                    session_id=sid,
                    title="Fallback Test",
                    filename="source.mp4",
                    created_at="2026-12-26T00:00:00+08:00",
                    status="completed",
                    progress=100.0,
                    provider="heuristic",
                )
            )
            return res

        monkeypatch.setattr(routes_analysis, "run_video_pipeline", fake_local)

        routes_analysis._run_job_sync(
            sid,
            vid,
            "Fallback Test",
            "colab_gpu",
            None,
            None,
            15,
            None,
            1,
            "",
            threading.Event(),
            compute_target_override="colab",
        )
        assert local_called == [sid]
        saved = routes_analysis.load_metadata(sid)
        assert saved is not None and saved.status == "completed"
        assert "自动切换本机" in runner.COLAB_POOL.last_notice
    finally:
        shutil.rmtree(sdir, ignore_errors=True)


def test_warm_gpu_reuse_across_two_videos_and_manual_release(tmp_path, monkeypatch):
    """Job #1 allocates A100 & stays warm; Job #2 reuses SAME session (1 colab new total); manual release stops it."""
    new_calls: list[str] = []
    status_calls: list[str] = []
    stop_calls: list[str] = []

    monkeypatch.setattr(runner, "find_colab_bin", lambda: "fake")
    monkeypatch.setattr(runner, "get_colab_status", lambda cfg: {"authenticated": True, "active_sessions": []})
    vid = tmp_path / "source.mp4"
    vid.write_bytes(b"0" * 1024)
    monkeypatch.setattr(runner, "_prepare_colab_proxy_video", lambda *a: (vid, 640, 360, 25.0))
    monkeypatch.setattr(runner, "_upload_file_chunked", lambda *a, **kw: None)
    monkeypatch.setattr(runner, "_download_result", lambda *a, **kw: None)

    def fake_colab(args, **kw):
        if args[0] == "new":
            s_name = args[args.index("-s") + 1]
            new_calls.append(s_name)
            return 0, "", ""
        if args[0] == "status":
            s_name = args[args.index("-s") + 1]
            status_calls.append(s_name)
            return 0, "ok", ""
        return 0, "", ""

    monkeypatch.setattr(runner, "_run_colab", fake_colab)
    monkeypatch.setattr(
        runner,
        "stop_colab_session",
        lambda name, retries=3: stop_calls.append(name) or True,
    )

    class FakeProc:
        stdout = iter(["[PROGRESS:95.0] done\n"])

        def poll(self):
            return 0

        def wait(self, timeout=None):
            return 0

        def kill(self):
            pass

    monkeypatch.setattr(runner.subprocess, "Popen", lambda *a, **kw: FakeProc())
    monkeypatch.setattr(runner, "_receive_result", lambda archive, sdir: _dummy_result(sdir.name))

    cfg = RuntimeSettings(
        colab_gpu_tier="A100",
        colab_high_mem=False,
        colab_keep_alive_mode=True,
        gdrive_auto_backup=False,
    )
    sid1, sid2 = "test_warm_job1", "test_warm_job2"
    try:
        r1 = runner.run_colab_video_pipeline(sid1, vid, "Video 1", settings=cfg, keep_alive=True)
        assert r1.processing_stats["colab_gpu_kept_warm"] is True
        assert r1.processing_stats["colab_gpu_reused"] is False
        assert len(new_calls) == 1
        assert len(stop_calls) == 0
        assert runner.COLAB_POOL.state == "idle_warm"
        assert runner.COLAB_POOL.jobs_completed == 1
        first_vm = runner.COLAB_POOL.session_name

        # Job #2 reuses the exact same warm VM without calling `colab new`!
        r2 = runner.run_colab_video_pipeline(sid2, vid, "Video 2", settings=cfg, keep_alive=True)
        assert r2.processing_stats["colab_gpu_kept_warm"] is True
        assert r2.processing_stats["colab_gpu_reused"] is True
        assert len(new_calls) == 1
        assert status_calls == [first_vm]
        assert len(stop_calls) == 0
        assert runner.COLAB_POOL.state == "idle_warm"
        assert runner.COLAB_POOL.jobs_completed == 2

        # Manual release via API stops the warm VM cleanly
        client = TestClient(app)
        pool_res = client.get("/api/colab/pool")
        assert pool_res.status_code == 200
        assert pool_res.json()["state"] == "idle_warm"
        assert pool_res.json()["jobs_completed"] == 2

        rel_res = client.post("/api/colab/release")
        assert rel_res.status_code == 200
        assert rel_res.json()["ok"] is True
        assert rel_res.json()["released"] is True
        assert stop_calls == [first_vm]
        assert runner.COLAB_POOL.state == "offline"
    finally:
        shutil.rmtree(SESSIONS_DIR / sid1, ignore_errors=True)
        shutil.rmtree(SESSIONS_DIR / sid2, ignore_errors=True)


def test_watchdog_30min_idle_and_browser_close_safety(monkeypatch):
    """Verify 30-min inactivity auto-release, browser-close 20s grace auto-release, and queue protection."""
    stopped: list[str] = []
    monkeypatch.setattr(runner, "stop_colab_session", lambda name, retries=3: stopped.append(name) or True)
    monkeypatch.setattr(
        runner,
        "load_settings",
        lambda: RuntimeSettings(colab_idle_timeout_minutes=30),
    )

    pool = runner.COLAB_POOL
    t0 = time.monotonic()

    # Case 1: 30-minute inactivity watchdog
    pool.mark_busy("affectlens_w1_111111", "A100", None, "j1", "Vid1")
    pool.mark_job_finished_keep_warm()
    pool.last_activity_ts = t0
    pool.idle_since_ts = t0

    # Protected while queue is non-empty!
    pool.bind_queue_counter(lambda: 1)
    assert pool.check_watchdog_once(now=t0 + 40 * 60) is None
    assert pool.state == "idle_warm"

    # Once queue is empty: 29m59s does NOT release, 30m01s DOES release!
    pool.bind_queue_counter(lambda: 0)
    assert pool.check_watchdog_once(now=t0 + 29 * 60 + 59) is None
    assert pool.state == "idle_warm"
    reason = pool.check_watchdog_once(now=t0 + 30 * 60 + 1)
    assert reason is not None and "30 分钟" in reason
    assert pool.state == "offline"
    assert stopped == ["affectlens_w1_111111"]

    # Case 2: All browser tabs closed (20s refresh grace!)
    stopped.clear()
    pool.clients.clear()
    pool.had_clients = False
    pool.all_clients_closed_since = None

    pool.mark_busy("affectlens_w2_222222", "A100", None, "j2", "Vid2")
    pool.mark_job_finished_keep_warm()

    client = TestClient(app)
    assert client.post("/api/colab/client-ping", json={"client_id": "tab-1", "user_active": True}).status_code == 200
    # Simulate sendBeacon text/plain close payload
    assert client.post(
        "/api/colab/client-leave",
        content=json.dumps({"client_id": "tab-1"}),
        headers={"Content-Type": "text/plain"},
    ).status_code == 200
    assert pool.all_clients_closed_since is not None
    leave_ts = pool.all_clients_closed_since

    # At 10s (refresh grace), GPU is NOT released yet
    assert pool.check_watchdog_once(now=leave_ts + 10.0) is None
    assert pool.state == "idle_warm"

    # At 21s with no reconnect, GPU IS auto-released!
    reason2 = pool.check_watchdog_once(now=leave_ts + 21.0)
    assert reason2 is not None and "关闭" in reason2
    assert pool.state == "offline"
    assert stopped == ["affectlens_w2_222222"]


def test_legacy_t4_setting_auto_migrates_to_a100(tmp_path, monkeypatch):
    fake_settings_file = tmp_path / "runtime_settings.json"
    fake_settings_file.write_text(json.dumps({"colab_gpu_tier": "T4"}), encoding="utf-8")
    monkeypatch.setattr("backend.config.SETTINGS_FILE", fake_settings_file)
    cfg = load_settings()
    assert cfg.colab_gpu_tier == "A100"
    assert cfg.colab_keep_alive_mode is True
    assert cfg.colab_fallback_to_local is True
    assert cfg.colab_idle_timeout_minutes == 30


def test_dashscope_key_auto_routes_deepseek_and_maps_alias():
    from backend.core.llm_reasoner import _resolve_cloud_provider_creds

    cfg = RuntimeSettings(
        dashscope_api_key="sk-ws-demo-dashscope-key",
        dashscope_base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        deepseek_api_key="sk-ws-demo-dashscope-key",
        deepseek_base_url="https://api.deepseek.com/v1",
        deepseek_model="deepseek-flash",
    )
    creds = _resolve_cloud_provider_creds(cfg, "deepseek")
    assert creds is not None
    key, url, model, allow_images = creds
    assert key == "sk-ws-demo-dashscope-key"
    assert url == "https://dashscope.aliyuncs.com/compatible-mode/v1"
    assert model == "deepseek-v4.1-flash"
    assert allow_images is True

    # Empty deepseek_api_key + DashScope base_url automatically reuses dashscope_api_key
    cfg2 = RuntimeSettings(
        dashscope_api_key="sk-ws-demo-dashscope-key",
        dashscope_base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        deepseek_api_key="",
        deepseek_base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        deepseek_model="deepseek-v4-pro",
    )
    creds2 = _resolve_cloud_provider_creds(cfg2, "deepseek")
    assert creds2 is not None and creds2[0] == "sk-ws-demo-dashscope-key" and creds2[2] == "deepseek-v4-pro"

    # Zhipu routed via Bailian reuses dashscope_api_key & maps glm-5.3-flash -> ZHIPU/GLM-5.3-Flash
    cfg3 = RuntimeSettings(
        dashscope_api_key="sk-ws-demo-dashscope-key",
        dashscope_base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        zhipu_api_key="",
        zhipu_base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        zhipu_model="glm-5.3-flash",
    )
    creds3 = _resolve_cloud_provider_creds(cfg3, "zhipu")
    assert creds3 is not None and creds3[0] == "sk-ws-demo-dashscope-key"
    assert creds3[1] == "https://dashscope.aliyuncs.com/compatible-mode/v1"
    assert creds3[2] == "ZHIPU/GLM-5.3-Flash"


def test_vlm_verify_records_provenance_and_auto_routes_bailian_doubao(tmp_path, monkeypatch):
    from backend.core import llm_reasoner
    from backend.schemas import MicroExpressionEvent

    crop = tmp_path / "m1.jpg"
    crop.write_bytes(b"fakejpg")
    ev = MicroExpressionEvent(
        id="ME_1",
        person_id="P1",
        category="micro_disgust",
        label_zh="微厌恶",
        onset_t=1.0,
        apex_t=1.1,
        offset_t=1.2,
        duration_ms=200,
        peak_z_score=4.2,
        primary_aus=["AU9"],
        intensity=0.6,
        description="test",
        apex_crop="m1.jpg",
    )
    called_with = []

    def fake_call(api_key, base_url, model_name, prompt, imgs, **kw):
        called_with.append((api_key, base_url, model_name))
        return {"ME_1": "瞬时鼻翼抽皱，属真实情绪泄露"}, model_name

    monkeypatch.setattr(llm_reasoner, "_call_openai_style", fake_call)
    cfg = RuntimeSettings(
        dashscope_api_key="sk-ws-demo-key",
        dashscope_base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        dashscope_model="qwen4-max",
        doubao_api_key="sk-ws-demo-key",
        doubao_base_url="https://ark.cn-beijing.volces.com/api/v3",
        doubao_model="doubao-seed-2.1-pro",
    )
    detail = {}
    cnt = llm_reasoner.verify_micro_expressions_with_cloud_vlm(
        cfg, [ev], tmp_path, provider_hint="doubao", detail_out=detail
    )
    assert cnt == 1
    assert called_with == [("sk-ws-demo-key", "https://dashscope.aliyuncs.com/compatible-mode/v1", "qwen4-max")]
    assert detail["status"] == "ok"
    assert detail["actual_provider"] == "dashscope"
    assert detail["actual_model"] == "qwen4-max"
    assert detail["verified_count"] == 1
    assert "百炼未托管豆包" in detail["note"]


