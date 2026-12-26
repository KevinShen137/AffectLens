from __future__ import annotations

import ctypes
import shutil
import subprocess
import sys
import tarfile
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from backend.config import RuntimeSettings
from backend.core import colab_runner as runner, colab_worker as worker
from backend.core.audio_analyzer import AudioAnalyzer
from backend.core.pipeline import JobCancelledError
from backend.core.visual_analyzer import VisualAnalyzer


def test_preload_cuda_in_dependency_order(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(ctypes, "CDLL", lambda path, mode: calls.append((path, mode)))
    for name in worker._CUDA_LIBS:
        (tmp_path / name).touch()
    worker._preload_cuda([tmp_path])
    assert calls == [(str(tmp_path / name), ctypes.RTLD_GLOBAL) for name in (
        "libcublasLt.so.12", "libcublas.so.12", "libcudnn.so.9", "libcudnn_ops.so.9")]


def test_whisper_probe_consumes_lazy_generator(monkeypatch):
    class Whisper:
        def __init__(self, key, device, compute_type):
            assert (device, compute_type) == ("cuda", "float16")

        def transcribe(self, samples, **kwargs):
            assert len(samples) == 8000 and not samples.any() and not kwargs["vad_filter"]

            def delayed():
                yield None
                raise RuntimeError("libcublas.so.12")

            return delayed(), None

    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=Whisper))
    with pytest.raises(RuntimeError, match="libcublas"):
        worker._cuda_get_whisper("large-v3-turbo")


@pytest.mark.parametrize("failure", ["lazy", "native"])
def test_cuda_mid_inference_restarts_whole_audio_exactly_once(tmp_path, monkeypatch, failure):
    audio = np.ones(16000, np.float32)
    monkeypatch.setenv("AFFECTLENS_CUDA_WHISPER", "1")
    analyzer = AudioAnalyzer(settings=RuntimeSettings())
    for lib in worker._CUDA_LIBS:
        (tmp_path / lib).touch()
    monkeypatch.setattr(worker, "_cuda_dirs", lambda roots: [tmp_path])
    monkeypatch.setattr(worker, "_preload_cuda", lambda dirs: [])
    calls = []

    def gpu_transcribe(samples, **kw):
        def stream():
            yield SimpleNamespace(start=0, end=1, text="partial", words=[])
            raise RuntimeError("out of memory")
        return stream(), SimpleNamespace(language="zh")

    def child(args, **kwargs):
        assert kwargs["env"]["LD_LIBRARY_PATH"].startswith(str(tmp_path))
        if failure == "native":
            raise subprocess.CalledProcessError(-6, args)
        worker._cuda_child(Path(args[-2]), args[-1])

    class CPU:
        def __init__(self, key, device, compute_type, **kwargs):
            assert (device, compute_type) == ("cpu", "int8")

        def transcribe(self, samples, **kwargs):
            calls.append(len(samples))
            return iter(["complete"]), SimpleNamespace(language="zh")

    monkeypatch.setattr(analyzer, "_whisper_cache", {})
    monkeypatch.setattr(analyzer, "_resolve_whisper_model_source", lambda: "local")
    monkeypatch.setattr(worker, "_cuda_get_whisper", lambda key: SimpleNamespace(transcribe=gpu_transcribe))
    monkeypatch.setattr(worker.subprocess, "run", child)
    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=CPU))
    assert analyzer._transcribe_video(audio) == (["complete"], "zh")
    assert calls == [16000]
    assert analyzer.inference_devices["whisper"] == "cpu/int8"


@pytest.mark.parametrize("kind", ["campp", "funasr"])
def test_funasr_cuda_generate_failure_sticks_to_cpu(kind, monkeypatch):
    devices = []

    class Model:
        def __init__(self, device, **opts):
            devices.append(device)
            self.device = device

        def generate(self, **kwargs):
            if self.device != "cpu":
                raise RuntimeError("CUDA error")
            return ["ok"]

    monkeypatch.setenv("AFFECTLENS_CUDA_AUDIO", "1")
    monkeypatch.setitem(sys.modules, "funasr", SimpleNamespace(AutoModel=Model))
    analyzer = AudioAnalyzer(settings=RuntimeSettings())
    for _ in range(2):
        assert analyzer._speech_generate(kind, input=[]) == ["ok"]
    assert devices == ["cuda:0", "cpu"]


def test_emotion_falls_back_once(monkeypatch):
    from contextlib import nullcontext
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(inference_mode=nullcontext))
    visual = VisualAnalyzer.__new__(VisualAnalyzer)
    visual.emotieff = object()
    visual._emotion_cuda = True
    engines = []

    def load(engine, **opts):
        engines.append(engine)
        return object()

    monkeypatch.setitem(sys.modules, "emotiefflib.facial_analysis", SimpleNamespace(EmotiEffLibRecognizer=load))
    for _ in range(2):
        assert visual.predict_emotion_crop(np.zeros((3, 3, 3), np.uint8)) is None
    assert engines == ["onnx"]


@pytest.mark.parametrize("path,kind,output", [
    ("../analysis.json", tarfile.REGTYPE, True),
    ("/tmp/evil", tarfile.REGTYPE, True),
    ("crops/link.jpg", tarfile.SYMTYPE, True),
    ("crops/link.jpg", tarfile.LNKTYPE, True),
    ("crops/pipe.jpg", tarfile.FIFOTYPE, True),
    ("metadata.json", tarfile.REGTYPE, True),
    ("backend/../escape.py", tarfile.REGTYPE, False),
    ("job/job_config.json", tarfile.SYMTYPE, False),
])
def test_archive_allowlist(tmp_path, path, kind, output):
    archive = tmp_path / "bundle.tar.gz"
    with tarfile.open(archive, "w:gz") as tf:
        member = tarfile.TarInfo(path)
        member.type = kind
        member.linkname = "../../outside" if kind != tarfile.REGTYPE else ""
        tf.addfile(member)
    with pytest.raises(ValueError):
        worker.safe_extract(archive, tmp_path / "stage", output=output)
    assert not (tmp_path / "analysis.json").exists()


def test_bundle_and_chunked_video_roundtrip(tmp_path, monkeypatch):
    archive = tmp_path / "source.tgz"
    runner._pack_code_and_config_bundle(archive, tmp_path, {"session_id": "test"})
    worker.safe_extract(archive, tmp_path / "stage", output=False)
    assert (tmp_path / "stage/backend/core/audio_analyzer.py").is_file()
    assert not (tmp_path / "stage/data").exists()
    source = tmp_path / "source.mp4"
    source.write_bytes(b"a" * 1024**2 + b"b" * 25)

    def upload(args, **kwargs):
        shutil.copyfile(args[-2], tmp_path / Path(args[-1]).name)
        return 0, "", ""

    monkeypatch.setattr(runner, "_run_colab", upload)
    runner._upload_file_chunked("test", source, "T4", lambda *args: None, None, chunk_mb=1)
    assert len(list(tmp_path.glob("video_part_*"))) == 2
    target = tmp_path / "joined.mp4"
    worker.assemble_video(tmp_path, target, source.stat().st_size)
    assert target.read_bytes() == source.read_bytes()
    (tmp_path / "video_part_0001.bin").write_bytes(b"x")
    with pytest.raises(ValueError):
        worker.assemble_video(tmp_path, tmp_path / "missing", 1)


def test_result_checksum_retry_only_damaged_chunk(tmp_path, monkeypatch):
    remote = tmp_path / "remote"
    remote.mkdir()
    original = remote / "output.tar.gz"
    original.write_bytes(b"a" * worker.PART_BYTES + b"tail")
    worker.split_output(original)
    calls = []

    def download(args, **kwargs):
        name = Path(args[-2]).name
        calls.append(name)
        shutil.copyfile(remote / name, args[-1])
        if name == "result_0001.bin" and calls.count(name) == 1:
            Path(args[-1]).write_bytes(b"fail")
        return 0, "", ""

    monkeypatch.setattr(runner, "_run_colab", download)
    archive = tmp_path / "joined"
    runner._download_result("job", archive, lambda *args: None, None)
    assert calls == ["result_manifest.json", "result_0000.bin", "result_0001.bin", "result_0001.bin"]
    assert archive.read_bytes() == original.read_bytes()


def test_worker_silent_cancel():
    event = threading.Event()

    def silent():
        event.wait(3)
        yield "end"

    def cancel():
        event.set()
        raise JobCancelledError()

    with pytest.raises(JobCancelledError):
        list(runner._worker_lines(SimpleNamespace(stdout=silent()), cancel))


@pytest.mark.parametrize("case", ["timeout", "callback", "cancel"])
def test_cleanup_on_allocation_and_callback_errors(case, tmp_path, monkeypatch):
    stopped = []
    event = threading.Event()
    monkeypatch.setattr(runner, "find_colab_bin", lambda: "fake")
    monkeypatch.setattr(runner, "get_colab_status", lambda cfg: {"authenticated": True})
    monkeypatch.setattr(runner, "_prepare_colab_proxy_video", lambda *args: (tmp_path, 1, 1, 1))

    def new(args, **kw):
        assert args[0] == "new"
        if case == "cancel":
            event.set()
        return (124 if case == "timeout" else 0), "", ""

    def progress(pct, *args):
        if pct == 9:
            raise RuntimeError("log failed")

    monkeypatch.setattr(runner, "_run_colab", new)
    monkeypatch.setattr(runner, "stop_colab_session", lambda name, retries: stopped.append(name) or True)
    with pytest.raises((RuntimeError, JobCancelledError)):
        runner.run_colab_video_pipeline("job", tmp_path / "video.mp4", "test",
            settings=RuntimeSettings(colab_auto_stop=False), cancel_event=event, progress_cb=progress)
    assert len(stopped) == 1
    assert stopped[0] not in runner._ACTIVE_COLAB_SESSIONS


def test_failed_stop_retains_cleanup_handle(monkeypatch):
    monkeypatch.setattr(runner, "_ACTIVE_COLAB_SESSIONS", {"test"})
    monkeypatch.setattr(runner, "_run_colab", lambda *a, **kw: (1, "", "not found: network"))
    monkeypatch.setattr(runner.time, "sleep", lambda _: None)
    assert not runner.stop_colab_session("test")
    assert runner._ACTIVE_COLAB_SESSIONS == {"test"}

def test_restart_cleanup_only_abandoned_owned_sessions(monkeypatch):
    stopped = []
    def stop(args, **kwargs):
        stopped.append(args[-1])
        return 0, "", ""
    monkeypatch.setattr(runner, "_run_colab", stop)
    owned = "affectlens_a12_012345"
    with runner._reserve_cleanup(owned):
        (runner._PENDING_DIR / "unrelated").touch()
        runner.retry_pending_cleanup()
        assert not stopped
    runner.retry_pending_cleanup()
    assert stopped == [owned]
    assert not (runner._PENDING_DIR / owned).exists()


def test_no_orphan_or_second_application_on_refusal(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(runner, "find_colab_bin", lambda: "fake")
    monkeypatch.setattr(runner, "get_colab_status",
                        lambda cfg: {"authenticated": True, "active_sessions": ["other"]})
    monkeypatch.setattr(runner, "_prepare_colab_proxy_video", lambda *args: (tmp_path, 1, 1, 1))

    def cli(args, **kwargs):
        calls.append(args[0])
        return 1, "", "Allocation refused"

    monkeypatch.setattr(runner, "_run_colab", cli)
    with pytest.raises(RuntimeError, match="并发"):
        runner.run_colab_video_pipeline("job", tmp_path / "source.mp4", "test", settings=RuntimeSettings())
    assert calls == ["new"]
    assert not list(runner._PENDING_DIR.iterdir())


def test_cuda_probe_installs_missing_libs_in_isolated_directory(monkeypatch):
    installed = []

    def install(packages, *, target):
        installed.extend(packages)
        lib = target / "nvidia/cublas/lib"
        lib.mkdir(parents=True)
        for name in worker._CUDA_LIBS:
            (lib / name).touch()

    def whisper(cmd, **kw):
        folder = Path(cmd[-2])
        assert kw["env"]["LD_LIBRARY_PATH"].split(":")[0] == str(folder / "runtime/nvidia/cublas/lib")
        (folder / "result.json").write_text('[[], "en"]')

    monkeypatch.setattr(worker, "_install", install)
    monkeypatch.setattr(worker.subprocess, "run", whisper)
    assert worker.transcribe_cuda("model", np.ones(8000)) == ([], "en")
    assert {"nvidia-cublas-cu12", "nvidia-cudnn-cu12==9.*"} <= set(installed)


@pytest.mark.parametrize("transport", ["disconnect", "early_disconnect", "silent_timeout"])
@pytest.mark.parametrize("outcome", ["done", "failed", "download_error"])
def test_exec_disconnect_recovers_without_rerun(outcome, transport, tmp_path, monkeypatch):
    from backend.core import pipeline
    from backend.schemas import SessionAnalysisResult

    remote = tmp_path / "remote"
    remote.mkdir()
    work = pipeline.get_session_dir("job")
    video = work / "source.mp4"
    video.write_bytes(b"dummy")
    cli_calls = []
    for prefix in ("base_", ""):
        result = SessionAnalysisResult(
            session_id="job", title="test", filename=video.name, created_at="now",
            duration_sec=5, fps=25, analysis_fps=25, width=100, height=100,
            processing_stats={"stage": prefix or "final"})
        (remote / "analysis.json").write_text(result.model_dump_json())
        archive = remote / f"{prefix}output.tar.gz"
        with tarfile.open(archive, "w:gz") as tf:
            tf.add(remote / "analysis.json", arcname="analysis.json")
        worker.split_output(archive, prefix)
    states = iter(['{"state":"running","pct":82,"label":"loading"}',
                   '{"state":"failed","label":"out of memory"}' if outcome == "failed" else '{"state":"done"}'])

    def cli(args, **kwargs):
        cli_calls.append(args[0])
        if args[0] == "download":
            file = Path(args[-2]).name
            target = Path(args[-1])
            if file == "worker_status.json":
                target.write_text(next(states))
            elif file == "result_manifest.json" and outcome == "download_error":
                return 1, "", "timeout"
            else:
                shutil.copyfile(remote / file, target)
        return 0, "", ""

    monkeypatch.setattr(runner, "find_colab_bin", lambda: "fake")
    monkeypatch.setattr(runner, "get_colab_status", lambda cfg: {"authenticated": True})
    monkeypatch.setattr(runner, "_prepare_colab_proxy_video", lambda *args: (video, 200, 200, 30))
    monkeypatch.setattr(runner, "_run_colab", cli)
    monkeypatch.setattr(runner.time, "sleep", lambda _: None)
    initial_progress = 25 if transport == "early_disconnect" else 40
    proc = SimpleNamespace(stdout=iter([f"[PROGRESS:{initial_progress}] speaking", "Connection was lost."]),
                           poll=lambda: 1, wait=lambda **kw: 1)
    monkeypatch.setattr(runner.subprocess, "Popen", lambda *a, **kw: proc)
    if transport == "silent_timeout":
        def silent(*args, **kwargs):
            yield "[PROGRESS:82] loading"
            raise TimeoutError("simulated lost CLI output")
        monkeypatch.setattr(runner, "_worker_lines", silent)
    output = runner.run_colab_video_pipeline("job", video, "t", settings=RuntimeSettings(gdrive_auto_backup=False))
    assert cli_calls.count("new") == cli_calls.count("stop") == 1
    assert cli_calls[-1] == "stop"
    assert output.processing_stats["colab_gpu_released"]
    assert output.processing_stats["stage"] == ("final" if outcome == "done" else "base_")
    assert bool(output.processing_stats.get("colab_checkpoint_recovered")) == (outcome != "done")
    assert pipeline.load_metadata("job").status == "completed"
    assert pipeline.load_result("job").width == 200


def test_cancel_recovery_does_not_report_success(tmp_path):
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(JobCancelledError):
        runner._recover_worker("fake", tmp_path, cancel, lambda *args: None)
