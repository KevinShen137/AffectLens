from __future__ import annotations

import atexit
import fcntl
import hashlib
import queue
import uuid
import json
import logging
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

from backend.config import ROOT_DIR, RuntimeSettings, SESSIONS_DIR, load_settings
from backend.core.colab_worker import PART_BYTES, safe_extract
from backend.core.llm_reasoner import (
    generate_deep_report,
    render_report_markdown,
    verify_micro_expressions_with_cloud_vlm,
)
from backend.core.pipeline import (
    JobCancelledError,
    get_session_dir,
    save_metadata,
    save_result,
)
from backend.schemas import (
    ConfirmedSpeakerGroup,
    SessionAnalysisResult,
    SessionMetadata,
)

logger = logging.getLogger("affectlens.colab")

class ColabGPUUnavailableError(RuntimeError):
    """Raised when requested high-tier Colab GPU (A100/H100) is unavailable,
    allowing automatic seamless fallback to local Mac / Cloud API pipeline."""


_PENDING_DIR = ROOT_DIR / "data" / "colab_pending"
_ACTIVE_COLAB_SESSIONS: set[str] = set()
_ACTIVE_COLAB_LOCK = threading.Lock()

# Never auto-fallback to slow T4! A100 unavailable -> auto-fallback to local Mac / Cloud API.
_GPU_FALLBACK_CHAINS: dict[str, list[str]] = {
    "H100": ["H100", "A100"],
    "A100": ["A100"],
    "L4": ["L4"],
}


def find_colab_bin() -> Optional[str]:
    """Locate the official google-colab-cli executable reliably even when ~/.local/bin isn't in PATH."""
    found = shutil.which("colab")
    if found:
        return found
    for cand in (
        Path.home() / ".local" / "bin" / "colab",
        Path("/opt/homebrew/bin/colab"),
        Path("/usr/local/bin/colab"),
    ):
        if cand.exists() and os.access(cand, os.X_OK):
            return str(cand)
    return None


def _colab_env() -> dict[str, str]:
    env = os.environ.copy()
    local_bin = str(Path.home() / ".local" / "bin")
    if local_bin not in env.get("PATH", ""):
        env["PATH"] = f"{local_bin}:{env.get('PATH', '')}"
    env.setdefault("COLAB_CLI_REQUEST_TIMEOUT", "120")
    return env


def _run_colab(
    args: list[str],
    timeout: Optional[float] = 60.0,
    cancel_event: Optional[threading.Event] = None,
) -> tuple[int, str, str]:
    colab_bin = find_colab_bin()
    if not colab_bin:
        return 127, "", "未检测到 google-colab-cli，请运行 uv tool install google-colab-cli"
    if cancel_event is not None:
        started = time.monotonic()
        proc = subprocess.Popen([colab_bin, *args], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True, env=_colab_env())
        try:
            while True:
                if cancel_event.is_set():
                    raise JobCancelledError("用户已中止传输")
                if timeout and time.monotonic() - started >= timeout:
                    return 124, "", f"传输超时 ({timeout}s)"
                try:
                    out, err = proc.communicate(timeout=0.5)
                    return proc.returncode, out, err
                except subprocess.TimeoutExpired:
                    continue
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.communicate()
    try:
        proc = subprocess.run(
            [colab_bin] + args,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=_colab_env(),
        )
        return proc.returncode, proc.stdout or "", proc.stderr or ""
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout.decode("utf-8", errors="ignore") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        err = exc.stderr.decode("utf-8", errors="ignore") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        return 124, out, f"命令超时 ({timeout}s): {err}"


def detect_gdrive_archive_dir(cfg: Optional[RuntimeSettings] = None) -> Optional[Path]:
    """Locate Google Drive for Desktop archive directory on macOS, or use user's custom path."""
    c = cfg or load_settings()
    if c.gdrive_backup_dir.strip():
        return Path(c.gdrive_backup_dir.strip()).expanduser()

    cloud_root = Path.home() / "Library" / "CloudStorage"
    if cloud_root.exists():
        drives = sorted(cloud_root.glob("GoogleDrive-*"))
        for drv in drives:
            for sub in ("My Drive", "我的云端硬盘"):
                cand = drv / sub
                if cand.exists():
                    return cand / "AffectLens_Archive"
            return drv / "AffectLens_Archive"
    return None


def backup_session_to_gdrive(
    session_id: str,
    result: SessionAnalysisResult,
    cfg: Optional[RuntimeSettings] = None,
) -> Optional[str]:
    """Copy analysis report (Markdown + JSON + micro-expression crops + optional video) into Google Drive."""
    archive_root = detect_gdrive_archive_dir(cfg)
    if archive_root is None:
        return None
    c = cfg or load_settings()
    sdir = SESSIONS_DIR / session_id
    if not sdir.exists():
        return None

    safe_title = re.sub(r'[\\/:*?"<>|\s]+', "_", result.title).strip("_")[:48] or "session"
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    dest = archive_root / f"{stamp}_{safe_title}_{session_id[:6]}"
    dest.mkdir(parents=True, exist_ok=True)

    # 1. Human-readable Markdown report
    md = render_report_markdown(
        title=result.title,
        duration_sec=result.duration_sec,
        persons=result.persons,
        utterances=result.utterances,
        micro_expressions=result.micro_expressions,
        report=result.report,
    )
    (dest / "分析报告.md").write_text(md, encoding="utf-8")

    # 2. Structured JSON result
    res_path = sdir / "analysis.json"
    if res_path.exists():
        shutil.copy2(res_path, dest / "analysis.json")
    else:
        (dest / "analysis.json").write_text(result.model_dump_json(indent=2), encoding="utf-8")

    # 3. Micro-expression 3-frame evidence & speaker avatars
    crops_src = sdir / "crops"
    if crops_src.exists():
        crops_dst = dest / "crops"
        crops_dst.mkdir(parents=True, exist_ok=True)
        for f in crops_src.iterdir():
            if f.is_file():
                shutil.copy2(f, crops_dst / f.name)

    # 4. Optionally back up the original video file
    if c.gdrive_backup_include_video and result.filename:
        vid_src = sdir / result.filename
        if vid_src.exists():
            shutil.copy2(vid_src, dest / result.filename)

    return str(dest)


def _reserve_cleanup(name: str):
    """Record ownership before allocation. OS releases this lock on a hard exit."""
    _PENDING_DIR.mkdir(parents=True, exist_ok=True)
    handle = (_PENDING_DIR / name).open("x")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return handle
    except BaseException:
        handle.close()
        raise


def retry_pending_cleanup() -> None:
    """Only retry our own abandoned names. Never stop unrelated account sessions."""
    for path in _PENDING_DIR.glob("affectlens_*"):
        if not re.fullmatch(r"affectlens_[A-Za-z0-9_-]{1,8}_[a-f0-9]{6}", path.name) or path.is_symlink():
            continue
        try:
            with path.open("r") as handle:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                with _ACTIVE_COLAB_LOCK:
                    _ACTIVE_COLAB_SESSIONS.add(path.name)
                if not stop_colab_session(path.name):
                    logger.error("Colab cleanup still unconfirmed for %s", path.name)
        except (BlockingIOError, FileNotFoundError):
            continue
        except OSError as exc:
            logger.warning("Cannot retry Colab cleanup: %s", exc)


def stop_colab_session(session_name: str, retries: int = 3) -> bool:
    """Stop the named VM, keeping the recovery marker on unconfirmed responses."""
    ok = False
    for attempt in range(retries):
        try:
            rc, out, err = _run_colab(["stop", "-s", session_name], timeout=45.0)
        except OSError as exc:
            rc, out, err = 1, "", str(exc)
        if rc == 0:
            ok = True
            break
        if f"Session '{session_name}' not found" in (out + err):
            # A missing local name alone cannot establish remote release.
            try:
                check, usage, _ = _run_colab(["usage"], timeout=15)
            except OSError:
                check, usage = 1, ""
            if check == 0 and re.search(r"Active assignments:\s*0\b", usage):
                ok = True
                break
        logger.warning("colab stop -s %s attempt %d failed: %s", session_name, attempt + 1, err.strip())
        time.sleep(1.5)
    if ok:
        if re.fullmatch(r"affectlens_[A-Za-z0-9_-]{1,8}_[a-f0-9]{6}", session_name):
            (_PENDING_DIR / session_name).unlink(missing_ok=True)
        with _ACTIVE_COLAB_LOCK:
            _ACTIVE_COLAB_SESSIONS.discard(session_name)
    return ok


def stop_all_colab_sessions() -> dict:
    """Emergency kill switch: releases EVERY running Colab runtime on this account."""
    rc, out, err = _run_colab(["stop", "--all"], timeout=45.0)
    if rc == 0:
        with _ACTIVE_COLAB_LOCK:
            _ACTIVE_COLAB_SESSIONS.clear()
        COLAB_POOL.clear_after_external_stop("已通过一键释放全部 GPU 清理完毕")
    return {
        "ok": rc == 0,
        "message": (out.strip() or err.strip() or "已释放全部 Colab 运行时"),
    }


def _emergency_release_on_exit() -> None:
    try:
        COLAB_HUNTER.stop()
    except Exception:
        pass
    try:
        COLAB_POOL.release_gpu(reason="后端服务退出，自动释放云端显卡", silent_if_offline=True)
    except Exception:
        pass
    with _ACTIVE_COLAB_LOCK:
        names = list(_ACTIVE_COLAB_SESSIONS)
    for name in names:
        try:
            stop_colab_session(name, retries=2)
        except Exception:
            pass


class ColabGPUPool:
    """
    Persistent warm Colab GPU pool for sequential multi-video queues with:
      - Manual release button + prominent UI reminder banner
      - Fail-safe #1: 30-minute page inactivity auto-release
      - Fail-safe #2: All browser tabs closed (20s refresh grace) auto-release
      - Fail-safe #3: Backend shutdown / Ctrl+C / next-startup recovery release
    """

    BROWSER_CLOSE_GRACE_SEC = 20.0
    CLIENT_STALE_SEC = 50.0

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.state: str = "offline"  # offline | provisioning | busy | idle_warm | releasing
        self.session_name: Optional[str] = None
        self.gpu_tier: Optional[str] = None
        self.cleanup_lease = None
        self.allocated_at: Optional[float] = None
        self.current_job_id: Optional[str] = None
        self.current_job_title: Optional[str] = None
        self.jobs_completed: int = 0
        self.last_activity_ts: float = time.monotonic()
        self.idle_since_ts: Optional[float] = None
        self.release_after_queue: bool = False
        self.last_notice: str = ""
        self.clients: dict[str, float] = {}
        self.had_clients: bool = False
        self.all_clients_closed_since: Optional[float] = None
        self._queue_count_fn: Callable[[], int] = lambda: 0
        self._watchdog_started: bool = False

    def bind_queue_counter(self, fn: Callable[[], int]) -> None:
        with self._lock:
            self._queue_count_fn = fn

    def ensure_watchdog(self) -> None:
        with self._lock:
            if self._watchdog_started:
                return
            self._watchdog_started = True
        threading.Thread(target=self._watchdog_loop, name="colab-gpu-watchdog", daemon=True).start()

    def record_client_ping(self, client_id: str, user_active: bool = True) -> None:
        now = time.monotonic()
        with self._lock:
            self.clients[client_id] = now
            self.had_clients = True
            self.all_clients_closed_since = None
            if user_active:
                self.last_activity_ts = now

    def record_client_leave(self, client_id: str) -> None:
        now = time.monotonic()
        with self._lock:
            self.clients.pop(client_id, None)
            if self.had_clients and not self.clients and self.all_clients_closed_since is None:
                self.all_clients_closed_since = now

    def set_release_after_queue(self, enabled: bool) -> None:
        with self._lock:
            self.release_after_queue = bool(enabled)

    def _prune_stale_clients_locked(self, now: float) -> None:
        stale = [cid for cid, ts in self.clients.items() if now - ts > self.CLIENT_STALE_SEC]
        for cid in stale:
            self.clients.pop(cid, None)
        if self.had_clients and not self.clients and self.all_clients_closed_since is None:
            self.all_clients_closed_since = now

    def mark_provisioning(self, job_id: str, job_title: str, tier: str) -> None:
        with self._lock:
            if self.session_name is None:
                self.state = "provisioning"
                self.gpu_tier = tier
            self.current_job_id = job_id
            self.current_job_title = job_title
            self.last_activity_ts = time.monotonic()
            self.idle_since_ts = None

    def mark_busy(
        self,
        session_name: str,
        gpu_tier: str,
        cleanup_lease,
        job_id: str,
        job_title: str,
    ) -> None:
        now = time.monotonic()
        with self._lock:
            self.session_name = session_name
            self.gpu_tier = gpu_tier
            self.cleanup_lease = cleanup_lease
            if self.allocated_at is None:
                self.allocated_at = now
            self.state = "busy"
            self.current_job_id = job_id
            self.current_job_title = job_title
            self.last_activity_ts = now
            self.idle_since_ts = None

    def get_reusable_warm_session(self, desired_tier: str) -> Optional[tuple[str, str, object]]:
        with self._lock:
            if not self.session_name or not self.gpu_tier:
                return None
            # Reuse existing warm GPU (even if desired tier differs slightly, reuse warm A100/H100!)
            return self.session_name, self.gpu_tier, self.cleanup_lease

    def mark_job_finished_keep_warm(self) -> None:
        now = time.monotonic()
        with self._lock:
            self.jobs_completed += 1
            self.current_job_id = None
            self.current_job_title = None
            self.last_activity_ts = now
            self.idle_since_ts = now
            if self.session_name:
                self.state = "idle_warm"
            else:
                self.state = "offline"

    def adopt_hunted_gpu(
        self,
        session_name: str,
        gpu_tier: str,
        cleanup_lease,
        notice: str = "",
    ) -> None:
        """Adopt a GPU acquired by the standalone A100 hunter directly into the guarded warm pool."""
        now = time.monotonic()
        with self._lock:
            self.session_name = session_name
            self.gpu_tier = gpu_tier
            self.cleanup_lease = cleanup_lease
            self.allocated_at = now
            self.current_job_id = None
            self.current_job_title = None
            self.jobs_completed = 0
            self.last_activity_ts = now
            self.idle_since_ts = now
            self.release_after_queue = False
            self.state = "idle_warm"
            self.last_notice = f"[{datetime.now().strftime('%H:%M:%S')}] {notice or f'已成功抢到 Colab {gpu_tier} GPU！暖机待命中，请上传视频或不用时手动释放'}"
        self.ensure_watchdog()

    def mark_provisioning_aborted(self) -> None:
        with self._lock:
            if self.session_name is None:
                self.state = "offline"
                self.gpu_tier = None
                self.current_job_id = None
                self.current_job_title = None

    def record_notice(self, notice: str) -> None:
        with self._lock:
            self.last_notice = f"[{datetime.now().strftime('%H:%M:%S')}] {notice}"

    def clear_after_external_stop(self, notice: str) -> None:
        with self._lock:
            if self.cleanup_lease is not None:
                try:
                    self.cleanup_lease.close()
                except Exception:
                    pass
            if self.session_name:
                (_PENDING_DIR / self.session_name).unlink(missing_ok=True)
            self.session_name = None
            self.gpu_tier = None
            self.cleanup_lease = None
            self.allocated_at = None
            self.current_job_id = None
            self.current_job_title = None
            self.jobs_completed = 0
            self.idle_since_ts = None
            self.release_after_queue = False
            self.state = "offline"
            self.last_notice = f"[{datetime.now().strftime('%H:%M:%S')}] {notice}"

    def release_gpu(self, reason: str = "用户手动释放云端显卡", silent_if_offline: bool = False) -> dict:
        try:
            COLAB_HUNTER.abort_prewarm()
        except Exception:
            pass
        with self._lock:
            name = self.session_name
            tier = self.gpu_tier
            lease = self.cleanup_lease
            if not name:
                self.state = "offline"
                if not silent_if_offline:
                    self.last_notice = f"[{datetime.now().strftime('%H:%M:%S')}] 当前无运行中的云端显卡"
                return {"ok": True, "released": False, "message": "当前无运行中的云端显卡"}
            self.state = "releasing"

        released = stop_colab_session(name, retries=3)
        with self._lock:
            if lease is not None:
                try:
                    lease.close()
                except Exception:
                    pass
            if released:
                self.session_name = None
                self.gpu_tier = None
                self.cleanup_lease = None
                self.allocated_at = None
                self.current_job_id = None
                self.current_job_title = None
                self.jobs_completed = 0
                self.idle_since_ts = None
                self.release_after_queue = False
                self.state = "offline"
                msg = f"{reason}（已释放 Colab {tier or ''} GPU，停止计费）"
                self.last_notice = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
                logger.info("ColabGPUPool released %s: %s", name, reason)
                return {"ok": True, "released": True, "message": msg}
            else:
                self.state = "idle_warm"
                msg = f"未能确认释放 {name}，请手动执行 colab stop -s {name}"
                self.last_notice = f"[{datetime.now().strftime('%H:%M:%S')}] ⚠️ {msg}"
                return {"ok": False, "released": False, "message": msg}

    def check_watchdog_once(self, now: Optional[float] = None) -> Optional[str]:
        """Single deterministic check tick (also directly unit-testable!)."""
        now_t = time.monotonic() if now is None else now
        cfg = load_settings()
        idle_limit = max(300.0, float(cfg.colab_idle_timeout_minutes) * 60.0)

        release_reason: Optional[str] = None
        with self._lock:
            self._prune_stale_clients_locked(now_t)
            if self.state != "idle_warm" or not self.session_name:
                return None
            if self._queue_count_fn() > 0:
                return None

            if self.release_after_queue:
                release_reason = "队列已全部完成，按设定自动释放云端显卡"
            elif (
                self.all_clients_closed_since is not None
                and (now_t - self.all_clients_closed_since) >= self.BROWSER_CLOSE_GRACE_SEC
            ):
                release_reason = "检测到网页已全部关闭，自动释放云端显卡防止空耗额度"
            else:
                ref_ts = max(self.last_activity_ts, self.idle_since_ts or 0.0)
                if (now_t - ref_ts) >= idle_limit:
                    release_reason = f"网页已闲置满 {cfg.colab_idle_timeout_minutes} 分钟，自动释放云端显卡防止空耗额度"

        if release_reason:
            self.release_gpu(reason=release_reason)
            return release_reason
        return None

    def _watchdog_loop(self) -> None:
        while True:
            time.sleep(5.0)
            try:
                self.check_watchdog_once()
            except Exception as exc:
                logger.warning("Colab watchdog tick error: %s", exc)

    def get_snapshot(self, queue_items: Optional[list[dict]] = None) -> dict:
        now = time.monotonic()
        cfg = load_settings()
        idle_limit = max(300.0, float(cfg.colab_idle_timeout_minutes) * 60.0)
        with self._lock:
            self._prune_stale_clients_locked(now)
            uptime_sec = round(now - self.allocated_at) if self.allocated_at else 0
            idle_rem: Optional[int] = None
            close_rem: Optional[int] = None
            if self.state == "idle_warm" and self.session_name:
                ref_ts = max(self.last_activity_ts, self.idle_since_ts or now)
                idle_rem = max(0, int(round(idle_limit - (now - ref_ts))))
                if self.all_clients_closed_since is not None:
                    close_rem = max(
                        0,
                        int(round(self.BROWSER_CLOSE_GRACE_SEC - (now - self.all_clients_closed_since))),
                    )
            return {
                "state": self.state,
                "active": self.state in ("provisioning", "busy", "idle_warm", "releasing"),
                "gpu_tier": self.gpu_tier,
                "session_name": self.session_name,
                "uptime_sec": uptime_sec,
                "jobs_completed": self.jobs_completed,
                "current_job_id": self.current_job_id,
                "current_job_title": self.current_job_title,
                "idle_timeout_minutes": cfg.colab_idle_timeout_minutes,
                "idle_seconds_remaining": idle_rem,
                "browser_close_countdown_sec": close_rem,
                "connected_clients": len(self.clients),
                "release_after_queue": self.release_after_queue,
                "keep_alive_mode": cfg.colab_keep_alive_mode,
                "fallback_to_local": cfg.colab_fallback_to_local,
                "last_notice": self.last_notice,
                "queue": queue_items or [],
                "hunter": COLAB_HUNTER.get_snapshot(),
            }


class ColabA100Hunter:
    """
    Standalone homepage background daemon that continuously retries allocating
    a Google Colab A100 (or H100->A100) GPU BEFORE the user uploads any video.
    Once acquired:
      - Immediately hands the VM to COLAB_POOL (activating billing banner + idle/close watchdogs!)
      - Optionally pre-warms Python deps + OpenGraphAU Swin-Base + SMIRK 3D on the A100
      - Stops hunting and notifies the UI so the user can upload a video and run immediately.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._prewarm_cancel = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.state: str = "idle"  # idle | hunting | prewarming | acquired | stopped | error
        self.target_tier: str = "A100"  # A100 | H100
        self.high_mem: bool = True
        self.interval_sec: int = 20
        self.auto_prewarm: bool = True
        self.attempts: int = 0
        self.started_at_mono: Optional[float] = None
        self.next_retry_mono: Optional[float] = None
        self.last_attempt_at: str = ""
        self.last_error: str = ""
        self.acquired_tier: Optional[str] = None
        self.acquired_session_name: Optional[str] = None
        self.acquired_at: str = ""
        self.prewarm_done: bool = False
        self.prewarm_status: str = ""
        self.logs: list[str] = []

    def _log(self, msg: str) -> None:
        stamp = datetime.now().strftime("%H:%M:%S")
        line = f"[{stamp}] {msg}"
        with self._lock:
            self.logs.append(line)
            if len(self.logs) > 40:
                self.logs = self.logs[-40:]
        logger.info("ColabHunter: %s", msg)

    def abort_prewarm(self) -> None:
        self._prewarm_cancel.set()

    def start(
        self,
        target_tier: str = "A100",
        high_mem: bool = True,
        interval_sec: int = 20,
        auto_prewarm: bool = True,
    ) -> dict:
        tier = target_tier.upper().strip()
        if tier not in ("A100", "H100"):
            tier = "A100"
        interval = max(10, min(120, int(interval_sec)))

        with self._lock:
            if self.state in ("hunting", "prewarming") and self._thread and self._thread.is_alive():
                return self.get_snapshot()

            # If a GPU is already active in COLAB_POOL, no need to hunt another one!
            if COLAB_POOL.session_name and COLAB_POOL.state in ("idle_warm", "busy"):
                self.state = "acquired"
                self.acquired_tier = COLAB_POOL.gpu_tier
                self.acquired_session_name = COLAB_POOL.session_name
                self.last_error = ""
                self._log(f"当前已有活跃的 Colab {COLAB_POOL.gpu_tier} 显卡，可直接上传视频使用，无需重复抢卡")
                return self.get_snapshot()

            self._stop_event.clear()
            self._prewarm_cancel.clear()
            self.target_tier = tier
            self.high_mem = bool(high_mem)
            self.interval_sec = interval
            self.auto_prewarm = bool(auto_prewarm)
            self.attempts = 0
            self.started_at_mono = time.monotonic()
            self.next_retry_mono = None
            self.last_attempt_at = ""
            self.last_error = ""
            self.acquired_tier = None
            self.acquired_session_name = None
            self.acquired_at = ""
            self.prewarm_done = False
            self.prewarm_status = ""
            self.state = "hunting"
            self.logs = []
            self._log(
                f"启动持续抢卡守护：目标 {tier}{' (高内存优先)' if self.high_mem else ''} · 间隔 {interval}s · 绝不降级 T4/L4"
            )
            self._thread = threading.Thread(
                target=self._hunt_loop,
                name="colab-a100-hunter",
                daemon=True,
            )
            self._thread.start()
            return self.get_snapshot()

    def stop(self) -> dict:
        with self._lock:
            was_running = self.state in ("hunting", "prewarming")
            self._stop_event.set()
            self._prewarm_cancel.set()
            self.next_retry_mono = None
            if was_running:
                self.state = "stopped"
                self._log("用户已手动停止持续抢卡")
        return self.get_snapshot()

    def _run_prewarm(self, colab_name: str, allocated_tier: str) -> None:
        colab_bin = find_colab_bin()
        if not colab_bin or self._prewarm_cancel.is_set():
            return
        with self._lock:
            self.state = "prewarming"
            self.prewarm_status = f"正在预热 {allocated_tier} 满配环境（OpenGraphAU Swin-Base + SMIRK 3D + Whisper）..."
        self._log(self.prewarm_status)
        worker_path = ROOT_DIR / "backend" / "core" / "colab_worker.py"
        try:
            rc, out, err = _run_colab(
                [
                    "exec",
                    "-s",
                    colab_name,
                    "--timeout",
                    "0",
                    "--env",
                    "AFFECTLENS_PREWARM_ONLY=1",
                    "-f",
                    str(worker_path),
                ],
                timeout=600.0,
                cancel_event=self._prewarm_cancel,
            )
            if rc == 0:
                with self._lock:
                    self.prewarm_done = True
                    self.prewarm_status = "满配发烧模型与依赖已预热缓存完毕（上传视频即可秒启动）"
                self._log("✅ 满配发烧模型预热完成！上传视频即可直接开跑")
            else:
                detail = (err or out).strip().splitlines()[-1] if (err or out).strip() else f"code={rc}"
                with self._lock:
                    self.prewarm_status = f"预热未完全结束（任务运行时会自动补全）：{detail[:100]}"
                self._log(f"⚠️ 预热提示：{detail[:120]}")
        except JobCancelledError:
            with self._lock:
                self.prewarm_status = "已中断预热（任务启动或显卡已释放）"
            self._log("预热已让位给正式任务或手动释放")
        except Exception as exc:
            with self._lock:
                self.prewarm_status = f"预热异常（不影响任务使用显卡）：{str(exc)[:100]}"
            self._log(f"⚠️ 预热异常：{str(exc)[:120]}")
        finally:
            with self._lock:
                if self.state == "prewarming":
                    self.state = "acquired" if COLAB_POOL.session_name == colab_name else "stopped"

    def _hunt_loop(self) -> None:
        # Pre-flight OAuth check once before hammering Colab
        cfg = load_settings()
        status = get_colab_status(cfg)
        if not status.get("installed"):
            with self._lock:
                self.state = "error"
                self.last_error = "未检测到 google-colab-cli，请先安装并执行 colab usage 完成登录"
            self._log(f"❌ {self.last_error}")
            return
        if not status.get("authenticated"):
            with self._lock:
                self.state = "error"
                self.last_error = f"Colab 尚未完成 Google OAuth 登录，请在终端执行 `{status.get('login_command') or 'colab usage'}`"
            self._log(f"❌ {self.last_error}")
            return

        tiers_to_try = ["H100", "A100"] if self.target_tier == "H100" else ["A100"]

        while not self._stop_event.is_set():
            # Abort loop if user already started a Colab job or acquired a GPU elsewhere
            if COLAB_POOL.session_name and COLAB_POOL.state in ("idle_warm", "busy"):
                with self._lock:
                    self.state = "acquired"
                    self.acquired_tier = COLAB_POOL.gpu_tier
                    self.acquired_session_name = COLAB_POOL.session_name
                    self.next_retry_mono = None
                self._log(f"检测到已有运行中的 Colab {COLAB_POOL.gpu_tier}，自动结束抢卡")
                return
            if COLAB_POOL.state == "provisioning":
                self._log("检测到有分析任务正在申请 GPU，暂停本次抢卡等待 15s...")
                with self._lock:
                    self.next_retry_mono = time.monotonic() + 15.0
                if self._stop_event.wait(15.0):
                    break
                continue

            with self._lock:
                self.attempts += 1
                attempt_no = self.attempts
                self.last_attempt_at = datetime.now().strftime("%H:%M:%S")
                self.next_retry_mono = None

            colab_name = f"affectlens_hunt_{uuid.uuid4().hex[:6]}"
            cleanup_lease = _reserve_cleanup(colab_name)
            with _ACTIVE_COLAB_LOCK:
                _ACTIVE_COLAB_SESSIONS.add(colab_name)

            allocated_tier = ""
            allocation_uncertain = False
            last_reason = ""
            try:
                for tier in tiers_to_try:
                    if self._stop_event.is_set():
                        break
                    variants = [["new", "-s", colab_name, "--gpu", tier]]
                    if self.high_mem:
                        variants.insert(0, ["new", "-s", colab_name, "--gpu", tier, "--high-mem"])

                    for idx, cmd_args in enumerate(variants):
                        if self._stop_event.is_set():
                            break
                        mode_lbl = f"{tier} High-RAM" if "--high-mem" in cmd_args else tier
                        self._log(f"第 {attempt_no} 次抢卡：正在请求 {mode_lbl}...")
                        allocation_uncertain = True
                        try:
                            rc, out, err = _run_colab(cmd_args, timeout=140.0, cancel_event=self._stop_event)
                        except JobCancelledError:
                            # Clean up possible partial allocation on user cancel
                            self._log("抢卡中止中，核对并清理可能已建好的远端实例...")
                            stop_colab_session(colab_name, retries=2)
                            allocation_uncertain = False
                            return

                        if rc == 0:
                            allocated_tier = tier
                            allocation_uncertain = False
                            break

                        raw_msg = (err or out).strip()
                        last_reason = raw_msg.splitlines()[-1] if raw_msg else f"exit {rc}"
                        low_msg = last_reason.lower()
                        if "allocation refused" in low_msg or "backend rejected accelerator" in low_msg or "quota" in low_msg or "unavailable" in low_msg:
                            allocation_uncertain = False
                            if idx == 0 and len(variants) > 1:
                                self._log(f"{mode_lbl} 暂缺，同轮尝试标准 {tier}...")
                                continue
                        elif rc == 124 or "timed out" in low_msg:
                            # Timeout: defensively stop session name before retrying later
                            stop_colab_session(colab_name, retries=2)
                            allocation_uncertain = False
                            last_reason = f"{mode_lbl} 申请超时（已做防泄漏清理）"
                        else:
                            allocation_uncertain = False
                            if "unauthorized" in low_msg or "401" in low_msg:
                                with self._lock:
                                    self.state = "error"
                                    self.last_error = f"Colab 授权已失效：{last_reason[:160]}"
                                self._log(f"❌ {self.last_error}")
                                return
                    if allocated_tier:
                        break
            finally:
                if not allocated_tier:
                    if allocation_uncertain:
                        stop_colab_session(colab_name, retries=2)
                    else:
                        (_PENDING_DIR / colab_name).unlink(missing_ok=True)
                        with _ACTIVE_COLAB_LOCK:
                            _ACTIVE_COLAB_SESSIONS.discard(colab_name)
                    try:
                        cleanup_lease.close()
                    except Exception:
                        pass

            if allocated_tier:
                with self._lock:
                    self.acquired_tier = allocated_tier
                    self.acquired_session_name = colab_name
                    self.acquired_at = datetime.now().strftime("%H:%M:%S")
                    self.last_error = ""
                    self.state = "acquired"
                    self.next_retry_mono = None
                self._log(f"🎉 第 {attempt_no} 次尝试成功抢到 Colab {allocated_tier} ({colab_name})！已交由暖机看门狗托管")
                COLAB_POOL.adopt_hunted_gpu(
                    colab_name,
                    allocated_tier,
                    cleanup_lease,
                    notice=f"持续抢卡成功锁定 Colab {allocated_tier} GPU！现在可直接上传视频开始满血分析，不用时请手动释放",
                )
                if self.auto_prewarm and not self._stop_event.is_set():
                    self._run_prewarm(colab_name, allocated_tier)
                return

            if self._stop_event.is_set():
                break

            with self._lock:
                self.last_error = last_reason[:200]
                self.next_retry_mono = time.monotonic() + float(self.interval_sec)
            self._log(f"暂未抢到（{last_reason[:110]}），{self.interval_sec} 秒后自动重试...")
            if self._stop_event.wait(float(self.interval_sec)):
                break

        with self._lock:
            self.next_retry_mono = None
            if self.state == "hunting":
                self.state = "stopped"

    def get_snapshot(self) -> dict:
        now = time.monotonic()
        with self._lock:
            # If pool released our acquired GPU, reflect cleanly back to idle/stopped
            if self.state == "acquired" and (not COLAB_POOL.session_name or COLAB_POOL.session_name != self.acquired_session_name):
                self.state = "idle"
                self.acquired_session_name = None
                self.acquired_tier = None
                self.prewarm_done = False

            elapsed = round(now - self.started_at_mono) if (self.started_at_mono and self.state in ("hunting", "prewarming")) else 0
            next_in = (
                max(0, int(round(self.next_retry_mono - now)))
                if (self.next_retry_mono is not None and self.state == "hunting")
                else 0
            )
            return {
                "state": self.state,
                "active": self.state in ("hunting", "prewarming"),
                "target_tier": self.target_tier,
                "high_mem": self.high_mem,
                "interval_sec": self.interval_sec,
                "auto_prewarm": self.auto_prewarm,
                "attempts": self.attempts,
                "elapsed_sec": elapsed,
                "next_retry_in_sec": next_in,
                "last_attempt_at": self.last_attempt_at,
                "last_error": self.last_error,
                "acquired_tier": self.acquired_tier,
                "acquired_session_name": self.acquired_session_name,
                "acquired_at": self.acquired_at,
                "prewarm_done": self.prewarm_done,
                "prewarm_status": self.prewarm_status,
                "logs": list(self.logs[-25:]),
            }


COLAB_HUNTER = ColabA100Hunter()
COLAB_POOL = ColabGPUPool()

atexit.register(_emergency_release_on_exit)


def get_colab_status(cfg: Optional[RuntimeSettings] = None) -> dict:
    """Non-blocking status check: CLI installed, OAuth logged-in, compute unit balance, active GPUs, Drive path."""
    colab_bin = find_colab_bin()
    gdrive_dir = detect_gdrive_archive_dir(cfg)
    if not colab_bin:
        return {
            "installed": False,
            "authenticated": False,
            "version": "",
            "usage_summary": "",
            "active_sessions": [],
            "gdrive_ready": gdrive_dir is not None,
            "gdrive_dir": str(gdrive_dir) if gdrive_dir else "",
            "login_command": "uv tool install google-colab-cli && colab usage",
        }

    _, ver_out, _ = _run_colab(["version"], timeout=6.0)
    rc_u, u_out, u_err = _run_colab(["usage"], timeout=12.0)
    combined_u = f"{u_out}\n{u_err}"
    needs_auth = (
        "To authorize colab-cli" in combined_u
        or "Enter the authorization code" in combined_u
        or "401" in combined_u
        or "Unauthorized" in combined_u
    )

    if needs_auth or rc_u != 0:
        return {
            "installed": True,
            "authenticated": False,
            "version": ver_out.strip(),
            "usage_summary": "尚未完成首次 Google OAuth 授权",
            "active_sessions": [],
            "gdrive_ready": gdrive_dir is not None,
            "gdrive_dir": str(gdrive_dir) if gdrive_dir else "",
            "login_command": f"{colab_bin} usage",
        }

    rc_s, s_out, _ = _run_colab(["sessions"], timeout=10.0)
    active_lines = [ln.strip() for ln in s_out.splitlines() if "Hardware:" in ln]

    return {
        "installed": True,
        "authenticated": True,
        "version": ver_out.strip(),
        "usage_summary": u_out.strip(),
        "active_sessions": active_lines if rc_s == 0 else [],
        "gdrive_ready": gdrive_dir is not None,
        "gdrive_dir": str(gdrive_dir) if gdrive_dir else "",
        "login_command": f"{colab_bin} usage",
    }


def _prepare_colab_proxy_video(
    video_path: Path,
    sdir: Path,
    target_fps: int,
    report_cb: Callable[[float, str, Optional[float]], None],
    cancel_event: Optional[threading.Event],
) -> tuple[Path, int, int, float]:
    """
    Use Apple Silicon hardware VideoToolbox (h264_videotoolbox) BEFORE allocating any
    Colab GPU to shrink massive Retina/4K/60fps videos (e.g. 1.75 GB -> ~85 MB) in seconds!
    Preserves exact aspect ratio so normalized [0..1] face overlays align 100% with the
    original local HD video during playback.
    Returns (upload_video_path, orig_width, orig_height, orig_fps).
    """
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    orig_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    frame_cnt = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    est_dur = frame_cnt / max(1.0, orig_fps) if frame_cnt > 0 else 0.0

    orig_mb = video_path.stat().st_size / (1024 * 1024)
    # If already compact (<= 40 MB and <= 1280px), upload as-is
    if orig_mb <= 40.0 and max(orig_w, orig_h) <= 1280:
        return video_path, orig_w, orig_h, orig_fps

    proxy_path = sdir / f"colab_proxy_{target_fps}fps.mp4"
    if proxy_path.exists() and proxy_path.stat().st_size > 100_000:
        pmb = proxy_path.stat().st_size / (1024 * 1024)
        report_cb(
            4.5,
            f"已复用硬件瘦身代理视频（{orig_mb:.0f} MB → {pmb:.1f} MB，节省上传时间）...",
            None,
        )
        return proxy_path, orig_w, orig_h, orig_fps

    report_cb(
        3.0,
        f"正在用 Mac 硬件加速为云端上传瘦身视频（原片 {orig_mb:.0f} MB · {orig_w}×{orig_h} · 保留原片画质供本地播放）...",
        max(5.0, est_dur * 0.03),
    )

    # Maintain exact aspect ratio while bounding longest side to 1080px (super sharp for faces!)
    vf = (
        "scale='if(gt(iw,ih),min(960,iw),-2)':'if(gt(iw,ih),-2,min(1080,ih))'"
        if orig_w > 0 and orig_h > 0
        else "scale=-2:min(1080\\,ih)"
    )
    out_fps = min(max(10, target_fps), int(round(orig_fps)) if orig_fps > 1 else target_fps)
    tmp_proxy = proxy_path.with_suffix(".tmp.mp4")

    for vcodec_args in (
        ["-c:v", "h264_videotoolbox", "-b:v", "950k"],
        ["-c:v", "libx264", "-preset", "veryfast", "-crf", "28"],
    ):
        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError("用户已中止任务")
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(video_path),
            "-vf",
            vf,
            "-r",
            str(out_fps),
            *vcodec_args,
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-b:a",
            "64k",
            "-movflags",
            "+faststart",
            str(tmp_proxy),
        ]
        t_enc = time.perf_counter()
        with subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL) as encoder:
            while encoder.poll() is None:
                if cancel_event and cancel_event.is_set():
                    encoder.kill()
                    encoder.wait()
                    tmp_proxy.unlink(missing_ok=True)
                    raise JobCancelledError("已中止视频转码")
                time.sleep(0.25)
        if encoder.returncode == 0 and tmp_proxy.exists() and tmp_proxy.stat().st_size > 50_000:
            tmp_proxy.replace(proxy_path)
            pmb = proxy_path.stat().st_size / (1024 * 1024)
            dt = time.perf_counter() - t_enc
            ratio = max(0, round((1.0 - pmb / max(0.1, orig_mb)) * 100))
            report_cb(
                5.0,
                f"视频硬件瘦身完成：{orig_mb:.0f} MB → {pmb:.1f} MB（压缩 {ratio}%，仅耗时 {dt:.1f}s，现再申请 GPU 绝不浪费额度）",
                None,
            )
            return proxy_path, orig_w, orig_h, orig_fps
        tmp_proxy.unlink(missing_ok=True)

    return video_path, orig_w, orig_h, orig_fps


def _pack_code_and_config_bundle(
    out_tar: Path,
    sdir: Path,
    job_config: dict,
) -> None:
    """Create a tiny (~180 KB) tar.gz containing ONLY AffectLens backend core + job config (NO video!)."""
    backend_dir = ROOT_DIR / "backend"
    with tarfile.open(out_tar, "w:gz", compresslevel=6) as tf:
        disc_path = sdir / "discovery_clusters.json"
        if disc_path.exists():
            tf.add(disc_path, arcname="job/discovery_clusters.json")

        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tmpf:
            json.dump(job_config, tmpf, ensure_ascii=False, indent=2)
            cfg_tmp = Path(tmpf.name)
        try:
            tf.add(cfg_tmp, arcname="job/job_config.json")
        finally:
            cfg_tmp.unlink(missing_ok=True)

        for pyf in backend_dir.rglob("*.py"):
            rel = pyf.relative_to(ROOT_DIR)
            parts = rel.parts
            if "__pycache__" in parts or "tests" in parts or "api" in parts:
                continue
            tf.add(pyf, arcname=str(rel))


def _upload_file_chunked(
    colab_name: str,
    local_file: Path,
    allocated_tier: str,
    report_cb: Callable[[float, str, Optional[float]], None],
    cancel_event: Optional[threading.Event],
    chunk_mb: int = 12,
) -> None:
    """
    Upload video in small 12 MB binary slices via `colab upload` so `colab_cli`'s
    base64 JSON PUT NEVER spikes RAM or hits write timeouts — AND gives real-time
    per-chunk MB/s & ETA progress!
    """
    total_bytes = local_file.stat().st_size
    total_mb = total_bytes / (1024 * 1024)
    chunk_bytes = chunk_mb * 1024 * 1024
    n_chunks = max(1, (total_bytes + chunk_bytes - 1) // chunk_bytes)
    t_start = time.perf_counter()
    sent_bytes = 0

    with tempfile.TemporaryDirectory(prefix="affectlens_chunks_") as cdir:
        with local_file.open("rb") as src:
            for idx in range(n_chunks):
                if cancel_event is not None and cancel_event.is_set():
                    raise JobCancelledError("用户已中止上传")
                data = src.read(chunk_bytes)
                if not data:
                    break
                part_path = Path(cdir) / f"video_part_{idx:04d}.bin"
                part_path.write_bytes(data)
                remote_path = f"/content/video_part_{idx:04d}.bin"

                last_err = ""
                uploaded_ok = False
                for attempt in range(3):
                    rc, out, err = _run_colab(
                        ["upload", "-s", colab_name, str(part_path), remote_path],
                        timeout=180.0, **({"cancel_event": cancel_event} if cancel_event else {}),
                    )
                    if rc == 0:
                        uploaded_ok = True
                        break
                    last_err = (err or out).strip()
                    logger.warning("Chunk %d/%d upload attempt %d failed: %s", idx + 1, n_chunks, attempt + 1, last_err[:120])
                    time.sleep(1.5)

                part_path.unlink(missing_ok=True)
                if not uploaded_ok:
                    raise RuntimeError(f"上传视频分片 {idx + 1}/{n_chunks} 至 Colab 失败: {last_err}")

                sent_bytes += len(data)
                elapsed = max(0.2, time.perf_counter() - t_start)
                speed_mbs = (sent_bytes / (1024 * 1024)) / elapsed
                rem_mb = max(0.0, total_mb - sent_bytes / (1024 * 1024))
                eta = rem_mb / max(0.1, speed_mbs)
                pct = 11.0 + (sent_bytes / max(1, total_bytes)) * 9.0  # 11% -> 20%
                report_cb(
                    round(pct, 1),
                    f"正在分片上传至 Colab {allocated_tier}：第 {idx + 1}/{n_chunks} 片（{sent_bytes / (1024*1024):.1f} / {total_mb:.1f} MB · 速度 {speed_mbs:.1f} MB/s）",
                    round(eta, 1),
                )


def _worker_lines(proc, check_cancel, timeout=8 * 3600, idle_timeout=45 * 60):
    """Poll cancellation even when the remote process produces no output."""
    lines = queue.SimpleQueue()

    def read_output():
        try:
            for line in proc.stdout:
                lines.put(line)
        finally:
            lines.put(None)

    threading.Thread(target=read_output, daemon=True).start()
    deadline = time.monotonic() + timeout
    last_line = time.monotonic()
    while True:
        check_cancel()
        if time.monotonic() >= deadline or time.monotonic() - last_line > idle_timeout:
            raise TimeoutError("Colab 执行超时")
        try:
            line = lines.get(timeout=0.5)
        except queue.Empty:
            continue
        if line is None:
            return
        last_line = time.monotonic()
        yield line


def _recover_worker(name, directory, cancel_event, progress, *, timeout=8*3600):
    """Follow the original detached process via the contents API. Never rerun it."""
    status_path = directory / "worker_status.json"
    deadline = time.monotonic() + timeout
    last_update = time.monotonic()
    previous = None
    failures = 0
    while time.monotonic() < deadline and time.monotonic() - last_update < 45 * 60:
        if cancel_event and cancel_event.is_set():
            raise JobCancelledError("用户已中止重连")
        status_path.unlink(missing_ok=True)
        try:
            rc, _, _ = _run_colab(["download", "-s", name, "/content/worker_status.json", str(status_path)],
                                  timeout=35, cancel_event=cancel_event)
            if rc != 0:
                raise OSError("无法访问远端状态")
            status = json.loads(status_path.read_bytes())
            if status["state"] == "done":
                return
            if status["state"] == "failed":
                raise RuntimeError(str(status["label"])[:240])
            if status != previous:
                progress(float(status["pct"]), str(status["label"])[:240])
                previous = status
                last_update = time.monotonic()
            failures = 0
        except (OSError, ValueError, TypeError, KeyError) as exc:
            failures += 1
            if failures >= 5:
                raise RuntimeError("Colab 断线后未能恢复远端状态") from exc
        if cancel_event:
            if cancel_event.wait(6):
                raise JobCancelledError("用户已中止重连")
        else:
            time.sleep(6)
    raise TimeoutError("Colab 重连等待超时")


def _download_result(name: str, archive: Path, report, cancel_event, prefix=""):
    def fetch(filename, expected=None):
        target = archive.parent / filename
        for attempt in range(3):
            if cancel_event and cancel_event.is_set():
                raise JobCancelledError("用户已中止下载")
            target.unlink(missing_ok=True)
            rc, out, err = _run_colab(["download", "-s", name, f"/content/{filename}", str(target)],
                                      timeout=180, **({"cancel_event": cancel_event} if cancel_event else {}))
            if rc == 0 and target.is_file():
                data = target.read_bytes()
                if expected is None or [len(data), hashlib.sha256(data).hexdigest()] == expected:
                    return data
            logger.warning("Retrying download %s (%s)", filename, (err or out)[:120])
        raise RuntimeError(f"下载 {filename} 失败或校验不符")

    parts = json.loads(fetch(f"{prefix}result_manifest.json"))
    if not isinstance(parts, list) or not 1 <= len(parts) <= 256:
        raise ValueError("无效结果分片清单")
    with archive.open("xb") as dst:
        for i, item in enumerate(parts):
            if not isinstance(item, list) or len(item) != 2 or not 0 < item[0] <= PART_BYTES:
                raise ValueError("无效结果分片大小")
            dst.write(fetch(f"{prefix}result_{i:04d}.bin", item))
            report(95.5 + (i+1)/len(parts), f"结果分片已校验 {i+1}/{len(parts)}")


def _receive_result(archive: Path, sdir: Path) -> SessionAnalysisResult:
    stage = archive.parent / "verified"
    stage.mkdir()
    safe_extract(archive, stage, output=True)
    result = SessionAnalysisResult.model_validate_json((stage / "analysis.json").read_bytes())
    if result.session_id != sdir.name or result.source_type != "video":
        raise ValueError("Colab 返回会话不匹配")
    for name in [*(p.avatar_crop for p in result.persons),
                 *(crop for m in result.micro_expressions for crop in (m.onset_crop, m.apex_crop, m.offset_crop))]:
        if name and not re.fullmatch(r"[\w.-]+\.(jpg|jpeg|png)", name):
            raise ValueError("非法切片文件名")
    for path in stage.rglob("*"):
        if path.is_file() and path.name != "analysis.json":
            dest = sdir / path.relative_to(stage)
            if dest.parent.is_symlink():
                raise ValueError("切片目录不可为链接")
            dest.parent.mkdir(exist_ok=True)
            shutil.move(str(path), dest)
    return result


def run_colab_video_pipeline(
    session_id: str,
    video_path: Path,
    title: str,
    settings: Optional[RuntimeSettings] = None,
    colab_gpu_tier_override: Optional[str] = None,
    colab_vlm_model_override: Optional[str] = None,
    gdrive_backup_override: Optional[bool] = None,
    provider_override: Optional[str] = None,
    vision_verify_override: Optional[str] = None,
    analysis_fps_override: Optional[int] = None,
    confirmed_speakers: Optional[list[ConfirmedSpeakerGroup]] = None,
    expected_speaker_count: Optional[int] = None,
    focus_context: str = "",
    progress_cb: Optional[Callable[[float, str, Optional[float]], None]] = None,
    cancel_event: Optional[threading.Event] = None,
    keep_alive: bool = False,
) -> SessionAnalysisResult:
    """
    Fully automated Google Colab Pro GPU pipeline:
      1. Verify Colab OAuth before allocating anything
      2. Provision requested GPU (A100/H100/L4/T4 with automatic fallback chain)
      3. Upload video + job bundle
      4. Stream remote CUDA execution (Whisper + CAM++ + SenseVoice + High-FPS Vision + Flagship VLM)
      5. Download complete results & micro-expression evidence crops
      6. Optionally run Stage-3 API report (if user chose use_stage3_api)
      7. Automatically back up report + crops (+ optional video) to Google Drive
      8. Always request release in finally, before optional cloud work.
    """
    cfg = settings or load_settings()
    colab_bin = find_colab_bin()
    if not colab_bin:
        raise RuntimeError("未安装 google-colab-cli，请运行: uv tool install google-colab-cli")

    def _check_cancel() -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError("用户已中止 Colab GPU 任务")

    def _report(pct: float, label: str, eta: Optional[float] = None) -> None:
        if progress_cb:
            progress_cb(pct, label, eta)

    # Pre-flight auth check
    _report(1.5, "正在校验 Google Colab Pro 授权与计算单元余额...")
    status = get_colab_status(cfg)
    if not status["authenticated"]:
        raise RuntimeError(
            "尚未完成 Google Colab 一次性登录授权！请在终端运行 `colab usage` 并完成浏览器 Google 登录授权后再试。"
        )
    bal_hint = status.get("usage_summary", "").replace("\n", " · ").strip()
    if bal_hint:
        _report(2.0, f"Colab Pro 授权有效（{bal_hint[:80]}）")

    _check_cancel()

    sdir = get_session_dir(session_id)
    file_size_mb = round(video_path.stat().st_size / (1024 * 1024), 2) if video_path.exists() else 0.0
    eff_fps = analysis_fps_override or max(15, cfg.analysis_fps)  # GPU easily handles 25-30 FPS!
    eff_colab_vlm = (colab_vlm_model_override or cfg.colab_vlm_model or "auto").strip()
    do_gdrive = cfg.gdrive_auto_backup if gdrive_backup_override is None else gdrive_backup_override

    # STEP 1 (BEFORE GPU ALLOCATION = ZERO CU COST!): Hardware-shrink huge videos on M3 Pro!
    upload_video_path, orig_w, orig_h, orig_fps = _prepare_colab_proxy_video(
        video_path, sdir, eff_fps, _report, cancel_event
    )

    _check_cancel()

    # STEP 2: Reuse existing warm GPU (if keep_alive) OR allocate high-tier GPU (NO T4 fallback!)
    desired_tier = (colab_gpu_tier_override or cfg.colab_gpu_tier or "A100").upper()
    if desired_tier == "T4":
        desired_tier = "A100"
    fallback_chain = _GPU_FALLBACK_CHAINS.get(desired_tier, ["A100"])

    reused_warm = False
    colab_name = ""
    allocated_tier = ""
    cleanup_lease = None
    allocation_uncertain = False
    last_err = ""

    # Always check if COLAB_POOL already holds a warm/hunted GPU first!
    COLAB_HUNTER.abort_prewarm()
    if COLAB_HUNTER.state == "hunting":
        COLAB_HUNTER.stop()
    if keep_alive or COLAB_POOL.session_name:
        COLAB_POOL.ensure_watchdog()
        warm = COLAB_POOL.get_reusable_warm_session(desired_tier)
        if warm is not None:
            w_name, w_tier, w_lease = warm
            _report(6.0, f"♻️ 检测到已就绪的 Colab {w_tier} 显卡 ({w_name})，正在校验连通性...")
            rc_st, _, _ = _run_colab(["status", "-s", w_name], timeout=12.0)
            if rc_st == 0:
                colab_name = w_name
                allocated_tier = w_tier
                cleanup_lease = w_lease
                reused_warm = True
                COLAB_POOL.mark_busy(colab_name, allocated_tier, cleanup_lease, session_id, title)
                _report(8.5, f"⚡ 直接复用已抢到/暖机 Colab {allocated_tier} GPU（跳过申请与环境重装！）")
            else:
                _report(6.2, f"⚠️ 先前暖机实例 {w_name} 已失效，正在清理并重新申请 {desired_tier}...")
                COLAB_POOL.release_gpu(reason="暖机实例已失效，自动清理", silent_if_offline=True)

    if not reused_warm:
        colab_name = f"affectlens_{session_id[:8]}_{uuid.uuid4().hex[:6]}"
        cleanup_lease = _reserve_cleanup(colab_name)
        if keep_alive:
            COLAB_POOL.mark_provisioning(session_id, title, desired_tier)

        with _ACTIVE_COLAB_LOCK:
            _ACTIVE_COLAB_SESSIONS.add(colab_name)

    vm_unhealthy = False
    try:
        if not reused_warm:
            for tier in fallback_chain:
                _check_cancel()
                _report(6.5, f"正在向 Google Colab Pro 申请 {tier} GPU 实例（绝不降级慢速 T4）...")
                attempts_args = [["new", "-s", colab_name, "--gpu", tier]]
                if cfg.colab_high_mem and tier in ("A100", "H100"):
                    attempts_args.insert(0, ["new", "-s", colab_name, "--gpu", tier, "--high-mem"])

                for a_idx, new_args in enumerate(attempts_args):
                    _check_cancel()
                    allocation_uncertain = True
                    rc, out, err = _run_colab(new_args, timeout=165.0)
                    if rc == 0:
                        allocated_tier = tier
                        break
                    last_err = (err or out).strip().splitlines()[-1] if (err or out).strip() else f"exit {rc}"
                    if rc == 124 or "timed out" in last_err.lower():
                        raise ColabGPUUnavailableError(
                            f"{tier} 申请超时，已停止继续申请，请核对 colab sessions 中是否有未命名实例"
                        )
                    if "allocation refused" in last_err.lower():
                        allocation_uncertain = False
                        last_err = "Colab 拒绝分配，可能已达并发、用量或当前资源限制"
                        if status.get("active_sessions"):
                            raise ColabGPUUnavailableError(f"{last_err}，请等待已有任务结束再重试")
                    elif "backend rejected accelerator" in last_err.lower():
                        allocation_uncertain = False
                    else:
                        raise ColabGPUUnavailableError(f"{tier} 分配结果未知，已停止继续申请。{last_err[:180]}")
                    if a_idx == 0 and len(attempts_args) > 1:
                        _report(7.0, f"{tier} High-RAM 暂不可用（{last_err[:70]}），改试标准 {tier}...")
                if allocated_tier:
                    break
                suffix = "，尝试下一档 GPU" if tier != fallback_chain[-1] else ""
                _report(7.5, f"⚠️ {tier} 申请失败（{last_err[:90]}）{suffix}")
                logger.warning("Colab GPU tier %s unavailable (%s); trying fallback...", tier, last_err[:120])

            if not allocated_tier:
                raise ColabGPUUnavailableError(f"无法申请 Google Colab GPU（尝试 {fallback_chain} 均无库存）: {last_err}")

            if keep_alive:
                COLAB_POOL.mark_busy(colab_name, allocated_tier, cleanup_lease, session_id, title)

        _check_cancel()
        _report(
            9.0,
            f"✅ {'已复用暖机' if reused_warm else '成功申请'} Colab {allocated_tier} GPU · 正在上传精简代码与任务配置...",
        )

        with tempfile.TemporaryDirectory(prefix="affectlens_colab_") as tmpd:
            local_in_tar = Path(tmpd) / "colab_input.tar.gz"
            local_out_tar = Path(tmpd) / "colab_output.tar.gz"
            job_config = {
                "session_id": session_id,
                "title": title,
                "video_filename": upload_video_path.name,
                "video_bytes": upload_video_path.stat().st_size,
                "analysis_fps": eff_fps,
                "confirmed_speakers": [g.model_dump() for g in confirmed_speakers] if confirmed_speakers else [],
                "expected_speaker_count": expected_speaker_count,
                "focus_context": focus_context,
                "colab_vlm_model": eff_colab_vlm,
                "whisper_model": cfg.whisper_model or "large-v3-turbo",
                "enable_funasr_ser": cfg.enable_funasr_ser,
                "enable_voiceprint_diarization": cfg.enable_voiceprint_diarization,
                "colab_ultimate_vision": cfg.colab_ultimate_vision,
                "neural_au_model": cfg.neural_au_model,
                "emotion_model": cfg.emotion_model,
                "enable_smirk_3d": cfg.enable_smirk_3d,
                "save_dense_face_mesh": cfg.save_dense_face_mesh,
            }
            _pack_code_and_config_bundle(local_in_tar, sdir, job_config)

            _check_cancel()
            rc_up, out_up, err_up = _run_colab(
                ["upload", "-s", colab_name, str(local_in_tar), "/content/colab_input.tar.gz"],
                timeout=120.0, **({"cancel_event": cancel_event} if cancel_event else {}),
            )
            if rc_up != 0:
                raise RuntimeError(f"上传代码包至 Colab 失败: {(err_up or out_up).strip()}")

            # Chunked upload of shrunk proxy video (12 MB slices with live speed & ETA!)
            _upload_file_chunked(
                colab_name,
                upload_video_path,
                allocated_tier,
                _report,
                cancel_event,
                chunk_mb=12,
            )

            _check_cancel()
            _report(20.5, f"视频已全部到达 {allocated_tier} GPU · 正在启动云端满血 CUDA 流水线...")
            worker_path = ROOT_DIR / "backend" / "core" / "colab_worker.py"
            proc = subprocess.Popen(
                [
                    colab_bin,
                    "exec",
                    "-s",
                    colab_name,
                    "--timeout",
                    "0",
                    "-f",
                    str(worker_path),
                ],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                env=_colab_env(),
            )

            prog_re = re.compile(r"\[PROGRESS:([0-9.]+)(?:\|([0-9.]+))?\]\s*(.+)")
            recent_logs: list[str] = []
            current_pct = 20.5
            last_download_update = 0.0
            checkpoint = Path(tmpd) / "checkpoint" / "base.tar.gz"
            checkpoint_ready = False
            worker_started = time.monotonic()

            def track_stage(pct, label, eta=None):
                nonlocal current_pct, checkpoint_ready
                current_pct = min(94.0, pct)
                _report(current_pct, label, eta)
                if 81.5 <= pct < 95 and not checkpoint_ready and eff_colab_vlm != "use_stage3_api":
                    checkpoint.parent.mkdir(exist_ok=True)
                    checkpoint.unlink(missing_ok=True)
                    try:
                        _download_result(colab_name, checkpoint, lambda *a: None, cancel_event, prefix="base_")
                        checkpoint_ready = True
                        _report(current_pct, "已在本机暂存语音、视觉结果和证据切片，继续等待 Qwen")
                    except (OSError, ValueError, RuntimeError) as exc:
                        logger.warning("Colab checkpoint unavailable: %s", exc)

            stream_interrupted = False
            try:
                assert proc.stdout is not None
                for raw_line in _worker_lines(proc, _check_cancel):
                    line = raw_line.strip()
                    if not line:
                        continue
                    logger.debug("Colab: %s", line[:1200])
                    recent_logs.append(line[:1500])
                    if len(recent_logs) > 40:
                        recent_logs.pop(0)
                    m = prog_re.search(line)
                    if m:
                        pct = float(m.group(1))
                        eta_s = float(m.group(2)) if m.group(2) else None
                        lbl = m.group(3).strip()
                        track_stage(pct, lbl, eta_s)
                    elif "Whisper CUDA transcribe completed" in line:
                        _report(current_pct, "Whisper CUDA 全片转写成功")
                    elif "CUDA Whisper failed" in line:
                        _report(current_pct, "CUDA Whisper 异常，已改用 CPU/int8 从头转写")
                    elif "[WARN]" in line or "WARNING:affectlens." in line:
                        _report(current_pct, "⚠️ " + line[:240])
                    elif "%|" in line and time.monotonic() - last_download_update > 10:
                        match = re.search(r"([^/\s]+\.(?:pt|bin|safetensors)):\s*(\d+)%", line)
                        if match:
                            _report(current_pct, f"正在下载模型 {match[1]} · {match[2]}%")
                            last_download_update = time.monotonic()
                rc_exec = proc.wait(timeout=30.0)
            except (TimeoutError, subprocess.TimeoutExpired) as exc:
                # A quiet/broken notebook connection does not imply that the
                # detached worker died. Enter the same recovery/checkpoint path
                # as a failing CLI and respect the original overall deadline.
                stream_interrupted = True
                rc_exec = 124
                logger.warning("Colab CLI stream timed out: %s", exc)
            finally:
                if proc.poll() is None:
                    proc.kill()
                proc.wait()

            try:
                if rc_exec != 0:
                    if (current_pct >= 31 or stream_interrupted
                            or any("connection was lost" in line.lower() for line in recent_logs)):
                        _report(current_pct, "Colab 长连接断开，正在恢复原任务进度...")
                        _recover_worker(colab_name, Path(tmpd), cancel_event, track_stage,
                                        timeout=8*3600 - (time.monotonic() - worker_started))
                    else:
                        clean_tail = " | ".join(re.sub(r"\x1b\[[0-9;]*m", "", l) for l in recent_logs[-14:])
                        raise RuntimeError(f"Colab GPU 远端执行失败 (code={rc_exec}): {clean_tail}")
                _check_cancel()
                _report(95.5, f"GPU 计算完成 · 正在从 Colab {allocated_tier} 回传分析结果与微表情切片...")
                _download_result(colab_name, local_out_tar, _report, cancel_event)
                _check_cancel()
            except (RuntimeError, TimeoutError) as exc:
                _check_cancel()
                if not checkpoint_ready:
                    raise
                logger.warning("Colab VLM or final transfer failed: %s", exc)
                _report(96.5, "Qwen 或最终传输中断，恢复本机已校验的语音和视觉结果")
                result = _receive_result(checkpoint, sdir)
                result.report.communication_insights.insert(0, "Qwen 或回传中断，已恢复完整转写、视觉和量化报告。")
                result.processing_stats["colab_checkpoint_recovered"] = True
            else:
                result = _receive_result(local_out_tar, sdir)
    except Exception:
        # Never leave a broken/crashed/OOM'd VM warm!
        vm_unhealthy = True
        raise
    finally:
        keep_vm_warm = (
            keep_alive
            and bool(allocated_tier)
            and not vm_unhealthy
            and not (cancel_event is not None and cancel_event.is_set())
        )
        if keep_vm_warm:
            COLAB_POOL.mark_job_finished_keep_warm()
        else:
            # Release immediately on single-shot mode, cancel, allocation failure, or unhealthy VM!
            try:
                if allocated_tier or allocation_uncertain:
                    released = stop_colab_session(colab_name, retries=3)
                else:
                    released = True
                    if colab_name:
                        (_PENDING_DIR / colab_name).unlink(missing_ok=True)
            finally:
                if cleanup_lease is not None:
                    try:
                        cleanup_lease.close()
                    except Exception:
                        pass
                if keep_alive:
                    if allocated_tier:
                        COLAB_POOL.clear_after_external_stop("任务中断/异常，已自动释放云端显卡")
                    else:
                        COLAB_POOL.mark_provisioning_aborted()
            if not released:
                raise RuntimeError(f"未能确认 GPU 释放，请立即检查 colab sessions 的实例列表，"
                                   f"执行 colab stop -s {colab_name}，若申请超时还需核对未命名实例")
            with _ACTIVE_COLAB_LOCK:
                _ACTIVE_COLAB_SESSIONS.discard(colab_name)

    _check_cancel()
    _report(
        97.0,
        f"⚡ Colab {allocated_tier} GPU 保持暖机待命（等待下一个排队任务或手动释放）"
        if keep_alive
        else f"已释放 Colab {allocated_tier} GPU",
    )
    result.filename = video_path.name
    if orig_w > 0 and orig_h > 0:
        result.width = orig_w
        result.height = orig_h
    if orig_fps > 1.0:
        result.fps = round(orig_fps, 2)

    # Optional Stage-3 external API refinement if user chose `use_stage3_api`
    if eff_colab_vlm == "use_stage3_api":
        eff_vlm = (vision_verify_override or cfg.vision_verify_mode or "local").strip()
        active_prov = (provider_override or cfg.llm_provider or "deepseek").strip()
        gpu_note = "Colab GPU 已切入暖机待命" if keep_alive else "Colab GPU 已释放"
        if eff_vlm != "local" and result.micro_expressions:
            _report(97.5, f"{gpu_note} · 正在调用云端视觉模型 ({eff_vlm}) 精核微表情...")
            verify_micro_expressions_with_cloud_vlm(
                settings=cfg,
                micro_expressions=result.micro_expressions,
                crops_dir=sdir / "crops",
                provider_hint=None if eff_vlm == "cloud_vlm" else eff_vlm,
            )
        _check_cancel()
        if active_prov != "heuristic":
            _report(98.5, f"{gpu_note} · 正在调用 {active_prov} 生成四层读心报告与实时思绪流...")
            monologue_stream = []
            result.report = generate_deep_report(
                settings=cfg,
                persons=result.persons,
                utterances=result.utterances,
                micro_expressions=result.micro_expressions,
                duration_sec=result.duration_sec,
                crops_dir=sdir / "crops",
                provider_override=active_prov,
                focus_context=focus_context,
                track_a_baselines=result.track_a_baselines,
                track_b_events=result.track_b_events,
                forensic_findings=result.forensic_findings,
                prompt_profile_id=cfg.active_prompt_profile_id,
                monologue_out=monologue_stream,
            )
            if monologue_stream:
                result.inner_monologue_stream = monologue_stream

    _check_cancel()
    result.processing_stats["colab_gpu_released"] = not keep_alive
    result.processing_stats["colab_gpu_kept_warm"] = bool(keep_alive)
    result.processing_stats["colab_gpu_reused"] = bool(reused_warm)
    save_result(result)

    # Optional automatic Google Drive cloud archive!
    if do_gdrive:
        _report(99.2, "正在自动备份分析报告与微表情证据到 Google 云盘...")
        try:
            saved_dir = backup_session_to_gdrive(session_id, result, cfg)
            if saved_dir:
                result.processing_stats["gdrive_backup_path"] = saved_dir
                save_result(result)
        except Exception as exc:
            logger.warning("Google Drive backup skipped: %s", exc)

    meta = SessionMetadata(
        session_id=session_id,
        title=result.title,
        source_type="video",
        filename=video_path.name,
        created_at=result.created_at,
        status="completed",
        progress=100.0,
        stage_label=(
            f"Colab {allocated_tier} 分析完成（显卡暖机待命中，用完请手动释放）"
            if keep_alive
            else "Colab GPU 分析完成（GPU 已释放）"
        ),
        duration_sec=result.duration_sec,
        person_count=len(result.persons),
        micro_expression_count=len(result.micro_expressions),
        overall_congruence_score=result.report.overall_congruence_score,
        provider=result.report.provider,
        file_size_mb=file_size_mb,
        eta_seconds=0.0,
        has_source_video=True,
    )
    save_metadata(meta)
    return result
