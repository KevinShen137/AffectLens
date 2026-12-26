"""
AffectLens Remote Google Colab GPU Worker
=========================================
Executed automatically on a Google Colab Pro GPU VM (T4 / L4 / A100 / H100)
via `colab exec -s <session> --timeout 0 -f backend/core/colab_worker.py`.

Pipeline executed on Colab CUDA GPU:
  1. Unpack /content/colab_input.tar.gz (video + AffectLens backend core + job_config.json)
  2. Install lightweight missing runtime deps with `uv pip` / `pip`
  3. Run Stage 1 (CUDA faster-whisper + CUDA FunASR SenseVoiceSmall + CAM++ voiceprint)
     & Stage 2 (CUDA EmotiEffLib + YuNet/SFace + MediaPipe 52 Blendshapes at high FPS)
  4. Free Stage 1/2 VRAM, then load flagship open-source VLM on CUDA GPU
     (Qwen2.5-VL-32B / Qwen2.5-VL-72B-AWQ / Qwen3-VL-8B / Qwen2.5-VL-7B auto-matched to VRAM)
     to perform BOTH:
       - Pass A: Visual micro-expression verification on top 8 apex face crops
       - Pass B: Deep psychological, subtext & credibility report generation
  5. Pack result.json + crops/ + audio_cache.json into /content/colab_output.tar.gz
"""
from __future__ import annotations

import ctypes
import gc
import hashlib
import importlib.util
import tempfile
from types import SimpleNamespace
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any


_STATUS = Path("/content/worker_status.json")


def _write_status(state, pct, label):
    tmp = _STATUS.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(state=state, pct=pct, label=label, updated=time.time())), encoding="utf-8")
    tmp.replace(_STATUS)


def emit_progress(pct: float, label: str, eta: float | None = None) -> None:
    if sys.argv[1:2] == ["--pipeline"]:
        _write_status("running", pct, label)
    if eta is not None and eta > 0:
        print(f"[PROGRESS:{pct:.1f}|{eta:.1f}] {label}", flush=True)
    else:
        print(f"[PROGRESS:{pct:.1f}] {label}", flush=True)


def _install(packages: list[str], *, target: Path | None = None) -> None:
    # Install into the same interpreter that will run the job, even on a venv VM.
    extra = ["--target", str(target)] if target else []
    pip = [sys.executable, "-m", "pip", "install", "-q", "--retries", "3"]
    if shutil.which("uv"):
        try:
            subprocess.run(["uv", "pip", "install", "--python", sys.executable, "-q",
                            *extra, *packages], check=True, timeout=600)
            return
        except (OSError, subprocess.SubprocessError):
            print("[WARN] uv install failed, retrying with pip", flush=True)
    subprocess.run([*pip, *extra, *packages], check=True, timeout=900)


_WARM_CACHE_DIR = Path("/content/affectlens_cache")
_DEPS_STAMP = _WARM_CACHE_DIR / "deps_ready.json"


def ensure_dependencies(need_vlm: bool) -> bool:
    if _DEPS_STAMP.is_file():
        try:
            stamp = json.loads(_DEPS_STAMP.read_text(encoding="utf-8"))
            if stamp.get("base") and (not need_vlm or stamp.get("vlm")):
                emit_progress(28.0, "♻️ 复用暖机 GPU 环境（0 秒跳过依赖重装与模型重下）...")
                return bool(stamp.get("vlm")) if need_vlm else False
        except (OSError, ValueError):
            pass

    emit_progress(25.0, "正在安装核心分析依赖并检查可选 GPU 组件（暖机后后续排队任务 0 秒复用）...")
    _install(["faster-whisper>=1.1,<2", "mediapipe>=0.10.21,<0.11",
              "onnxruntime>=1.19", "librosa>=0.10.2", "soundfile>=0.12",
              "pydantic>=2.9,<3", "python-dotenv>=1", "httpx>=0.27",
              "opencv-contrib-python>=4.10", "scipy", "pillow", "gdown>=5"])
    # The serialized EfficientNet predates timm 1.x's conv_s2d member.
    # EmotiEffLib declares timm==0.9.* for its torch extra (also supports SMIRK MobileNetV3!).
    for packages in (["emotiefflib>=1.1", "timm==0.9.16"], ["funasr>=1.2.6", "modelscope>=1.22"]):
        try:
            _install(packages)
        except (OSError, subprocess.SubprocessError) as exc:
            print(f"[WARN] Optional {packages} unavailable: {exc}", flush=True)
    vlm_ok = False
    if need_vlm:
        try:
            _install(["transformers>=4.57,<5", "accelerate>=1.0", "bitsandbytes>=0.46"])
            vlm_ok = True
        except (OSError, subprocess.SubprocessError) as exc:
            print(f"[WARN] VLM installation failed, retaining heuristic report: {exc}", flush=True)
            vlm_ok = False
    try:
        _WARM_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        _DEPS_STAMP.write_text(json.dumps({"base": True, "vlm": vlm_ok}), encoding="utf-8")
    except OSError:
        pass
    return vlm_ok


_CUDA_LIBS = ("libcublasLt.so.12", "libcublas.so.12", "libcudnn.so.9", "libcudnn_ops.so.9")


def _cuda_dirs(roots) -> list[Path]:
    return [p for root in roots for p in (Path(root) / "nvidia").glob("*/lib") if p.is_dir()]


def _preload_cuda(dirs: list[Path]):
    handles = []
    for name in _CUDA_LIBS:
        path = next((p / name for p in dirs if (p / name).is_file()), name)
        handles.append(ctypes.CDLL(str(path), mode=ctypes.RTLD_GLOBAL))
    return handles


def _cuda_get_whisper(key: str):
    import numpy as np
    from faster_whisper import WhisperModel

    model = WhisperModel(key or "large-v3-turbo", device="cuda", compute_type="float16")
    # No VAD: silence must reach encode. Consume the lazy generator too.
    segments, _ = model.transcribe(np.zeros(8000, dtype=np.float32), vad_filter=False,
                                   beam_size=1, word_timestamps=True)
    list(segments)
    return model


def _cuda_child(directory: Path, key: str) -> None:
    import numpy as np

    _handles = _preload_cuda(_cuda_dirs([directory / "runtime", *sys.path]))
    model = _cuda_get_whisper(key)
    segments, info = model.transcribe(np.load(directory / "audio.npy"), beam_size=3,
                                      vad_filter=True, word_timestamps=True,
                                      condition_on_previous_text=True)
    rows = [dict(start=s.start, end=s.end, text=s.text,
                 words=[dict(word=w.word, start=w.start, end=w.end) for w in s.words or []])
            for s in segments]
    print("[COLAB] Whisper CUDA transcribe completed", flush=True)
    (directory / "result.json").write_text(json.dumps([rows, info.language]), encoding="utf-8")


def transcribe_cuda(key: str, audio):
    import numpy as np

    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        persistent_rt = _WARM_CACHE_DIR / "cuda12_runtime"
        dirs = _cuda_dirs([persistent_rt, *sys.path])
        # Avoid replacing CUDA 13/PyTorch libraries in the notebook environment.
        if not all(any((d / lib).is_file() for d in dirs) for lib in _CUDA_LIBS):
            runtime = persistent_rt if _WARM_CACHE_DIR.parent.exists() else (directory / "runtime")
            runtime.mkdir(parents=True, exist_ok=True)
            _install(["nvidia-cublas-cu12", "nvidia-cudnn-cu12==9.*", "nvidia-cuda-runtime-cu12"],
                     target=runtime)
            dirs = _cuda_dirs([runtime]) + dirs
        env = os.environ.copy()
        env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, [*map(str, dirs), env.get("LD_LIBRARY_PATH")]))
        np.save(directory / "audio.npy", audio)
        subprocess.run([sys.executable, "-m", "backend.core.colab_worker", "--whisper", tmp, key],
                       env=env, cwd=Path(__file__).resolve().parents[2], check=True, timeout=5400)
        rows, language = json.loads((directory / "result.json").read_text(encoding="utf-8"),
                                    object_hook=lambda d: SimpleNamespace(**d))
        return rows, language or "zh"


def _prefetch_sensevoice() -> None:
    """Prime FunASR's official HF snapshot ahead of CPU-heavy audio work (cached across warm jobs)."""
    try:
        destination = (_WARM_CACHE_DIR / "sensevoice") if _WARM_CACHE_DIR.parent.exists() else (Path.cwd() / "sensevoice")
        if (destination / "model.pt").is_file() and (destination / "config.yaml").is_file():
            os.environ["AFFECTLENS_SENSEVOICE_HF"] = str(destination)
            print("[COLAB] Reusing cached SenseVoice HF snapshot", flush=True)
            return
        destination.mkdir(parents=True, exist_ok=True)
        subprocess.run([sys.executable, "-c",
                        f"from huggingface_hub import snapshot_download; "
                        f"snapshot_download('FunAudioLLM/SenseVoiceSmall', local_dir={str(destination)!r}, "
                        f"ignore_patterns=['*.onnx', '*.bin', '*.safetensors', 'examples/*'])"],
                       check=True, timeout=180)
        if not (destination / "model.pt").is_file() or not (destination / "config.yaml").is_file():
            raise FileNotFoundError("incomplete SenseVoice weights")
        os.environ["AFFECTLENS_SENSEVOICE_HF"] = str(destination)
        print("[COLAB] SenseVoice HF snapshot ready", flush=True)
    except (OSError, subprocess.SubprocessError):
        print("[WARN] SenseVoice HF mirror unavailable, using ModelScope", flush=True)


def detect_gpu() -> tuple[bool, str, float]:
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            name = str(props.name)
            vram_gb = round(props.total_memory / (1024 ** 3), 1)
            return True, name, vram_gb
    except Exception:
        pass
    return False, "CPU", 0.0


def pick_colab_vlm(requested: str, vram_gb: float) -> tuple[str, str]:
    """Returns (hf_model_id, precision_mode: 'bf16' | '4bit' | 'awq')."""
    req = (requested or "auto").strip()
    if req == "auto":
        if vram_gb >= 72.0:
            return "Qwen/Qwen2.5-VL-32B-Instruct", "bf16"
        if vram_gb >= 36.0:
            return "Qwen/Qwen2.5-VL-32B-Instruct", "4bit"
        if vram_gb >= 20.0:
            return "Qwen/Qwen2.5-VL-7B-Instruct", "bf16"
        return "Qwen/Qwen2.5-VL-7B-Instruct", "4bit"

    low = req.lower()
    if "awq" in low or "gptq" in low:
        return req, "awq"
    if "72b" in low:
        return req, "4bit" if vram_gb < 140 else "bf16"
    if "32b" in low:
        return req, "bf16" if vram_gb >= 72.0 else "4bit"
    return req, "bf16" if vram_gb >= 20.0 else "4bit"


def _load_vlm_inference(model_id, precision):
    import torch
    from PIL import Image
    from transformers import AutoProcessor

    # Load model cleanly across transformers versions (Qwen2.5-VL / Qwen3-VL / generic ImageTextToText)
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 and torch.cuda.is_bf16_supported() else torch.float16
    load_kwargs: dict[str, Any] = {
        "device_map": {"": 0},
        "trust_remote_code": False,
        "dtype": dtype,
    }
    if precision == "4bit":
        from transformers import BitsAndBytesConfig

        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
    elif precision == "awq":
        load_kwargs["dtype"] = torch.float16

    from transformers import AutoModelForImageTextToText

    model = AutoModelForImageTextToText.from_pretrained(model_id, **load_kwargs).eval()
    processor = AutoProcessor.from_pretrained(
        model_id,
        trust_remote_code=False,
        min_pixels=64 * 28 * 28,
        max_pixels=256 * 28 * 28,
    )

    def _infer(prompt_text: str, image_paths: list[Path], max_new_tokens: int = 1800) -> str:
        content: list[dict[str, Any]] = []
        pil_images: list[Image.Image] = []
        for p in image_paths:
            if p.exists():
                im = Image.open(p).convert("RGB")
                pil_images.append(im)
                content.append({"type": "image", "image": im})
        content.append({"type": "text", "text": prompt_text})
        messages = [{"role": "user", "content": content}]
        text_prompt = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = processor(
            text=[text_prompt],
            images=pil_images if pil_images else None,
            padding=True,
            return_tensors="pt",
        )
        if inputs["input_ids"].shape[1] + max_new_tokens > 16384:
            raise ValueError("VLM 上下文超出显存保护预算")
        inputs = inputs.to(model.device)
        with torch.inference_mode():
            gen_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )
        in_len = inputs["input_ids"].shape[1]
        out_ids = gen_ids[:, in_len:]
        return processor.batch_decode(out_ids, skip_special_tokens=True)[0]

    return _infer


def _review_crops(infer, result_obj, crops_dir, label):
    # Bind each answer to the image in code. A small VLM can omit or invent
    # identifiers when asked to return eight entries in a single JSON object.
    ranked = sorted(result_obj.micro_expressions, key=lambda m: m.peak_z_score, reverse=True)
    targets = [m for m in ranked if m.apex_crop and (crops_dir / m.apex_crop).is_file()][:8]
    reviewed = 0
    for i, m in enumerate(targets):
        emit_progress(87 + 3*i/len(targets), f"正在逐张核验微表情切片 {i+1}/{len(targets)}")
        try:
            text = infer(
                "仅描述图中实际可见的眉眼和口部动作，说明可能受说话或遮挡影响的部位。"
                "不判断内心意图、真假或动作持续时间。看不清请明确说明。只输出一句简短中文，不超过60字。",
                [crops_dir / m.apex_crop], max_new_tokens=100,
            ).strip()
            if text:
                m.cloud_vlm_note = f"[{label}] {text[:180]}"
                reviewed += 1
        except Exception as exc:
            print(f"[WARN] Crop {m.id} skipped: {exc}", flush=True)
            if "out of memory" in str(exc).lower():
                break
    result_obj.processing_stats.update(colab_vlm_reviewed=reviewed, colab_vlm_targets=len(targets))
    if reviewed < len(targets):
        print(f"[WARN] VLM reviewed {reviewed}/{len(targets)} crops", flush=True)


def run_gpu_vlm_passes(
    model_id: str,
    precision: str,
    gpu_name: str,
    result_obj: Any,
    crops_dir: Path,
    focus_context: str,
) -> None:
    import torch
    from backend.core.llm_reasoner import (
        _build_llm_prompt,
        _extract_json_block,
        _merge_llm_json_into_report,
        _select_keyframe_paths,
    )

    short_model = model_id.split("/")[-1]
    gpu_short = gpu_name.replace("NVIDIA ", "").replace("Tesla ", "")
    emit_progress(82.0, f"正在 {gpu_short} GPU 上加载开源满血 VLM ({short_model} · {precision})...")

    _infer = _load_vlm_inference(model_id, precision)
    _review_crops(_infer, result_obj, crops_dir, f"Colab {gpu_short} · {short_model}")

    gc.collect()
    torch.cuda.empty_cache()
    # Pass B: Full Deep Psychological, Subtext & Credibility Report
    emit_progress(91.0, f"正在用 {short_model} 生成心理状态、潜台词与可信度深度报告...")
    report_prompt = _build_llm_prompt(
        result_obj.persons,
        result_obj.utterances,
        result_obj.micro_expressions,
        result_obj.duration_sec,
        focus_context,
    )
    key_imgs = _select_keyframe_paths(result_obj.micro_expressions, crops_dir, max_images=6)
    try:
        raw_r = None
        try:
            raw_r = _infer(report_prompt, key_imgs, max_new_tokens=2200)
        except (torch.cuda.OutOfMemoryError, ValueError) as exc:
            print(f"[WARN] Retrying smaller text-only report: {exc}", flush=True)
        if raw_r is None:
            gc.collect()
            torch.cuda.empty_cache()
            short_prompt = _build_llm_prompt(result_obj.persons, result_obj.utterances,
                result_obj.micro_expressions, result_obj.duration_sec, focus_context, budget=16)
            raw_r = _infer(short_prompt, [], max_new_tokens=1600)
        parsed_r = _extract_json_block(raw_r)
        result_obj.report = _merge_llm_json_into_report(
            result_obj.report,
            parsed_r,
            provider="colab_gpu",
            model_name=f"Colab {gpu_short} · {short_model}",
            utterances=result_obj.utterances,
        )
    except Exception as exc:
        print(f"[WARN] Pass B VLM deep report failed ({exc}); keeping heuristic fallback.", flush=True)
        result_obj.report.communication_insights.insert(
            0,
            f"注：Colab GPU VLM（{short_model}）生成或解析异常（{exc}），已保留完整高精度多模态量化报告。",
        )



PART_BYTES = 8 * 1024 * 1024


def safe_extract(archive: Path, dest: Path, *, output: bool) -> None:
    """Only regular files in the protocol allowlist, into an empty staging directory."""
    pattern = (r"(?:analysis\.json|audio_cache\.json|face_mesh\.json\.gz|crops/[\w.-]+\.(?:jpg|jpeg|png))"
               if output else r"(?:job/(?:job_config|discovery_clusters)\.json|backend/(?:core/)?\w+\.py)")
    total = 0
    seen = set()
    with tarfile.open(archive, "r|gz") as tf:
        for member in tf:
            total += member.size
            if (not member.isfile() or member.issparse() or member.name in seen
                    or not re.fullmatch(pattern, member.name) or member.size < 0
                    or len(seen) >= 50000 or total > (2**31 if output else 64 * 1024**2)):
                raise ValueError(f"拒绝不安全或过大的归档成员 {member.name!r}")
            seen.add(member.name)
            target = dest / member.name
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.resolve().is_relative_to(dest.resolve()):
                raise ValueError("归档成员越界")
            with tf.extractfile(member) as src, target.open("xb") as dst:
                shutil.copyfileobj(src, dst, 1024**2)


def split_output(archive: Path, prefix: str = "") -> None:
    parts = []
    with archive.open("rb") as src:
        while chunk := src.read(PART_BYTES):
            (archive.parent / f"{prefix}result_{len(parts):04d}.bin").write_bytes(chunk)
            parts.append([len(chunk), hashlib.sha256(chunk).hexdigest()])
    (archive.parent / f"{prefix}result_manifest.json").write_text(json.dumps(parts), encoding="utf-8")


def assemble_video(root: Path, target: Path, size: int) -> None:
    parts = sorted(root.glob("video_part_*.bin"))
    with target.open("xb") as dst:
        for i, part in enumerate(parts):
            if part.name != f"video_part_{i:04d}.bin" or part.is_symlink():
                raise ValueError("视频分片缺失或顺序错误")
            with part.open("rb") as src:
                shutil.copyfileobj(src, dst, 1024**2)
    if not parts or target.stat().st_size != size:
        raise ValueError("上传视频长度校验失败")
    for part in parts:
        part.unlink()


def main() -> None:
    if os.getenv("AFFECTLENS_PREWARM_ONLY") == "1":
        prewarm_environment()
        return
    content_root = Path("/content")
    # Clean per-job artifacts from prior queued jobs on this warm VM while keeping model/pip caches!
    for pattern in ("result_*.bin", "result_manifest.json", "base_*", "colab_output.tar.gz", "worker_status.json"):
        for stale in content_root.glob(pattern):
            try:
                stale.unlink(missing_ok=True)
            except OSError:
                pass

    work_root = content_root / "affectlens_work"
    work_root.mkdir(parents=True, exist_ok=True)
    for sub in ("job", "backend", "data/sessions"):
        sp = work_root / sub
        if sp.exists():
            shutil.rmtree(sp, ignore_errors=True)

    input_tar = content_root / "colab_input.tar.gz"
    if not input_tar.exists():
        raise FileNotFoundError("Missing /content/colab_input.tar.gz on Colab VM")

    emit_progress(21.0, "正在 Colab 云端解压任务包与拼装视频分片...")
    safe_extract(input_tar, work_root, output=False)
    job_dir = work_root / "job"
    cfg_raw = json.loads((job_dir / "job_config.json").read_text(encoding="utf-8"))
    ext = Path(cfg_raw["video_filename"]).suffix.lower()
    if ext not in {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}:
        raise ValueError("视频文件类型错误")
    assemble_video(input_tar.parent, job_dir / f"source{ext}", cfg_raw["video_bytes"])

    # colab exec runs in a notebook kernel. A fresh interpreter sees the newly
    # installed packages, even when the kernel already imported torch/numpy.
    ready = ensure_dependencies(cfg_raw.get("colab_vlm_model") != "use_stage3_api")
    # The notebook WebSocket can disappear mid-job. The worker must never
    # inherit its stdout pipe, otherwise the next print can terminate the job.
    logfile = Path("/content/worker.log")
    with logfile.open("wb") as output:
        proc = subprocess.Popen([sys.executable, "-u", "-m", "backend.core.colab_worker",
                                 "--pipeline", str(int(ready))], cwd=work_root,
                                stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
                                start_new_session=True)
    with logfile.open(encoding="utf-8", errors="replace") as log:
        while True:
            lines = log.read()
            if lines:
                print(lines, end="", flush=True)
            if proc.poll() is not None:
                print(log.read(), end="", flush=True)
                break
            time.sleep(0.5)
    if proc.returncode:
        _write_status("failed", 0, f"分析子进程退出 ({proc.returncode})")
        raise RuntimeError(f"Colab 分析子进程退出 ({proc.returncode})")


def _pack_output(sdir: Path, prefix=""):
    out_tar = Path("/content") / f"{prefix}colab_output.tar.gz"
    with tarfile.open(out_tar, "w:gz") as tf:
        for fname in ("analysis.json", "audio_cache.json", "face_mesh.json.gz"):
            fpath = sdir / fname
            if fpath.is_file():
                tf.add(fpath, arcname=fname)
        for cf in (sdir / "crops").glob("*"):
            if cf.is_file():
                tf.add(cf, arcname=f"crops/{cf.name}")
    split_output(out_tar, prefix)
    return out_tar.stat().st_size


def prewarm_environment() -> None:
    """Pre-install deps & warm-cache flagship OpenGraphAU Swin-Base + SMIRK 3D on an idle A100."""
    _WARM_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    os.environ["AFFECTLENS_MODELS_DIR"] = str(_WARM_CACHE_DIR / "models")
    ensure_dependencies(need_vlm=True)
    has_cuda, gpu_name, vram_gb = detect_gpu()
    print(f"[PREWARM] GPU={gpu_name} ({vram_gb}GB) CUDA={has_cuda}", flush=True)
    # Pre-fetch OpenGraphAU Swin-Base + SMIRK 3D + EmotiEffLib B2/MobileViT directly into warm cache
    models_dir = _WARM_CACHE_DIR / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    try:
        import gdown
        for fname, gid in (
            ("opengraphau_swin_base_stage1.pth", "1nWwowmq4pQn1ACnSOOeyBy6-n0rmqTQ9"),
            ("smirk_em1.pt", "1T65uEd9dVLHgVw5KiUYL66NUee-MCzoE"),
        ):
            dest = models_dir / fname
            if not dest.exists() or dest.stat().st_size < 500_000:
                print(f"[PREWARM] Downloading {fname}...", flush=True)
                gdown.download(id=gid, output=str(dest), quiet=True, fuzzy=True)
    except Exception as exc:
        print(f"[PREWARM_WARN] Flagship vision prefetch skipped: {exc}", flush=True)
    _prefetch_sensevoice()
    print("[PREWARM_DONE] Colab A100 warm cache ready!", flush=True)


def run_pipeline(vlm_ready: bool) -> None:
    t0 = time.perf_counter()
    work_root = Path.cwd()
    job_dir = work_root / "job"
    cfg_raw = json.loads((job_dir / "job_config.json").read_text(encoding="utf-8"))
    import logging
    logging.basicConfig(level=logging.WARNING)
    logging.getLogger("affectlens").setLevel(logging.INFO)
    colab_vlm_req = str(cfg_raw.get("colab_vlm_model", "auto"))
    need_vlm = colab_vlm_req != "use_stage3_api"

    has_cuda, gpu_name, vram_gb = detect_gpu()
    print(f"[COLAB_HW] cuda={has_cuda} gpu={gpu_name} vram={vram_gb}GB", flush=True)
    vlm_ready = vlm_ready and has_cuda
    # Persist downloaded OpenGraphAU Swin-Base + SMIRK 3D + MediaPipe models across queued warm jobs!
    if _WARM_CACHE_DIR.parent.exists():
        warm_models = _WARM_CACHE_DIR / "models"
        warm_models.mkdir(parents=True, exist_ok=True)
        os.environ["AFFECTLENS_MODELS_DIR"] = str(warm_models)
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
    if cfg_raw.get("enable_funasr_ser", True):
        import threading
        threading.Thread(target=_prefetch_sensevoice, daemon=True).start()

    import cv2
    cv2.setNumThreads(max(1, min(2, os.cpu_count() or 1)))
    from backend.config import RuntimeSettings
    from backend.core.audio_analyzer import AudioAnalyzer
    from backend.core.model_manager import ensure_core_models
    from backend.core.pipeline import get_session_dir, run_video_pipeline, save_result
    from backend.schemas import ConfirmedSpeakerGroup

    emit_progress(31.0, f"GPU 依赖已就绪 ({gpu_name} {vram_gb}GB) · 正在高速拉取人脸/情绪基础模型...")
    ensure_core_models()

    if has_cuda:
        os.environ["AFFECTLENS_CUDA_WHISPER"] = "1"
        os.environ["AFFECTLENS_CUDA_AUDIO"] = "1"

    session_id = str(cfg_raw["session_id"])
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", session_id):
        raise ValueError("无效会话 ID")
    title = str(cfg_raw.get("title", "Video Analysis"))
    analysis_fps = int(cfg_raw.get("analysis_fps", 25))
    focus_context = str(cfg_raw.get("focus_context", ""))
    expected_speakers = cfg_raw.get("expected_speaker_count")

    # Copy video + discovery_clusters.json into local session dir on Colab
    sdir = get_session_dir(session_id)
    video_candidates = list(job_dir.glob("source.*")) or [
        p for p in job_dir.iterdir() if p.suffix.lower() in {".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v"}
    ]
    if not video_candidates:
        raise FileNotFoundError(f"Missing source video in job bundle (files={list(job_dir.iterdir())})")
    video_path = sdir / video_candidates[0].name
    video_candidates[0].replace(video_path)

    disc_file = job_dir / "discovery_clusters.json"
    if disc_file.exists():
        shutil.copy2(disc_file, sdir / "discovery_clusters.json")

    confirmed_groups = [
        ConfirmedSpeakerGroup(**g) for g in (cfg_raw.get("confirmed_speakers") or [])
    ] or None

    ultimate_vision = bool(cfg_raw.get("colab_ultimate_vision", True)) and has_cuda
    colab_neural_au = (
        "swin_base_stage1"
        if (ultimate_vision and vram_gb >= 16.0)
        else str(cfg_raw.get("neural_au_model", "swin_tiny_stage2"))
    )
    colab_smirk = bool(ultimate_vision or cfg_raw.get("enable_smirk_3d", False))
    colab_emotion = str(cfg_raw.get("emotion_model", "enet_b2_hybrid"))

    if ultimate_vision:
        emit_progress(
            32.0,
            f"正在为 {gpu_name} ({vram_gb}GB) 预备发烧满配视觉模型：OpenGraphAU ({colab_neural_au} · 41-AU) + SMIRK CVPR2024 3D 表情...",
        )

    runtime_cfg = RuntimeSettings(
        asr_provider="local",  # Run CUDA Whisper + CUDA CAM++ + CUDA SenseVoice right on Colab GPU!
        vision_verify_mode="local",  # Handled in Pass A on Colab GPU VLM!
        llm_provider="heuristic",  # Upgraded in Pass B on Colab GPU VLM!
        whisper_model=str(cfg_raw.get("whisper_model", "large-v3-turbo")),
        analysis_fps=analysis_fps,
        enable_funasr_ser=bool(cfg_raw.get("enable_funasr_ser", True)),
        enable_voiceprint_diarization=bool(cfg_raw.get("enable_voiceprint_diarization", True)),
        neural_au_model=colab_neural_au,  # type: ignore[arg-type]
        emotion_model=colab_emotion,      # type: ignore[arg-type]
        enable_smirk_3d=colab_smirk,
        save_dense_face_mesh=bool(cfg_raw.get("save_dense_face_mesh", True)),
    )

    def _cb(pct: float, label: str, eta: Any) -> None:
        # Map pipeline 0..100 -> 33..81
        mapped = 33.0 + (min(100.0, max(0.0, pct)) / 100.0) * 48.0
        eta_val = float(eta) if isinstance(eta, (int, float)) and eta > 0 else None
        emit_progress(mapped, f"[Colab {gpu_name.split()[-1]}] {label}", eta_val)

    result = run_video_pipeline(
        session_id=session_id,
        video_path=video_path,
        title=title,
        settings=runtime_cfg,
        provider_override="heuristic",
        asr_provider_override="local",
        vision_verify_override="local",
        analysis_fps_override=analysis_fps,
        confirmed_speakers=confirmed_groups,
        expected_speaker_count=expected_speakers,
        focus_context=focus_context,
        progress_cb=_cb,
    )

    # Free Stage 1/2 GPU memory before loading flagship VLM
    AudioAnalyzer._whisper_cache.clear()
    AudioAnalyzer._funasr_model = None
    AudioAnalyzer._campp_model = None
    gc.collect()
    if has_cuda:
        import torch

        torch.cuda.empty_cache()

    selected_vlm_label = "use_stage3_api"
    if need_vlm and not vlm_ready:
        selected_vlm_label = "heuristic"
        result.report.communication_insights.insert(0, "GPU 或 VLM 依赖不可用，已保留量化报告。")
    if vlm_ready:
        # Preserve analysis even if loading a multi-GB VLM exhausts host RAM.
        result.processing_stats.update(compute_target="colab", colab_gpu=f"{gpu_name} ({vram_gb}GB)",
                                       colab_vlm_succeeded=False, colab_vlm="heuristic")
        save_result(result)
        _pack_output(sdir, "base_")
        emit_progress(81.5, "阶段结果已就绪，开始保护转写与人脸切片")
        free_gb = torch.cuda.mem_get_info()[0] / 1024**3
        vlm_id, prec = pick_colab_vlm(colab_vlm_req, min(vram_gb, free_gb))
        if ("72b" in vlm_id.lower() and free_gb < 48) or ("32b" in vlm_id.lower() and free_gb < 24):
            print("[WARN] Insufficient free VRAM for requested model, selecting smaller model", flush=True)
            vlm_id, prec = pick_colab_vlm("auto", free_gb)
        if prec == "awq" and not importlib.util.find_spec("awq"):
            print("[WARN] AWQ backend unavailable, selecting a supported model", flush=True)
            vlm_id, prec = pick_colab_vlm("auto", free_gb)
        selected_vlm_label = f"{vlm_id} ({prec})"
        try:
            if free_gb < 8:
                raise RuntimeError("剩余显存不足 8 GiB")
            run_gpu_vlm_passes(
                model_id=vlm_id,
                precision=prec,
                gpu_name=gpu_name,
                result_obj=result,
                crops_dir=sdir / "crops",
                focus_context=focus_context,
            )
        except Exception as exc:
            print(f"[WARN] Colab GPU VLM stage skipped ({exc}); preserving all extracted data.", flush=True)
            result.report.communication_insights.insert(
                0,
                f"注：Colab GPU 开源 VLM（{vlm_id}）加载异常（{exc}），已保留完整高帧率视觉与微表情量化结果，可在报告页一键改用云端 API 秒级重新生成深度解读。",
            )

    if has_cuda:
        gc.collect()
        torch.cuda.empty_cache()
    result.processing_stats.update(
        {
            "compute_target": "colab",
            "colab_gpu": f"{gpu_name} ({vram_gb}GB)",
            "colab_vlm": selected_vlm_label,
            "colab_vlm_succeeded": result.report.provider == "colab_gpu",
            "colab_elapsed_sec": round(time.perf_counter() - t0, 2),
        }
    )
    save_result(result)

    # Pack outputs (analysis.json, audio_cache.json, crops/) for fast download back to Mac
    emit_progress(95.0, "正在打包分析结果与微表情三帧切片回传本机...")
    size = _pack_output(sdir)
    _write_status("done", 95, "结果包已就绪")
    print(f"[COLAB_DONE] output_bytes={size}", flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--whisper"]:
        _cuda_child(Path(sys.argv[2]), sys.argv[3])
    elif sys.argv[1:2] == ["--prewarm"]:
        prewarm_environment()
    elif sys.argv[1:2] == ["--pipeline"]:
        try:
            run_pipeline(bool(int(sys.argv[2])))
        except BaseException as exc:
            _write_status("failed", 0, f"{type(exc).__name__}: {str(exc)[:240]}")
            raise
    else:
        main()
