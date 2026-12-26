from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable, Optional

import httpx

from backend.config import MODELS_DIR

logger = logging.getLogger("affectlens.models")

MODEL_SPECS: dict[str, dict[str, str | list[str]]] = {
    "face_landmarker.task": {
        "urls": [
            "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        ],
        "desc": "MediaPipe Face Landmarker (478 3D landmarks + 52 ARKit Blendshapes + Pose Matrix)",
    },
    "face_detection_yunet_2023mar.onnx": {
        "urls": [
            "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
            "https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx",
        ],
        "desc": "OpenCV YuNet Multi-Face Detector (ONNX)",
    },
    "face_recognition_sface_2021dec.onnx": {
        "urls": [
            "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
            "https://huggingface.co/opencv/face_recognition_sface/resolve/main/face_recognition_sface_2021dec.onnx",
        ],
        "desc": "OpenCV SFace Identity Re-ID Recognizer (ONNX)",
    },
}

# Optional neural FACS AU (41-AU pixel-level OpenGraphAU) and CVPR 2024 3DMM (SMIRK) checkpoints.
# Hosted publicly on Google Drive (downloaded via gdown or direct drive.usercontent URL).
OPTIONAL_VISION_MODELS: dict[str, dict[str, str]] = {
    "opengraphau_swin_tiny_stage2.pth": {
        "gdrive_id": "1yRWnYY5BR_FDiquaKnzf_aCdkyjZM77E",
        "arch": "swin_tiny_stage2",
        "desc": "OpenGraphAU Swin-Tiny Stage2 (41 维像素级 FACS AU + 左右不对称肌肉 · 本机推荐)",
    },
    "opengraphau_resnet50_stage2.pth": {
        "gdrive_id": "1UMnpbj_YKlqHF1m0DHV0KYD3qmcOmeXp",
        "arch": "resnet50_stage2",
        "desc": "OpenGraphAU ResNet-50 Stage2 (41 维像素级 FACS AU · 轻量高速)",
    },
    "opengraphau_swin_base_stage1.pth": {
        "gdrive_id": "1nWwowmq4pQn1ACnSOOeyBy6-n0rmqTQ9",
        "arch": "swin_base_stage1",
        "desc": "OpenGraphAU Swin-Base Stage1 (41 维旗舰像素级 FACS AU · Colab A100 满配)",
    },
    "smirk_em1.pt": {
        "gdrive_id": "1T65uEd9dVLHgVw5KiUYL66NUee-MCzoE",
        "arch": "smirk_encoder",
        "desc": "SMIRK CVPR 2024 3D 表情重建编码器 (50 维 FLAME 表情 + 眼睑 + 下颌解耦参数)",
    },
}


def get_model_path(filename: str) -> Path:
    return MODELS_DIR / filename


def download_gdrive_model(
    filename: str,
    progress_cb: Optional[Callable[[str], None]] = None,
    min_bytes: int = 500_000,
) -> Path:
    """Download an optional neural vision checkpoint from Google Drive into MODELS_DIR."""
    spec = OPTIONAL_VISION_MODELS.get(filename)
    if not spec:
        raise ValueError(f"Unknown optional vision model: {filename}")
    dest = get_model_path(filename)
    if dest.exists() and dest.stat().st_size >= min_bytes:
        return dest

    gid = spec["gdrive_id"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".part")

    if progress_cb:
        progress_cb(f"正在下载高精度视觉模型 {filename}...")
    logger.info("Downloading %s (gdrive_id=%s) -> %s", filename, gid, dest)

    try:
        import gdown  # type: ignore

        out = gdown.download(id=gid, output=str(tmp_path), quiet=True, fuzzy=True)
        if out and tmp_path.exists() and tmp_path.stat().st_size >= min_bytes:
            tmp_path.replace(dest)
            logger.info("Saved %s (%d bytes)", filename, dest.stat().st_size)
            return dest
    except Exception as exc:
        logger.warning("gdown failed for %s (%s), trying direct usercontent fallback", filename, exc)
        tmp_path.unlink(missing_ok=True)

    # Direct drive.usercontent fallback (handles confirm=t for large public files)
    direct_urls = [
        f"https://drive.usercontent.google.com/download?id={gid}&export=download&confirm=t",
        f"https://drive.google.com/uc?export=download&confirm=t&id={gid}",
    ]
    return download_file(direct_urls, dest, progress_cb=progress_cb)


def get_optional_models_status() -> dict[str, bool]:
    return {
        name: get_model_path(name).exists() and get_model_path(name).stat().st_size >= 500_000
        for name in OPTIONAL_VISION_MODELS
    }


def download_file(
    urls: list[str],
    dest: Path,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Path:
    if dest.exists() and dest.stat().st_size > 10_000:
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".part")
    last_err: Optional[Exception] = None

    for url in urls:
        try:
            if progress_cb:
                progress_cb(f"正在下载模型 {dest.name}...")
            logger.info("Downloading %s from %s", dest.name, url)
            with httpx.stream("GET", url, follow_redirects=True, timeout=120.0) as resp:
                resp.raise_for_status()
                with tmp_path.open("wb") as f:
                    for chunk in resp.iter_bytes(chunk_size=1024 * 128):
                        f.write(chunk)
            if tmp_path.stat().st_size < 10_000:
                raise RuntimeError(f"Downloaded file {dest.name} is unexpectedly small")
            tmp_path.replace(dest)
            logger.info("Saved model %s (%d bytes)", dest.name, dest.stat().st_size)
            return dest
        except Exception as exc:
            last_err = exc
            logger.warning("Failed downloading %s from %s: %s", dest.name, url, exc)
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

    raise RuntimeError(f"Unable to download model {dest.name}: {last_err}")


def ensure_core_models(progress_cb: Optional[Callable[[str], None]] = None) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    for filename, spec in MODEL_SPECS.items():
        urls = spec["urls"]
        assert isinstance(urls, list)
        paths[filename] = download_file(urls, get_model_path(filename), progress_cb=progress_cb)
    return paths
