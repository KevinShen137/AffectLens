from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist

from backend.core.model_manager import ensure_core_models
from backend.core.visual_analyzer import crop_face_with_margin
from backend.schemas import (
    BBox,
    ConfirmedSpeakerGroup,
    DiscoveredFaceCluster,
    SpeakerDiscoveryResult,
)

logger = logging.getLogger("affectlens.discovery")


@dataclass
class ConfirmedSpeakerPrototype:
    person_id: str
    display_name: str
    embeddings: np.ndarray  # shape (K, 128), L2-normalized
    anchor_bbox: BBox
    lock_spatial_zone: bool = True


def _spatial_hint(cx: float, cy: float) -> str:
    horiz = "画面左侧" if cx < 0.42 else ("画面右侧" if cx > 0.58 else "画面居中")
    vert = "偏上" if cy < 0.35 else ("偏下" if cy > 0.68 else "")
    return f"{horiz}{vert}"


def discover_speakers_in_video(
    session_id: str,
    video_path: Path,
    session_dir: Path,
    title: str,
    num_samples: int = 28,
) -> SpeakerDiscoveryResult:
    """
    Fast (~3-5s) video sampling to discover candidate speakers before full analysis.
    Combines SFace embeddings with spatial-zone proximity so split-screen / interview
    speakers cluster cleanly, then persists cluster prototypes for user confirmation.
    """
    paths = ensure_core_models()
    yunet_path = str(paths["face_detection_yunet_2023mar.onnx"])
    sface_path = str(paths["face_recognition_sface_2021dec.onnx"])

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频文件: {video_path.name}")

    native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    if native_fps <= 1.0 or native_fps > 120.0:
        native_fps = 25.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    duration_sec = round(frame_count / native_fps, 2) if frame_count > 0 else 0.0
    file_size_mb = round(video_path.stat().st_size / (1024 * 1024), 2) if video_path.exists() else 0.0

    det_max_w = 960
    if width > det_max_w:
        scale = det_max_w / float(width)
        det_w = det_max_w
        det_h = max(64, int(round(height * scale)))
        inv_sx = width / float(det_w)
        inv_sy = height / float(det_h)
    else:
        det_w, det_h = max(64, width), max(64, height)
        inv_sx, inv_sy = 1.0, 1.0

    detector = cv2.FaceDetectorYN.create(
        yunet_path, "", (det_w, det_h), score_threshold=0.70, nms_threshold=0.3, top_k=12
    )
    recognizer = cv2.FaceRecognizerSF.create(sface_path, "")

    sample_indices = (
        np.linspace(0, max(0, frame_count - 1), num=min(num_samples, max(1, frame_count)), dtype=int).tolist()
        if frame_count > 0
        else list(range(0, 200, 10))
    )

    samples: list[dict] = []
    best_overview_frame: Optional[np.ndarray] = None
    best_overview_faces: list[tuple[tuple[int, int, int, int], np.ndarray]] = []

    try:
        for fidx in sample_indices:
            if frame_count > 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(fidx))
            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None:
                continue

            det_in = (
                cv2.resize(frame_bgr, (det_w, det_h), interpolation=cv2.INTER_AREA)
                if (det_w, det_h) != (width, height)
                else frame_bgr
            )
            _, raw_faces = detector.detect(det_in)
            if raw_faces is None or len(raw_faces) == 0:
                continue

            frame_faces_here: list[tuple[tuple[int, int, int, int], np.ndarray]] = []
            for raw_row in raw_faces:
                row = np.array(raw_row, dtype=np.float32, copy=True)
                row[0] *= inv_sx
                row[1] *= inv_sy
                row[2] *= inv_sx
                row[3] *= inv_sy
                for k in range(4, 14, 2):
                    row[k] *= inv_sx
                    row[k + 1] *= inv_sy

                fx, fy, fw, fh, score = float(row[0]), float(row[1]), float(row[2]), float(row[3]), float(row[14])
                # Ignore tiny UI/comment avatars (< 4.5% of shorter side or < 44px)
                if fw < max(44.0, min(width, height) * 0.05) or fh < max(44.0, min(width, height) * 0.05):
                    continue
                x1, y1 = max(0, int(round(fx))), max(0, int(round(fy)))
                x2, y2 = min(width - 1, int(round(fx + fw))), min(height - 1, int(round(fy + fh)))
                if x2 - x1 < 40 or y2 - y1 < 40:
                    continue
                try:
                    aligned = recognizer.alignCrop(frame_bgr, row)
                    emb = recognizer.feature(aligned).reshape(-1).astype(np.float32)
                    norm = float(np.linalg.norm(emb))
                    if norm < 1e-8:
                        continue
                    emb = emb / norm
                except Exception:
                    continue

                crop_bgr, _ = crop_face_with_margin(frame_bgr, (x1, y1, x2, y2), margin_ratio=0.25)
                gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY) if crop_bgr.size > 0 else np.zeros((8, 8), np.uint8)
                sharp = min(1.0, float(cv2.Laplacian(gray, cv2.CV_64F).var()) / 150.0)
                area_norm = ((x2 - x1) * (y2 - y1)) / float(max(1, width * height))
                quality = round(0.50 * score + 0.30 * sharp + 0.20 * min(1.0, area_norm * 25.0), 3)

                bbox_norm = BBox(
                    x1=round(x1 / max(1, width), 4),
                    y1=round(y1 / max(1, height), 4),
                    x2=round(x2 / max(1, width), 4),
                    y2=round(y2 / max(1, height), 4),
                )
                samples.append(
                    {
                        "emb": emb,
                        "bbox": bbox_norm,
                        "bbox_px": (x1, y1, x2, y2),
                        "quality": quality,
                        "crop_bgr": crop_bgr,
                    }
                )
                frame_faces_here.append(((x1, y1, x2, y2), emb))

            if len(frame_faces_here) > len(best_overview_faces):
                best_overview_faces = frame_faces_here
                best_overview_frame = frame_bgr.copy()
    finally:
        cap.release()

    crops_dir = session_dir / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)

    if not samples:
        return SpeakerDiscoveryResult(
            session_id=session_id,
            title=title,
            width=width,
            height=height,
            duration_sec=duration_sec,
            fps=round(native_fps, 2),
            file_size_mb=file_size_mb,
            suggested_speaker_count=0,
            clusters=[],
        )

    # Cluster samples using joint SFace cosine distance + soft spatial center distance
    # This cleanly merges tilted/laughing angles of the same person in split-screen livestreams!
    n = len(samples)
    if n == 1:
        labels = np.array([1])
    else:
        embs = np.stack([s["emb"] for s in samples], axis=0)
        centers = np.array(
            [[0.5 * (s["bbox"].x1 + s["bbox"].x2), 0.5 * (s["bbox"].y1 + s["bbox"].y2)] for s in samples],
            dtype=np.float64,
        )
        # Pairwise cosine distance in [0, 2], spatial Euclidean distance in [0, 1.4]
        cos_d = pdist(embs, metric="cosine")
        spa_d = pdist(centers, metric="euclidean")
        # Joint distance: strong appearance weight + spatial anchor bonus when faces stay in distinct zones
        joint_d = 0.72 * cos_d + 0.28 * np.minimum(1.0, spa_d * 1.4)
        Z = linkage(joint_d, method="average")
        labels = fcluster(Z, t=0.52, criterion="distance")

    grouped: dict[int, list[dict]] = {}
    for s, lbl in zip(samples, labels):
        grouped.setdefault(int(lbl), []).append(s)

    # Sort clusters by sample count * quality descending, cap at 8 candidate clusters
    sorted_groups = sorted(
        grouped.values(),
        key=lambda g: len(g) * float(np.mean([x["quality"] for x in g])),
        reverse=True,
    )[:8]

    clusters_out: list[DiscoveredFaceCluster] = []
    cluster_store: dict[str, dict] = {}

    for idx, grp in enumerate(sorted_groups, start=1):
        cid = f"C{idx}"
        grp.sort(key=lambda x: x["quality"], reverse=True)
        avg_bbox = BBox(
            x1=round(float(np.mean([x["bbox"].x1 for x in grp])), 4),
            y1=round(float(np.mean([x["bbox"].y1 for x in grp])), 4),
            x2=round(float(np.mean([x["bbox"].x2 for x in grp])), 4),
            y2=round(float(np.mean([x["bbox"].y2 for x in grp])), 4),
        )
        cx = 0.5 * (avg_bbox.x1 + avg_bbox.x2)
        cy = 0.5 * (avg_bbox.y1 + avg_bbox.y2)
        hint = _spatial_hint(cx, cy)

        # Save up to 3 diverse thumbnails (best quality + median + distinct angle)
        pick_indices = sorted({0, len(grp) // 2, len(grp) - 1})[:3]
        thumbs: list[str] = []
        for t_i, s_i in enumerate(pick_indices, start=1):
            crop = grp[s_i]["crop_bgr"]
            if crop is not None and crop.size > 0:
                fname = f"disc_{cid}_{t_i}.jpg"
                resized = cv2.resize(crop, (200, 200), interpolation=cv2.INTER_AREA)
                cv2.imwrite(str(crops_dir / fname), resized, [int(cv2.IMWRITE_JPEG_QUALITY), 86])
                thumbs.append(fname)

        # Store up to 10 top L2-normalized embeddings per cluster for multi-pose matching
        top_embs = [x["emb"].tolist() for x in grp[:10]]
        cluster_store[cid] = {
            "cluster_id": cid,
            "embeddings": top_embs,
            "avg_bbox": avg_bbox.model_dump(),
            "thumbnails": thumbs,
        }

        clusters_out.append(
            DiscoveredFaceCluster(
                cluster_id=cid,
                suggested_name=f"人物 {idx}（{hint}）",
                sample_count=len(grp),
                avg_bbox=avg_bbox,
                spatial_hint=hint,
                thumbnails=thumbs,
                avg_quality=round(float(np.mean([x["quality"] for x in grp])), 3),
            )
        )

    # Save annotated overview preview frame
    preview_name: Optional[str] = None
    if best_overview_frame is not None:
        vis = best_overview_frame.copy()
        for (x1, y1, x2, y2), emb in best_overview_faces:
            # Match to nearest discovered cluster
            best_cid = "C1"
            best_sim = -1.0
            for cid, cinfo in cluster_store.items():
                embs_arr = np.asarray(cinfo["embeddings"], dtype=np.float32)
                sim = float(np.max(embs_arr @ emb))
                if sim > best_sim:
                    best_sim = sim
                    best_cid = cid
            cv2.rectangle(vis, (x1, y1), (x2, y2), (238, 211, 34), max(2, width // 360))
            cv2.putText(
                vis,
                best_cid,
                (x1, max(28, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                max(0.8, width / 900.0),
                (238, 211, 34),
                max(2, width // 420),
                cv2.LINE_AA,
            )
        # Resize preview nicely to max 720px long edge
        scale_p = min(1.0, 720.0 / max(1, width, height))
        if scale_p < 1.0:
            vis = cv2.resize(vis, (int(width * scale_p), int(height * scale_p)), interpolation=cv2.INTER_AREA)
        preview_name = "discovery_overview.jpg"
        cv2.imwrite(str(crops_dir / preview_name), vis, [int(cv2.IMWRITE_JPEG_QUALITY), 86])

    # Suggest speaker count: clusters appearing in >= 18% of samples (at least 1)
    prominent = [c for c in clusters_out if c.sample_count >= max(2, int(n * 0.14))]
    suggested_count = max(1, min(len(prominent) if prominent else len(clusters_out), 6))

    # Persist discovery cluster prototypes for Phase 2 guided tracking
    (session_dir / "discovery_clusters.json").write_text(
        json.dumps(cluster_store, ensure_ascii=False), encoding="utf-8"
    )

    result = SpeakerDiscoveryResult(
        session_id=session_id,
        title=title,
        width=width,
        height=height,
        duration_sec=duration_sec,
        fps=round(native_fps, 2),
        file_size_mb=file_size_mb,
        preview_frame=preview_name,
        suggested_speaker_count=suggested_count,
        clusters=clusters_out,
    )
    (session_dir / "discovery.json").write_text(
        result.model_dump_json(indent=2), encoding="utf-8"
    )
    return result


def build_confirmed_prototypes(
    session_dir: Path,
    groups: list[ConfirmedSpeakerGroup],
) -> list[ConfirmedSpeakerPrototype]:
    """Build Multi-Pose Prototype Banks from user-confirmed/merged face clusters."""
    store_path = session_dir / "discovery_clusters.json"
    if not store_path.exists() or not groups:
        return []
    store = json.loads(store_path.read_text(encoding="utf-8"))
    prototypes: list[ConfirmedSpeakerPrototype] = []

    for idx, grp in enumerate(groups, start=1):
        pid = f"P{idx}"
        emb_list: list[np.ndarray] = []
        boxes: list[BBox] = []
        for cid in grp.cluster_ids:
            cinfo = store.get(cid)
            if not cinfo:
                continue
            for vec in cinfo.get("embeddings", []):
                arr = np.asarray(vec, dtype=np.float32)
                norm = float(np.linalg.norm(arr))
                if norm > 1e-8:
                    emb_list.append(arr / norm)
            if cinfo.get("avg_bbox"):
                boxes.append(BBox(**cinfo["avg_bbox"]))
        if not emb_list:
            continue
        embs_mat = np.stack(emb_list[:24], axis=0)
        avg_box = BBox(
            x1=round(float(np.mean([b.x1 for b in boxes])), 4),
            y1=round(float(np.mean([b.y1 for b in boxes])), 4),
            x2=round(float(np.mean([b.x2 for b in boxes])), 4),
            y2=round(float(np.mean([b.y2 for b in boxes])), 4),
        )
        prototypes.append(
            ConfirmedSpeakerPrototype(
                person_id=pid,
                display_name=grp.display_name.strip() or f"主讲人 {idx}",
                embeddings=embs_mat,
                anchor_bbox=avg_box,
                lock_spatial_zone=grp.lock_spatial_zone,
            )
        )
    return prototypes
