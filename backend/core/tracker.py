from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from backend.core.model_manager import ensure_core_models
from backend.core.speaker_discovery import ConfirmedSpeakerPrototype
from backend.schemas import BBox

logger = logging.getLogger("affectlens.tracker")


@dataclass
class DetectedFace:
    person_id: str
    bbox_px: tuple[int, int, int, int]  # x1, y1, x2, y2
    bbox_norm: BBox
    det_score: float
    raw_row: np.ndarray  # 15-element YuNet detection vector
    embedding: Optional[np.ndarray] = None


@dataclass
class PersonTrack:
    person_id: str
    display_name: str
    embedding: np.ndarray
    prototype_bank: list[np.ndarray] = field(default_factory=list)
    anchor_bbox: Optional[BBox] = None
    lock_spatial_zone: bool = False
    last_bbox_px: tuple[int, int, int, int] = (0, 0, 0, 0)
    last_seen_t: float = -99.0
    seen_frames: int = 0
    best_avatar_quality: float = -1.0
    best_avatar_bgr: Optional[np.ndarray] = None
    embedding_updates: int = 1


def _compute_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    return float(inter) / float(area_a + area_b - inter)


def _center_dist_norm(a: BBox, b: BBox) -> float:
    ax, ay = 0.5 * (a.x1 + a.x2), 0.5 * (a.y1 + a.y2)
    bx, by = 0.5 * (b.x1 + b.x2), 0.5 * (b.y1 + b.y2)
    return math.hypot(ax - bx, ay - by)


class MultiFaceTracker:
    """
    High-precision multi-face detector & persistent identity tracker using
    OpenCV YuNet + SFace. Supports TWO modes:
      1. Guided Mode (user-confirmed N speakers with multi-pose prototype banks + spatial anchors):
         NEVER creates duplicate/ghost tracks! Matches every face optimally to the N confirmed speakers.
      2. Auto Mode (multi-pose gallery + spatial affinity + Hungarian 1-to-1 matching).
    """

    def __init__(
        self,
        max_faces: int = 6,
        score_threshold: float = 0.72,
        reid_cosine_threshold: float = 0.38,
        cont_cosine_threshold: float = 0.28,
        min_face_px: int = 40,
        detect_max_width: int = 960,
        confirmed_prototypes: Optional[list[ConfirmedSpeakerPrototype]] = None,
        reuse_stable_embeddings: bool = False,
    ) -> None:
        paths = ensure_core_models()
        self.yunet_path = str(paths["face_detection_yunet_2023mar.onnx"])
        self.sface_path = str(paths["face_recognition_sface_2021dec.onnx"])
        self.max_faces = max_faces
        self.score_threshold = score_threshold
        self.reid_cosine_threshold = reid_cosine_threshold
        self.cont_cosine_threshold = cont_cosine_threshold
        self.min_face_px = min_face_px
        self.detect_max_width = detect_max_width
        self.guided_mode = bool(confirmed_prototypes)
        self._reuse_embeddings = bool(reuse_stable_embeddings and confirmed_prototypes
                                      and all(p.lock_spatial_zone for p in confirmed_prototypes))
        self._recent_features: list[tuple[float, tuple, np.ndarray, np.ndarray]] = []

        self._input_size: tuple[int, int] = (640, 480)
        self.detector = cv2.FaceDetectorYN.create(
            self.yunet_path,
            "",
            self._input_size,
            score_threshold=self.score_threshold,
            nms_threshold=0.3,
            top_k=30,
        )
        self.recognizer = cv2.FaceRecognizerSF.create(self.sface_path, "")
        self.tracks: dict[str, PersonTrack] = {}
        self._next_id = 1

        if confirmed_prototypes:
            self.max_faces = len(confirmed_prototypes)
            for proto in confirmed_prototypes:
                bank = [proto.embeddings[i].copy() for i in range(len(proto.embeddings))]
                mean_emb = np.mean(proto.embeddings, axis=0)
                nrm = float(np.linalg.norm(mean_emb))
                if nrm > 1e-8:
                    mean_emb = mean_emb / nrm
                self.tracks[proto.person_id] = PersonTrack(
                    person_id=proto.person_id,
                    display_name=proto.display_name,
                    embedding=mean_emb.astype(np.float32),
                    prototype_bank=bank,
                    anchor_bbox=proto.anchor_bbox,
                    lock_spatial_zone=proto.lock_spatial_zone,
                )

    def reset(self) -> None:
        self._recent_features.clear()
        if not self.guided_mode:
            self.tracks.clear()
            self._next_id = 1
        else:
            for tr in self.tracks.values():
                tr.last_seen_t = -99.0
                tr.seen_frames = 0

    def _bank_similarity(self, feat: np.ndarray, track: PersonTrack) -> float:
        f = feat.reshape(-1)
        if track.prototype_bank:
            sims = [float(np.dot(f, p.reshape(-1))) for p in track.prototype_bank]
            sims.sort(reverse=True)
            top_k = sims[: min(3, len(sims))]
            return float(0.65 * top_k[0] + 0.35 * np.mean(top_k))
        return float(np.dot(f, track.embedding.reshape(-1)))

    def _cached_feature(self, t: float, bbox: tuple, preview: np.ndarray):
        # Only locked, isolated speakers with almost unchanged aligned pixels.
        # Cached hits retain the ORIGINAL timestamp, never a sliding expiry.
        matches = [entry for entry in self._recent_features
                   if 0 < t - entry[0] <= 0.12 and _compute_iou(bbox, entry[1]) > 0.3]
        if len(matches) != 1:
            return None
        entry = matches[0]
        if _compute_iou(bbox, entry[1]) >= 0.8 and cv2.absdiff(preview, entry[2]).mean() <= 5.0:
            return entry
        return None

    def detect_and_track(
        self, frame_bgr: np.ndarray, t: float
    ) -> list[DetectedFace]:
        h, w = frame_bgr.shape[:2]
        if w > self.detect_max_width:
            scale = self.detect_max_width / float(w)
            det_w = self.detect_max_width
            det_h = max(64, int(round(h * scale)))
            det_frame = cv2.resize(frame_bgr, (det_w, det_h), interpolation=cv2.INTER_AREA)
            inv_sx = w / float(det_w)
            inv_sy = h / float(det_h)
        else:
            det_w, det_h = w, h
            det_frame = frame_bgr
            inv_sx = 1.0
            inv_sy = 1.0

        if (det_w, det_h) != self._input_size:
            self.detector.setInputSize((det_w, det_h))
            self._input_size = (det_w, det_h)

        _, raw_faces = self.detector.detect(det_frame)
        if raw_faces is None or len(raw_faces) == 0:
            self._recent_features.clear()
            return []
        reuse = self._reuse_embeddings and len(raw_faces) == self.max_faces
        features = []

        min_dim = max(self.min_face_px, int(min(w, h) * 0.048))
        candidates: list[tuple[tuple[int, int, int, int], BBox, float, np.ndarray, np.ndarray]] = []
        for raw_row in raw_faces:
            row = np.array(raw_row, dtype=np.float32, copy=True)
            if inv_sx != 1.0 or inv_sy != 1.0:
                row[0] *= inv_sx
                row[1] *= inv_sy
                row[2] *= inv_sx
                row[3] *= inv_sy
                for k in range(4, 14, 2):
                    row[k] *= inv_sx
                    row[k + 1] *= inv_sy

            fx, fy, fw, fh = float(row[0]), float(row[1]), float(row[2]), float(row[3])
            score = float(row[14])
            if fw < min_dim or fh < min_dim:
                continue
            x1 = max(0, int(round(fx)))
            y1 = max(0, int(round(fy)))
            x2 = min(w - 1, int(round(fx + fw)))
            y2 = min(h - 1, int(round(fy + fh)))
            if x2 - x1 < min_dim or y2 - y1 < min_dim:
                continue
            try:
                aligned = self.recognizer.alignCrop(frame_bgr, row)
                box = (x1, y1, x2, y2)
                if reuse:
                    preview = cv2.resize(aligned, (16, 16), interpolation=cv2.INTER_AREA)
                    cached = self._cached_feature(t, box, preview)
                else:
                    cached = None
                if cached is not None:
                    features.append(cached)
                    feat = cached[3]
                else:
                    feat = self.recognizer.feature(aligned).reshape(-1).astype(np.float32)
                    norm = float(np.linalg.norm(feat))
                    if norm > 1e-8:
                        feat = feat / norm
                    if reuse:
                        features.append((t, box, preview, feat))
            except Exception as exc:
                logger.debug("SFace feature extraction failed: %s", exc)
                continue
            bbox_norm = BBox(
                x1=round(x1 / max(1, w), 4),
                y1=round(y1 / max(1, h), 4),
                x2=round(x2 / max(1, w), 4),
                y2=round(y2 / max(1, h), 4),
            )
            candidates.append(((x1, y1, x2, y2), bbox_norm, score, row, feat))

        self._recent_features = features if len(features) == self.max_faces else []
        if not candidates:
            return []

        candidates.sort(
            key=lambda item: (item[0][2] - item[0][0]) * (item[0][3] - item[0][1]) * item[2],
            reverse=True,
        )
        candidates = candidates[: max(self.max_faces + 2, 6)]

        # Optimal 1-to-1 Hungarian assignment against existing / confirmed tracks
        track_ids = list(self.tracks.keys())
        assigned_map: dict[int, str] = {}

        if track_ids:
            n_c = len(candidates)
            n_t = len(track_ids)
            score_mat = np.full((n_c, n_t), -10.0, dtype=np.float64)

            for ci, (bbox_px, bbox_norm, _, _, feat) in enumerate(candidates):
                for ti, pid in enumerate(track_ids):
                    tr = self.tracks[pid]
                    cos = self._bank_similarity(feat, tr)
                    dt = max(0.0, t - tr.last_seen_t) if tr.last_seen_t >= 0 else 99.0
                    iou = _compute_iou(bbox_px, tr.last_bbox_px) if tr.last_seen_t >= 0 else 0.0

                    # Spatial anchor affinity (crucial for split-screen livestreams/PK/interviews!)
                    spatial_bonus = 0.0
                    if tr.anchor_bbox is not None:
                        dist = _center_dist_norm(bbox_norm, tr.anchor_bbox)
                        if tr.lock_spatial_zone:
                            spatial_bonus = max(-0.35, 0.34 - dist * 1.1)
                        else:
                            spatial_bonus = max(-0.10, 0.16 - dist * 0.5)

                    if self.guided_mode:
                        total_s = 0.72 * cos + 0.18 * iou + spatial_bonus
                        if total_s >= 0.12 or (cos >= 0.16 and spatial_bonus >= 0.12):
                            score_mat[ci, ti] = total_s
                    else:
                        if dt <= 0.85:
                            if iou >= 0.22 and cos >= 0.14:
                                score_mat[ci, ti] = 0.50 * cos + 0.40 * iou + spatial_bonus
                            elif cos >= self.cont_cosine_threshold:
                                score_mat[ci, ti] = 0.70 * cos + 0.20 * iou + spatial_bonus
                        else:
                            if cos >= self.reid_cosine_threshold or (cos >= 0.28 and spatial_bonus >= 0.12):
                                score_mat[ci, ti] = 0.80 * cos + spatial_bonus

            row_ind, col_ind = linear_sum_assignment(-score_mat)
            for r_i, c_i in zip(row_ind, col_ind):
                if score_mat[r_i, c_i] > -5.0:
                    assigned_map[int(r_i)] = track_ids[int(c_i)]

        results: list[DetectedFace] = []
        used_pids = set(assigned_map.values())

        for ci, (bbox_px, bbox_norm, score, row, feat) in enumerate(candidates):
            pid = assigned_map.get(ci)
            if pid is None:
                if self.guided_mode:
                    # Strictly ignore noise/extra background faces when user locked confirmed speakers
                    continue
                if len(self.tracks) < self.max_faces:
                    pid = f"P{self._next_id}"
                    self._next_id += 1
                    self.tracks[pid] = PersonTrack(
                        person_id=pid,
                        display_name=f"人物 {self._next_id - 1} ({pid})",
                        embedding=feat.copy(),
                        prototype_bank=[feat.copy()],
                        anchor_bbox=bbox_norm,
                        last_bbox_px=bbox_px,
                        last_seen_t=t,
                        seen_frames=1,
                    )
                    used_pids.add(pid)
                else:
                    unused = [
                        (p, self._bank_similarity(feat, tr))
                        for p, tr in self.tracks.items()
                        if p not in used_pids
                    ]
                    if not unused:
                        continue
                    best_p, best_s = max(unused, key=lambda x: x[1])
                    if best_s < 0.12:
                        continue
                    pid = best_p
                    used_pids.add(pid)

            tr = self.tracks[pid]
            tr.last_bbox_px = bbox_px
            tr.last_seen_t = t
            tr.seen_frames += 1

            results.append(
                DetectedFace(
                    person_id=pid,
                    bbox_px=bbox_px,
                    bbox_norm=bbox_norm,
                    det_score=score,
                    raw_row=row,
                    embedding=feat,
                )
            )

        return results

    def update_track_prototype(
        self,
        person_id: str,
        embedding: Optional[np.ndarray],
        face_quality: float,
        crop_bgr: Optional[np.ndarray],
    ) -> None:
        track = self.tracks.get(person_id)
        if track is None:
            return
        if embedding is not None and face_quality >= 0.62:
            # In guided mode keep confirmed bank intact; only add genuinely novel good-quality angles up to 16
            if len(track.prototype_bank) < 16:
                f = embedding.reshape(-1)
                if not track.prototype_bank or max(
                    float(np.dot(f, p.reshape(-1))) for p in track.prototype_bank
                ) < 0.82:
                    track.prototype_bank.append(f.copy())
            if not self.guided_mode:
                alpha = 0.08 if track.embedding_updates > 5 else 0.22
                blended = (1.0 - alpha) * track.embedding + alpha * embedding.reshape(-1)
                norm = float(np.linalg.norm(blended))
                if norm > 1e-8:
                    track.embedding = (blended / norm).astype(np.float32)
                    track.embedding_updates += 1
        if crop_bgr is not None and crop_bgr.size > 0 and face_quality > track.best_avatar_quality:
            track.best_avatar_quality = face_quality
            track.best_avatar_bgr = crop_bgr.copy()

    def save_avatars(self, crops_dir: Path) -> dict[str, str]:
        crops_dir.mkdir(parents=True, exist_ok=True)
        saved: dict[str, str] = {}
        for pid, track in self.tracks.items():
            if track.best_avatar_bgr is not None:
                fname = f"avatar_{pid}.jpg"
                out = crops_dir / fname
                resized = cv2.resize(track.best_avatar_bgr, (224, 224), interpolation=cv2.INTER_AREA)
                cv2.imwrite(str(out), resized, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
                saved[pid] = fname
        return saved
