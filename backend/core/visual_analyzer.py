from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Optional

import cv2
import mediapipe as mp
import numpy as np

from backend.core.model_manager import ensure_core_models
from backend.schemas import (
    BBox,
    DuchenneState,
    EMOTION_LABELS,
    EmotionScores,
    GazeVector,
    HeadPose,
)

logger = logging.getLogger("affectlens.visual")

# Compact 18 landmark indices (MediaPipe 478 topology) for crisp lightweight HUD preview:
# Left brow (3), Right brow (3), Left eye center/iris (1), Right eye center/iris (1),
# Nose tip (1), Mouth left/right/top/bottom (4), Chin & cheeks (5)
HUD_LANDMARK_INDICES = [
    70, 105, 107,   # left eyebrow
    336, 334, 300,  # right eyebrow
    468, 473,       # left & right iris centers
    1,              # nose tip
    61, 291, 13, 14,# mouth left, right, upper inner, lower inner
    152, 234, 454, 10, 168,  # chin, left cheek, right cheek, forehead, nose bridge
]

# Mapping from EmotiEffLib AffectNet 8-class names to our canonical lowercase keys
_EMOTIEFF_CLASS_MAP = {
    "anger": "anger",
    "angry": "anger",
    "contempt": "contempt",
    "disgust": "disgust",
    "fear": "fear",
    "happiness": "happiness",
    "happy": "happiness",
    "neutral": "neutral",
    "sadness": "sadness",
    "sad": "sadness",
    "surprise": "surprise",
}


@dataclass
class FaceFrameMetrics:
    t: float
    person_id: str
    bbox_norm: BBox
    bbox_px: tuple[int, int, int, int]
    face_quality: float
    is_frontal: bool
    emotions: EmotionScores
    aus: dict[str, float]
    blendshapes: dict[str, float]
    asymmetry: float
    lip_openness: float
    head_pose: HeadPose
    gaze: GazeVector
    duchenne: DuchenneState
    blink: bool
    landmarks_preview: list[tuple[float, float]]
    crop_bgr: Optional[np.ndarray] = None
    neural_aus: dict[str, float] = field(default_factory=dict)
    neural_au_calibrated: bool = False
    smirk_exp_50d: Optional[list[float]] = None
    smirk_exp_intensity: float = 0.0
    smirk_eyelid_asym: float = 0.0
    dense_mesh_478: Optional[list[int]] = None


def crop_face_with_margin(
    frame_bgr: np.ndarray,
    bbox_px: tuple[int, int, int, int],
    margin_ratio: float = 0.38,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = bbox_px
    fw = max(1, x2 - x1)
    fh = max(1, y2 - y1)
    mx = int(fw * margin_ratio)
    my = int(fh * margin_ratio)
    cx1 = max(0, x1 - mx)
    cy1 = max(0, y1 - my)
    cx2 = min(w, x2 + mx)
    cy2 = min(h, y2 + my)
    crop = frame_bgr[cy1:cy2, cx1:cx2]
    return crop, (cx1, cy1, cx2, cy2)


def _matrix_to_euler_deg(mat: np.ndarray) -> HeadPose:
    """Decompose MediaPipe 4x4 facial transformation matrix to yaw, pitch, roll (degrees)."""
    r = np.asarray(mat, dtype=np.float64)[:3, :3]
    sy = math.sqrt(r[0, 0] * r[0, 0] + r[1, 0] * r[1, 0])
    singular = sy < 1e-6
    if not singular:
        pitch = math.atan2(r[2, 1], r[2, 2])
        yaw = math.atan2(-r[2, 0], sy)
        roll = math.atan2(r[1, 0], r[0, 0])
    else:
        pitch = math.atan2(-r[1, 2], r[1, 1])
        yaw = math.atan2(-r[2, 0], sy)
        roll = 0.0
    return HeadPose(
        yaw=round(math.degrees(yaw), 2),
        pitch=round(math.degrees(pitch), 2),
        roll=round(math.degrees(roll), 2),
    )


def _extract_aus_and_asymmetry(bs: dict[str, float]) -> tuple[dict[str, float], float]:
    g = lambda k: float(bs.get(k, 0.0))
    smile_l, smile_r = g("mouthSmileLeft"), g("mouthSmileRight")
    dimple_l, dimple_r = g("mouthDimpleLeft"), g("mouthDimpleRight")
    brow_down_l, brow_down_r = g("browDownLeft"), g("browDownRight")
    smile_asym = abs(smile_l - smile_r)
    dimple_asym = abs(dimple_l - dimple_r)
    brow_asym = abs(brow_down_l - brow_down_r)

    aus = {
        "AU1": round(g("browInnerUp"), 4),
        "AU2": round(0.5 * (g("browOuterUpLeft") + g("browOuterUpRight")), 4),
        "AU4": round(0.5 * (brow_down_l + brow_down_r), 4),
        "AU5": round(0.5 * (g("eyeWideLeft") + g("eyeWideRight")), 4),
        "AU6": round(0.5 * (g("cheekSquintLeft") + g("cheekSquintRight")), 4),
        "AU7": round(0.5 * (g("eyeSquintLeft") + g("eyeSquintRight")), 4),
        "AU9": round(0.5 * (g("noseSneerLeft") + g("noseSneerRight")), 4),
        "AU10": round(0.5 * (g("mouthUpperUpLeft") + g("mouthUpperUpRight")), 4),
        "AU12": round(0.5 * (smile_l + smile_r), 4),
        "AU14": round(min(1.0, max(dimple_l, dimple_r, smile_asym * 1.15)), 4),
        "AU15": round(0.5 * (g("mouthFrownLeft") + g("mouthFrownRight")), 4),
        "AU17": round(g("mouthShrugLower"), 4),
        "AU20": round(0.5 * (g("mouthStretchLeft") + g("mouthStretchRight")), 4),
        "AU23_24": round(
            min(
                1.0,
                0.55 * (g("mouthPressLeft") + g("mouthPressRight"))
                + 0.40 * (g("mouthRollUpper") + g("mouthRollLower")),
            ),
            4,
        ),
        "AU45": round(0.5 * (g("eyeBlinkLeft") + g("eyeBlinkRight")), 4),
    }
    asymmetry = round(min(1.0, max(smile_asym, dimple_asym, 0.7 * brow_asym)), 4)
    return aus, asymmetry


def _extract_gaze(bs: dict[str, float], head_pose: HeadPose) -> GazeVector:
    g = lambda k: float(bs.get(k, 0.0))
    # Horizontal: positive = looking toward viewer's right
    look_right = 0.5 * (g("eyeLookOutRight") + g("eyeLookInLeft"))
    look_left = 0.5 * (g("eyeLookOutLeft") + g("eyeLookInRight"))
    gx = float(np.clip(look_right - look_left, -1.0, 1.0))

    look_up = 0.5 * (g("eyeLookUpLeft") + g("eyeLookUpRight"))
    look_down = 0.5 * (g("eyeLookDownLeft") + g("eyeLookDownRight"))
    gy = float(np.clip(look_up - look_down, -1.0, 1.0))

    # Approximate eye gaze angle relative to head (~38 deg horizontal max, ~28 deg vertical max)
    eye_yaw = gx * 38.0
    eye_pitch = gy * 28.0
    total_yaw = head_pose.yaw * 0.65 + eye_yaw
    total_pitch = head_pose.pitch * 0.65 + eye_pitch
    aversion_deg = round(math.sqrt(total_yaw * total_yaw + total_pitch * total_pitch), 2)
    return GazeVector(x=round(gx, 3), y=round(gy, 3), aversion_deg=aversion_deg)


def _evaluate_duchenne(aus: dict[str, float], bs: dict[str, float]) -> DuchenneState:
    au12 = aus["AU12"]
    au6 = aus["AU6"]
    au4 = aus["AU4"]
    au7 = aus["AU7"]
    smile_asym = abs(float(bs.get("mouthSmileLeft", 0.0)) - float(bs.get("mouthSmileRight", 0.0)))

    if au12 < 0.30:
        return DuchenneState(is_smiling=False, duchenne_score=0.0, label="none")

    ratio = min(1.0, au6 / (au12 + 0.12))
    sym_factor = max(0.25, 1.0 - 0.9 * smile_asym)
    tension_penalty = max(0.0, au4 * 0.45 + max(0.0, au7 - au6 - 0.15) * 0.35)
    score = float(np.clip(ratio * sym_factor - tension_penalty, 0.0, 1.0))

    if score >= 0.48:
        label = "genuine_duchenne"
    elif score <= 0.30 or (au12 >= 0.40 and au6 < 0.14):
        label = "polite_masked"
    else:
        label = "ambiguous"

    return DuchenneState(
        is_smiling=True,
        duchenne_score=round(score, 3),
        label=label,
    )


def _blendshapes_fallback_emotions(aus: dict[str, float]) -> EmotionScores:
    """Fast heuristic emotion estimate from FACS AUs when CNN frame is skipped/interpolated."""
    raw = {
        "happiness": max(0.0, aus["AU12"] * 0.75 + aus["AU6"] * 0.45 - aus["AU4"] * 0.3),
        "anger": max(0.0, aus["AU4"] * 0.6 + aus["AU7"] * 0.35 + aus["AU23_24"] * 0.4),
        "disgust": max(0.0, aus["AU9"] * 0.8 + aus["AU10"] * 0.4),
        "contempt": max(0.0, aus["AU14"] * 0.85),
        "fear": max(0.0, aus["AU1"] * 0.35 + aus["AU2"] * 0.25 + aus["AU5"] * 0.45 + aus["AU20"] * 0.4),
        "sadness": max(0.0, aus["AU1"] * 0.45 + aus["AU4"] * 0.3 + aus["AU15"] * 0.65),
        "surprise": max(0.0, aus["AU1"] * 0.35 + aus["AU2"] * 0.45 + aus["AU5"] * 0.55),
        "neutral": 0.35,
    }
    total = sum(raw.values()) + 1e-8
    probs = {k: round(v / total, 4) for k, v in raw.items()}
    dominant = max(probs, key=probs.get)  # type: ignore[arg-type]
    valence = float(
        np.clip(
            probs["happiness"] * 0.95
            + probs["surprise"] * 0.15
            - (probs["anger"] + probs["disgust"] + probs["sadness"] + probs["fear"] + probs["contempt"]) * 0.85,
            -1.0,
            1.0,
        )
    )
    arousal = float(
        np.clip(
            (probs["anger"] + probs["fear"] + probs["surprise"] + probs["happiness"] * 0.7) * 0.9
            - probs["neutral"] * 0.35
            - probs["sadness"] * 0.2,
            -1.0,
            1.0,
        )
    )
    return EmotionScores(
        scores=probs,
        dominant=dominant,
        valence=round(valence, 4),
        arousal=round(arousal, 4),
    )


class VisualAnalyzer:
    """
    Runs per-face native-resolution MediaPipe FaceLandmarker (478 3D landmarks,
    52 ARKit blendshapes, pose matrix) + upgraded EmotiEffLib (B2 + MobileViT VA hybrid)
    + optional pixel-level OpenGraphAU (41 FACS AUs incl. L/R asymmetry)
    + optional CVPR 2024 SMIRK 3D expression encoder (50-dim FLAME space).
    """

    def __init__(
        self,
        use_emotieff: bool = True,
        emotion_model: str = "enet_b2_hybrid",
        neural_au_model: str = "off",
        enable_smirk_3d: bool = False,
    ) -> None:
        paths = ensure_core_models()
        model_path = str(paths["face_landmarker.task"])

        BaseOptions = mp.tasks.BaseOptions
        FaceLandmarker = mp.tasks.vision.FaceLandmarker
        FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
        VisionRunningMode = mp.tasks.vision.RunningMode

        options = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=VisionRunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=0.35,
            min_face_presence_confidence=0.35,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
        )
        self.landmarker = FaceLandmarker.create_from_options(options)

        self.emotieff = None
        self.emotieff_va = None
        self._emotion_cuda = False
        self.emotion_model_name = emotion_model
        self.emotion_backend_label = "MediaPipe AU 启发式"
        if use_emotieff:
            self._init_emotieff(emotion_model)

        self.neural_au = None
        self.neural_au_label = "off"
        if neural_au_model and neural_au_model != "off":
            try:
                from backend.core.neural_au import OpenGraphAUDetector

                self.neural_au = OpenGraphAUDetector(arch=neural_au_model, auto_download=True)
                self.neural_au_label = f"OpenGraphAU ({neural_au_model} · 41-AU · {self.neural_au.device})"
            except Exception as exc:
                logger.warning("OpenGraphAU (%s) unavailable, falling back to MediaPipe Blendshapes: %s", neural_au_model, exc)
                self.neural_au = None
                self.neural_au_label = f"MediaPipe 52-BS (OpenGraphAU 回退: {str(exc)[:60]})"

        self.smirk_3d = None
        self.smirk_3d_label = "off"
        if enable_smirk_3d:
            try:
                from backend.core.neural_au import Smirk3DExpressionDetector

                self.smirk_3d = Smirk3DExpressionDetector(auto_download=True)
                self.smirk_3d_label = f"SMIRK CVPR2024 3D ({self.smirk_3d.device})"
            except Exception as exc:
                logger.warning("SMIRK 3D unavailable: %s", exc)
                self.smirk_3d = None
                self.smirk_3d_label = f"off ({str(exc)[:50]})"

    def _init_emotieff(self, emotion_model: str) -> None:
        try:
            from emotiefflib.facial_analysis import EmotiEffLibRecognizer

            use_cuda = False
            try:
                import torch
                use_cuda = torch.cuda.is_available()
            except Exception:
                use_cuda = False

            def _load_one(name: str):
                if use_cuda:
                    try:
                        m = EmotiEffLibRecognizer(engine="torch", model_name=name, device="cuda")
                        return m, True
                    except Exception:
                        pass
                return EmotiEffLibRecognizer(engine="onnx", model_name=name), False

            if emotion_model == "enet_b2_hybrid":
                try:
                    self.emotieff, c1 = _load_one("enet_b2_8")
                    # Pair with VA-capable backbone (mobilevit_va_mtl preferred, fallback enet_b0_8_va_mtl)
                    try:
                        self.emotieff_va, c2 = _load_one("mobilevit_va_mtl")
                        va_name = "mobilevit_va_mtl"
                    except Exception:
                        self.emotieff_va, c2 = _load_one("enet_b0_8_va_mtl")
                        va_name = "enet_b0_8_va_mtl"
                    self._emotion_cuda = bool(c1 or c2)
                    dev_tag = "CUDA" if self._emotion_cuda else "ONNX"
                    self.emotion_backend_label = f"EmotiEffLib enet_b2_8 + {va_name} ({dev_tag})"
                    logger.info("Loaded %s", self.emotion_backend_label)
                    return
                except Exception as exc:
                    logger.warning("enet_b2_hybrid load failed (%s), falling back to enet_b0_8_va_mtl", exc)

            target_name = emotion_model if emotion_model in ("mobilevit_va_mtl", "enet_b0_8_va_mtl", "enet_b2_8") else "enet_b0_8_va_mtl"
            self.emotieff, c1 = _load_one(target_name)
            self._emotion_cuda = c1
            dev_tag = "CUDA" if c1 else "ONNX"
            self.emotion_backend_label = f"EmotiEffLib {target_name} ({dev_tag})"
            logger.info("Loaded %s", self.emotion_backend_label)
        except Exception as exc:
            logger.warning("EmotiEffLib unavailable, falling back to AU emotion mapping: %s", exc)
            self.emotieff = None
            self.emotieff_va = None

    def close(self) -> None:
        try:
            self.landmarker.close()
        except Exception:
            pass
        self.neural_au = None
        self.smirk_3d = None

    @staticmethod
    def _decode_emotieff_vec(rec: Any, rgb: np.ndarray, use_cuda: bool) -> tuple[dict[str, float], Optional[float], Optional[float]]:
        if use_cuda:
            import torch
            with torch.inference_mode():
                features = rec.extract_features(rgb)
        else:
            features = rec.extract_features(rgb)
        _, raw_scores = rec.classify_emotions(features, logits=True)
        vec = np.asarray(raw_scores, dtype=np.float64).reshape(-1)
        idx_to_class = getattr(rec, "idx_to_emotion_class", None)
        num_classes = len(idx_to_class) if idx_to_class else 8
        emo_logits = vec[:num_classes]
        shifted = emo_logits - np.max(emo_logits)
        exp_vals = np.exp(shifted)
        probs_arr = exp_vals / (np.sum(exp_vals) + 1e-9)

        scores: dict[str, float] = {label: 0.0 for label in EMOTION_LABELS}
        if idx_to_class:
            for i, cname in idx_to_class.items():
                canon = _EMOTIEFF_CLASS_MAP.get(str(cname).lower(), str(cname).lower())
                if canon in scores:
                    scores[canon] = float(probs_arr[int(i)])
        else:
            for i, label in enumerate(EMOTION_LABELS[: len(probs_arr)]):
                scores[label] = float(probs_arr[i])

        val = float(np.clip(vec[num_classes], -1.0, 1.0)) if len(vec) >= num_classes + 2 else None
        aro = float(np.clip(vec[num_classes + 1], -1.0, 1.0)) if len(vec) >= num_classes + 2 else None
        return scores, val, aro

    def predict_emotion_crop(self, face_bgr: np.ndarray) -> Optional[EmotionScores]:
        if self.emotieff is None or face_bgr.size == 0:
            return None
        try:
            rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
            scores, val, aro = self._decode_emotieff_vec(self.emotieff, rgb, self._emotion_cuda)

            emotieff_va = getattr(self, "emotieff_va", None)
            if emotieff_va is not None:
                try:
                    va_scores, val2, aro2 = self._decode_emotieff_vec(emotieff_va, rgb, self._emotion_cuda)
                    # Weighted ensemble: 65% EfficientNet-B2 + 35% MobileViT/VA model
                    for k in EMOTION_LABELS:
                        scores[k] = 0.65 * scores.get(k, 0.0) + 0.35 * va_scores.get(k, 0.0)
                    if val is None and val2 is not None:
                        val = val2
                    if aro is None and aro2 is not None:
                        aro = aro2
                except Exception as exc_va:
                    logger.debug("Secondary VA model failed: %s", exc_va)

            scores = {k: round(float(scores.get(k, 0.0)), 4) for k in EMOTION_LABELS}
            dominant = max(scores, key=scores.get)  # type: ignore[arg-type]

            if val is None:
                val = float(
                    np.clip(
                        scores["happiness"] * 0.95
                        + scores["surprise"] * 0.15
                        - (
                            scores["anger"]
                            + scores["disgust"]
                            + scores["fear"]
                            + scores["sadness"]
                            + scores["contempt"]
                        )
                        * 0.85,
                        -1.0,
                        1.0,
                    )
                )
            if aro is None:
                aro = float(
                    np.clip(
                        (scores["anger"] + scores["fear"] + scores["surprise"] + scores["happiness"] * 0.7) * 0.9
                        - scores["neutral"] * 0.35
                        - scores["sadness"] * 0.25,
                        -1.0,
                        1.0,
                    )
                )
            return EmotionScores(
                scores=scores,
                dominant=dominant,
                valence=round(val, 4),
                arousal=round(aro, 4),
            )
        except Exception as exc:
            logger.warning("EmotiEffLib predict failed: %s", exc)
            self.emotieff = None
            self.emotieff_va = None
            if self._emotion_cuda:
                self._emotion_cuda = False
                try:
                    from emotiefflib.facial_analysis import EmotiEffLibRecognizer
                    self.emotieff = EmotiEffLibRecognizer(engine="onnx", model_name="enet_b0_8_va_mtl")
                    return self.predict_emotion_crop(face_bgr)
                except Exception as fallback:
                    logger.warning("EmotiEffLib ONNX unavailable: %s", fallback)
            return None

    def apply_neural_calibration_batch(
        self,
        items: list[tuple[FaceFrameMetrics, np.ndarray]],
        batch_size: int = 16,
    ) -> int:
        """
        Run batched OpenGraphAU (41 FACS AUs) & optional SMIRK 3D on collected face crops,
        calibrating `fm.aus`, `fm.asymmetry`, `fm.duchenne`, and attaching 3D expression telemetry.
        Returns number of calibrated frames.
        """
        if not items or (self.neural_au is None and self.smirk_3d is None):
            return 0
        crops = [c for _, c in items]
        neural_list: list[dict[str, float]] = []
        if self.neural_au is not None:
            try:
                from backend.core.neural_au import calibrate_aus_with_neural

                neural_list = self.neural_au.predict_batch(crops, batch_size=batch_size)
                for (fm, _), n_aus in zip(items, neural_list):
                    cal_aus, cal_asym, extra_aus = calibrate_aus_with_neural(fm.aus, n_aus, fm.asymmetry)
                    fm.aus = cal_aus
                    fm.asymmetry = cal_asym
                    fm.neural_aus = extra_aus
                    fm.neural_au_calibrated = True
                    # Re-evaluate Duchenne smile using pixel-verified AU6 + AU12 + asymmetric AU14!
                    fm.duchenne = _evaluate_duchenne(fm.aus, fm.blendshapes)
            except Exception as exc:
                logger.warning("OpenGraphAU batch calibration failed: %s", exc)

        if self.smirk_3d is not None:
            try:
                sm_list = self.smirk_3d.predict_batch(crops, batch_size=max(batch_size, 24))
                for (fm, _), sm in zip(items, sm_list):
                    fm.smirk_exp_50d = sm.expression_50d
                    fm.smirk_exp_intensity = sm.exp_intensity
                    fm.smirk_eyelid_asym = sm.eyelid_asymmetry
            except Exception as exc:
                logger.warning("SMIRK 3D batch inference failed: %s", exc)

        return len(items)

    def analyze_face_crop(
        self,
        frame_bgr: np.ndarray,
        t: float,
        person_id: str,
        bbox_px: tuple[int, int, int, int],
        bbox_norm: BBox,
        run_emotion_cnn: bool = True,
        previous_emotions: Optional[EmotionScores] = None,
        keep_crop: bool = False,
        extract_dense_mesh: bool = False,
    ) -> Optional[FaceFrameMetrics]:
        frame_h, frame_w = frame_bgr.shape[:2]
        padded_crop, (cx1, cy1, cx2, cy2) = crop_face_with_margin(frame_bgr, bbox_px, margin_ratio=0.38)
        if padded_crop.size == 0 or padded_crop.shape[0] < 24 or padded_crop.shape[1] < 24:
            return None

        crop_h, crop_w = padded_crop.shape[:2]
        rgb_padded = cv2.cvtColor(padded_crop, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_padded)
        result = self.landmarker.detect(mp_image)

        if not result.face_landmarks or not result.face_blendshapes:
            return None

        lms = result.face_landmarks[0]
        bs_list = result.face_blendshapes[0]
        bs: dict[str, float] = {b.category_name: float(b.score) for b in bs_list}

        if result.facial_transformation_matrixes:
            head_pose = _matrix_to_euler_deg(result.facial_transformation_matrixes[0])
        else:
            head_pose = HeadPose()

        aus, asymmetry = _extract_aus_and_asymmetry(bs)
        gaze = _extract_gaze(bs, head_pose)
        duchenne = _evaluate_duchenne(aus, bs)
        blink = aus["AU45"] >= 0.52

        # Lip openness combining jawOpen blendshape + normalized inner lip gap (landmarks 13 & 14)
        inter_ocular = math.hypot(
            (lms[33].x - lms[263].x) * crop_w,
            (lms[33].y - lms[263].y) * crop_h,
        )
        lip_gap_px = math.hypot(
            (lms[13].x - lms[14].x) * crop_w,
            (lms[13].y - lms[14].y) * crop_h,
        )
        lip_mar = lip_gap_px / max(1.0, inter_ocular)
        lip_openness = round(0.6 * float(bs.get("jawOpen", 0.0)) + 0.4 * min(1.0, lip_mar * 2.2), 4)

        # Face quality & frontality
        x1, y1, x2, y2 = bbox_px
        tight_crop = frame_bgr[max(0, y1) : min(frame_h, y2), max(0, x1) : min(frame_w, x2)]
        gray = cv2.cvtColor(tight_crop, cv2.COLOR_BGR2GRAY) if tight_crop.size > 0 else np.zeros((8, 8), np.uint8)
        sharpness = min(1.0, float(cv2.Laplacian(gray, cv2.CV_64F).var()) / 180.0)
        size_score = min(1.0, min(x2 - x1, y2 - y1) / 140.0)
        frontal_score = max(
            0.0,
            math.cos(math.radians(min(85.0, abs(head_pose.yaw))))
            * math.cos(math.radians(min(85.0, abs(head_pose.pitch)))),
        )
        face_quality = round(float(np.clip(0.45 * frontal_score + 0.35 * size_score + 0.20 * sharpness, 0.0, 1.0)), 3)
        is_frontal = abs(head_pose.yaw) <= 32.0 and abs(head_pose.pitch) <= 26.0

        # Emotions: EmotiEffLib on tight face crop (with 10% margin) when scheduled
        emotions: Optional[EmotionScores] = None
        if run_emotion_cnn:
            emo_crop, _ = crop_face_with_margin(frame_bgr, bbox_px, margin_ratio=0.10)
            emotions = self.predict_emotion_crop(emo_crop)
        if emotions is None:
            emotions = previous_emotions if previous_emotions is not None and self.emotieff is not None else _blendshapes_fallback_emotions(aus)

        # Map compact 18 HUD landmarks from padded crop coords back to normalized full frame [0,1]
        landmarks_preview: list[tuple[float, float]] = []
        n_lms = len(lms)
        inv_fw = 1.0 / max(1, frame_w)
        inv_fh = 1.0 / max(1, frame_h)
        for idx in HUD_LANDMARK_INDICES:
            if idx < n_lms:
                px_x = cx1 + lms[idx].x * crop_w
                px_y = cy1 + lms[idx].y * crop_h
                landmarks_preview.append(
                    (round(px_x * inv_fw, 4), round(px_y * inv_fh, 4))
                )

        # Optional quantized full 478-point 3D mesh (scaled 0..10000) for high-density HUD toggle
        dense_mesh_478: Optional[list[int]] = None
        if extract_dense_mesh and n_lms >= 468:
            pts_q: list[int] = []
            for pt in lms[:478]:
                qx = int(round(max(0.0, min(1.0, (cx1 + pt.x * crop_w) * inv_fw)) * 10000.0))
                qy = int(round(max(0.0, min(1.0, (cy1 + pt.y * crop_h) * inv_fh)) * 10000.0))
                pts_q.append(qx)
                pts_q.append(qy)
            dense_mesh_478 = pts_q

        return FaceFrameMetrics(
            t=round(t, 4),
            person_id=person_id,
            bbox_norm=bbox_norm,
            bbox_px=bbox_px,
            face_quality=face_quality,
            is_frontal=is_frontal,
            emotions=emotions,
            aus=aus,
            blendshapes=bs,
            asymmetry=asymmetry,
            lip_openness=lip_openness,
            head_pose=head_pose,
            gaze=gaze,
            duchenne=duchenne,
            blink=blink,
            landmarks_preview=landmarks_preview,
            crop_bgr=padded_crop.copy() if keep_crop else None,
            dense_mesh_478=dense_mesh_478,
        )
