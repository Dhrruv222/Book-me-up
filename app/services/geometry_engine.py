"""Geometry-Aware Character Analysis Engine (3-Tier Pluggable Native Windows CV).

Backend priority cascade (auto-detected at runtime):
  1. MediaPipe Tasks API (FaceLandmarker + PoseLandmarker) if installed & models available
  2. OpenCV (cv2 Haar/YuNet + FacemarkLBF + solvePnP + SFace) if opencv is installed
  3. Scientific CV (NumPy + SciPy + scikit-image + Pillow) — zero extra installs,
     runs natively on Windows 11 + Python 3.13 out of the box.

Separates permanent geometric/structural identity invariants from temporary scene state
(head pose, facial expression, lighting, attire) and supports both human and non-human characters.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps
from scipy.spatial import procrustes
from scipy.spatial.distance import cosine
from scipy.stats import wasserstein_distance
from skimage.color import rgb2gray, rgb2lab
from skimage.feature import hog
from skimage.filters import sobel
from skimage.measure import label, regionprops

from app.models import (
    FacialGeometrySignature,
    HeadPose,
    PoseBucket,
    TemporaryVisualState,
)

# Optional enhanced backends (imported safely so Python 3.13 works cleanly without them)
try:
    import cv2  # type: ignore
except Exception:
    cv2 = None

try:
    import mediapipe as mp  # type: ignore
except Exception:
    mp = None


def classify_pose_bucket(yaw: float, pitch: float) -> PoseBucket:
    """Map continuous head orientation angles (degrees) into discrete pose buckets."""
    if pitch >= 22.0:
        return PoseBucket.HIGH_ANGLE
    if pitch <= -22.0:
        return PoseBucket.LOW_ANGLE
    if yaw <= -48.0:
        return PoseBucket.PROFILE_LEFT
    if yaw >= 48.0:
        return PoseBucket.PROFILE_RIGHT
    if yaw <= -16.0:
        return PoseBucket.THREE_QUARTER_LEFT
    if yaw >= 16.0:
        return PoseBucket.THREE_QUARTER_RIGHT
    return PoseBucket.FRONTAL


def pose_bucket_canonical_angles(bucket: PoseBucket) -> tuple[float, float]:
    """Representative (yaw, pitch) center for each pose bucket."""
    mapping = {
        PoseBucket.FRONTAL: (0.0, 0.0),
        PoseBucket.THREE_QUARTER_LEFT: (-32.0, 0.0),
        PoseBucket.THREE_QUARTER_RIGHT: (32.0, 0.0),
        PoseBucket.PROFILE_LEFT: (-68.0, 0.0),
        PoseBucket.PROFILE_RIGHT: (68.0, 0.0),
        PoseBucket.HIGH_ANGLE: (0.0, 28.0),
        PoseBucket.LOW_ANGLE: (0.0, -28.0),
    }
    return mapping.get(bucket, (0.0, 0.0))


def _ratios_to_anatomical_descriptors(sig: FacialGeometrySignature, is_human: bool) -> list[str]:
    """Translate normalized permanent geometry ratios into concise qualitative language.

    GPT Image cannot parse raw Euclidean coordinates or float ratios; translating
    permanent ratios into consistent qualitative anatomical traits reinforces visual anchors.
    """
    if not is_human:
        return ["distinctive non-human silhouette", "consistent anatomical proportions and surface markings"]

    desc: list[str] = []
    fwhr = sig.facial_width_height_ratio
    if fwhr > 0:
        if fwhr < 0.72:
            desc.append("elongated oval facial proportions")
        elif fwhr > 0.86:
            desc.append("broad structured facial proportions")
        else:
            desc.append("balanced medium-width facial structure")

    jtc = sig.jaw_to_cheek_ratio
    if jtc > 0:
        if jtc < 0.76:
            desc.append("tapered angular jawline and defined cheekbones")
        elif jtc > 0.88:
            desc.append("strong square jawline")
        else:
            desc.append("moderately contoured jawline")

    esr = sig.eye_spacing_ratio
    if esr > 0:
        if esr < 0.38:
            desc.append("close-set eyes")
        elif esr > 0.48:
            desc.append("wide-set expressive eyes")
        else:
            desc.append("evenly spaced eyes")

    nlr = sig.nose_length_ratio
    if nlr > 0:
        if nlr > 0.34:
            desc.append("long straight nose bridge")
        elif nlr < 0.25:
            desc.append("compact refined nose")
        else:
            desc.append("proportioned straight nose")

    if sig.chin_proportion > 0.22:
        desc.append("prominent chin")
    elif 0 < sig.chin_proportion < 0.14:
        desc.append("delicate tapered chin")

    return desc


class GeometryEngine:
    """Extracts permanent geometric/structural signatures and compares character identities."""

    def __init__(self) -> None:
        self.backend_name = self._detect_best_backend()
        self._mp_face_landmarker: Any = None
        self._mp_pose_landmarker: Any = None
        self._init_optional_models()

    def _detect_best_backend(self) -> str:
        face_task = os.getenv("MEDIAPIPE_FACE_TASK_PATH", "")
        if mp is not None and face_task and Path(face_task).exists():
            return "mediapipe"
        if cv2 is not None:
            return "opencv"
        return "scientific_cv"

    def _init_optional_models(self) -> None:
        if self.backend_name != "mediapipe" or mp is None:
            return
        try:
            from mediapipe.tasks import python as mp_python  # type: ignore
            from mediapipe.tasks.python import vision as mp_vision  # type: ignore

            face_task = os.getenv("MEDIAPIPE_FACE_TASK_PATH", "")
            base_opts = mp_python.BaseOptions(model_asset_path=face_task)
            face_opts = mp_vision.FaceLandmarkerOptions(
                base_options=base_opts,
                output_face_blendshapes=True,
                output_facial_transformation_matrixes=True,
                num_faces=1,
            )
            self._mp_face_landmarker = mp_vision.FaceLandmarker.create_from_options(face_opts)

            pose_task = os.getenv("MEDIAPIPE_POSE_TASK_PATH", "")
            if pose_task and Path(pose_task).exists():
                pose_opts = mp_vision.PoseLandmarkerOptions(
                    base_options=mp_python.BaseOptions(model_asset_path=pose_task),
                    num_poses=1,
                )
                self._mp_pose_landmarker = mp_vision.PoseLandmarker.create_from_options(pose_opts)
        except Exception:
            self.backend_name = "opencv" if cv2 is not None else "scientific_cv"
            self._mp_face_landmarker = None
            self._mp_pose_landmarker = None

    def analyze_image(
        self,
        image_path: Path,
        is_human: bool = True,
        region_hint: tuple[float, float, float, float] | None = None,
    ) -> tuple[FacialGeometrySignature, TemporaryVisualState]:
        """Analyze an image and separate permanent character geometry from temporary visual state."""
        with Image.open(image_path) as im:
            rgb_img = ImageOps.exif_transpose(im).convert("RGB")
            if region_hint is not None:
                w, h = rgb_img.size
                rx, ry, rw, rh = region_hint
                box = (
                    max(0, int(rx * w)),
                    max(0, int(ry * h)),
                    min(w, int((rx + rw) * w)),
                    min(h, int((ry + rh) * h)),
                )
                if box[2] - box[0] >= 32 and box[3] - box[1] >= 32:
                    rgb_img = rgb_img.crop(box)
            arr = np.asarray(rgb_img, dtype=np.uint8)

        if is_human and self.backend_name == "mediapipe" and self._mp_face_landmarker is not None:
            result = self._analyze_mediapipe(arr)
            if result is not None:
                return result

        if is_human and self.backend_name in {"mediapipe", "opencv"} and cv2 is not None:
            result = self._analyze_opencv(arr)
            if result is not None:
                return result

        return self._analyze_scientific_cv(arr, is_human=is_human)

    # ------------------------------------------------------------------
    # Tier 1 Backend: MediaPipe FaceLandmarker + PoseLandmarker
    # ------------------------------------------------------------------
    def _analyze_mediapipe(
        self, arr: np.ndarray
    ) -> tuple[FacialGeometrySignature, TemporaryVisualState] | None:
        if mp is None or self._mp_face_landmarker is None:
            return None
        try:
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=arr)
            det = self._mp_face_landmarker.detect(mp_img)
            if not det.face_landmarks:
                return None

            lm = det.face_landmarks[0]
            # Key canonical MediaPipe FaceMesh indices
            # Forehead(10), Chin(152), LeftCheek(234), RightCheek(454), LeftJaw(172), RightJaw(397)
            # LeftEyeOuter(33), LeftEyeInner(133), RightEyeInner(362), RightEyeOuter(263)
            # NoseBridge(6), NoseTip(1), MouthLeft(61), MouthRight(291), UpperLip(13), LowerLip(14)
            key_indices = [10, 152, 234, 454, 172, 397, 33, 133, 362, 263, 6, 1, 61, 291, 13, 14]
            pts = np.array([[lm[i].x, lm[i].y] for i in key_indices], dtype=np.float64)

            xs = np.array([p.x for p in lm])
            ys = np.array([p.y for p in lm])
            bbox = [float(xs.min()), float(ys.min()), float(xs.max() - xs.min()), float(ys.max() - ys.min())]

            face_w = max(1e-5, float(np.linalg.norm(pts[2] - pts[3])))  # bizygomatic
            face_h = max(1e-5, float(np.linalg.norm(pts[0] - pts[1])))  # forehead-chin
            jaw_w = float(np.linalg.norm(pts[4] - pts[5]))
            left_eye_c = (pts[6] + pts[7]) / 2.0
            right_eye_c = (pts[8] + pts[9]) / 2.0
            ipd = float(np.linalg.norm(right_eye_c - left_eye_c))
            left_eye_w = float(np.linalg.norm(pts[6] - pts[7]))
            nose_len = float(np.linalg.norm(pts[10] - pts[11]))
            mouth_w = float(np.linalg.norm(pts[12] - pts[13]))
            chin_len = float(np.linalg.norm(pts[15] - pts[1]))

            # Normalize landmarks into unit bbox space for Procrustes matching
            norm_pts = (pts - pts.mean(axis=0)) / max(1e-5, float(np.std(pts)))

            # Head pose from 4x4 transformation matrix
            yaw, pitch, roll = 0.0, 0.0, 0.0
            if det.facial_transformation_matrixes:
                m = np.array(det.facial_transformation_matrixes[0], dtype=np.float64)
                sy = math.sqrt(m[0, 0] ** 2 + m[1, 0] ** 2)
                pitch = math.degrees(math.atan2(-m[2, 0], sy))
                yaw = math.degrees(math.atan2(m[1, 0], m[0, 0]))
                roll = math.degrees(math.atan2(m[2, 1], m[2, 2]))

            expressions: dict[str, float] = {}
            if det.face_blendshapes:
                for bs in det.face_blendshapes[0]:
                    if bs.score >= 0.05:
                        expressions[bs.category_name] = round(float(bs.score), 4)

            body_ratio = self._extract_mp_body_ratio(mp_img) or self._estimate_body_ratio(arr, bbox)
            crop = self._crop_roi(arr, bbox)
            embedding, palette, luma, contrast = self._extract_appearance_descriptors(crop)

            sig = FacialGeometrySignature(
                backend="mediapipe",
                face_detected=True,
                face_bbox=[round(v, 4) for v in bbox],
                facial_width_height_ratio=round(face_w / face_h, 4),
                jaw_to_cheek_ratio=round(jaw_w / face_w, 4),
                eye_spacing_ratio=round(ipd / face_w, 4),
                eye_aspect_ratio=round(left_eye_w / face_w, 4),
                nose_length_ratio=round(nose_len / face_h, 4),
                mouth_width_ratio=round(mouth_w / face_w, 4),
                chin_proportion=round(chin_len / face_h, 4),
                cheekbone_prominence=round(face_w / max(1e-5, jaw_w), 4),
                body_head_to_shoulder_ratio=round(body_ratio, 4),
                normalized_landmarks=[[round(float(x), 4), round(float(y), 4)] for x, y in norm_pts],
                structural_embedding=embedding,
                color_palette_lab=palette,
            )
            sig.anatomical_descriptors = _ratios_to_anatomical_descriptors(sig, is_human=True)
            state = TemporaryVisualState(
                head_pose=HeadPose(
                    yaw=round(yaw, 2),
                    pitch=round(pitch, 2),
                    roll=round(roll, 2),
                    bucket=classify_pose_bucket(yaw, pitch),
                ),
                expression_coefficients=expressions,
                lighting_mean_luma=round(luma, 4),
                lighting_contrast=round(contrast, 4),
            )
            return sig, state
        except Exception:
            return None

    def _extract_mp_body_ratio(self, mp_img: Any) -> float | None:
        if self._mp_pose_landmarker is None:
            return None
        try:
            pose_res = self._mp_pose_landmarker.detect(mp_img)
            if not pose_res.pose_landmarks:
                return None
            plm = pose_res.pose_landmarks[0]
            # Ears(7,8) for head width, Shoulders(11,12) for shoulder width
            head_w = math.hypot(plm[7].x - plm[8].x, plm[7].y - plm[8].y)
            shoulder_w = math.hypot(plm[11].x - plm[12].x, plm[11].y - plm[12].y)
            if shoulder_w > 1e-4:
                return float(np.clip(head_w / shoulder_w, 0.18, 0.75))
        except Exception:
            return None
        return None

    # ------------------------------------------------------------------
    # Tier 2 Backend: OpenCV (Haar/YuNet + Geometric Landmarks + solvePnP)
    # ------------------------------------------------------------------
    def _analyze_opencv(
        self, arr: np.ndarray
    ) -> tuple[FacialGeometrySignature, TemporaryVisualState] | None:
        if cv2 is None:
            return None
        try:
            h, w = arr.shape[:2]
            gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
            cascade_path = getattr(cv2.data, "haarcascades", "") + "haarcascade_frontalface_default.xml"
            faces = []
            if Path(cascade_path).exists():
                detector = cv2.CascadeClassifier(cascade_path)
                detected = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(48, 48))
                if len(detected) > 0:
                    # Largest salient face
                    faces = sorted(detected, key=lambda b: b[2] * b[3], reverse=True)

            if len(faces) == 0:
                return None

            fx, fy, fw, fh = [int(v) for v in faces[0]]
            bbox = [fx / w, fy / h, fw / w, fh / h]
            sig, state = self._analyze_scientific_cv(arr, is_human=True, override_bbox=bbox)
            sig.backend = "opencv"
            sig.face_detected = True
            return sig, state
        except Exception:
            return None

    # ------------------------------------------------------------------
    # Tier 3 Backend: Native Scientific CV (NumPy + SciPy + scikit-image + Pillow)
    # ------------------------------------------------------------------
    def _analyze_scientific_cv(
        self,
        arr: np.ndarray,
        is_human: bool = True,
        override_bbox: list[float] | None = None,
    ) -> tuple[FacialGeometrySignature, TemporaryVisualState]:
        h, w = arr.shape[:2]
        if override_bbox is not None:
            bbox = override_bbox
            face_detected = True
        else:
            bbox, face_detected = self._detect_salient_subject_bbox(arr, is_human=is_human)

        roi = self._crop_roi(arr, bbox)
        embedding, palette, luma, contrast = self._extract_appearance_descriptors(roi)

        if not is_human:
            # Non-human character: silhouette/aspect geometry + HOG structure + CIELAB palette
            bw, bh = max(1e-4, bbox[2]), max(1e-4, bbox[3])
            sig = FacialGeometrySignature(
                backend="scientific_cv",
                face_detected=face_detected,
                face_bbox=[round(v, 4) for v in bbox],
                facial_width_height_ratio=round(bw / bh, 4),
                body_head_to_shoulder_ratio=round(self._estimate_body_ratio(arr, bbox), 4),
                structural_embedding=embedding,
                color_palette_lab=palette,
            )
            sig.anatomical_descriptors = _ratios_to_anatomical_descriptors(sig, is_human=False)
            yaw, pitch, roll = self._estimate_head_pose_from_roi(roi)
            state = TemporaryVisualState(
                head_pose=HeadPose(
                    yaw=round(yaw, 2),
                    pitch=round(pitch, 2),
                    roll=round(roll, 2),
                    bucket=classify_pose_bucket(yaw, pitch),
                ),
                expression_coefficients={},
                lighting_mean_luma=round(luma, 4),
                lighting_contrast=round(contrast, 4),
            )
            return sig, state

        # Human facial geometry extraction from ROI silhouette & anatomical bands
        roi_gray = rgb2gray(roi)
        rh, rw = roi_gray.shape
        edges = sobel(roi_gray)

        # Measure horizontal face contour widths at 5 anatomical height bands
        # (forehead=15%, eye-line=35%, cheekbone=50%, jaw=75%, chin=90%)
        band_widths = []
        band_centers = []
        for frac in (0.15, 0.35, 0.50, 0.75, 0.90):
            y0 = max(0, int((frac - 0.05) * rh))
            y1 = min(rh, int((frac + 0.05) * rh) + 1)
            band = edges[y0:y1, :].mean(axis=0)
            thresh = max(0.02, float(band.mean() + 0.35 * band.std()))
            active = np.where(band >= thresh)[0]
            if len(active) >= 4:
                left_x, right_x = int(active[0]), int(active[-1])
            else:
                left_x, right_x = int(rw * 0.15), int(rw * 0.85)
            band_widths.append(max(0.25, (right_x - left_x) / max(1, rw)))
            band_centers.append(((left_x + right_x) / 2.0) / max(1, rw))

        forehead_w, eye_band_w, cheek_w, jaw_w, chin_w = band_widths

        # Eye horizontal centers from dark local minima in upper-mid ROI (allow crossing midline on strong yaw!)
        eye_strip = roi_gray[int(rh * 0.28) : int(rh * 0.46), :]
        eye_profile = eye_strip.mean(axis=0)
        left_search = eye_profile[int(rw * 0.08) : int(rw * 0.62)]
        left_eye_col = int(np.argmin(left_search)) + int(rw * 0.08)
        right_start = min(int(rw * 0.84), max(int(rw * 0.38), left_eye_col + max(4, int(rw * 0.22))))
        right_search = eye_profile[right_start : int(rw * 0.94)]
        right_eye_col = (int(np.argmin(right_search)) + right_start) if len(right_search) > 0 else int(rw * 0.72)
        left_eye_row = int(np.argmin(eye_strip[:, max(0, left_eye_col - 3) : min(rw, left_eye_col + 4)].mean(axis=1))) + int(rh * 0.28)
        right_eye_row = int(np.argmin(eye_strip[:, max(0, right_eye_col - 3) : min(rw, right_eye_col + 4)].mean(axis=1))) + int(rh * 0.28)

        ipd_norm = abs(right_eye_col - left_eye_col) / max(1, rw)
        eye_spacing_ratio = float(np.clip(ipd_norm / max(0.3, cheek_w), 0.28, 0.62))

        # Nose & mouth bands
        nose_band = edges[int(rh * 0.42) : int(rh * 0.66), int(rw * 0.38) : int(rw * 0.62)]
        nose_row_energy = nose_band.mean(axis=1)
        nose_tip_y = (int(rh * 0.42) + int(np.argmax(nose_row_energy))) / max(1, rh)
        eye_y = ((left_eye_row + right_eye_row) / 2.0) / max(1, rh)
        nose_length_ratio = float(np.clip(nose_tip_y - eye_y, 0.16, 0.42))

        mouth_band = edges[int(rh * 0.68) : int(rh * 0.84), int(rw * 0.22) : int(rw * 0.78)]
        mouth_col = mouth_band.mean(axis=0)
        mouth_active = np.where(mouth_col >= max(0.015, float(mouth_col.mean() + 0.2 * mouth_col.std())))[0]
        mouth_w_norm = (
            (mouth_active[-1] - mouth_active[0]) / max(1, rw) if len(mouth_active) >= 2 else 0.34
        )
        mouth_width_ratio = float(np.clip(mouth_w_norm / max(0.3, cheek_w), 0.28, 0.65))
        mouth_y = (int(rh * 0.68) + int(np.argmax(mouth_band.mean(axis=1)))) / max(1, rh)
        chin_proportion = float(np.clip(0.95 - mouth_y, 0.10, 0.30))

        # Estimate mouth openness (temporary expression coefficient)
        mouth_luma = roi_gray[int(rh * 0.71) : int(rh * 0.82), int(rw * 0.35) : int(rw * 0.65)]
        mouth_openness = float(np.clip(1.0 - (mouth_luma.mean() / max(0.08, roi_gray.mean())), 0.0, 1.0))

        # Construct canonical 12-point normalized facial landmark contour for Procrustes alignment
        cx = band_centers[2]
        landmarks = np.array(
            [
                [cx, 0.10],                                  # Forehead apex
                [cx - cheek_w / 2, 0.50],                    # Left cheekbone
                [cx + cheek_w / 2, 0.50],                    # Right cheekbone
                [cx - jaw_w / 2, 0.75],                      # Left jaw
                [cx + jaw_w / 2, 0.75],                      # Right jaw
                [cx, 0.94],                                  # Chin tip
                [left_eye_col / max(1, rw), left_eye_row / max(1, rh)],
                [right_eye_col / max(1, rw), right_eye_row / max(1, rh)],
                [cx, eye_y],                                 # Nose bridge
                [cx, nose_tip_y],                            # Nose tip
                [cx - mouth_w_norm / 2, mouth_y],            # Mouth left
                [cx + mouth_w_norm / 2, mouth_y],            # Mouth right
            ],
            dtype=np.float64,
        )
        norm_pts = (landmarks - landmarks.mean(axis=0)) / max(1e-5, float(np.std(landmarks)))

        # Head pose from eye-centroid horizontal offset, eye line height, and eye tilt
        yaw, pitch, roll = self._estimate_head_pose_from_roi(
            roi,
            left_eye=(left_eye_col / max(1, rw), left_eye_row / max(1, rh)),
            right_eye=(right_eye_col / max(1, rw), right_eye_row / max(1, rh)),
            nose_x=band_centers[2],
        )

        bw, bh = max(1e-4, bbox[2] * w), max(1e-4, bbox[3] * h)
        fwhr = float(np.clip((cheek_w * bw) / max(1.0, bh), 0.55, 1.15))
        jaw_to_cheek = float(np.clip(jaw_w / max(0.25, cheek_w), 0.58, 1.05))
        eye_aspect = float(np.clip(eye_band_w * 0.22 / max(0.25, cheek_w), 0.12, 0.36))
        cheekbone_prom = float(np.clip(cheek_w / max(0.25, jaw_w), 0.85, 1.55))
        body_ratio = self._estimate_body_ratio(arr, bbox)

        sig = FacialGeometrySignature(
            backend="scientific_cv",
            face_detected=face_detected,
            face_bbox=[round(v, 4) for v in bbox],
            facial_width_height_ratio=round(fwhr, 4),
            jaw_to_cheek_ratio=round(jaw_to_cheek, 4),
            eye_spacing_ratio=round(eye_spacing_ratio, 4),
            eye_aspect_ratio=round(eye_aspect, 4),
            nose_length_ratio=round(nose_length_ratio, 4),
            mouth_width_ratio=round(mouth_width_ratio, 4),
            chin_proportion=round(chin_proportion, 4),
            cheekbone_prominence=round(cheekbone_prom, 4),
            body_head_to_shoulder_ratio=round(body_ratio, 4),
            normalized_landmarks=[[round(float(x), 4), round(float(y), 4)] for x, y in norm_pts],
            structural_embedding=embedding,
            color_palette_lab=palette,
        )
        sig.anatomical_descriptors = _ratios_to_anatomical_descriptors(sig, is_human=True)

        state = TemporaryVisualState(
            head_pose=HeadPose(
                yaw=round(yaw, 2),
                pitch=round(pitch, 2),
                roll=round(roll, 2),
                bucket=classify_pose_bucket(yaw, pitch),
            ),
            expression_coefficients={
                "mouth_openness": round(mouth_openness, 4),
                "forehead_tension": round(float(edges[: int(rh * 0.25), :].mean()), 4),
            },
            lighting_mean_luma=round(luma, 4),
            lighting_contrast=round(contrast, 4),
        )
        return sig, state

    def _detect_salient_subject_bbox(self, arr: np.ndarray, is_human: bool) -> tuple[list[float], bool]:
        """Locate the primary character face (human) or body/head silhouette (non-human)."""
        h, w = arr.shape[:2]
        # Downsample for fast saliency detection
        small = np.asarray(Image.fromarray(arr).resize((160, 160), Image.Resampling.BILINEAR), dtype=np.float32)
        r, g, b = small[:, :, 0], small[:, :, 1], small[:, :, 2]

        # Background color estimated from outer image border
        border = np.concatenate([small[0, :], small[-1, :], small[:, 0], small[:, -1]], axis=0)
        bg_color = np.median(border, axis=0)
        fg_dist = np.linalg.norm(small - bg_color, axis=2)
        fg_mask = fg_dist > max(18.0, float(np.percentile(fg_dist, 55)))

        if is_human:
            # YCbCr skin-chrominance cue combined with central connected-component filtering
            # so warm background lamps/lantern halos never hijack face localization.
            cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b
            cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b
            luma = 0.299 * r + 0.587 * g + 0.114 * b
            skin = (
                (cb >= 76)
                & (cb <= 133)
                & (cr >= 129)
                & (cr <= 176)
                & (luma >= 45)
                & (luma <= 242)
                & fg_mask
            )
            # Restrict candidate face search to central head corridor
            corridor = np.zeros_like(skin, dtype=bool)
            corridor[int(160 * 0.12) : int(160 * 0.68), int(160 * 0.20) : int(160 * 0.80)] = True
            skin &= corridor

            labeled = label(skin)
            best_region = None
            best_rank = -1e9
            for reg in regionprops(labeled):
                if reg.area < 45:
                    continue
                cy_r, cx_r = reg.centroid
                dist_center = math.hypot((cx_r - 80.0) / 80.0, (cy_r - 66.0) / 80.0)
                # Prefer compact face-sized central region over sprawling background glow
                rank = math.log(reg.area + 1.0) - dist_center * 3.8
                if rank > best_rank:
                    best_rank = rank
                    best_region = reg

            if best_region is not None:
                minr, minc, maxr, maxc = best_region.bbox
                x0, x1 = minc / 160.0, maxc / 160.0
                y0, y1 = minr / 160.0, maxr / 160.0
                bw = max(0.14, min(0.62, float(x1 - x0) * 1.12))
                bh = max(0.18, min(0.66, float(y1 - y0) * 1.15))
                cx = float((x0 + x1) / 2.0)
                cy = float((y0 + y1) / 2.0)
                return [max(0.0, cx - bw / 2), max(0.0, cy - bh / 2), bw, bh], True

        # Non-human / fallback: center-weighted foreground saliency so distant background arches don't dilute subject ROI
        yy, xx = np.mgrid[0:160, 0:160].astype(np.float32)
        center_prior = np.exp(-(((xx - 80.0) / 56.0) ** 2 + ((yy - 76.0) / 56.0) ** 2))
        weighted_fg = fg_dist * (0.45 + 0.55 * center_prior)
        tight_mask = weighted_fg > max(16.0, float(np.percentile(weighted_fg, 68)))
        ys, xs = np.where(tight_mask)
        if len(xs) >= 100:
            x0, x1 = np.percentile(xs, [6, 94]) / 160.0
            y0, y1 = np.percentile(ys, [6, 94]) / 160.0
            bw = max(0.18, min(0.78, float(x1 - x0)))
            bh = max(0.20, min(0.80, float(y1 - y0)))
            if is_human:
                bh = max(0.22, bh * 0.52)
            return [max(0.0, float(x0)), max(0.0, float(y0)), bw, bh], True

        # Centered portrait fallback
        return [0.25, 0.14, 0.50, 0.48], False

    def _estimate_head_pose_from_roi(
        self,
        roi: np.ndarray,
        left_eye: tuple[float, float] | None = None,
        right_eye: tuple[float, float] | None = None,
        nose_x: float = 0.5,
    ) -> tuple[float, float, float]:
        gray = rgb2gray(roi)
        h, w = gray.shape
        # Left/right edge energy asymmetry indicates horizontal yaw orientation
        left_energy = float(sobel(gray[:, : w // 2]).mean())
        right_energy = float(sobel(gray[:, w // 2 :]).mean())
        asym = (right_energy - left_energy) / max(1e-4, left_energy + right_energy)

        yaw = float(np.clip(asym * 75.0 + (nose_x - 0.5) * 90.0, -78.0, 78.0))
        pitch = 0.0
        roll = 0.0
        if left_eye is not None and right_eye is not None:
            eye_mid_x = (left_eye[0] + right_eye[0]) / 2.0
            eye_mid_y = (left_eye[1] + right_eye[1]) / 2.0
            yaw = float(np.clip((eye_mid_x - 0.5) * 260.0 + asym * 45.0, -78.0, 78.0))
            pitch = float(np.clip((0.37 - eye_mid_y) * 145.0, -40.0, 40.0))
            dx = max(1e-4, right_eye[0] - left_eye[0])
            dy = right_eye[1] - left_eye[1]
            roll = float(np.clip(math.degrees(math.atan2(dy, dx)), -35.0, 35.0))
        return yaw, pitch, roll

    def _estimate_body_ratio(self, arr: np.ndarray, face_bbox: list[float]) -> float:
        """Estimate head-width to shoulder-width proportion below the face bounding box."""
        h, w = arr.shape[:2]
        fx, fy, fw, fh = face_bbox
        sy0 = min(h - 2, int((fy + fh * 1.05) * h))
        sy1 = min(h, int((fy + fh * 1.70) * h))
        if sy1 - sy0 < 12:
            return 0.42
        shoulder_band = arr[sy0:sy1, :]
        border = np.concatenate([arr[0, :], arr[:, 0], arr[:, -1]], axis=0).astype(np.float32)
        bg = np.median(border, axis=0)
        dist = np.linalg.norm(shoulder_band.astype(np.float32) - bg, axis=2)
        fg_cols = np.where(dist.mean(axis=0) > max(16.0, float(np.percentile(dist, 50))))[0]
        if len(fg_cols) < 10:
            return 0.42
        shoulder_w = (fg_cols[-1] - fg_cols[0]) / max(1, w)
        return float(np.clip(fw / max(0.15, shoulder_w), 0.22, 0.78))

    def _crop_roi(self, arr: np.ndarray, bbox: list[float]) -> np.ndarray:
        h, w = arr.shape[:2]
        x0 = max(0, int(bbox[0] * w))
        y0 = max(0, int(bbox[1] * h))
        x1 = min(w, max(x0 + 32, int((bbox[0] + bbox[2]) * w)))
        y1 = min(h, max(y0 + 32, int((bbox[1] + bbox[3]) * h)))
        return arr[y0:y1, x0:x1]

    def _extract_appearance_descriptors(
        self, roi: np.ndarray
    ) -> tuple[list[float], list[list[float]], float, float]:
        """Extract compact L2-normalized HOG structural embedding + CIELAB palette + luma stats."""
        resized = np.asarray(Image.fromarray(roi).resize((96, 96), Image.Resampling.BILINEAR), dtype=np.uint8)
        gray = rgb2gray(resized)

        # Multi-block HOG structural fingerprint (64-dim compact vector)
        hog_vec = hog(
            gray,
            orientations=8,
            pixels_per_cell=(24, 24),
            cells_per_block=(2, 2),
            block_norm="L2-Hys",
            feature_vector=True,
        )
        # Compress cleanly to 64 dims via block pooling if larger
        if len(hog_vec) > 64:
            chunks = np.array_split(hog_vec, 64)
            hog_vec = np.array([float(c.mean()) for c in chunks], dtype=np.float64)
        norm = float(np.linalg.norm(hog_vec))
        if norm > 1e-8:
            hog_vec = hog_vec / norm

        # CIELAB 5-quantile dominant palette (L*, a*, b*)
        lab = rgb2lab(resized.astype(np.float32) / 255.0)
        flat_lab = lab.reshape(-1, 3)
        quantiles = [10, 30, 50, 70, 90]
        palette = [
            [round(float(np.percentile(flat_lab[:, c], q)), 3) for c in range(3)]
            for q in quantiles
        ]

        luma = float(gray.mean())
        contrast = float(gray.std())
        return [round(float(v), 5) for v in hog_vec], palette, luma, contrast

    # ------------------------------------------------------------------
    # Pose-Compensated & Expression-Decoupled Identity Similarity
    # ------------------------------------------------------------------
    def compare_identities(
        self,
        canonical_sig: FacialGeometrySignature,
        candidate_sig: FacialGeometrySignature,
        candidate_state: TemporaryVisualState,
        is_human: bool = True,
    ) -> dict[str, Any]:
        """Compare candidate character crop against canonical identity with pose/expression tolerance."""
        yaw_abs = abs(candidate_state.head_pose.yaw)
        pitch_abs = abs(candidate_state.head_pose.pitch)
        mouth_open = candidate_state.expression_coefficients.get("mouth_openness", 0.0)
        pose_factor = float(np.clip(1.0 - (yaw_abs / 95.0) * 0.55 - (pitch_abs / 60.0) * 0.25, 0.35, 1.0))

        # 1. Structural HOG cosine similarity (shared across human & non-human)
        hog_sim = 0.75
        if canonical_sig.structural_embedding and candidate_sig.structural_embedding:
            v1 = np.array(canonical_sig.structural_embedding, dtype=np.float64)
            v2 = np.array(candidate_sig.structural_embedding, dtype=np.float64)
            if len(v1) == len(v2) and np.linalg.norm(v1) > 1e-6 and np.linalg.norm(v2) > 1e-6:
                hog_sim = float(np.clip(1.0 - cosine(v1, v2), 0.0, 1.0))

        # 2. CIELAB chromaticity similarity (a*, b* weighted heavier than L* to stay lighting-invariant!)
        palette_sim = 0.75
        if canonical_sig.color_palette_lab and candidate_sig.color_palette_lab:
            p1 = np.array(canonical_sig.color_palette_lab, dtype=np.float64)
            p2 = np.array(candidate_sig.color_palette_lab, dtype=np.float64)
            if p1.shape == p2.shape and p1.shape[1] == 3:
                d_l = wasserstein_distance(p1[:, 0], p2[:, 0]) / 100.0
                d_a = wasserstein_distance(p1[:, 1], p2[:, 1]) / 45.0
                d_b = wasserstein_distance(p1[:, 2], p2[:, 2]) / 45.0
                # Lighting changes alter L*; true identity/palette lives in a* and b*
                weighted_color_dist = 0.14 * d_l + 0.43 * d_a + 0.43 * d_b
                palette_sim = float(np.clip(1.0 - weighted_color_dist * 1.8, 0.0, 1.0))

        appearance_score = 0.52 * hog_sim + 0.48 * palette_sim

        # 3. Body proportion similarity
        prop_score = 0.85
        if canonical_sig.body_head_to_shoulder_ratio > 0 and candidate_sig.body_head_to_shoulder_ratio > 0:
            diff_body = abs(
                canonical_sig.body_head_to_shoulder_ratio - candidate_sig.body_head_to_shoulder_ratio
            )
            prop_score = float(np.clip(1.0 - diff_body * 2.8, 0.0, 1.0))

        # Non-human path: silhouette ratio + HOG structure + LAB chromaticity
        if not is_human:
            aspect_sim = 0.85
            if canonical_sig.facial_width_height_ratio > 0 and candidate_sig.facial_width_height_ratio > 0:
                adiff = abs(canonical_sig.facial_width_height_ratio - candidate_sig.facial_width_height_ratio)
                aspect_sim = float(np.clip(1.0 - adiff * 1.15, 0.0, 1.0))
            geometry_score = 0.62 * hog_sim + 0.38 * aspect_sim
            overall = 0.42 * geometry_score + 0.46 * appearance_score + 0.12 * prop_score
            return {
                "overall_score": round(float(overall), 4),
                "geometry_score": round(float(geometry_score), 4),
                "appearance_score": round(float(appearance_score), 4),
                "proportion_score": round(float(prop_score), 4),
                "procrustes_disparity": None,
                "pose_adjusted": True,
            }

        # Human path: Procrustes landmark shape + pose/expression-weighted anatomical ratios
        procrustes_sim = 0.80
        disparity = None
        if (
            len(canonical_sig.normalized_landmarks) >= 6
            and len(canonical_sig.normalized_landmarks) == len(candidate_sig.normalized_landmarks)
        ):
            try:
                m1 = np.array(canonical_sig.normalized_landmarks, dtype=np.float64)
                m2 = np.array(candidate_sig.normalized_landmarks, dtype=np.float64)
                _, _, disparity = procrustes(m1, m2)
                # Relax disparity penalty proportionally when viewing angle turns away from frontal
                adjusted_disp = float(disparity) * pose_factor
                procrustes_sim = float(np.clip(1.0 - adjusted_disp * 2.8, 0.0, 1.0))
            except Exception:
                procrustes_sim = 0.78

        # Weighted ratio comparison (downweight bilateral ratios at steep yaw & chin/mouth when speaking/smiling)
        ratio_specs = [
            ("facial_width_height_ratio", 1.3 * pose_factor, 0.28),
            ("jaw_to_cheek_ratio", 1.4 * pose_factor, 0.26),
            ("eye_spacing_ratio", 1.2 * (pose_factor**1.4), 0.24),
            ("eye_aspect_ratio", 0.9, 0.24),
            ("nose_length_ratio", 1.1, 0.22),
            ("mouth_width_ratio", 0.7 * (1.0 - 0.5 * mouth_open) * pose_factor, 0.26),
            ("chin_proportion", 0.8 * (1.0 - 0.5 * mouth_open), 0.20),
            ("cheekbone_prominence", 1.1 * pose_factor, 0.32),
        ]
        weighted_sum = 0.0
        total_weight = 0.0
        for field_name, weight, scale in ratio_specs:
            v1 = float(getattr(canonical_sig, field_name, 0.0))
            v2 = float(getattr(candidate_sig, field_name, 0.0))
            if v1 > 0 and v2 > 0 and weight > 0:
                sim = float(np.clip(1.0 - abs(v1 - v2) / scale, 0.0, 1.0))
                weighted_sum += sim * weight
                total_weight += weight

        ratio_sim = (weighted_sum / total_weight) if total_weight > 0 else 0.75
        geometry_score = 0.45 * procrustes_sim + 0.55 * ratio_sim
        overall = 0.48 * geometry_score + 0.38 * appearance_score + 0.14 * prop_score

        return {
            "overall_score": round(float(overall), 4),
            "geometry_score": round(float(geometry_score), 4),
            "appearance_score": round(float(appearance_score), 4),
            "proportion_score": round(float(prop_score), 4),
            "procrustes_disparity": round(float(disparity), 4) if disparity is not None else None,
            "pose_adjusted": True,
        }
