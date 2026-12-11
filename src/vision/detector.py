"""MTCNN multi-face detection and eye-landmark face alignment."""

import io
import math
from typing import Union
import cv2
import numpy as np
from PIL import Image, ImageOps
import torch
from facenet_pytorch import MTCNN
from facenet_pytorch.models.mtcnn import extract_face, fixed_image_standardization

import config
from src.database.models import DetectedFace


ImageSource = Union[Image.Image, np.ndarray, bytes, io.BytesIO]


def load_pil_rgb(source: ImageSource) -> Image.Image:
    """Convert an uploaded file, bytes buffer, NumPy array, or PIL image into RGB PIL.Image."""
    if isinstance(source, Image.Image):
        img = ImageOps.exif_transpose(source)
        return img.convert("RGB")

    if isinstance(source, np.ndarray):
        arr = source
        if arr.ndim == 2:
            arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
        elif arr.shape[2] == 4:
            arr = cv2.cvtColor(arr, cv2.COLOR_RGBA2RGB)
        return Image.fromarray(arr.astype(np.uint8)).convert("RGB")

    if isinstance(source, (bytes, bytearray)):
        img = Image.open(io.BytesIO(source))
        img = ImageOps.exif_transpose(img)
        return img.convert("RGB")

    if hasattr(source, "read"):
        raw = source.read()
        if hasattr(source, "seek"):
            source.seek(0)
        img = Image.open(io.BytesIO(raw))
        img = ImageOps.exif_transpose(img)
        return img.convert("RGB")

    raise TypeError(f"Unsupported image source type: {type(source)}")


def enhance_low_light_rgb(
    pil_image: Image.Image,
    dark_threshold: float = 80.0,
    force: bool = False,
) -> Image.Image:
    """Apply gentle LAB-space CLAHE enhancement when an image is underexposed/low-light."""
    rgb = np.array(pil_image.convert("RGB"))
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    mean_l = float(l_chan.mean())
    if not force and mean_l >= dark_threshold:
        return pil_image

    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_chan)
    merged = cv2.merge((l_eq, a_chan, b_chan))
    enhanced_rgb = cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)
    return Image.fromarray(enhanced_rgb)


def compute_image_sharpness(
    pil_image: Image.Image,
    box: tuple[int, int, int, int] | None = None,
) -> float:
    """Estimate focus sharpness using variance of the Laplacian (higher = sharper)."""
    rgb = np.array(pil_image.convert("RGB"))
    if box is not None:
        h, w = rgb.shape[:2]
        x1 = max(0, min(w - 1, int(box[0])))
        y1 = max(0, min(h - 1, int(box[1])))
        x2 = max(x1 + 1, min(w, int(box[2])))
        y2 = max(y1 + 1, min(h, int(box[3])))
        roi = rgb[y1:y2, x1:x2]
    else:
        roi = rgb
    gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _align_image_by_eyes(
    pil_image: Image.Image,
    box: np.ndarray,
    landmarks: np.ndarray,
) -> tuple[Image.Image, np.ndarray]:
    """Rotate image around the eye midpoint so eyes lie horizontally, updating bounding box."""
    left_eye = landmarks[0]
    right_eye = landmarks[1]
    dx = float(right_eye[0] - left_eye[0])
    dy = float(right_eye[1] - left_eye[1])
    angle_deg = math.degrees(math.atan2(dy, dx))

    # Skip tiny or implausible extreme rotations
    if abs(angle_deg) < 1.5 or abs(angle_deg) > 45.0:
        return pil_image, box

    eye_center = (
        float((left_eye[0] + right_eye[0]) / 2.0),
        float((left_eye[1] + right_eye[1]) / 2.0),
    )

    rgb_np = np.array(pil_image)
    h, w = rgb_np.shape[:2]
    rot_mat = cv2.getRotationMatrix2D(eye_center, angle_deg, 1.0)
    aligned_np = cv2.warpAffine(
        rgb_np,
        rot_mat,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REFLECT_101,
    )

    x1, y1, x2, y2 = [float(v) for v in box]
    corners = np.array(
        [[x1, y1, 1.0], [x2, y1, 1.0], [x2, y2, 1.0], [x1, y2, 1.0]],
        dtype=np.float32,
    )
    transformed = (rot_mat @ corners.T).T
    new_box = np.array(
        [
            max(0.0, float(transformed[:, 0].min())),
            max(0.0, float(transformed[:, 1].min())),
            min(float(w), float(transformed[:, 0].max())),
            min(float(h), float(transformed[:, 1].max())),
        ],
        dtype=np.float32,
    )
    return Image.fromarray(aligned_np), new_box


class FaceDetector:
    """Detects and aligns one or more faces using MTCNN."""

    def __init__(
        self,
        image_size: int = config.MTCNN_IMAGE_SIZE,
        margin: int = config.MTCNN_MARGIN,
        min_face_size: int = config.MTCNN_MIN_FACE_SIZE,
        thresholds: tuple[float, float, float] = config.MTCNN_THRESHOLDS,
        device: str | None = None,
    ) -> None:
        self.image_size = image_size
        self.margin = margin
        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.mtcnn = MTCNN(
            image_size=image_size,
            margin=margin,
            min_face_size=min_face_size,
            thresholds=list(thresholds),
            keep_all=True,
            post_process=True,
            device=self.device,
        )

    def detect_and_align(
        self,
        source: ImageSource,
        min_prob: float = config.DEFAULT_MIN_DETECTION_PROB,
    ) -> list[DetectedFace]:
        """Detect all faces in an image (with low-light CLAHE fallback) and return aligned (3, 160, 160) tensors."""
        raw_pil = load_pil_rgb(source)
        pil_image = enhance_low_light_rgb(raw_pil)
        boxes, probs, landmarks = self.mtcnn.detect(pil_image, landmarks=True)

        # Fallback: if no face found and image wasn't enhanced yet, try CLAHE once
        if (boxes is None or len(boxes) == 0) and pil_image is raw_pil:
            enhanced = enhance_low_light_rgb(raw_pil, force=True)
            boxes, probs, landmarks = self.mtcnn.detect(enhanced, landmarks=True)
            if boxes is not None and len(boxes) > 0:
                pil_image = enhanced

        if boxes is None or len(boxes) == 0:
            return []

        detected_faces: list[DetectedFace] = []
        img_w, img_h = pil_image.size

        for idx, (box, prob) in enumerate(zip(boxes, probs)):
            if prob is None or float(prob) < min_prob:
                continue

            face_landmarks = landmarks[idx] if landmarks is not None else None
            aligned_img = pil_image
            crop_box = np.asarray(box, dtype=np.float32)

            if face_landmarks is not None:
                aligned_img, crop_box = _align_image_by_eyes(
                    pil_image, crop_box, np.asarray(face_landmarks, dtype=np.float32)
                )

            # Clamp display box to original image bounds
            x1 = max(0, int(round(box[0])))
            y1 = max(0, int(round(box[1])))
            x2 = min(img_w, int(round(box[2])))
            y2 = min(img_h, int(round(box[3])))
            if x2 <= x1 or y2 <= y1:
                continue

            face_tensor = extract_face(
                aligned_img,
                crop_box,
                image_size=self.image_size,
                margin=self.margin,
                save_path=None,
            )
            face_tensor = fixed_image_standardization(face_tensor)

            detected_faces.append(
                DetectedFace(
                    box=(x1, y1, x2, y2),
                    detection_prob=float(prob),
                    landmarks=face_landmarks,
                    aligned_tensor=face_tensor,
                )
            )

        # Deterministic left-to-right ordering for multi-face classroom images
        detected_faces.sort(key=lambda f: (f.box[0], f.box[1]))
        return detected_faces
