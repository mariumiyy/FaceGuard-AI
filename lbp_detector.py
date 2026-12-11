"""Strategy 2: Print/Screen spoof detection using Local Binary Patterns (LBP) texture features."""

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Optional, Sequence
import cv2
import joblib
import numpy as np
from skimage.feature import local_binary_pattern
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import config
from src.vision.detector import ImageSource, load_pil_rgb


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


@dataclass
class LBPResult:
    """LBP texture-based spoof detection outcome."""

    passed: bool
    status: str  # "LIVE_TEXTURE", "SPOOF_SUSPECTED", or "MODEL_NOT_TRAINED"
    live_probability: float
    spoof_probability: float
    threshold: float
    processing_time_ms: float
    reason: str


def extract_lbp_features(
    image_source: ImageSource,
    face_box: Optional[tuple[int, int, int, int]] = None,
    roi_size: tuple[int, int] = (128, 128),
) -> np.ndarray:
    """Extract multi-channel, multi-scale uniform LBP histogram features (88-D vector).

    Combines:
    - Grayscale uniform LBP (P=8, R=1) -> 10 bins
    - Grayscale uniform LBP (P=16, R=2) -> 18 bins
    - Grayscale 2x2 spatial grid uniform LBP (P=8, R=1) -> 4 * 10 = 40 bins
    - YCrCb Cr-channel uniform LBP (P=8, R=1) -> 10 bins (captures print/screen chroma artifacts)
    - HSV S-channel uniform LBP (P=8, R=1) -> 10 bins
    """
    rgb = np.array(load_pil_rgb(image_source))
    h, w = rgb.shape[:2]

    if face_box is not None:
        x1, y1, x2, y2 = face_box
        x1 = max(0, min(w - 1, int(x1)))
        y1 = max(0, min(h - 1, int(y1)))
        x2 = max(x1 + 1, min(w, int(x2)))
        y2 = max(y1 + 1, min(h, int(y2)))
        roi = rgb[y1:y2, x1:x2]
    else:
        roi = rgb

    roi_resized = cv2.resize(roi, roi_size, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(roi_resized, cv2.COLOR_RGB2GRAY)
    ycrcb = cv2.cvtColor(roi_resized, cv2.COLOR_RGB2YCrCb)
    hsv = cv2.cvtColor(roi_resized, cv2.COLOR_RGB2HSV)

    def _lbp_hist(channel: np.ndarray, p: int, r: int) -> np.ndarray:
        lbp = local_binary_pattern(channel, P=p, R=r, method="uniform")
        n_bins = p + 2
        hist, _ = np.histogram(lbp.ravel(), bins=n_bins, range=(0, n_bins))
        hist = hist.astype(np.float32)
        total = float(hist.sum())
        return hist / total if total > 0 else hist

    feat_parts: list[np.ndarray] = [
        _lbp_hist(gray, p=8, r=1),
        _lbp_hist(gray, p=16, r=2),
        _lbp_hist(ycrcb[:, :, 1], p=8, r=1),
        _lbp_hist(hsv[:, :, 1], p=8, r=1),
    ]

    # 2x2 spatial grid on grayscale (P=8, R=1)
    half_h, half_w = roi_size[1] // 2, roi_size[0] // 2
    for row_idx in range(2):
        for col_idx in range(2):
            patch = gray[
                row_idx * half_h : (row_idx + 1) * half_h,
                col_idx * half_w : (col_idx + 1) * half_w,
            ]
            feat_parts.append(_lbp_hist(patch, p=8, r=1))

    return np.concatenate(feat_parts).astype(np.float32)


def load_labeled_images_from_folders(
    real_dir: Path,
    spoof_dir: Path,
    detector=None,
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """Load properly labelled real (y=1) and spoof (y=0) images and extract LBP features."""
    features: list[np.ndarray] = []
    labels: list[int] = []
    metadata: list[dict] = []

    for label, folder, label_name in ((1, real_dir, "real"), (0, spoof_dir, "spoof")):
        if not folder.exists():
            continue
        files = sorted(
            p for p in folder.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        for img_path in files:
            pil_img = load_pil_rgb(img_path.read_bytes())
            face_box = None
            if detector is not None:
                faces = detector.detect_and_align(pil_img, min_prob=0.85)
                if faces:
                    face_box = faces[0].box
            vec = extract_lbp_features(pil_img, face_box=face_box)
            features.append(vec)
            labels.append(label)
            metadata.append(
                {
                    "path": str(img_path),
                    "label": label,
                    "label_name": label_name,
                    "face_cropped": face_box is not None,
                }
            )

    if not features:
        return (
            np.empty((0, 88), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
            metadata,
        )

    return np.stack(features), np.asarray(labels, dtype=np.int64), metadata


class LBPSpoofDetector:
    """Baseline real-vs-spoof texture classifier trained on LBP features."""

    def __init__(self, model_path: Optional[Path] = None) -> None:
        self.model_path = Path(model_path) if model_path else config.LBP_MODEL_PATH
        self.pipeline: Optional[Pipeline] = None
        if self.model_path.exists():
            self.load(self.model_path)

    @property
    def is_trained(self) -> bool:
        return self.pipeline is not None

    def fit(self, X: np.ndarray, y: np.ndarray) -> dict:
        """Train StandardScaler + balanced LogisticRegression on labeled LBP vectors (1=real, 0=spoof)."""
        X_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y, dtype=np.int64)
        unique_classes = set(np.unique(y_arr).tolist())
        if unique_classes != {0, 1}:
            raise ValueError(
                f"Training labels must contain both spoof (0) and real (1); got {unique_classes}."
            )

        self.pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        C=1.0,
                        random_state=42,
                    ),
                ),
            ]
        )
        self.pipeline.fit(X_arr, y_arr)

        preds = self.pipeline.predict(X_arr)
        train_acc = float(np.mean(preds == y_arr))
        return {
            "total_samples": int(len(y_arr)),
            "real_samples": int(np.sum(y_arr == 1)),
            "spoof_samples": int(np.sum(y_arr == 0)),
            "train_accuracy": train_acc,
        }

    def save(self, model_path: Optional[Path] = None) -> Path:
        """Persist trained LBP pipeline to disk."""
        if self.pipeline is None:
            raise RuntimeError("Cannot save untrained LBP model.")
        target = Path(model_path) if model_path else self.model_path
        target.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.pipeline, target)
        return target

    def load(self, model_path: Optional[Path] = None) -> None:
        """Load a previously trained LBP pipeline from disk."""
        target = Path(model_path) if model_path else self.model_path
        self.pipeline = joblib.load(target)

    def predict(
        self,
        image_source: ImageSource,
        face_box: Optional[tuple[int, int, int, int]] = None,
        threshold: float = config.DEFAULT_LBP_THRESHOLD,
    ) -> LBPResult:
        """Predict whether a single face image has live or spoof texture."""
        start = time.perf_counter()
        if self.pipeline is None:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            return LBPResult(
                passed=False,
                status="MODEL_NOT_TRAINED",
                live_probability=0.0,
                spoof_probability=0.0,
                threshold=threshold,
                processing_time_ms=elapsed_ms,
                reason="LBP classifier has not been trained on labeled real/spoof samples yet.",
            )

        feat = extract_lbp_features(image_source, face_box=face_box).reshape(1, -1)
        probs = self.pipeline.predict_proba(feat)[0]
        classes = list(self.pipeline.classes_)
        live_idx = classes.index(1)
        spoof_idx = classes.index(0)

        live_prob = float(probs[live_idx])
        spoof_prob = float(probs[spoof_idx])
        passed = live_prob >= threshold
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        return LBPResult(
            passed=passed,
            status="LIVE_TEXTURE" if passed else "SPOOF_SUSPECTED",
            live_probability=live_prob,
            spoof_probability=spoof_prob,
            threshold=threshold,
            processing_time_ms=elapsed_ms,
            reason=(
                f"Live texture score {live_prob:.2f} >= {threshold:.2f}."
                if passed
                else f"Suspicious print/screen texture detected (live score {live_prob:.2f} < {threshold:.2f})."
            ),
        )

    def evaluate_sequence(
        self,
        frames: Sequence[ImageSource],
        face_boxes: Optional[Sequence[Optional[tuple[int, int, int, int]]]] = None,
        threshold: float = config.DEFAULT_LBP_THRESHOLD,
    ) -> LBPResult:
        """Evaluate LBP texture across a sequence of frames by averaging live probabilities."""
        start = time.perf_counter()
        if self.pipeline is None:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            return LBPResult(
                passed=False,
                status="MODEL_NOT_TRAINED",
                live_probability=0.0,
                spoof_probability=0.0,
                threshold=threshold,
                processing_time_ms=elapsed_ms,
                reason="LBP classifier has not been trained on labeled real/spoof samples yet.",
            )

        if not frames:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            return LBPResult(
                passed=False,
                status="SPOOF_SUSPECTED",
                live_probability=0.0,
                spoof_probability=1.0,
                threshold=threshold,
                processing_time_ms=elapsed_ms,
                reason="No frames provided for LBP evaluation.",
            )

        live_probs: list[float] = []
        for idx, frame in enumerate(frames):
            box = face_boxes[idx] if face_boxes is not None and idx < len(face_boxes) else None
            res = self.predict(frame, face_box=box, threshold=threshold)
            live_probs.append(res.live_probability)

        mean_live = float(np.mean(live_probs))
        mean_spoof = 1.0 - mean_live
        passed = mean_live >= threshold
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        return LBPResult(
            passed=passed,
            status="LIVE_TEXTURE" if passed else "SPOOF_SUSPECTED",
            live_probability=mean_live,
            spoof_probability=mean_spoof,
            threshold=threshold,
            processing_time_ms=elapsed_ms,
            reason=(
                f"Mean live texture score across {len(frames)} frame(s): {mean_live:.2f} >= {threshold:.2f}."
                if passed
                else f"Suspicious print/screen texture (mean live score {mean_live:.2f} < {threshold:.2f})."
            ),
        )
