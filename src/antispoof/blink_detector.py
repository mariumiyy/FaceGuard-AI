"""Strategy 1: Blink-based liveness detection using MediaPipe Face Mesh and Eye Aspect Ratio (EAR).

Limitation note: Blink detection confirms eye movement in a frame sequence and helps reject
static printed photos, but blink detection alone does NOT defeat video replay attacks
where a recorded video already contains natural blinks.
"""

from dataclasses import dataclass, field
import time
from typing import Optional, Sequence
import mediapipe as mp
import numpy as np

import config
from src.vision.detector import ImageSource, load_pil_rgb


# MediaPipe Face Mesh 6-point landmark indices for each eye: [p1, p2, p3, p4, p5, p6]
LEFT_EYE_INDICES: tuple[int, ...] = (33, 160, 158, 133, 153, 144)
RIGHT_EYE_INDICES: tuple[int, ...] = (362, 385, 387, 263, 373, 380)


@dataclass
class FrameEyeObservation:
    """Per-frame Eye Aspect Ratio observation and eye-visibility status."""

    frame_index: int
    face_detected: bool
    eyes_detected: bool
    left_ear: Optional[float]
    right_ear: Optional[float]
    avg_ear: Optional[float]
    reason: str = ""


@dataclass
class BlinkChallengeResult:
    """Aggregated blink liveness decision over a sequence of frames."""

    passed: bool
    status: str  # "LIVE_BLINK_VERIFIED", "NO_BLINK_DETECTED", "EYES_NOT_DETECTED", "INSUFFICIENT_FRAMES"
    blink_count: int
    total_frames: int
    eyes_detected_frames: int
    eye_detection_rate: float
    min_ear_observed: Optional[float]
    max_ear_observed: Optional[float]
    ear_threshold: float
    processing_time_ms: float
    reason: str
    observations: list[FrameEyeObservation] = field(default_factory=list)


def compute_ear(eye_points: np.ndarray) -> float:
    """Compute Eye Aspect Ratio (EAR) from 6 (x, y) eye landmarks.

    EAR = (||p2 - p6|| + ||p3 - p5||) / (2 * ||p1 - p4||)
    """
    pts = np.asarray(eye_points, dtype=np.float32)
    if pts.shape != (6, 2):
        raise ValueError(f"Expected 6x2 eye landmark array, got {pts.shape}.")

    horiz = float(np.linalg.norm(pts[0] - pts[3]))
    if horiz < 1e-6:
        return 0.0

    vert_1 = float(np.linalg.norm(pts[1] - pts[5]))
    vert_2 = float(np.linalg.norm(pts[2] - pts[4]))
    return (vert_1 + vert_2) / (2.0 * horiz)


class BlinkDetector:
    """Detects facial landmarks with MediaPipe and verifies a natural blink challenge."""

    def __init__(
        self,
        ear_threshold: float = config.DEFAULT_EAR_THRESHOLD,
        consec_frames: int = config.DEFAULT_EAR_CONSEC_FRAMES,
        min_blinks: int = config.DEFAULT_MIN_BLINKS,
        min_eye_detection_ratio: float = 0.50,
        min_detection_confidence: float = 0.50,
    ) -> None:
        self.ear_threshold = float(ear_threshold)
        self.consec_frames = int(consec_frames)
        self.min_blinks = int(min_blinks)
        self.min_eye_detection_ratio = float(min_eye_detection_ratio)
        self.min_detection_confidence = float(min_detection_confidence)
        self._face_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=self.min_detection_confidence,
        )

    def _extract_eye_points(
        self,
        landmarks,
        indices: tuple[int, ...],
        width: int,
        height: int,
    ) -> tuple[bool, Optional[np.ndarray]]:
        coords = []
        for idx in indices:
            lm = landmarks[idx]
            if not (0.0 <= lm.x <= 1.0 and 0.0 <= lm.y <= 1.0):
                return False, None
            coords.append([lm.x * width, lm.y * height])
        pts = np.asarray(coords, dtype=np.float32)
        eye_width = float(np.linalg.norm(pts[0] - pts[3]))
        if eye_width < 4.0:
            return False, None
        return True, pts

    def analyze_frame(
        self,
        frame_source: ImageSource,
        frame_index: int = 0,
    ) -> FrameEyeObservation:
        """Detect facial landmarks on a single RGB frame and compute left/right EAR."""
        rgb = np.array(load_pil_rgb(frame_source))
        height, width = rgb.shape[:2]
        result = self._face_mesh.process(rgb)

        if not result.multi_face_landmarks:
            return FrameEyeObservation(
                frame_index=frame_index,
                face_detected=False,
                eyes_detected=False,
                left_ear=None,
                right_ear=None,
                avg_ear=None,
                reason="No face detected by facial landmark detector.",
            )

        landmarks = result.multi_face_landmarks[0].landmark
        left_ok, left_pts = self._extract_eye_points(
            landmarks, LEFT_EYE_INDICES, width, height
        )
        right_ok, right_pts = self._extract_eye_points(
            landmarks, RIGHT_EYE_INDICES, width, height
        )

        if not (left_ok and right_ok and left_pts is not None and right_pts is not None):
            return FrameEyeObservation(
                frame_index=frame_index,
                face_detected=True,
                eyes_detected=False,
                left_ear=None,
                right_ear=None,
                avg_ear=None,
                reason="Eyes could not be detected reliably (occluded, out of frame, or too small).",
            )

        left_ear = compute_ear(left_pts)
        right_ear = compute_ear(right_pts)
        avg_ear = (left_ear + right_ear) / 2.0

        return FrameEyeObservation(
            frame_index=frame_index,
            face_detected=True,
            eyes_detected=True,
            left_ear=left_ear,
            right_ear=right_ear,
            avg_ear=avg_ear,
            reason="OK",
        )

    def evaluate_observations(
        self,
        observations: Sequence[FrameEyeObservation],
        elapsed_ms: float = 0.0,
    ) -> BlinkChallengeResult:
        """Evaluate blink transitions over precomputed FrameEyeObservation records."""
        total_frames = len(observations)
        if total_frames < max(3, self.consec_frames + 2):
            eyes_cnt = sum(1 for o in observations if o.eyes_detected)
            rate = eyes_cnt / total_frames if total_frames else 0.0
            return BlinkChallengeResult(
                passed=False,
                status="INSUFFICIENT_FRAMES",
                blink_count=0,
                total_frames=total_frames,
                eyes_detected_frames=eyes_cnt,
                eye_detection_rate=rate,
                min_ear_observed=None,
                max_ear_observed=None,
                ear_threshold=self.ear_threshold,
                processing_time_ms=elapsed_ms,
                reason=(
                    f"At least {max(3, self.consec_frames + 2)} sequential frames are required "
                    f"to observe a full open -> close -> open blink (received {total_frames})."
                ),
                observations=list(observations),
            )

        valid_ears_all: list[float] = [
            obs.avg_ear for obs in observations if obs.eyes_detected and obs.avg_ear is not None
        ]
        # Adaptive EAR threshold: accommodates natural variation in eye anatomy while
        # still strictly rejecting static photos (requires >= 0.045 EAR dip from open baseline).
        effective_threshold = self.ear_threshold
        if valid_ears_all:
            open_baseline = float(np.percentile(valid_ears_all, 75))
            min_observed = float(min(valid_ears_all))
            if (open_baseline - min_observed) >= 0.045:
                adaptive_thresh = min(0.25, open_baseline * 0.78)
                effective_threshold = max(self.ear_threshold, adaptive_thresh)

        blink_count = 0
        closed_streak = 0
        seen_open_before_close = False
        eyes_detected_frames = 0
        valid_ears: list[float] = []

        for obs in observations:
            if not obs.eyes_detected or obs.avg_ear is None:
                # Reset streak when eyes disappear so missing eyes never fake a blink
                closed_streak = 0
                continue

            eyes_detected_frames += 1
            valid_ears.append(obs.avg_ear)

            if obs.avg_ear < effective_threshold:
                if seen_open_before_close:
                    closed_streak += 1
            else:
                if closed_streak >= self.consec_frames:
                    blink_count += 1
                closed_streak = 0
                seen_open_before_close = True

        eye_rate = eyes_detected_frames / total_frames
        min_ear = min(valid_ears) if valid_ears else None
        max_ear = max(valid_ears) if valid_ears else None

        if eyes_detected_frames == 0 or eye_rate < self.min_eye_detection_ratio:
            return BlinkChallengeResult(
                passed=False,
                status="EYES_NOT_DETECTED",
                blink_count=0,
                total_frames=total_frames,
                eyes_detected_frames=eyes_detected_frames,
                eye_detection_rate=eye_rate,
                min_ear_observed=min_ear,
                max_ear_observed=max_ear,
                ear_threshold=self.ear_threshold,
                processing_time_ms=elapsed_ms,
                reason=(
                    f"Eyes detected in only {eyes_detected_frames}/{total_frames} frames "
                    f"({eye_rate:.0%}); cannot verify natural blink."
                ),
                observations=list(observations),
            )

        passed = blink_count >= self.min_blinks
        status = "LIVE_BLINK_VERIFIED" if passed else "NO_BLINK_DETECTED"
        reason = (
            f"Verified {blink_count} natural blink(s) across {eyes_detected_frames} eye-visible frames."
            if passed
            else f"Detected {blink_count} blink(s); required at least {self.min_blinks} natural blink(s)."
        )

        return BlinkChallengeResult(
            passed=passed,
            status=status,
            blink_count=blink_count,
            total_frames=total_frames,
            eyes_detected_frames=eyes_detected_frames,
            eye_detection_rate=eye_rate,
            min_ear_observed=min_ear,
            max_ear_observed=max_ear,
            ear_threshold=self.ear_threshold,
            processing_time_ms=elapsed_ms,
            reason=reason,
            observations=list(observations),
        )

    def evaluate_sequence(self, frames: Sequence[ImageSource]) -> BlinkChallengeResult:
        """Run MediaPipe landmark extraction + EAR blink detection on a frame sequence."""
        start = time.perf_counter()
        observations = [
            self.analyze_frame(frame, frame_index=idx)
            for idx, frame in enumerate(frames)
        ]
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return self.evaluate_observations(observations, elapsed_ms=elapsed_ms)

    def close(self) -> None:
        """Release underlying MediaPipe resources."""
        if self._face_mesh is not None:
            self._face_mesh.close()
