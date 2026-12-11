"""Attendance marking workflow combining liveness verification, recognition, and duplicate protection."""

from dataclasses import dataclass
from typing import Optional, Sequence

import config
from src.antispoof.blink_detector import BlinkChallengeResult, BlinkDetector
from src.antispoof.fusion import LivenessFusionResult, LivenessMode, evaluate_liveness_fusion
from src.antispoof.lbp_detector import LBPSpoofDetector
from src.database.db_manager import DatabaseManager
from src.database.models import RecognitionResult
from src.services.enrollment_service import EnrollmentService
from src.vision.detector import ImageSource, compute_image_sharpness, load_pil_rgb


@dataclass
class AttendanceFaceOutcome:
    """Per-face outcome of an attendance scan."""

    recognition: RecognitionResult
    action: str  # "MARKED", "DUPLICATE_PREVENTED", "FLAGGED_FOR_REVIEW", "REJECTED_UNKNOWN", "LIVENESS_FAILED"
    message: str
    attendance_id: Optional[int] = None


@dataclass
class AttendanceSessionResult:
    """Overall result of an attendance capture attempt."""

    liveness: LivenessFusionResult
    reference_frame_index: int
    outcomes: list[AttendanceFaceOutcome]


class AttendanceService:
    """Marks attendance only after passing both liveness verification and face recognition."""

    def __init__(
        self,
        db: DatabaseManager,
        enrollment_service: EnrollmentService,
        blink_detector: BlinkDetector,
        lbp_detector: LBPSpoofDetector,
    ) -> None:
        self.db = db
        self.enrollment_service = enrollment_service
        self.blink_detector = blink_detector
        self.lbp_detector = lbp_detector

    def _select_best_reference_frame(
        self,
        frames: Sequence[ImageSource],
        blink_res: Optional[BlinkChallengeResult] = None,
    ) -> int:
        """Select the sharpest, eyes-open frame from a sequence instead of blindly picking the middle frame."""
        n = len(frames)
        if n <= 1:
            return 0

        candidate_indices: list[int] = []
        if blink_res is not None and blink_res.observations:
            # Prefer frames where eyes are clearly detected and open above threshold
            open_indices = [
                obs.frame_index
                for obs in blink_res.observations
                if obs.eyes_detected
                and obs.avg_ear is not None
                and obs.avg_ear >= blink_res.ear_threshold
                and 0 <= obs.frame_index < n
            ]
            if open_indices:
                candidate_indices = open_indices
            else:
                detected_indices = [
                    obs.frame_index
                    for obs in blink_res.observations
                    if obs.face_detected and 0 <= obs.frame_index < n
                ]
                candidate_indices = detected_indices

        if not candidate_indices:
            # Sample up to 7 evenly spaced frames for sharpness scoring
            step = max(1, n // 7)
            candidate_indices = list(range(0, n, step))

        best_idx = candidate_indices[len(candidate_indices) // 2]
        best_score = -1.0
        for idx in candidate_indices:
            try:
                pil_frame = load_pil_rgb(frames[idx])
                sharpness = compute_image_sharpness(pil_frame)
                if sharpness > best_score:
                    best_score = sharpness
                    best_idx = idx
            except Exception:
                continue
        return best_idx

    def _extract_lbp_sample_frames_and_boxes(
        self,
        frames: Sequence[ImageSource],
        min_detection_prob: float = config.DEFAULT_MIN_DETECTION_PROB,
    ) -> tuple[list[ImageSource], list[Optional[tuple[int, int, int, int]]]]:
        """Sample up to 5 frames and extract MTCNN face ROIs so LBP evaluates face texture, not background."""
        n = len(frames)
        if n <= 5:
            indices = list(range(n))
        else:
            step = max(1, n // 5)
            indices = list(range(0, n, step))[:5]

        sampled_frames: list[ImageSource] = []
        face_boxes: list[Optional[tuple[int, int, int, int]]] = []
        for idx in indices:
            frm = frames[idx]
            sampled_frames.append(frm)
            try:
                faces = self.enrollment_service.detector.detect_and_align(
                    frm, min_prob=min_detection_prob
                )
                face_boxes.append(faces[0].box if faces else None)
            except Exception:
                face_boxes.append(None)
        return sampled_frames, face_boxes

    def verify_liveness(
        self,
        frames: Sequence[ImageSource],
        mode: LivenessMode = "blink_only",
        lbp_threshold: float = config.DEFAULT_LBP_THRESHOLD,
        min_detection_prob: float = config.DEFAULT_MIN_DETECTION_PROB,
    ) -> tuple[LivenessFusionResult, Optional[BlinkChallengeResult]]:
        """Run the selected liveness verification strategy on a sequence of frames."""
        blink_res = None
        lbp_res = None

        if mode in ("blink_only", "combined"):
            blink_res = self.blink_detector.evaluate_sequence(frames)
        if mode in ("lbp_only", "combined"):
            lbp_frames, face_boxes = self._extract_lbp_sample_frames_and_boxes(
                frames, min_detection_prob=min_detection_prob
            )
            lbp_res = self.lbp_detector.evaluate_sequence(
                lbp_frames, face_boxes=face_boxes, threshold=lbp_threshold
            )

        fusion = evaluate_liveness_fusion(
            mode=mode,
            blink_result=blink_res,
            lbp_result=lbp_res,
        )
        return fusion, blink_res

    def process_attendance_sequence(
        self,
        frames: Sequence[ImageSource],
        course: str,
        session_label: str = "Session-1",
        attendance_date: Optional[str] = None,
        liveness_mode: LivenessMode = "blink_only",
        recognition_threshold: float = config.DEFAULT_RECOGNITION_THRESHOLD,
        review_threshold: float = config.DEFAULT_REVIEW_THRESHOLD,
        lbp_threshold: float = config.DEFAULT_LBP_THRESHOLD,
        min_detection_prob: float = config.DEFAULT_MIN_DETECTION_PROB,
        actor: str = "operator",
        role: str = "operator",
    ) -> AttendanceSessionResult:
        """Verify liveness first; if live, recognize faces on sharpest eyes-open frame and record attendance."""
        if not frames:
            raise ValueError("At least one frame is required for attendance processing.")

        clean_course = course.strip()
        clean_session = session_label.strip() or "Session-1"
        if not clean_course:
            raise ValueError("Course code is required to mark attendance.")

        liveness, blink_res = self.verify_liveness(
            frames=frames,
            mode=liveness_mode,
            lbp_threshold=lbp_threshold,
            min_detection_prob=min_detection_prob,
        )

        # Select the sharpest eyes-open frame for recognition (never a mid-blink or blurry frame)
        ref_idx = self._select_best_reference_frame(frames, blink_res=blink_res)
        ref_frame = frames[ref_idx]

        if not liveness.passed:
            self.db.log_access(
                actor=actor,
                role=role,
                action="ATTENDANCE_REJECTED_LIVENESS",
                target_id=clean_course,
                details=f"Mode={liveness_mode}; status={liveness.status}; reason={liveness.reason}",
            )
            return AttendanceSessionResult(
                liveness=liveness,
                reference_frame_index=ref_idx,
                outcomes=[],
            )

        rec_results = self.enrollment_service.recognize_image(
            ref_frame,
            recognition_threshold=recognition_threshold,
            review_threshold=review_threshold,
            min_detection_prob=min_detection_prob,
            queue_manual_reviews=False,
            actor=actor,
            role=role,
        )

        outcomes: list[AttendanceFaceOutcome] = []
        for rec in rec_results:
            if rec.status == "UNKNOWN":
                self.db.log_access(
                    actor=actor,
                    role=role,
                    action="ATTENDANCE_REJECTED_UNKNOWN",
                    target_id=clean_course,
                    details=f"Rejected unknown face (best cosine={rec.similarity:.4f}).",
                )
                outcomes.append(
                    AttendanceFaceOutcome(
                        recognition=rec,
                        action="REJECTED_UNKNOWN",
                        message=f"Rejected unknown person (best similarity {rec.similarity:.2f} < {review_threshold:.2f}).",
                    )
                )
            elif rec.status == "MANUAL_REVIEW":
                review_id = self.db.add_manual_review_item(
                    candidate_student_id=rec.student_id,
                    candidate_name=rec.student_name,
                    course=clean_course,
                    session_label=clean_session,
                    similarity_score=rec.similarity,
                    notes=f"Uncertain match during {clean_course} [{clean_session}] (score={rec.similarity:.4f}).",
                )
                self.db.log_access(
                    actor=actor,
                    role=role,
                    action="ATTENDANCE_FLAGGED_REVIEW",
                    target_id=rec.student_id or "",
                    details=f"Queued review #{review_id} for {rec.student_name} (score={rec.similarity:.4f}).",
                )
                outcomes.append(
                    AttendanceFaceOutcome(
                        recognition=rec,
                        action="FLAGGED_FOR_REVIEW",
                        message=f"Uncertain match for {rec.student_name} ({rec.similarity:.2f}) — flagged as Review #{review_id}.",
                    )
                )
            else:
                marked, msg, att_id = self.db.record_attendance(
                    student_id=rec.student_id or "",
                    student_name=rec.student_name,
                    course=clean_course,
                    confidence=rec.similarity,
                    liveness_method=liveness_mode,
                    liveness_passed=True,
                    session_label=clean_session,
                    attendance_date=attendance_date,
                    actor=actor,
                    role=role,
                )
                outcomes.append(
                    AttendanceFaceOutcome(
                        recognition=rec,
                        action="MARKED" if marked else "DUPLICATE_PREVENTED",
                        message=msg,
                        attendance_id=att_id,
                    )
                )

        return AttendanceSessionResult(
            liveness=liveness,
            reference_frame_index=ref_idx,
            outcomes=outcomes,
        )
