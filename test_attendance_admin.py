"""Comprehensive tests for Phase 4 Attendance Management, RBAC Auth, Admin & Database Constraints."""

from pathlib import Path
import sqlite3
import numpy as np
import pytest

from src.antispoof.blink_detector import BlinkChallengeResult
from src.antispoof.lbp_detector import LBPResult
from src.database.db_manager import DatabaseManager
from src.database.models import DetectedFace
from src.security.auth import AuthManager
from src.security.encryption import TemplateEncryptor
from src.services.admin_service import AdminService
from src.services.attendance_service import AttendanceService
from src.services.enrollment_service import EnrollmentService
from src.vision.embedder import FaceEmbedder


class _StubDetector:
    def detect_and_align(self, source, min_prob=0.90):
        # Return 1 dummy face; _StubEmbedder determines the embedding returned
        return [DetectedFace((10, 10, 100, 100), 0.99, None, None)]


class _StubEmbedder(FaceEmbedder):
    def __init__(self, next_embedding: np.ndarray) -> None:
        self.model_name = "vggface2"
        self._next = self.l2_normalize(next_embedding)

    def embed_tensors(self, face_tensors):
        return np.stack([self._next for _ in face_tensors])


class _StubBlinkDetector:
    def __init__(self, passed: bool = True) -> None:
        self.passed = passed

    def evaluate_sequence(self, frames):
        return BlinkChallengeResult(
            passed=self.passed,
            status="LIVE_BLINK_VERIFIED" if self.passed else "NO_BLINK_DETECTED",
            blink_count=1 if self.passed else 0,
            total_frames=len(frames),
            eyes_detected_frames=len(frames),
            eye_detection_rate=1.0,
            min_ear_observed=0.14 if self.passed else 0.30,
            max_ear_observed=0.31,
            ear_threshold=0.21,
            processing_time_ms=5.0,
            reason="Stub blink result",
        )


class _StubLBPDetector:
    def __init__(self, trained: bool = True, passed: bool = True) -> None:
        self.is_trained = trained
        self.passed = passed

    def evaluate_sequence(self, frames, face_boxes=None, threshold=0.50):
        return LBPResult(
            passed=self.passed,
            status="LIVE_TEXTURE" if self.passed else "SPOOF_SUSPECTED",
            live_probability=0.90 if self.passed else 0.15,
            spoof_probability=0.10 if self.passed else 0.85,
            threshold=threshold,
            processing_time_ms=3.0,
            reason="Stub LBP result",
        )


def test_schema_tables_constraints_and_auth(tmp_path: Path) -> None:
    db = DatabaseManager(tmp_path / "phase4.db")
    auth = AuthManager(db)

    with db.get_connection() as conn:
        tables = {
            r["name"]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
    assert {
        "students",
        "face_templates",
        "courses",
        "attendance",
        "users",
        "consent_records",
        "manual_review_queue",
        "access_logs",
    }.issubset(tables)

    # Admin auth succeeds; operator auth succeeds; invalid password fails
    admin_user = auth.authenticate("admin", "ChangeMe123!")
    assert admin_user is not None and admin_user.role == "admin"
    op_user = auth.authenticate("operator", "Operator123!")
    assert op_user is not None and op_user.role == "operator"
    assert auth.authenticate("admin", "wrong-pass") is None

    admin_svc = AdminService(db)
    with pytest.raises(PermissionError):
        admin_svc.correct_attendance(op_user, 1, "EXCUSED", "Unauthorized")


def test_attendance_liveness_duplicates_review_admin_and_deletion(tmp_path: Path) -> None:
    db = DatabaseManager(tmp_path / "att_flow.db")
    auth = AuthManager(db)
    admin_user = auth.authenticate("admin", "ChangeMe123!")
    assert admin_user is not None

    enc = TemplateEncryptor(key_path=tmp_path / "k.key", key_str="")
    student_vec = np.zeros(512, dtype=np.float32)
    student_vec[0] = 1.0

    # Enroll student using 10 embeddings
    embedder = _StubEmbedder(student_vec)
    enroll_svc = EnrollmentService(db, enc, _StubDetector(), embedder)
    samples = [student_vec.copy() for _ in range(10)]
    enroll_svc.enroll_student("BSCS-101", "Zainab Ali", "CS-401", True, samples)

    # 1. Liveness failure must block attendance
    att_fail = AttendanceService(
        db, enroll_svc, _StubBlinkDetector(passed=False), _StubLBPDetector(passed=True)
    )
    res_fail = att_fail.process_attendance_sequence(
        frames=[np.zeros((64, 64, 3), dtype=np.uint8)] * 5,
        course="CS-401",
        session_label="Lecture-01",
        attendance_date="2026-12-06",
        liveness_mode="combined",
    )
    assert res_fail.liveness.passed is False
    assert len(db.query_attendance()) == 0

    # 2. Liveness pass + exact match marks attendance; repeat prevents duplicate
    att_ok = AttendanceService(
        db, enroll_svc, _StubBlinkDetector(passed=True), _StubLBPDetector(passed=True)
    )
    res_1 = att_ok.process_attendance_sequence(
        frames=[np.zeros((64, 64, 3), dtype=np.uint8)] * 5,
        course="CS-401",
        session_label="Lecture-01",
        attendance_date="2026-12-06",
        liveness_mode="combined",
    )
    assert len(res_1.outcomes) == 1
    assert res_1.outcomes[0].action == "MARKED"

    res_dup = att_ok.process_attendance_sequence(
        frames=[np.zeros((64, 64, 3), dtype=np.uint8)] * 5,
        course="CS-401",
        session_label="Lecture-01",
        attendance_date="2026-12-06",
        liveness_mode="combined",
    )
    assert res_dup.outcomes[0].action == "DUPLICATE_PREVENTED"
    assert len(db.query_attendance()) == 1

    # 3. Unknown person rejected
    unk_vec = np.zeros(512, dtype=np.float32)
    unk_vec[5] = 1.0
    embedder._next = unk_vec
    res_unk = att_ok.process_attendance_sequence(
        frames=[np.zeros((64, 64, 3), dtype=np.uint8)] * 5,
        course="CS-401",
        session_label="Lecture-02",
        attendance_date="2026-12-06",
        liveness_mode="blink_only",
    )
    assert res_unk.outcomes[0].action == "REJECTED_UNKNOWN"
    assert len(db.query_attendance()) == 1

    # 4. Uncertain match flagged for manual review -> Admin approves for Lecture-02
    uncertain_vec = np.zeros(512, dtype=np.float32)
    uncertain_vec[0] = 0.62
    uncertain_vec[1] = np.sqrt(1.0 - 0.62**2)
    embedder._next = uncertain_vec
    res_rev = att_ok.process_attendance_sequence(
        frames=[np.zeros((64, 64, 3), dtype=np.uint8)] * 5,
        course="CS-401",
        session_label="Lecture-02",
        attendance_date="2026-12-06",
        liveness_mode="blink_only",
    )
    assert res_rev.outcomes[0].action == "FLAGGED_FOR_REVIEW"
    pending = db.get_manual_review_items("PENDING")
    assert len(pending) == 1

    admin_svc = AdminService(db)
    ok_approve, _ = admin_svc.resolve_manual_review(
        admin_user, pending[0]["id"], "APPROVED", "Confirmed on camera"
    )
    assert ok_approve is True
    assert len(db.query_attendance()) == 2

    # 5. Admin correction + CSV export
    df = admin_svc.get_attendance_dataframe(course="CS-401", student_query="Zainab")
    assert len(df) == 2
    first_id = int(df.iloc[0]["id"])
    assert admin_svc.correct_attendance(admin_user, first_id, "LATE", "Arrived 10m late") is True
    updated_df = admin_svc.get_attendance_dataframe(status="LATE")
    assert len(updated_df) == 1

    csv_bytes, csv_path = admin_svc.export_attendance_csv(
        admin_user, df, exports_dir=tmp_path / "exports"
    )
    assert csv_path.exists()
    assert b"BSCS-101" in csv_bytes

    # 6. Biometric-only deletion preserves student & attendance but removes template
    assert admin_svc.delete_biometric_data_only(admin_user, "BSCS-101") is True
    assert len(db.get_all_encrypted_templates()) == 0
    assert db.get_student_by_id("BSCS-101") is not None
    assert len(db.query_attendance()) == 2
    consents = db.get_consent_records("BSCS-101")
    assert consents[0]["revoked_at"] != ""

    # 7. Full student deletion cascades attendance & consent
    assert admin_svc.delete_student_record(admin_user, "BSCS-101") is True
    assert db.get_student_by_id("BSCS-101") is None
    assert len(db.query_attendance()) == 0

    # Verify DB-level constraint rejects invalid status
    with pytest.raises(sqlite3.IntegrityError):
        with db.get_connection() as conn:
            conn.execute(
                "INSERT INTO users (username, password_hash, salt, role, created_at) VALUES ('x', 'h', 's', 'superuser', 'now')"
            )
