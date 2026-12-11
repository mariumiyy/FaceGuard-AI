"""SQLite persistence layer for students, encrypted templates, courses, attendance, consent, users, and audit logs."""

from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sqlite3
from typing import Iterator, Optional

import config
from src.database.models import Student


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def local_date_iso() -> str:
    """Return current local YYYY-MM-DD date string."""
    return datetime.now().strftime("%Y-%m-%d")


class DatabaseManager:
    """Manages SQLite connections, schema initialization, constraints, and parameterized queries."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.db_path = Path(db_path) if db_path else config.DATABASE_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize_schema()

    @contextmanager
    def get_connection(self) -> Iterator[sqlite3.Connection]:
        """Yield a SQLite connection with foreign keys enabled and row factory set."""
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def initialize_schema(self) -> None:
        """Create or migrate all application tables with proper relational constraints."""
        with self.get_connection() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS courses (
                    course_code TEXT PRIMARY KEY,
                    course_name TEXT NOT NULL,
                    instructor TEXT DEFAULT '',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS students (
                    student_id TEXT PRIMARY KEY,
                    full_name TEXT NOT NULL,
                    course TEXT NOT NULL,
                    consent_given INTEGER NOT NULL CHECK (consent_given IN (0, 1)),
                    consent_timestamp TEXT NOT NULL,
                    num_samples INTEGER NOT NULL DEFAULT 0 CHECK (num_samples >= 0),
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS consent_records (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    student_id TEXT NOT NULL,
                    consent_given INTEGER NOT NULL CHECK (consent_given IN (0, 1)),
                    consent_text TEXT NOT NULL,
                    consent_timestamp TEXT NOT NULL,
                    revoked_at TEXT DEFAULT '',
                    FOREIGN KEY (student_id) REFERENCES students(student_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS face_templates (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    student_id TEXT NOT NULL UNIQUE,
                    encrypted_embedding BLOB NOT NULL,
                    embedding_dim INTEGER NOT NULL CHECK (embedding_dim > 0),
                    model_name TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (student_id) REFERENCES students(student_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS attendance (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    student_id TEXT NOT NULL,
                    student_name TEXT NOT NULL,
                    course TEXT NOT NULL,
                    session_label TEXT NOT NULL DEFAULT 'Session-1',
                    attendance_date TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    status TEXT NOT NULL DEFAULT 'PRESENT'
                        CHECK (status IN ('PRESENT', 'ABSENT', 'LATE', 'EXCUSED')),
                    liveness_method TEXT NOT NULL DEFAULT 'blink_only',
                    liveness_passed INTEGER NOT NULL DEFAULT 1 CHECK (liveness_passed IN (0, 1)),
                    notes TEXT DEFAULT '',
                    UNIQUE(student_id, course, attendance_date, session_label),
                    FOREIGN KEY (student_id) REFERENCES students(student_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS manual_review_queue (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    candidate_student_id TEXT,
                    candidate_name TEXT NOT NULL,
                    course TEXT,
                    session_label TEXT DEFAULT 'Session-1',
                    similarity_score REAL NOT NULL,
                    capture_timestamp TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'PENDING'
                        CHECK (status IN ('PENDING', 'APPROVED', 'REJECTED')),
                    reviewer TEXT DEFAULT '',
                    resolved_at TEXT DEFAULT '',
                    notes TEXT DEFAULT ''
                );

                CREATE TABLE IF NOT EXISTS users (
                    username TEXT PRIMARY KEY,
                    password_hash TEXT NOT NULL,
                    salt TEXT NOT NULL,
                    role TEXT NOT NULL CHECK (role IN ('admin', 'operator')),
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS access_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    role TEXT NOT NULL,
                    action TEXT NOT NULL,
                    target_id TEXT DEFAULT '',
                    details TEXT DEFAULT ''
                );

                CREATE TABLE IF NOT EXISTS system_settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )

            # Safe lightweight migration if an earlier Phase 2 attendance table exists without session_label
            att_cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(attendance)").fetchall()
            }
            if "session_label" not in att_cols:
                conn.executescript(
                    """
                    ALTER TABLE attendance RENAME TO attendance_legacy;
                    CREATE TABLE attendance (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        student_id TEXT NOT NULL,
                        student_name TEXT NOT NULL,
                        course TEXT NOT NULL,
                        session_label TEXT NOT NULL DEFAULT 'Session-1',
                        attendance_date TEXT NOT NULL,
                        timestamp TEXT NOT NULL,
                        confidence REAL NOT NULL,
                        status TEXT NOT NULL DEFAULT 'PRESENT'
                            CHECK (status IN ('PRESENT', 'ABSENT', 'LATE', 'EXCUSED')),
                        liveness_method TEXT NOT NULL DEFAULT 'blink_only',
                        liveness_passed INTEGER NOT NULL DEFAULT 1 CHECK (liveness_passed IN (0, 1)),
                        notes TEXT DEFAULT '',
                        UNIQUE(student_id, course, attendance_date, session_label),
                        FOREIGN KEY (student_id) REFERENCES students(student_id) ON DELETE CASCADE
                    );
                    INSERT INTO attendance (
                        id, student_id, student_name, course, attendance_date,
                        timestamp, confidence, status, liveness_method, liveness_passed, notes
                    )
                    SELECT id, student_id, student_name, course, attendance_date,
                           timestamp, confidence, status, liveness_method, liveness_passed, notes
                    FROM attendance_legacy;
                    DROP TABLE attendance_legacy;
                    """
                )

            rev_cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(manual_review_queue)").fetchall()
            }
            if "session_label" not in rev_cols:
                conn.execute(
                    "ALTER TABLE manual_review_queue ADD COLUMN session_label TEXT DEFAULT 'Session-1';"
                )

    # ------------------------------------------------------------------
    # Audit Logging & Users
    # ------------------------------------------------------------------
    def log_access(
        self,
        actor: str,
        role: str,
        action: str,
        target_id: str = "",
        details: str = "",
    ) -> None:
        """Record an audit trail entry in access_logs."""
        with self.get_connection() as conn:
            conn.execute(
                """
                INSERT INTO access_logs (timestamp, actor, role, action, target_id, details)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (utc_now_iso(), actor, role, action, target_id, details),
            )

    def get_access_logs(self, limit: int = 200) -> list[dict]:
        """Return recent audit trail records."""
        with self.get_connection() as conn:
            rows = conn.execute(
                "SELECT * FROM access_logs ORDER BY id DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
        return [dict(row) for row in rows]

    def count_users(self) -> int:
        with self.get_connection() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM users").fetchone()[0])

    def create_user(self, username: str, password_hash: str, salt: str, role: str) -> None:
        with self.get_connection() as conn:
            conn.execute(
                """
                INSERT INTO users (username, password_hash, salt, role, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (username, password_hash, salt, role, utc_now_iso()),
            )

    def get_user(self, username: str) -> Optional[dict]:
        with self.get_connection() as conn:
            row = conn.execute(
                "SELECT username, password_hash, salt, role, created_at FROM users WHERE username = ?",
                (username,),
            ).fetchone()
        return dict(row) if row else None

    # ------------------------------------------------------------------
    # Courses
    # ------------------------------------------------------------------
    def upsert_course(
        self,
        course_code: str,
        course_name: str,
        instructor: str = "",
    ) -> None:
        """Create or update a course record."""
        clean_code = course_code.strip()
        clean_name = course_name.strip() or clean_code
        if not clean_code:
            raise ValueError("Course code cannot be empty.")
        with self.get_connection() as conn:
            conn.execute(
                """
                INSERT INTO courses (course_code, course_name, instructor, created_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(course_code) DO UPDATE SET
                    course_name = excluded.course_name,
                    instructor = excluded.instructor
                """,
                (clean_code, clean_name, instructor.strip(), utc_now_iso()),
            )

    def get_all_courses(self) -> list[dict]:
        """Return all registered courses."""
        with self.get_connection() as conn:
            rows = conn.execute(
                "SELECT course_code, course_name, instructor, created_at FROM courses ORDER BY course_code ASC"
            ).fetchall()
        return [dict(row) for row in rows]

    # ------------------------------------------------------------------
    # Students, Consent & Encrypted Templates
    # ------------------------------------------------------------------
    def upsert_student_with_template(
        self,
        student_id: str,
        full_name: str,
        course: str,
        consent_given: bool,
        num_samples: int,
        encrypted_embedding: bytes,
        embedding_dim: int = config.EMBEDDING_DIM,
        model_name: str = config.FACENET_PRETRAINED,
        actor: str = "operator",
        role: str = "operator",
        consent_text: str = "Informed consent confirmed for encrypted facial embedding attendance verification.",
    ) -> None:
        """Insert or update a student profile, consent record, course, and encrypted template."""
        if not consent_given:
            raise ValueError("Informed consent is required before storing biometric templates.")

        now = utc_now_iso()
        with self.get_connection() as conn:
            conn.execute(
                """
                INSERT INTO courses (course_code, course_name, instructor, created_at)
                VALUES (?, ?, '', ?)
                ON CONFLICT(course_code) DO NOTHING
                """,
                (course, course, now),
            )

            existing = conn.execute(
                "SELECT created_at FROM students WHERE student_id = ?",
                (student_id,),
            ).fetchone()
            created_at = existing["created_at"] if existing else now

            conn.execute(
                """
                INSERT INTO students (
                    student_id, full_name, course, consent_given,
                    consent_timestamp, num_samples, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(student_id) DO UPDATE SET
                    full_name = excluded.full_name,
                    course = excluded.course,
                    consent_given = excluded.consent_given,
                    consent_timestamp = excluded.consent_timestamp,
                    num_samples = excluded.num_samples,
                    updated_at = excluded.updated_at
                """,
                (student_id, full_name, course, 1, now, num_samples, created_at, now),
            )

            conn.execute(
                """
                INSERT INTO consent_records (
                    student_id, consent_given, consent_text, consent_timestamp
                )
                VALUES (?, 1, ?, ?)
                """,
                (student_id, consent_text, now),
            )

            conn.execute(
                """
                INSERT INTO face_templates (
                    student_id, encrypted_embedding, embedding_dim, model_name, created_at
                )
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(student_id) DO UPDATE SET
                    encrypted_embedding = excluded.encrypted_embedding,
                    embedding_dim = excluded.embedding_dim,
                    model_name = excluded.model_name,
                    created_at = excluded.created_at
                """,
                (student_id, encrypted_embedding, embedding_dim, model_name, now),
            )

            conn.execute(
                """
                INSERT INTO access_logs (timestamp, actor, role, action, target_id, details)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    now,
                    actor,
                    role,
                    "ENROLL_STUDENT",
                    student_id,
                    f"Enrolled {full_name} ({course}) with {num_samples} samples; consent recorded; encrypted template stored.",
                ),
            )

    def get_all_students(self) -> list[Student]:
        """Return all enrolled students ordered by update timestamp descending."""
        with self.get_connection() as conn:
            rows = conn.execute(
                """
                SELECT student_id, full_name, course, consent_given,
                       consent_timestamp, num_samples, created_at, updated_at
                FROM students
                ORDER BY updated_at DESC
                """
            ).fetchall()
        return [
            Student(
                student_id=row["student_id"],
                full_name=row["full_name"],
                course=row["course"],
                consent_given=bool(row["consent_given"]),
                consent_timestamp=row["consent_timestamp"],
                num_samples=row["num_samples"],
                created_at=row["created_at"],
                updated_at=row["updated_at"],
            )
            for row in rows
        ]

    def get_student_by_id(self, student_id: str) -> Optional[Student]:
        """Return a single student by ID, or None if not found."""
        with self.get_connection() as conn:
            row = conn.execute(
                """
                SELECT student_id, full_name, course, consent_given,
                       consent_timestamp, num_samples, created_at, updated_at
                FROM students
                WHERE student_id = ?
                """,
                (student_id,),
            ).fetchone()
        if not row:
            return None
        return Student(
            student_id=row["student_id"],
            full_name=row["full_name"],
            course=row["course"],
            consent_given=bool(row["consent_given"]),
            consent_timestamp=row["consent_timestamp"],
            num_samples=row["num_samples"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def get_consent_records(self, student_id: Optional[str] = None) -> list[dict]:
        """Retrieve informed consent records."""
        with self.get_connection() as conn:
            if student_id:
                rows = conn.execute(
                    "SELECT * FROM consent_records WHERE student_id = ? ORDER BY id DESC",
                    (student_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM consent_records ORDER BY id DESC"
                ).fetchall()
        return [dict(row) for row in rows]

    def get_all_encrypted_templates(self) -> list[dict]:
        """Fetch all encrypted biometric templates joined with student metadata."""
        with self.get_connection() as conn:
            rows = conn.execute(
                """
                SELECT s.student_id, s.full_name, s.course,
                       t.encrypted_embedding, t.embedding_dim, t.model_name
                FROM face_templates t
                JOIN students s ON s.student_id = t.student_id
                ORDER BY s.student_id ASC
                """
            ).fetchall()
        return [dict(row) for row in rows]

    def delete_biometric_template(
        self,
        student_id: str,
        actor: str = "admin",
        role: str = "admin",
    ) -> bool:
        """Delete only the encrypted biometric template for a student while preserving profile/history."""
        now = utc_now_iso()
        with self.get_connection() as conn:
            cursor = conn.execute(
                "DELETE FROM face_templates WHERE student_id = ?",
                (student_id,),
            )
            deleted = cursor.rowcount > 0
            if deleted:
                conn.execute(
                    "UPDATE students SET num_samples = 0, updated_at = ? WHERE student_id = ?",
                    (now, student_id),
                )
                conn.execute(
                    "UPDATE consent_records SET revoked_at = ? WHERE student_id = ? AND revoked_at = ''",
                    (now, student_id),
                )
                conn.execute(
                    """
                    INSERT INTO access_logs (timestamp, actor, role, action, target_id, details)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        now,
                        actor,
                        role,
                        "DELETE_BIOMETRIC_TEMPLATE",
                        student_id,
                        "Deleted encrypted facial template; consent marked revoked.",
                    ),
                )
            return deleted

    def delete_student(
        self,
        student_id: str,
        actor: str = "admin",
        role: str = "admin",
    ) -> bool:
        """Delete a student completely (cascades to face_templates, consent_records, and attendance)."""
        with self.get_connection() as conn:
            cursor = conn.execute(
                "DELETE FROM students WHERE student_id = ?",
                (student_id,),
            )
            deleted = cursor.rowcount > 0
            if deleted:
                conn.execute(
                    """
                    INSERT INTO access_logs (timestamp, actor, role, action, target_id, details)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        utc_now_iso(),
                        actor,
                        role,
                        "DELETE_STUDENT",
                        student_id,
                        "Deleted student record and cascaded biometric template, consent, and attendance.",
                    ),
                )
            return deleted

    # ------------------------------------------------------------------
    # Attendance & Manual Review Queue
    # ------------------------------------------------------------------
    def record_attendance(
        self,
        student_id: str,
        student_name: str,
        course: str,
        confidence: float,
        liveness_method: str,
        liveness_passed: bool,
        session_label: str = "Session-1",
        attendance_date: Optional[str] = None,
        status: str = "PRESENT",
        notes: str = "",
        actor: str = "operator",
        role: str = "operator",
    ) -> tuple[bool, str, Optional[int]]:
        """Mark attendance if liveness passed and no duplicate exists for student/course/date/session."""
        if not liveness_passed:
            raise ValueError("Cannot record attendance when liveness verification did not pass.")

        att_date = attendance_date or local_date_iso()
        now = utc_now_iso()

        with self.get_connection() as conn:
            existing = conn.execute(
                """
                SELECT id, timestamp FROM attendance
                WHERE student_id = ? AND course = ? AND attendance_date = ? AND session_label = ?
                """,
                (student_id, course, att_date, session_label),
            ).fetchone()
            if existing:
                return (
                    False,
                    f"Duplicate prevented: {student_name} ({student_id}) already marked for {course} [{session_label}] on {att_date}.",
                    int(existing["id"]),
                )

            cursor = conn.execute(
                """
                INSERT INTO attendance (
                    student_id, student_name, course, session_label,
                    attendance_date, timestamp, confidence, status,
                    liveness_method, liveness_passed, notes
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?)
                """,
                (
                    student_id,
                    student_name,
                    course,
                    session_label,
                    att_date,
                    now,
                    float(confidence),
                    status,
                    liveness_method,
                    notes,
                ),
            )
            att_id = int(cursor.lastrowid)
            conn.execute(
                """
                INSERT INTO access_logs (timestamp, actor, role, action, target_id, details)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    now,
                    actor,
                    role,
                    "MARK_ATTENDANCE",
                    student_id,
                    f"Marked {status} for {course} [{session_label}] on {att_date} (conf={confidence:.4f}, liveness={liveness_method}).",
                ),
            )
            return True, f"Attendance marked for {student_name} ({student_id}).", att_id

    def query_attendance(
        self,
        course: Optional[str] = None,
        student_id: Optional[str] = None,
        status: Optional[str] = None,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
    ) -> list[dict]:
        """Query attendance records using parameterized SQL filters."""
        clauses: list[str] = []
        params: list[object] = []

        if course and course != "ALL":
            clauses.append("course = ?")
            params.append(course)
        if student_id:
            clauses.append("(student_id LIKE ? OR student_name LIKE ?)")
            like = f"%{student_id.strip()}%"
            params.extend([like, like])
        if status and status != "ALL":
            clauses.append("status = ?")
            params.append(status)
        if date_from:
            clauses.append("attendance_date >= ?")
            params.append(date_from)
        if date_to:
            clauses.append("attendance_date <= ?")
            params.append(date_to)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM attendance {where_sql} ORDER BY id DESC"

        with self.get_connection() as conn:
            rows = conn.execute(sql, tuple(params)).fetchall()
        return [dict(row) for row in rows]

    def update_attendance_status(
        self,
        attendance_id: int,
        new_status: str,
        notes: str,
        actor: str = "admin",
        role: str = "admin",
    ) -> bool:
        """Allow an administrator to manually correct an attendance record."""
        if new_status not in ("PRESENT", "ABSENT", "LATE", "EXCUSED"):
            raise ValueError(f"Invalid attendance status: {new_status}")

        with self.get_connection() as conn:
            existing = conn.execute(
                "SELECT student_id, status FROM attendance WHERE id = ?",
                (int(attendance_id),),
            ).fetchone()
            if not existing:
                return False

            old_status = existing["status"]
            conn.execute(
                "UPDATE attendance SET status = ?, notes = ? WHERE id = ?",
                (new_status, notes.strip(), int(attendance_id)),
            )
            conn.execute(
                """
                INSERT INTO access_logs (timestamp, actor, role, action, target_id, details)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    utc_now_iso(),
                    actor,
                    role,
                    "CORRECT_ATTENDANCE",
                    existing["student_id"],
                    f"Attendance #{attendance_id} changed from {old_status} to {new_status}. Note: {notes.strip()}",
                ),
            )
            return True

    def add_manual_review_item(
        self,
        candidate_student_id: Optional[str],
        candidate_name: str,
        course: Optional[str],
        similarity_score: float,
        session_label: str = "Session-1",
        notes: str = "",
    ) -> int:
        """Queue a low-confidence match for manual admin review."""
        now = utc_now_iso()
        with self.get_connection() as conn:
            cursor = conn.execute(
                """
                INSERT INTO manual_review_queue (
                    candidate_student_id, candidate_name, course, session_label,
                    similarity_score, capture_timestamp, status, notes
                )
                VALUES (?, ?, ?, ?, ?, ?, 'PENDING', ?)
                """,
                (
                    candidate_student_id,
                    candidate_name,
                    course or "",
                    session_label,
                    float(similarity_score),
                    now,
                    notes,
                ),
            )
            return int(cursor.lastrowid)

    def get_manual_review_items(self, status: Optional[str] = None) -> list[dict]:
        """List queued manual review items, optionally filtered by status."""
        with self.get_connection() as conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM manual_review_queue WHERE status = ? ORDER BY id DESC",
                    (status,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM manual_review_queue ORDER BY id DESC"
                ).fetchall()
        return [dict(row) for row in rows]

    def resolve_manual_review_item(
        self,
        review_id: int,
        decision: str,
        reviewer: str = "admin",
        notes: str = "",
    ) -> Optional[dict]:
        """Resolve a pending manual review item as APPROVED or REJECTED."""
        if decision not in ("APPROVED", "REJECTED"):
            raise ValueError("Decision must be 'APPROVED' or 'REJECTED'.")

        now = utc_now_iso()
        with self.get_connection() as conn:
            row = conn.execute(
                "SELECT * FROM manual_review_queue WHERE id = ?",
                (int(review_id),),
            ).fetchone()
            if not row:
                return None

            conn.execute(
                """
                UPDATE manual_review_queue
                SET status = ?, reviewer = ?, resolved_at = ?, notes = ?
                WHERE id = ?
                """,
                (decision, reviewer, now, notes.strip() or row["notes"], int(review_id)),
            )
            conn.execute(
                """
                INSERT INTO access_logs (timestamp, actor, role, action, target_id, details)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    now,
                    reviewer,
                    "admin",
                    f"MANUAL_REVIEW_{decision}",
                    row["candidate_student_id"] or "",
                    f"Review #{review_id} for {row['candidate_name']} resolved as {decision}.",
                ),
            )
            return dict(row)

    def get_summary_counts(self) -> dict[str, int]:
        """Return lightweight counts for dashboard KPI cards."""
        with self.get_connection() as conn:
            students_cnt = conn.execute("SELECT COUNT(*) FROM students").fetchone()[0]
            templates_cnt = conn.execute("SELECT COUNT(*) FROM face_templates").fetchone()[0]
            attendance_cnt = conn.execute("SELECT COUNT(*) FROM attendance").fetchone()[0]
            courses_cnt = conn.execute("SELECT COUNT(*) FROM courses").fetchone()[0]
            pending_reviews = conn.execute(
                "SELECT COUNT(*) FROM manual_review_queue WHERE status = 'PENDING'"
            ).fetchone()[0]
            logs_cnt = conn.execute("SELECT COUNT(*) FROM access_logs").fetchone()[0]
        return {
            "students": int(students_cnt),
            "templates": int(templates_cnt),
            "attendance": int(attendance_cnt),
            "courses": int(courses_cnt),
            "pending_reviews": int(pending_reviews),
            "access_logs": int(logs_cnt),
        }

    # ------------------------------------------------------------------
    # Persistent Settings & Privacy Retention Policy
    # ------------------------------------------------------------------
    def get_setting(self, key: str, default: Optional[str] = None) -> Optional[str]:
        """Retrieve a persisted application setting by key."""
        with self.get_connection() as conn:
            row = conn.execute(
                "SELECT value FROM system_settings WHERE key = ?",
                (key,),
            ).fetchone()
        return str(row["value"]) if row else default

    def set_setting(self, key: str, value: str) -> None:
        """Persist an application setting to SQLite."""
        with self.get_connection() as conn:
            conn.execute(
                """
                INSERT INTO system_settings (key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value = excluded.value,
                    updated_at = excluded.updated_at
                """,
                (key, str(value), utc_now_iso()),
            )

    def get_active_thresholds(self) -> dict[str, float]:
        """Load persisted recognition, anti-spoofing, and retention thresholds with config defaults."""
        def _f(k: str, default: float) -> float:
            raw = self.get_setting(k)
            try:
                return float(raw) if raw is not None else float(default)
            except (TypeError, ValueError):
                return float(default)

        return {
            "recognition_threshold": _f("recognition_threshold", config.DEFAULT_RECOGNITION_THRESHOLD),
            "review_threshold": _f("review_threshold", config.DEFAULT_REVIEW_THRESHOLD),
            "ear_threshold": _f("ear_threshold", config.DEFAULT_EAR_THRESHOLD),
            "lbp_threshold": _f("lbp_threshold", config.DEFAULT_LBP_THRESHOLD),
            "min_detection_prob": _f("min_detection_prob", config.DEFAULT_MIN_DETECTION_PROB),
            "retention_days": _f("retention_days", float(config.DEFAULT_RETENTION_DAYS)),
        }

    def save_active_thresholds(
        self,
        recognition_threshold: float,
        review_threshold: float,
        ear_threshold: float,
        lbp_threshold: float,
        min_detection_prob: float = config.DEFAULT_MIN_DETECTION_PROB,
        retention_days: int = config.DEFAULT_RETENTION_DAYS,
        actor: str = "admin",
        role: str = "admin",
    ) -> None:
        """Persist all active thresholds and retention period to SQLite and log audit entry."""
        updates = {
            "recognition_threshold": f"{float(recognition_threshold):.4f}",
            "review_threshold": f"{float(review_threshold):.4f}",
            "ear_threshold": f"{float(ear_threshold):.4f}",
            "lbp_threshold": f"{float(lbp_threshold):.4f}",
            "min_detection_prob": f"{float(min_detection_prob):.4f}",
            "retention_days": str(int(retention_days)),
        }
        now = utc_now_iso()
        with self.get_connection() as conn:
            for k, v in updates.items():
                conn.execute(
                    """
                    INSERT INTO system_settings (key, value, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(key) DO UPDATE SET
                        value = excluded.value,
                        updated_at = excluded.updated_at
                    """,
                    (k, v, now),
                )
            conn.execute(
                """
                INSERT INTO access_logs (timestamp, actor, role, action, target_id, details)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    now,
                    actor,
                    role,
                    "UPDATE_THRESHOLDS",
                    "system_settings",
                    (
                        f"rec={recognition_threshold:.2f}, rev={review_threshold:.2f}, "
                        f"ear={ear_threshold:.2f}, lbp={lbp_threshold:.2f}, "
                        f"det={min_detection_prob:.2f}, retention={int(retention_days)}d"
                    ),
                ),
            )

    def purge_expired_data(
        self,
        retention_days: int,
        actor: str = "admin",
        role: str = "admin",
    ) -> dict[str, int]:
        """Enforce biometric retention policy by purging templates older than retention_days."""
        if retention_days < 1:
            raise ValueError("Retention period must be at least 1 day.")

        cutoff = (datetime.now(timezone.utc) - timedelta(days=int(retention_days))).strftime(
            "%Y-%m-%d %H:%M:%S UTC"
        )
        now = utc_now_iso()
        with self.get_connection() as conn:
            expired_rows = conn.execute(
                "SELECT student_id FROM face_templates WHERE created_at < ?",
                (cutoff,),
            ).fetchall()
            expired_ids = [r["student_id"] for r in expired_rows]
            for sid in expired_ids:
                conn.execute("DELETE FROM face_templates WHERE student_id = ?", (sid,))
                conn.execute(
                    "UPDATE students SET num_samples = 0, updated_at = ? WHERE student_id = ?",
                    (now, sid),
                )
                conn.execute(
                    "UPDATE consent_records SET revoked_at = ? WHERE student_id = ? AND revoked_at = ''",
                    (now, sid),
                )

            log_cur = conn.execute(
                "DELETE FROM access_logs WHERE timestamp < ?",
                (cutoff,),
            )
            purged_logs = int(log_cur.rowcount)

            conn.execute(
                """
                INSERT INTO access_logs (timestamp, actor, role, action, target_id, details)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    now,
                    actor,
                    role,
                    "RETENTION_PURGE",
                    f"{int(retention_days)}d",
                    f"Purged {len(expired_ids)} expired template(s) and {purged_logs} old log(s) older than {cutoff}.",
                ),
            )
        return {"templates_purged": len(expired_ids), "logs_purged": purged_logs}
