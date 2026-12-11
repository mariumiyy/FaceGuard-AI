"""Administrator operations: attendance filtering, manual corrections, CSV export, and data deletion."""

from datetime import datetime
from pathlib import Path
from typing import Optional
import pandas as pd

import config
from src.database.db_manager import DatabaseManager
from src.security.auth import AuthenticatedUser, AuthManager


class AdminService:
    """Role-guarded service for attendance administration, CSV export, and privacy deletion."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db

    def get_attendance_dataframe(
        self,
        course: Optional[str] = None,
        student_query: Optional[str] = None,
        status: Optional[str] = None,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
    ) -> pd.DataFrame:
        """Fetch filtered attendance records as a Pandas DataFrame."""
        rows = self.db.query_attendance(
            course=course,
            student_id=student_query,
            status=status,
            date_from=date_from,
            date_to=date_to,
        )
        return pd.DataFrame(rows)

    def correct_attendance(
        self,
        user: Optional[AuthenticatedUser],
        attendance_id: int,
        new_status: str,
        notes: str,
    ) -> bool:
        """Manually update an attendance status (Admin only)."""
        AuthManager.require_admin(user)
        return self.db.update_attendance_status(
            attendance_id=attendance_id,
            new_status=new_status,
            notes=notes,
            actor=user.username,  # type: ignore[union-attr]
            role=user.role,       # type: ignore[union-attr]
        )

    def resolve_manual_review(
        self,
        user: Optional[AuthenticatedUser],
        review_id: int,
        decision: str,
        notes: str = "",
    ) -> tuple[bool, str]:
        """Approve or reject a flagged uncertain match (Admin only)."""
        AuthManager.require_admin(user)
        row = self.db.resolve_manual_review_item(
            review_id=review_id,
            decision=decision,
            reviewer=user.username,  # type: ignore[union-attr]
            notes=notes,
        )
        if not row:
            return False, f"Manual review item #{review_id} not found."

        if decision == "APPROVED" and row.get("candidate_student_id"):
            marked, msg, _ = self.db.record_attendance(
                student_id=row["candidate_student_id"],
                student_name=row["candidate_name"],
                course=row["course"] or "GENERAL",
                confidence=float(row["similarity_score"]),
                liveness_method="manual_admin_review",
                liveness_passed=True,
                session_label=row.get("session_label") or "Session-1",
                notes=f"Approved from manual review #{review_id}. {notes}".strip(),
                actor=user.username,  # type: ignore[union-attr]
                role=user.role,       # type: ignore[union-attr]
            )
            return True, f"Review #{review_id} approved. {msg}"

        return True, f"Review #{review_id} marked as {decision}."

    def delete_biometric_data_only(
        self,
        user: Optional[AuthenticatedUser],
        student_id: str,
    ) -> bool:
        """Delete only the encrypted facial embedding template for a student (Admin only)."""
        AuthManager.require_admin(user)
        return self.db.delete_biometric_template(
            student_id=student_id,
            actor=user.username,  # type: ignore[union-attr]
            role=user.role,       # type: ignore[union-attr]
        )

    def delete_student_record(
        self,
        user: Optional[AuthenticatedUser],
        student_id: str,
    ) -> bool:
        """Delete a student profile and cascade-remove templates, consent, and attendance (Admin only)."""
        AuthManager.require_admin(user)
        return self.db.delete_student(
            student_id=student_id,
            actor=user.username,  # type: ignore[union-attr]
            role=user.role,       # type: ignore[union-attr]
        )

    def export_attendance_csv(
        self,
        user: Optional[AuthenticatedUser],
        df: pd.DataFrame,
        exports_dir: Optional[Path] = None,
    ) -> tuple[bytes, Path]:
        """Serialize filtered attendance DataFrame to CSV, save to exports/, and log audit event."""
        AuthManager.require_admin(user)
        target_dir = Path(exports_dir) if exports_dir else config.EXPORTS_DIR
        target_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = target_dir / f"attendance_export_{stamp}.csv"

        csv_bytes = df.to_csv(index=False).encode("utf-8")
        out_path.write_bytes(csv_bytes)

        self.db.log_access(
            actor=user.username,  # type: ignore[union-attr]
            role=user.role,       # type: ignore[union-attr]
            action="EXPORT_CSV",
            target_id=out_path.name,
            details=f"Exported {len(df)} attendance record(s) to {out_path.name}.",
        )
        return csv_bytes, out_path
