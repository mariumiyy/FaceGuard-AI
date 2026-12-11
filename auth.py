"""Role-based authentication (PBKDF2-HMAC-SHA256) and session access control."""

from dataclasses import dataclass
import hashlib
import hmac
import os
from typing import Optional

import config
from src.database.db_manager import DatabaseManager


@dataclass
class AuthenticatedUser:
    """Authenticated application user with role metadata."""

    username: str
    role: str  # "admin" or "operator"


def hash_password(password: str, salt_hex: Optional[str] = None) -> tuple[str, str]:
    """Hash a password using PBKDF2-HMAC-SHA256 with a random 16-byte salt."""
    if not password:
        raise ValueError("Password cannot be empty.")
    salt = bytes.fromhex(salt_hex) if salt_hex else os.urandom(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 200_000)
    return digest.hex(), salt.hex()


def verify_password(password: str, expected_hash_hex: str, salt_hex: str) -> bool:
    """Verify a plaintext password against a stored PBKDF2 hash in constant time."""
    computed_hex, _ = hash_password(password, salt_hex=salt_hex)
    return hmac.compare_digest(computed_hex, expected_hash_hex)


class AuthManager:
    """Manages user accounts, role checks, and audit-logged authentication."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db
        self.bootstrap_default_users()

    def bootstrap_default_users(self) -> None:
        """Create default admin and operator accounts if no users exist yet."""
        if self.db.count_users() == 0:
            self.create_user(
                username=config.DEFAULT_ADMIN_USERNAME,
                password=config.DEFAULT_ADMIN_PASSWORD,
                role="admin",
                actor="system",
                actor_role="system",
            )
            self.create_user(
                username="operator",
                password="Operator123!",
                role="operator",
                actor="system",
                actor_role="system",
            )

    def create_user(
        self,
        username: str,
        password: str,
        role: str,
        actor: str = "admin",
        actor_role: str = "admin",
    ) -> None:
        """Create a new role-based user with salted PBKDF2 password hash."""
        clean_user = username.strip()
        if not clean_user:
            raise ValueError("Username cannot be empty.")
        if role not in ("admin", "operator"):
            raise ValueError("Role must be 'admin' or 'operator'.")

        pw_hash, salt_hex = hash_password(password)
        self.db.create_user(clean_user, pw_hash, salt_hex, role)
        self.db.log_access(
            actor=actor,
            role=actor_role,
            action="CREATE_USER",
            target_id=clean_user,
            details=f"Created user with role='{role}'.",
        )

    def authenticate(self, username: str, password: str) -> Optional[AuthenticatedUser]:
        """Verify credentials and record login outcome in access_logs."""
        clean_user = username.strip()
        row = self.db.get_user(clean_user)
        if not row:
            self.db.log_access(
                actor=clean_user or "anonymous",
                role="unknown",
                action="LOGIN_FAILED",
                target_id=clean_user,
                details="Unknown username.",
            )
            return None

        if verify_password(password, row["password_hash"], row["salt"]):
            self.db.log_access(
                actor=row["username"],
                role=row["role"],
                action="LOGIN_SUCCESS",
                target_id=row["username"],
                details="Authenticated successfully.",
            )
            return AuthenticatedUser(username=row["username"], role=row["role"])

        self.db.log_access(
            actor=clean_user,
            role=row["role"],
            action="LOGIN_FAILED",
            target_id=clean_user,
            details="Invalid password.",
        )
        return None

    @staticmethod
    def require_admin(user: Optional[AuthenticatedUser]) -> None:
        """Raise PermissionError if the current user is not an authenticated admin."""
        if user is None or user.role != "admin":
            raise PermissionError("Administrator privileges are required for this operation.")
