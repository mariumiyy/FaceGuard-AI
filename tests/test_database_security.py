"""Unit tests for SQLite database schema and Fernet biometric template encryption."""

from pathlib import Path
import numpy as np
import pytest

from src.database.db_manager import DatabaseManager
from src.security.encryption import TemplateEncryptor


def test_encryption_roundtrip_and_wrong_key(tmp_path: Path) -> None:
    key_path = tmp_path / "test.key"
    enc = TemplateEncryptor(key_path=key_path, key_str="")
    original = np.random.default_rng(42).normal(size=(512,)).astype(np.float32)

    token = enc.encrypt_embedding(original)
    assert isinstance(token, bytes)
    assert original.tobytes() not in token

    restored = enc.decrypt_embedding(token, expected_dim=512)
    np.testing.assert_allclose(restored, original, atol=1e-6)

    # Wrong key must fail decryption
    other_enc = TemplateEncryptor(key_path=tmp_path / "other.key", key_str="")
    with pytest.raises(ValueError):
        other_enc.decrypt_embedding(token, expected_dim=512)


def test_database_enrollment_consent_and_deletion(tmp_path: Path) -> None:
    db = DatabaseManager(tmp_path / "test_attendance.db")
    enc = TemplateEncryptor(key_path=tmp_path / "test.key", key_str="")
    emb = np.ones((512,), dtype=np.float32)
    emb = emb / np.linalg.norm(emb)
    token = enc.encrypt_embedding(emb)

    # Consent = False must raise ValueError
    with pytest.raises(ValueError):
        db.upsert_student_with_template(
            student_id="S001",
            full_name="Test Student",
            course="BSCS",
            consent_given=False,
            num_samples=10,
            encrypted_embedding=token,
        )

    # Consent = True stores student + encrypted template + audit log
    db.upsert_student_with_template(
        student_id="S001",
        full_name="Test Student",
        course="BSCS",
        consent_given=True,
        num_samples=10,
        encrypted_embedding=token,
    )

    student = db.get_student_by_id("S001")
    assert student is not None
    assert student.full_name == "Test Student"
    assert student.num_samples == 10

    templates = db.get_all_encrypted_templates()
    assert len(templates) == 1
    decrypted = enc.decrypt_embedding(templates[0]["encrypted_embedding"])
    np.testing.assert_allclose(decrypted, emb, atol=1e-6)

    # Manual review queue insert and fetch
    review_id = db.add_manual_review_item("S001", "Test Student", "BSCS", 0.61)
    assert review_id > 0
    pending = db.get_manual_review_items("PENDING")
    assert len(pending) == 1

    # Deletion removes student + cascades template + adds audit log
    assert db.delete_student("S001") is True
    assert db.get_student_by_id("S001") is None
    assert len(db.get_all_encrypted_templates()) == 0
    counts = db.get_summary_counts()
    assert counts["students"] == 0
    assert counts["templates"] == 0
    assert counts["access_logs"] >= 2
