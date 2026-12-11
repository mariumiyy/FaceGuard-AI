"""Unit tests for cosine similarity matching and enrollment validation rules."""

from pathlib import Path
import numpy as np
import pytest

from src.database.db_manager import DatabaseManager
from src.database.models import FaceTemplate
from src.security.encryption import TemplateEncryptor
from src.services.enrollment_service import EnrollmentService
from src.vision.embedder import FaceEmbedder
from src.vision.matcher import FaceMatcher, cosine_similarity


class _DummyDetector:
    """Stub detector for unit testing EnrollmentService validation without images."""

    def detect_and_align(self, source, min_prob=0.90):
        return []


def test_cosine_similarity_and_matcher_thresholds() -> None:
    v1 = np.zeros(512, dtype=np.float32)
    v1[0] = 1.0
    v2 = np.zeros(512, dtype=np.float32)
    v2[0] = 0.62
    v2[1] = np.sqrt(1.0 - 0.62**2)
    v3 = np.zeros(512, dtype=np.float32)
    v3[2] = 1.0

    assert pytest.approx(cosine_similarity(v1, v1), abs=1e-5) == 1.0
    assert pytest.approx(cosine_similarity(v1, v3), abs=1e-5) == 0.0

    templates = [
        FaceTemplate(
            student_id="BSCS-01",
            full_name="Ali Raza",
            course="AI",
            embedding=v1,
        )
    ]
    matcher = FaceMatcher(
        templates=templates,
        recognition_threshold=0.75,
        review_threshold=0.55,
    )

    res_match = matcher.match_embedding(v1)
    assert res_match.status == "MATCHED"
    assert res_match.student_id == "BSCS-01"

    res_review = matcher.match_embedding(v2)
    assert res_review.status == "MANUAL_REVIEW"
    assert res_review.student_id == "BSCS-01"

    res_unknown = matcher.match_embedding(v3)
    assert res_unknown.status == "UNKNOWN"
    assert res_unknown.student_id is None


def test_enrollment_requires_ten_samples_and_consent(tmp_path: Path) -> None:
    db = DatabaseManager(tmp_path / "enroll.db")
    enc = TemplateEncryptor(key_path=tmp_path / "k.key", key_str="")
    embedder = FaceEmbedder()
    service = EnrollmentService(
        db=db,
        encryptor=enc,
        detector=_DummyDetector(),
        embedder=embedder,
    )

    rng = np.random.default_rng(7)
    base = rng.normal(size=(512,)).astype(np.float32)
    base /= np.linalg.norm(base)
    samples = [
        embedder.l2_normalize(base + 0.02 * rng.normal(size=(512,)).astype(np.float32))
        for _ in range(9)
    ]

    # Fewer than 10 samples must fail
    with pytest.raises(ValueError, match="At least 10"):
        service.enroll_student("S1", "Student One", "CS", True, samples)

    # 10 samples without consent must fail
    samples.append(base)
    with pytest.raises(ValueError, match="consent"):
        service.enroll_student("S1", "Student One", "CS", False, samples)

    # 10 samples with consent succeeds
    result = service.enroll_student("S1", "Student One", "CS", True, samples)
    assert result["num_samples"] == 10
    assert result["mean_consistency"] > 0.90
