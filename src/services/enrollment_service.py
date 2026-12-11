"""Student enrollment and face recognition orchestration service."""

from typing import Sequence
import numpy as np

import config
from src.database.db_manager import DatabaseManager
from src.database.models import FaceTemplate, RecognitionResult
from src.security.encryption import TemplateEncryptor
from src.vision.detector import (
    FaceDetector,
    ImageSource,
    compute_image_sharpness,
    load_pil_rgb,
)
from src.vision.embedder import FaceEmbedder
from src.vision.matcher import FaceMatcher, cosine_similarity


class EnrollmentService:
    """Handles consent-gated biometric enrollment and multi-face recognition."""

    def __init__(
        self,
        db: DatabaseManager,
        encryptor: TemplateEncryptor,
        detector: FaceDetector,
        embedder: FaceEmbedder,
    ) -> None:
        self.db = db
        self.encryptor = encryptor
        self.detector = detector
        self.embedder = embedder

    def extract_single_face_embedding(
        self,
        image_source: ImageSource,
        min_prob: float = config.DEFAULT_MIN_DETECTION_PROB,
        min_sharpness: float = 12.0,
    ) -> tuple[bool, str, np.ndarray | None, tuple[int, int, int, int] | None]:
        """Validate that an enrollment image contains exactly one clear, sharp face and return its embedding."""
        pil_img = load_pil_rgb(image_source)
        faces = self.detector.detect_and_align(pil_img, min_prob=min_prob)
        if len(faces) == 0:
            return False, "No clear face detected in this image. Ensure good lighting and face the camera.", None, None
        if len(faces) > 1:
            return (
                False,
                f"Detected {len(faces)} faces; enrollment requires exactly 1 face per sample.",
                None,
                None,
            )

        sharpness = compute_image_sharpness(pil_img, faces[0].box)
        if sharpness < min_sharpness:
            return (
                False,
                f"Face image is too blurry (sharpness={sharpness:.1f} < {min_sharpness:.0f}). Hold still and retry.",
                None,
                None,
            )

        embedding = self.embedder.embed_single(faces[0].aligned_tensor)
        return (
            True,
            f"Face detected (conf {faces[0].detection_prob:.2f}, sharpness {sharpness:.0f}).",
            embedding,
            faces[0].box,
        )

    def enroll_student(
        self,
        student_id: str,
        full_name: str,
        course: str,
        consent_given: bool,
        sample_embeddings: Sequence[np.ndarray],
        min_samples: int = config.MIN_ENROLLMENT_IMAGES,
        actor: str = "operator",
        role: str = "operator",
    ) -> dict:
        """Aggregate sample embeddings into an encrypted template and save to SQLite."""
        clean_id = student_id.strip()
        clean_name = full_name.strip()
        clean_course = course.strip()

        if not clean_id or not clean_name or not clean_course:
            raise ValueError("Student ID, full name, and course are required.")
        if not consent_given:
            raise ValueError("Informed biometric consent must be confirmed before enrollment.")
        if len(sample_embeddings) < min_samples:
            raise ValueError(
                f"At least {min_samples} valid face images are required (received {len(sample_embeddings)})."
            )

        stacked = np.stack([np.asarray(e, dtype=np.float32) for e in sample_embeddings])
        initial_centroid = self.embedder.l2_normalize(stacked.mean(axis=0))

        # Outlier-robust centroid: downweight/filter extreme outliers (e.g., severe motion blur)
        initial_sims = np.array(
            [cosine_similarity(emb, initial_centroid) for emb in stacked],
            dtype=np.float32,
        )
        inliers = stacked[initial_sims >= 0.55]
        if len(inliers) >= max(3, len(stacked) // 2):
            centroid = self.embedder.l2_normalize(inliers.mean(axis=0))
        else:
            centroid = initial_centroid

        # Measure intra-sample consistency against the final averaged template
        consistencies = [cosine_similarity(emb, centroid) for emb in stacked]
        mean_consistency = float(np.mean(consistencies))

        encrypted_blob = self.encryptor.encrypt_embedding(centroid)
        self.db.upsert_student_with_template(
            student_id=clean_id,
            full_name=clean_name,
            course=clean_course,
            consent_given=True,
            num_samples=len(sample_embeddings),
            encrypted_embedding=encrypted_blob,
            embedding_dim=int(centroid.shape[0]),
            model_name=self.embedder.model_name,
            actor=actor,
            role=role,
        )

        return {
            "student_id": clean_id,
            "full_name": clean_name,
            "course": clean_course,
            "num_samples": len(sample_embeddings),
            "mean_consistency": mean_consistency,
            "encrypted_bytes": len(encrypted_blob),
        }

    def load_decrypted_templates(self) -> list[FaceTemplate]:
        """Decrypt all enrolled templates from SQLite into memory for matching."""
        rows = self.db.get_all_encrypted_templates()
        templates: list[FaceTemplate] = []
        for row in rows:
            emb = self.encryptor.decrypt_embedding(
                row["encrypted_embedding"],
                expected_dim=int(row["embedding_dim"]),
            )
            templates.append(
                FaceTemplate(
                    student_id=row["student_id"],
                    full_name=row["full_name"],
                    course=row["course"],
                    embedding=emb,
                    model_name=row["model_name"],
                )
            )
        return templates

    def recognize_image(
        self,
        image_source: ImageSource,
        recognition_threshold: float = config.DEFAULT_RECOGNITION_THRESHOLD,
        review_threshold: float = config.DEFAULT_REVIEW_THRESHOLD,
        min_detection_prob: float = config.DEFAULT_MIN_DETECTION_PROB,
        queue_manual_reviews: bool = True,
        actor: str = "operator",
        role: str = "operator",
    ) -> list[RecognitionResult]:
        """Detect all faces in an image, match against encrypted templates, and flag reviews."""
        faces = self.detector.detect_and_align(image_source, min_prob=min_detection_prob)
        if not faces:
            return []

        tensors = [f.aligned_tensor for f in faces]
        embeddings = self.embedder.embed_tensors(tensors)

        templates = self.load_decrypted_templates()
        matcher = FaceMatcher(
            templates=templates,
            recognition_threshold=recognition_threshold,
            review_threshold=review_threshold,
        )

        results: list[RecognitionResult] = []
        for face, emb in zip(faces, embeddings):
            res = matcher.match_embedding(
                query_embedding=emb,
                box=face.box,
                detection_prob=face.detection_prob,
            )
            if res.status == "MANUAL_REVIEW" and queue_manual_reviews:
                self.db.add_manual_review_item(
                    candidate_student_id=res.student_id,
                    candidate_name=res.student_name,
                    course=res.course,
                    similarity_score=res.similarity,
                    notes=(
                        f"Flagged during recognition (score={res.similarity:.4f} "
                        f"between review={review_threshold:.2f} and accept={recognition_threshold:.2f})."
                    ),
                )
            results.append(res)

        self.db.log_access(
            actor=actor,
            role=role,
            action="FACE_RECOGNITION_SCAN",
            details=(
                f"Detected {len(results)} face(s); "
                f"matched={sum(1 for r in results if r.status == 'MATCHED')}, "
                f"review={sum(1 for r in results if r.status == 'MANUAL_REVIEW')}, "
                f"unknown={sum(1 for r in results if r.status == 'UNKNOWN')}."
            ),
        )
        return results
