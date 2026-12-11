"""Lightweight dataclasses representing database entities and vision results."""

from dataclasses import dataclass
from typing import Optional
import numpy as np


@dataclass
class Student:
    """Enrolled student profile without raw biometric images."""

    student_id: str
    full_name: str
    course: str
    consent_given: bool
    consent_timestamp: str
    num_samples: int
    created_at: str
    updated_at: str


@dataclass
class FaceTemplate:
    """Encrypted 512-D FaceNet embedding template linked to a student."""

    student_id: str
    full_name: str
    course: str
    embedding: np.ndarray
    model_name: str = "vggface2"


@dataclass
class DetectedFace:
    """Single detected face from MTCNN with bounding box and aligned crop tensor."""

    box: tuple[int, int, int, int]  # (x1, y1, x2, y2)
    detection_prob: float
    landmarks: Optional[np.ndarray]
    aligned_tensor: object  # torch.Tensor of shape (3, 160, 160)


@dataclass
class RecognitionResult:
    """Cosine similarity decision for a single detected face."""

    box: tuple[int, int, int, int]
    detection_prob: float
    status: str  # "MATCHED", "MANUAL_REVIEW", or "UNKNOWN"
    student_id: Optional[str]
    student_name: str
    course: Optional[str]
    similarity: float
    second_best_similarity: float = 0.0
