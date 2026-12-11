"""Cosine similarity face matching with unknown rejection and manual review flagging."""

import cv2
import numpy as np
from PIL import Image

import config
from src.database.models import FaceTemplate, RecognitionResult


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Compute cosine similarity in [-1.0, 1.0] between two 1-D embedding vectors."""
    a = np.asarray(vec_a, dtype=np.float32).reshape(-1)
    b = np.asarray(vec_b, dtype=np.float32).reshape(-1)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom < 1e-12:
        return 0.0
    score = float(np.dot(a, b) / denom)
    return float(np.clip(score, -1.0, 1.0))


class FaceMatcher:
    """Matches query face embeddings against enrolled templates using cosine similarity."""

    def __init__(
        self,
        templates: list[FaceTemplate],
        recognition_threshold: float = config.DEFAULT_RECOGNITION_THRESHOLD,
        review_threshold: float = config.DEFAULT_REVIEW_THRESHOLD,
    ) -> None:
        if not (0.0 <= review_threshold <= recognition_threshold <= 1.0):
            raise ValueError(
                "Thresholds must satisfy 0.0 <= review_threshold <= recognition_threshold <= 1.0."
            )
        self.templates = templates
        self.recognition_threshold = float(recognition_threshold)
        self.review_threshold = float(review_threshold)

    def match_embedding(
        self,
        query_embedding: np.ndarray,
        box: tuple[int, int, int, int] = (0, 0, 0, 0),
        detection_prob: float = 1.0,
    ) -> RecognitionResult:
        """Compare one query embedding against all enrolled student templates."""
        if not self.templates:
            return RecognitionResult(
                box=box,
                detection_prob=detection_prob,
                status="UNKNOWN",
                student_id=None,
                student_name="Unknown",
                course=None,
                similarity=0.0,
                second_best_similarity=0.0,
            )

        scored: list[tuple[float, FaceTemplate]] = []
        for template in self.templates:
            sim = cosine_similarity(query_embedding, template.embedding)
            scored.append((sim, template))

        scored.sort(key=lambda item: item[0], reverse=True)
        best_sim, best_template = scored[0]
        second_sim = scored[1][0] if len(scored) > 1 else 0.0

        if best_sim >= self.recognition_threshold:
            return RecognitionResult(
                box=box,
                detection_prob=detection_prob,
                status="MATCHED",
                student_id=best_template.student_id,
                student_name=best_template.full_name,
                course=best_template.course,
                similarity=best_sim,
                second_best_similarity=second_sim,
            )

        if best_sim >= self.review_threshold:
            return RecognitionResult(
                box=box,
                detection_prob=detection_prob,
                status="MANUAL_REVIEW",
                student_id=best_template.student_id,
                student_name=best_template.full_name,
                course=best_template.course,
                similarity=best_sim,
                second_best_similarity=second_sim,
            )

        return RecognitionResult(
            box=box,
            detection_prob=detection_prob,
            status="UNKNOWN",
            student_id=None,
            student_name="Unknown",
            course=None,
            similarity=best_sim,
            second_best_similarity=second_sim,
        )


def annotate_recognition_image(
    pil_image: Image.Image,
    results: list[RecognitionResult],
) -> np.ndarray:
    """Draw bounding boxes, student names, statuses, and cosine scores on an RGB image."""
    canvas = np.array(pil_image.convert("RGB")).copy()

    color_map = {
        "MATCHED": (16, 185, 129),       # Emerald green
        "MANUAL_REVIEW": (245, 158, 11), # Amber
        "UNKNOWN": (239, 68, 68),        # Red
    }

    for res in results:
        x1, y1, x2, y2 = res.box
        color = color_map.get(res.status, (56, 189, 248))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

        if res.status == "MATCHED":
            label = f"{res.student_name} ({res.similarity:.2f})"
        elif res.status == "MANUAL_REVIEW":
            label = f"Review: {res.student_name} ({res.similarity:.2f})"
        else:
            label = f"Unknown ({res.similarity:.2f})"

        (tw, th), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2
        )
        label_y = max(y1 - 8, th + 8)
        cv2.rectangle(
            canvas,
            (x1, label_y - th - 6),
            (x1 + tw + 8, label_y + baseline),
            color,
            -1,
        )
        cv2.putText(
            canvas,
            label,
            (x1 + 4, label_y - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    return canvas
