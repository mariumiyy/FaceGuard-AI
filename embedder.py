"""Pretrained FaceNet (InceptionResnetV1) face embedding extractor."""

from typing import Sequence
import numpy as np
import torch
from facenet_pytorch import InceptionResnetV1

import config


class FaceEmbedder:
    """Generates L2-normalized 512-D embeddings from aligned face tensors."""

    def __init__(
        self,
        pretrained: str = config.FACENET_PRETRAINED,
        device: str | None = None,
    ) -> None:
        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.model_name = pretrained
        self.model = InceptionResnetV1(pretrained=pretrained).eval().to(self.device)

    @staticmethod
    def l2_normalize(vectors: np.ndarray) -> np.ndarray:
        """Normalize embedding vector(s) to unit L2 norm."""
        arr = np.asarray(vectors, dtype=np.float32)
        if arr.ndim == 1:
            norm = float(np.linalg.norm(arr))
            return arr / max(norm, 1e-12)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-12)
        return arr / norms

    def embed_tensors(self, face_tensors: Sequence[torch.Tensor]) -> np.ndarray:
        """Compute L2-normalized embeddings of shape (N, 512) for a batch of face tensors."""
        if not face_tensors:
            return np.empty((0, config.EMBEDDING_DIM), dtype=np.float32)

        batch = torch.stack(list(face_tensors)).to(self.device)
        with torch.no_grad():
            embeddings = self.model(batch).cpu().numpy().astype(np.float32)

        return self.l2_normalize(embeddings)

    def embed_single(self, face_tensor: torch.Tensor) -> np.ndarray:
        """Compute a single L2-normalized (512,) embedding vector."""
        return self.embed_tensors([face_tensor])[0]
