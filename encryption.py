"""Fernet symmetric encryption for stored biometric embedding templates."""

from pathlib import Path
from typing import Optional
import numpy as np
from cryptography.fernet import Fernet, InvalidToken

import config


class TemplateEncryptor:
    """Encrypts and decrypts 1-D NumPy float32 biometric embeddings."""

    def __init__(
        self,
        key_path: Optional[Path] = None,
        key_str: Optional[str] = None,
    ) -> None:
        self.key_path = Path(key_path) if key_path else config.KEY_FILE_PATH
        raw_key = (
            key_str if key_str is not None else config.BIOMETRIC_ENCRYPTION_KEY
        )
        self._key = self._load_or_create_key(raw_key)
        self._fernet = Fernet(self._key)

    def _load_or_create_key(self, raw_key: str) -> bytes:
        if raw_key:
            return raw_key.encode("utf-8")

        if self.key_path.exists():
            return self.key_path.read_bytes().strip()

        self.key_path.parent.mkdir(parents=True, exist_ok=True)
        new_key = Fernet.generate_key()
        self.key_path.write_bytes(new_key)
        return new_key

    def encrypt_embedding(self, embedding: np.ndarray) -> bytes:
        """Serialize a float32 embedding vector and encrypt it with Fernet."""
        vec = np.asarray(embedding, dtype=np.float32).reshape(-1)
        if vec.size == 0:
            raise ValueError("Cannot encrypt an empty embedding vector.")
        return self._fernet.encrypt(vec.tobytes())

    def decrypt_embedding(
        self,
        token: bytes,
        expected_dim: int = config.EMBEDDING_DIM,
    ) -> np.ndarray:
        """Decrypt a Fernet token back into a 1-D float32 NumPy array."""
        try:
            plaintext = self._fernet.decrypt(token)
        except InvalidToken as exc:
            raise ValueError(
                "Failed to decrypt biometric template: invalid encryption key or corrupted data."
            ) from exc

        vec = np.frombuffer(plaintext, dtype=np.float32).copy()
        if expected_dim and vec.shape != (expected_dim,):
            raise ValueError(
                f"Decrypted embedding has shape {vec.shape}, expected ({expected_dim},)."
            )
        return vec
