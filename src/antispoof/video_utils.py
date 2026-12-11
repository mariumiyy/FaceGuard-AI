"""Helpers to decode frame sequences from uploaded video clips or multi-image batches."""

import tempfile
from pathlib import Path
import cv2
import numpy as np
from PIL import Image


def extract_frames_from_video_bytes(
    video_bytes: bytes,
    suffix: str = ".mp4",
    max_frames: int = 45,
    sample_every_n: int = 1,
) -> list[Image.Image]:
    """Decode RGB PIL frames from an uploaded video file buffer."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(video_bytes)
        tmp_path = Path(tmp.name)

    frames: list[Image.Image] = []
    cap = cv2.VideoCapture(str(tmp_path))
    try:
        idx = 0
        while cap.isOpened() and len(frames) < max_frames:
            ok, bgr = cap.read()
            if not ok:
                break
            if idx % max(1, sample_every_n) == 0:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                frames.append(Image.fromarray(rgb.astype(np.uint8)))
            idx += 1
    finally:
        cap.release()
        tmp_path.unlink(missing_ok=True)

    return frames
