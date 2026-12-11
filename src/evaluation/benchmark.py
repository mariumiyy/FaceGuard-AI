"""Real processing latency (ms) and process memory usage (MB) benchmarking."""

from dataclasses import dataclass
import os
import time
from typing import Sequence
import numpy as np
import psutil

from src.antispoof.blink_detector import BlinkDetector
from src.antispoof.lbp_detector import extract_lbp_features
from src.vision.detector import FaceDetector, ImageSource
from src.vision.embedder import FaceEmbedder
from src.vision.matcher import cosine_similarity


@dataclass
class SystemBenchmarkReport:
    """Measured runtime latency and RAM consumption across pipeline stages."""

    samples_tested: int
    mtcnn_detect_ms: float
    facenet_embed_ms: float
    cosine_match_ms: float
    mediapipe_ear_ms: float
    lbp_extract_ms: float
    end_to_end_ms: float
    rss_memory_before_mb: float
    rss_memory_after_mb: float
    rss_memory_delta_mb: float


def get_process_memory_mb() -> float:
    """Return current process Resident Set Size (RSS) memory in megabytes."""
    proc = psutil.Process(os.getpid())
    return float(proc.memory_info().rss / (1024.0 * 1024.0))


def run_pipeline_benchmark(
    sample_images: Sequence[ImageSource],
    detector: FaceDetector,
    embedder: FaceEmbedder,
    blink_detector: BlinkDetector,
    enrolled_embeddings: Sequence[np.ndarray] | None = None,
) -> SystemBenchmarkReport:
    """Measure real wall-clock latency per stage and process RAM usage."""
    if not sample_images:
        raise ValueError("Provide at least one sample image to benchmark.")

    mem_before = get_process_memory_mb()
    gallery = (
        list(enrolled_embeddings)
        if enrolled_embeddings
        else [embedder.l2_normalize(np.ones(512, dtype=np.float32))]
    )

    mtcnn_times: list[float] = []
    facenet_times: list[float] = []
    match_times: list[float] = []
    ear_times: list[float] = []
    lbp_times: list[float] = []

    for idx, img in enumerate(sample_images):
        t0 = time.perf_counter()
        faces = detector.detect_and_align(img, min_prob=0.85)
        mtcnn_times.append((time.perf_counter() - t0) * 1000.0)

        if faces:
            t1 = time.perf_counter()
            emb = embedder.embed_single(faces[0].aligned_tensor)
            facenet_times.append((time.perf_counter() - t1) * 1000.0)

            t2 = time.perf_counter()
            for g in gallery:
                _ = cosine_similarity(emb, g)
            match_times.append((time.perf_counter() - t2) * 1000.0)
            box = faces[0].box
        else:
            box = None

        t3 = time.perf_counter()
        _ = blink_detector.analyze_frame(img, frame_index=idx)
        ear_times.append((time.perf_counter() - t3) * 1000.0)

        t4 = time.perf_counter()
        _ = extract_lbp_features(img, face_box=box)
        lbp_times.append((time.perf_counter() - t4) * 1000.0)

    mem_after = get_process_memory_mb()

    mean_mtcnn = float(np.mean(mtcnn_times)) if mtcnn_times else 0.0
    mean_facenet = float(np.mean(facenet_times)) if facenet_times else 0.0
    mean_match = float(np.mean(match_times)) if match_times else 0.0
    mean_ear = float(np.mean(ear_times)) if ear_times else 0.0
    mean_lbp = float(np.mean(lbp_times)) if lbp_times else 0.0

    return SystemBenchmarkReport(
        samples_tested=len(sample_images),
        mtcnn_detect_ms=mean_mtcnn,
        facenet_embed_ms=mean_facenet,
        cosine_match_ms=mean_match,
        mediapipe_ear_ms=mean_ear,
        lbp_extract_ms=mean_lbp,
        end_to_end_ms=mean_mtcnn + mean_facenet + mean_match + mean_ear + mean_lbp,
        rss_memory_before_mb=mem_before,
        rss_memory_after_mb=mem_after,
        rss_memory_delta_mb=mem_after - mem_before,
    )
