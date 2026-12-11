"""Tests for Phase 5 biometric evaluation metrics and system benchmarking."""

import numpy as np
import pytest

from src.antispoof.blink_detector import BlinkDetector
from src.evaluation.benchmark import get_process_memory_mb, run_pipeline_benchmark
from src.evaluation.metrics import compute_biometric_evaluation, plot_roc_and_far_frr
from src.vision.detector import FaceDetector
from src.vision.embedder import FaceEmbedder


def test_biometric_evaluation_metrics_exact() -> None:
    # Genuine scores: [0.80, 0.90, 0.60, 0.85] -> at threshold 0.70, 1 false reject => FRR = 0.25
    # Impostor scores: [0.20, 0.30, 0.75, 0.40] -> at threshold 0.70, 1 false accept => FAR = 0.25
    genuine = [0.80, 0.90, 0.60, 0.85]
    impostor = [0.20, 0.30, 0.75, 0.40]

    report = compute_biometric_evaluation(
        genuine_scores=genuine,
        impostor_scores=impostor,
        operating_threshold=0.70,
    )
    assert report.num_genuine_pairs == 4
    assert report.num_impostor_pairs == 4
    assert pytest.approx(report.far_at_threshold, abs=1e-6) == 0.25
    assert pytest.approx(report.frr_at_threshold, abs=1e-6) == 0.25
    assert pytest.approx(report.precision, abs=1e-6) == 0.75
    assert pytest.approx(report.recall, abs=1e-6) == 0.75
    assert pytest.approx(report.f1_score, abs=1e-6) == 0.75
    assert 0.0 <= report.eer <= 1.0
    assert 0.0 <= report.roc_auc <= 1.0

    fig = plot_roc_and_far_frr(report)
    assert fig is not None


def test_system_benchmark_reports_positive_memory_and_timings() -> None:
    mem = get_process_memory_mb()
    assert mem > 10.0

    detector = FaceDetector()
    embedder = FaceEmbedder()
    blink = BlinkDetector()
    sample = np.zeros((160, 160, 3), dtype=np.uint8)

    bench = run_pipeline_benchmark(
        sample_images=[sample],
        detector=detector,
        embedder=embedder,
        blink_detector=blink,
    )
    blink.close()

    assert bench.samples_tested == 1
    assert bench.mtcnn_detect_ms >= 0.0
    assert bench.mediapipe_ear_ms >= 0.0
    assert bench.lbp_extract_ms >= 0.0
    assert bench.rss_memory_after_mb > 10.0
