"""Unit and integration tests for Phase 3 Anti-Spoofing (Blink EAR, LBP, Fusion, PAD Metrics)."""

from pathlib import Path
import numpy as np
from PIL import Image
import pytest

from src.antispoof.blink_detector import (
    BlinkChallengeResult,
    BlinkDetector,
    FrameEyeObservation,
    compute_ear,
)
from src.antispoof.comparison import compute_pad_metrics, plot_antispoof_comparison
from src.antispoof.fusion import evaluate_liveness_fusion
from src.antispoof.lbp_detector import (
    LBPResult,
    LBPSpoofDetector,
    extract_lbp_features,
)


def test_compute_ear_open_vs_closed() -> None:
    open_eye = np.array(
        [[0, 10], [5, 14], [15, 14], [20, 10], [15, 6], [5, 6]],
        dtype=np.float32,
    )
    closed_eye = np.array(
        [[0, 10], [5, 10.5], [15, 10.5], [20, 10], [15, 9.5], [5, 9.5]],
        dtype=np.float32,
    )
    assert compute_ear(open_eye) > 0.35
    assert compute_ear(closed_eye) < 0.10


def test_blink_state_machine_and_missing_eyes() -> None:
    detector = BlinkDetector(ear_threshold=0.21, consec_frames=2, min_blinks=1)

    # 1. Valid natural blink: open -> closed for 2 frames -> open
    ears_with_blink = [0.30, 0.29, 0.15, 0.14, 0.28, 0.31]
    obs_blink = [
        FrameEyeObservation(i, True, True, e, e, e, "OK")
        for i, e in enumerate(ears_with_blink)
    ]
    res_blink = detector.evaluate_observations(obs_blink, elapsed_ms=12.0)
    assert res_blink.passed is True
    assert res_blink.blink_count == 1
    assert res_blink.status == "LIVE_BLINK_VERIFIED"

    # 2. Static photo / no blink
    obs_static = [
        FrameEyeObservation(i, True, True, 0.30, 0.30, 0.30, "OK")
        for i in range(6)
    ]
    res_static = detector.evaluate_observations(obs_static, elapsed_ms=10.0)
    assert res_static.passed is False
    assert res_static.blink_count == 0
    assert res_static.status == "NO_BLINK_DETECTED"

    # 3. Eyes cannot be detected
    obs_no_eyes = [
        FrameEyeObservation(i, False, False, None, None, None, "No face")
        for i in range(6)
    ]
    res_no_eyes = detector.evaluate_observations(obs_no_eyes, elapsed_ms=8.0)
    assert res_no_eyes.passed is False
    assert res_no_eyes.status == "EYES_NOT_DETECTED"

    detector.close()


def test_blink_detector_handles_blank_image() -> None:
    detector = BlinkDetector()
    blank = Image.new("RGB", (240, 240), (30, 40, 60))
    obs = detector.analyze_frame(blank, frame_index=0)
    assert obs.face_detected is False
    assert obs.eyes_detected is False
    assert obs.avg_ear is None
    detector.close()


def test_lbp_feature_extraction_and_classifier_mechanics(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    img_a = rng.integers(0, 255, size=(128, 128, 3), dtype=np.uint8)
    feat = extract_lbp_features(img_a)
    assert feat.shape == (88,)
    assert np.all(np.isfinite(feat))

    model_path = tmp_path / "lbp_test.joblib"
    lbp = LBPSpoofDetector(model_path=model_path)
    assert lbp.is_trained is False

    # Untrained detector must not pass
    untrained_res = lbp.predict(img_a)
    assert untrained_res.passed is False
    assert untrained_res.status == "MODEL_NOT_TRAINED"

    # Unit-test pipeline fit/save/load/predict contract (not a real-world spoof benchmark)
    real_feats = rng.normal(loc=0.2, scale=0.05, size=(12, 88)).astype(np.float32)
    spoof_feats = rng.normal(loc=0.8, scale=0.05, size=(12, 88)).astype(np.float32)
    X = np.vstack([real_feats, spoof_feats])
    y = np.array([1] * 12 + [0] * 12, dtype=np.int64)

    summary = lbp.fit(X, y)
    assert summary["total_samples"] == 24
    lbp.save()

    reloaded = LBPSpoofDetector(model_path=model_path)
    assert reloaded.is_trained is True
    res = reloaded.predict(img_a)
    assert 0.0 <= res.live_probability <= 1.0
    assert pytest.approx(res.live_probability + res.spoof_probability, abs=1e-5) == 1.0


def test_fusion_and_pad_metrics_math() -> None:
    b_pass = BlinkChallengeResult(True, "LIVE_BLINK_VERIFIED", 1, 6, 6, 1.0, 0.14, 0.30, 0.21, 15.0, "OK")
    b_fail = BlinkChallengeResult(False, "NO_BLINK_DETECTED", 0, 6, 6, 1.0, 0.29, 0.31, 0.21, 15.0, "No blink")
    l_pass = LBPResult(True, "LIVE_TEXTURE", 0.85, 0.15, 0.5, 5.0, "OK")
    l_fail = LBPResult(False, "SPOOF_SUSPECTED", 0.20, 0.80, 0.5, 5.0, "Spoof")

    assert evaluate_liveness_fusion("blink_only", b_pass, l_fail).passed is True
    assert evaluate_liveness_fusion("lbp_only", b_fail, l_pass).passed is True
    assert evaluate_liveness_fusion("combined", b_pass, l_pass).passed is True
    assert evaluate_liveness_fusion("combined", b_pass, l_fail).passed is False
    assert evaluate_liveness_fusion("combined", b_fail, l_pass).passed is False

    # Known ground truth: 2 bona fide (1 false reject -> BPCER = 0.5), 4 attacks (1 false accept -> APCER = 0.25)
    y_true = [False, False, True, True, True, True]
    y_pred = [False, True, False, True, True, True]
    m = compute_pad_metrics("Test", y_true, y_pred, [10.0] * 6)
    assert pytest.approx(m.apcer, abs=1e-6) == 0.25
    assert pytest.approx(m.bpcer, abs=1e-6) == 0.50
    assert pytest.approx(m.acer, abs=1e-6) == 0.375

    fig = plot_antispoof_comparison([m])
    assert fig is not None
