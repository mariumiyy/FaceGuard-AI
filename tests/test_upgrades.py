"""Tests verifying accuracy, liveness, persistence, retention, and camera HUD upgrades."""

from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter

import config
from src.antispoof.blink_detector import BlinkDetector, FrameEyeObservation
from src.antispoof.lbp_detector import LBPSpoofDetector
from src.database.db_manager import DatabaseManager
from src.vision.camera_capture import draw_live_overlay
from src.vision.detector import compute_image_sharpness, enhance_low_light_rgb


def test_adaptive_ear_detects_natural_blink_and_rejects_static_photo() -> None:
    detector = BlinkDetector(ear_threshold=0.21, consec_frames=1, min_blinks=1)

    # Natural blink where resting EAR is ~0.32 and blink dips to 0.22 (above 0.21, but >30% drop)
    ears_natural = [0.32, 0.31, 0.32, 0.22, 0.31, 0.32]
    obs_natural = [
        FrameEyeObservation(i, True, True, e, e, e, "OK")
        for i, e in enumerate(ears_natural)
    ]
    res_natural = detector.evaluate_observations(obs_natural, elapsed_ms=10.0)
    assert res_natural.passed is True
    assert res_natural.blink_count == 1

    # Static photo with slight camera noise (+/-0.005) must still be rejected
    ears_static = [0.30, 0.302, 0.298, 0.301, 0.299, 0.30]
    obs_static = [
        FrameEyeObservation(i, True, True, e, e, e, "OK")
        for i, e in enumerate(ears_static)
    ]
    res_static = detector.evaluate_observations(obs_static, elapsed_ms=10.0)
    assert res_static.passed is False
    assert res_static.status == "NO_BLINK_DETECTED"
    detector.close()


def test_low_light_enhancement_and_sharpness_scoring() -> None:
    dark_arr = np.full((120, 120, 3), 28, dtype=np.uint8)
    dark_arr[30:90, 30:90] = 45
    dark_pil = Image.fromarray(dark_arr)
    enhanced = enhance_low_light_rgb(dark_pil)
    assert float(np.array(enhanced).mean()) >= float(dark_arr.mean())

    # Checkerboard sharp vs blurred
    grid = np.zeros((128, 128, 3), dtype=np.uint8)
    grid[::4, ::4] = 255
    sharp_img = Image.fromarray(grid)
    blur_img = sharp_img.filter(ImageFilter.GaussianBlur(radius=3.0))
    assert compute_image_sharpness(sharp_img) > compute_image_sharpness(blur_img)


def test_persistent_settings_and_retention_purge(tmp_path: Path) -> None:
    db = DatabaseManager(tmp_path / "settings_test.db")
    db.save_active_thresholds(
        recognition_threshold=0.62,
        review_threshold=0.46,
        ear_threshold=0.22,
        lbp_threshold=0.55,
        min_detection_prob=0.82,
        retention_days=90,
        actor="admin",
        role="admin",
    )
    loaded = db.get_active_thresholds()
    assert abs(loaded["recognition_threshold"] - 0.62) < 1e-4
    assert abs(loaded["review_threshold"] - 0.46) < 1e-4
    assert abs(loaded["ear_threshold"] - 0.22) < 1e-4
    assert abs(loaded["lbp_threshold"] - 0.55) < 1e-4
    assert int(loaded["retention_days"]) == 90

    # Insert an expired template backdated to 2020 and verify retention purge removes it
    db.upsert_student_with_template(
        student_id="OLD-01",
        full_name="Old Student",
        course="CS-101",
        consent_given=True,
        num_samples=10,
        encrypted_embedding=b"dummy-encrypted-blob",
    )
    with db.get_connection() as conn:
        conn.execute(
            "UPDATE face_templates SET created_at = '2020-01-01 00:00:00 UTC' WHERE student_id = 'OLD-01'"
        )

    purged = db.purge_expired_data(retention_days=90, actor="admin", role="admin")
    assert purged["templates_purged"] == 1
    assert len(db.get_all_encrypted_templates()) == 0


def test_pretrained_baseline_lbp_model_is_ready() -> None:
    lbp = LBPSpoofDetector(config.LBP_MODEL_PATH)
    assert lbp.is_trained is True


def test_draw_live_overlay_preserves_shape() -> None:
    img = Image.fromarray(np.full((240, 320, 3), 100, dtype=np.uint8))
    out = draw_live_overlay(
        img,
        boxes=[(50, 40, 180, 190)],
        status_text="LIVE TEST",
        sub_text="Frame 1/10",
        progress_ratio=0.5,
    )
    assert out.size == (320, 240)
    assert out.mode == "RGB"

