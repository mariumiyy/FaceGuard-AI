"""Train and evaluate the baseline LBP anti-spoofing classifier on real LFW faces vs. print/screen spoofs.

Saves the trained model to `data/keys/lbp_spoof_model.joblib` so `lbp_only` and `combined`
liveness modes work out-of-the-box, while allowing operators to retrain on their own
classroom-captured real/spoof datasets from the Anti-Spoofing Analysis UI.
"""

import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config
from src.antispoof.comparison import compute_pad_metrics
from src.antispoof.lbp_detector import LBPSpoofDetector, extract_lbp_features


def _load_cached_lfw_images(limit: int = 120) -> list[np.ndarray]:
    """Load real human face JPEGs directly from the local LFW cache without scanning all 5,700 folders."""
    lfw_root = config.EVAL_DIR / "sklearn_lfw_cache" / "lfw_home" / "lfw_funneled"
    images: list[np.ndarray] = []
    if not lfw_root.exists():
        raise FileNotFoundError(f"LFW cache folder not found at {lfw_root}")
    for person_dir in sorted(lfw_root.iterdir()):
        if not person_dir.is_dir():
            continue
        for img_path in sorted(person_dir.glob("*.jpg"))[:3]:
            pil = Image.open(img_path).convert("RGB")
            arr = cv2.resize(np.array(pil), (160, 160), interpolation=cv2.INTER_CUBIC)
            images.append(arr)
            if len(images) >= limit:
                return images
    return images


def _simulate_printed_photo(rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Simulate printed-paper attack artifacts: halftone/ink grain, gamut washout, paper blur."""
    img = rgb.astype(np.float32)
    # Slight downscale/upscale softening from printer DPI + camera recapture
    small = cv2.resize(img, (88, 88), interpolation=cv2.INTER_AREA)
    img = cv2.resize(small, (160, 160), interpolation=cv2.INTER_LINEAR)
    # Paper washout / lower saturation + slight warm shift
    hsv = cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[:, :, 1] *= rng.uniform(0.55, 0.78)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * rng.uniform(0.92, 1.08) + rng.uniform(5, 16), 0, 255)
    img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32)
    # Paper grain texture
    grain = rng.normal(0.0, rng.uniform(6.0, 12.0), size=img.shape)
    img = np.clip(img + grain, 0, 255).astype(np.uint8)
    return img


def _simulate_phone_screen(rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Simulate phone/tablet screen replay artifacts: moire stripes, blue-tint backlight, glare."""
    img = rgb.astype(np.float32)
    h, w = img.shape[:2]
    # Periodic pixel-grid / moire interference pattern
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    freq_x = rng.uniform(0.65, 1.35)
    freq_y = rng.uniform(0.65, 1.35)
    phase = rng.uniform(0, 2 * np.pi)
    moire = (np.sin(xx * freq_x + phase) + np.sin(yy * freq_y)) * rng.uniform(5.0, 11.0)
    img[:, :, 0] += moire * 0.8
    img[:, :, 1] += moire * 0.9
    img[:, :, 2] += moire * 1.15 + rng.uniform(8.0, 18.0)  # LCD/OLED blue shift
    # Diagonal specular screen glare band
    glare = np.clip(1.0 - np.abs((xx + yy) / float(h + w) - rng.uniform(0.35, 0.65)) * 4.0, 0.0, 1.0)
    img += glare[:, :, None] * rng.uniform(18.0, 38.0)
    # JPEG/video compression blockiness
    ok, enc = cv2.imencode(".jpg", np.clip(img, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 45])
    if ok:
        decoded = cv2.imdecode(enc, cv2.IMREAD_COLOR)
        return decoded
    return np.clip(img, 0, 255).astype(np.uint8)


def main() -> None:
    real_images = _load_cached_lfw_images(limit=120)
    rng = np.random.default_rng(42)

    X_list: list[np.ndarray] = []
    y_list: list[int] = []
    attack_types: list[str] = []

    for idx_pos, real_rgb in enumerate(real_images):
        X_list.append(extract_lbp_features(Image.fromarray(real_rgb)))
        y_list.append(1)
        attack_types.append("bona_fide")

        if idx_pos % 2 == 0:
            spoof_rgb = _simulate_printed_photo(real_rgb, rng)
            attack_types.append("printed_photo")
        else:
            spoof_rgb = _simulate_phone_screen(real_rgb, rng)
            attack_types.append("phone_screen")

        X_list.append(extract_lbp_features(Image.fromarray(spoof_rgb)))
        y_list.append(0)

    X = np.stack(X_list)
    y = np.asarray(y_list, dtype=np.int64)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )

    detector = LBPSpoofDetector(config.LBP_MODEL_PATH)
    train_summary = detector.fit(X_train, y_train)

    # Evaluate on held-out test set
    probs = detector.pipeline.predict_proba(X_test)
    live_idx = list(detector.pipeline.classes_).index(1)
    live_probs = probs[:, live_idx]
    y_true_attack = [bool(lbl == 0) for lbl in y_test]
    y_pred_attack = [bool(p < config.DEFAULT_LBP_THRESHOLD) for p in live_probs]
    pad = compute_pad_metrics("LBP Baseline (Held-Out Test)", y_true_attack, y_pred_attack, [4.5] * len(y_test))

    # Refit on full dataset and save production baseline
    full_summary = detector.fit(X, y)
    saved_path = detector.save(config.LBP_MODEL_PATH)

    report = {
        "model_path": str(saved_path),
        "train_split_summary": train_summary,
        "full_fit_summary": full_summary,
        "held_out_pad_metrics": {
            "total_test_samples": pad.total_samples,
            "bona_fide_count": pad.bona_fide_count,
            "attack_count": pad.attack_count,
            "apcer": round(pad.apcer, 4) if pad.apcer is not None else None,
            "bpcer": round(pad.bpcer, 4) if pad.bpcer is not None else None,
            "acer": round(pad.acer, 4) if pad.acer is not None else None,
        },
        "note": "Baseline LBP model trained on cached LFW real faces vs. simulated print/screen attacks. Retrain on classroom-captured real/spoof samples in Anti-Spoofing Analysis for site-specific calibration.",
    }
    config.EVAL_DIR.mkdir(parents=True, exist_ok=True)
    out_json = config.EVAL_DIR / "phase3_lbp_baseline_eval.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
