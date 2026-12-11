"""Comparison engine for evaluating Blink-Only, LBP-Only, and Combined Anti-Spoofing.

Computes ISO/IEC 30107-3 Presentation Attack Detection (PAD) metrics:
- APCER: Attack Presentation Classification Error Rate
- BPCER: Bona Fide Presentation Classification Error Rate
- ACER:  Average Classification Error Rate = (APCER + BPCER) / 2
and processing latency (ms) across identical labeled test sequences.
"""

from dataclasses import dataclass
from typing import Optional, Sequence
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
from src.antispoof.blink_detector import BlinkDetector
from src.antispoof.fusion import evaluate_liveness_fusion
from src.antispoof.lbp_detector import LBPSpoofDetector
from src.vision.detector import ImageSource


@dataclass
class LabeledLivenessSample:
    """A labeled sequence of frames (or single-frame batch) for anti-spoof testing."""

    sample_id: str
    is_attack: bool  # True = spoof attack (print/screen/replay), False = genuine live person
    attack_type: str  # e.g., "live", "printed_photo", "screen_replay"
    frames: Sequence[ImageSource]


@dataclass
class StrategyPADMetrics:
    """Empirical APCER, BPCER, ACER, and timing results for one anti-spoof strategy."""

    strategy: str
    total_samples: int
    bona_fide_count: int
    attack_count: int
    false_accepts_attack: int
    false_rejects_bonafide: int
    apcer: Optional[float]
    bpcer: Optional[float]
    acer: Optional[float]
    mean_latency_ms: float
    total_latency_ms: float


def compute_pad_metrics(
    strategy: str,
    y_true_is_attack: Sequence[bool],
    y_pred_is_attack: Sequence[bool],
    latencies_ms: Sequence[float],
) -> StrategyPADMetrics:
    """Compute APCER, BPCER, ACER, and latency statistics from binary predictions."""
    if len(y_true_is_attack) != len(y_pred_is_attack):
        raise ValueError("Ground-truth and prediction lists must have equal length.")

    bona_fide_count = sum(1 for a in y_true_is_attack if not a)
    attack_count = sum(1 for a in y_true_is_attack if a)

    # APCER: Attack samples falsely predicted as bona fide (not attack)
    false_accepts_attack = sum(
        1 for yt, yp in zip(y_true_is_attack, y_pred_is_attack) if yt and not yp
    )
    # BPCER: Bona fide samples falsely predicted as attack
    false_rejects_bonafide = sum(
        1 for yt, yp in zip(y_true_is_attack, y_pred_is_attack) if (not yt) and yp
    )

    apcer = (false_accepts_attack / attack_count) if attack_count > 0 else None
    bpcer = (false_rejects_bonafide / bona_fide_count) if bona_fide_count > 0 else None
    acer = (
        0.5 * (apcer + bpcer)
        if (apcer is not None and bpcer is not None)
        else None
    )

    total_ms = float(sum(latencies_ms))
    mean_ms = float(np.mean(latencies_ms)) if latencies_ms else 0.0

    return StrategyPADMetrics(
        strategy=strategy,
        total_samples=len(y_true_is_attack),
        bona_fide_count=bona_fide_count,
        attack_count=attack_count,
        false_accepts_attack=false_accepts_attack,
        false_rejects_bonafide=false_rejects_bonafide,
        apcer=apcer,
        bpcer=bpcer,
        acer=acer,
        mean_latency_ms=mean_ms,
        total_latency_ms=total_ms,
    )


def compare_antispoof_strategies(
    samples: Sequence[LabeledLivenessSample],
    blink_detector: BlinkDetector,
    lbp_detector: LBPSpoofDetector,
    lbp_threshold: float = config.DEFAULT_LBP_THRESHOLD,
    face_detector=None,
) -> tuple[list[StrategyPADMetrics], pd.DataFrame]:
    """Evaluate Blink-Only, LBP-Only, and Combined strategies on labeled sequences."""
    if not samples:
        raise ValueError("At least one labeled liveness sample is required for comparison.")
    if not lbp_detector.is_trained:
        raise RuntimeError(
            "LBP classifier must be trained on labeled real/spoof samples before running comparison."
        )

    y_true: list[bool] = []
    pred_blink_attack: list[bool] = []
    pred_lbp_attack: list[bool] = []
    pred_comb_attack: list[bool] = []

    lat_blink: list[float] = []
    lat_lbp: list[float] = []
    lat_comb: list[float] = []
    detail_rows: list[dict] = []

    for sample in samples:
        y_true.append(bool(sample.is_attack))

        # 1. Blink Strategy independently
        blink_res = blink_detector.evaluate_sequence(sample.frames)

        # Optional face crop boxes for LBP if detector provided
        face_boxes = None
        if face_detector is not None:
            face_boxes = []
            for frame in sample.frames:
                faces = face_detector.detect_and_align(frame, min_prob=0.85)
                face_boxes.append(faces[0].box if faces else None)

        # 2. LBP Strategy independently
        lbp_res = lbp_detector.evaluate_sequence(
            sample.frames, face_boxes=face_boxes, threshold=lbp_threshold
        )

        # 3. Combined Strategy
        comb_res = evaluate_liveness_fusion(
            mode="combined", blink_result=blink_res, lbp_result=lbp_res
        )

        # Attack predicted when liveness check does NOT pass
        b_attack = not blink_res.passed
        l_attack = not lbp_res.passed
        c_attack = not comb_res.passed

        pred_blink_attack.append(b_attack)
        pred_lbp_attack.append(l_attack)
        pred_comb_attack.append(c_attack)

        lat_blink.append(blink_res.processing_time_ms)
        lat_lbp.append(lbp_res.processing_time_ms)
        lat_comb.append(comb_res.processing_time_ms)

        detail_rows.append(
            {
                "sample_id": sample.sample_id,
                "ground_truth": "attack" if sample.is_attack else "bona_fide",
                "attack_type": sample.attack_type,
                "num_frames": len(sample.frames),
                "blink_count": blink_res.blink_count,
                "eye_detection_rate": round(blink_res.eye_detection_rate, 3),
                "blink_passed": blink_res.passed,
                "blink_time_ms": round(blink_res.processing_time_ms, 2),
                "lbp_live_prob": round(lbp_res.live_probability, 4),
                "lbp_passed": lbp_res.passed,
                "lbp_time_ms": round(lbp_res.processing_time_ms, 2),
                "combined_passed": comb_res.passed,
                "combined_time_ms": round(comb_res.total_processing_time_ms, 2),
            }
        )

    metrics = [
        compute_pad_metrics("Blink Only (EAR)", y_true, pred_blink_attack, lat_blink),
        compute_pad_metrics("LBP Texture Only", y_true, pred_lbp_attack, lat_lbp),
        compute_pad_metrics("Combined (Blink + LBP)", y_true, pred_comb_attack, lat_comb),
    ]
    return metrics, pd.DataFrame(detail_rows)


def plot_antispoof_comparison(metrics: Sequence[StrategyPADMetrics]) -> plt.Figure:
    """Create side-by-side comparison charts for APCER/BPCER (%) and processing latency."""
    c = config.THEME_COLORS
    strategies = [m.strategy for m in metrics]
    apcer_vals = [(m.apcer * 100.0) if m.apcer is not None else 0.0 for m in metrics]
    bpcer_vals = [(m.bpcer * 100.0) if m.bpcer is not None else 0.0 for m in metrics]
    lat_vals = [m.mean_latency_ms for m in metrics]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.2))
    fig.patch.set_facecolor(c["card_bg"])

    for ax in (ax1, ax2):
        ax.set_facecolor(c["card_bg"])
        ax.tick_params(colors=c["primary_text"], labelsize=9)
        for spine in ax.spines.values():
            spine.set_color(c["border"])

    x = np.arange(len(strategies))
    width = 0.34
    bars1 = ax1.bar(x - width / 2, apcer_vals, width, label="APCER (%)", color=c["danger"])
    bars2 = ax1.bar(x + width / 2, bpcer_vals, width, label="BPCER (%)", color=c["accent_blue"])
    ax1.set_xticks(x)
    ax1.set_xticklabels(strategies, rotation=10, ha="right", color=c["primary_text"])
    ax1.set_ylabel("Error Rate (%)", color=c["primary_text"])
    ax1.set_title("APCER vs. BPCER (Lower is Better)", color=c["primary_text"], fontweight="bold")
    ax1.set_ylim(0, max(105.0, max(apcer_vals + bpcer_vals, default=10.0) * 1.15))
    ax1.legend(facecolor=c["card_bg"], edgecolor=c["border"], labelcolor=c["primary_text"])
    ax1.grid(axis="y", color=c["border"], linestyle="--", alpha=0.8)

    for bar in list(bars1) + list(bars2):
        val = bar.get_height()
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            val + 1.5,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            color=c["primary_text"],
            fontsize=8,
        )

    bars3 = ax2.bar(x, lat_vals, width=0.45, color=c["success"])
    ax2.set_xticks(x)
    ax2.set_xticklabels(strategies, rotation=10, ha="right", color=c["primary_text"])
    ax2.set_ylabel("Mean Latency (ms / sequence)", color=c["primary_text"])
    ax2.set_title("Processing Time Comparison", color=c["primary_text"], fontweight="bold")
    ax2.grid(axis="y", color=c["border"], linestyle="--", alpha=0.8)

    for bar in bars3:
        val = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            val + max(lat_vals, default=1.0) * 0.02,
            f"{val:.1f} ms",
            ha="center",
            va="bottom",
            color=c["primary_text"],
            fontsize=8,
        )

    plt.tight_layout()
    return fig
