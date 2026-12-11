"""Real experimental evaluation metrics: FAR, FRR, EER, ROC, Precision, Recall, F1, APCER, BPCER."""

from dataclasses import dataclass
from typing import Sequence
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    auc,
    f1_score,
    precision_score,
    recall_score,
    roc_curve,
)

import config


@dataclass
class BiometricEvalReport:
    """Genuine experimental biometric recognition evaluation report."""

    num_genuine_pairs: int
    num_impostor_pairs: int
    operating_threshold: float
    far_at_threshold: float
    frr_at_threshold: float
    precision: float
    recall: float
    f1_score: float
    eer: float
    eer_threshold: float
    roc_auc: float
    fpr: list[float]
    tpr: list[float]
    thresholds_sweep: list[float]
    far_sweep: list[float]
    frr_sweep: list[float]


def compute_biometric_evaluation(
    genuine_scores: Sequence[float],
    impostor_scores: Sequence[float],
    operating_threshold: float = config.DEFAULT_RECOGNITION_THRESHOLD,
) -> BiometricEvalReport:
    """Compute real FAR, FRR, EER, ROC/AUC, Precision, Recall, and F1 from similarity scores."""
    gen = np.asarray(genuine_scores, dtype=np.float64)
    imp = np.asarray(impostor_scores, dtype=np.float64)

    if gen.size == 0 or imp.size == 0:
        raise ValueError(
            "Both genuine_scores and impostor_scores must be non-empty to compute biometric metrics."
        )

    y_true = np.concatenate([np.ones(gen.size, dtype=np.int64), np.zeros(imp.size, dtype=np.int64)])
    y_scores = np.concatenate([gen, imp])

    # Operating-point predictions
    y_pred = (y_scores >= operating_threshold).astype(np.int64)
    far_op = float(np.mean(imp >= operating_threshold))
    frr_op = float(np.mean(gen < operating_threshold))

    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))

    # Threshold sweep for FAR, FRR, and EER
    sweep = np.linspace(0.0, 1.0, 201)
    far_list = [float(np.mean(imp >= t)) for t in sweep]
    frr_list = [float(np.mean(gen < t)) for t in sweep]

    diffs = np.abs(np.asarray(far_list) - np.asarray(frr_list))
    eer_idx = int(np.argmin(diffs))
    eer = float(0.5 * (far_list[eer_idx] + frr_list[eer_idx]))
    eer_threshold = float(sweep[eer_idx])

    # ROC curve & AUC
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    roc_auc = float(auc(fpr, tpr))

    return BiometricEvalReport(
        num_genuine_pairs=int(gen.size),
        num_impostor_pairs=int(imp.size),
        operating_threshold=float(operating_threshold),
        far_at_threshold=far_op,
        frr_at_threshold=frr_op,
        precision=prec,
        recall=rec,
        f1_score=f1,
        eer=eer,
        eer_threshold=eer_threshold,
        roc_auc=roc_auc,
        fpr=fpr.tolist(),
        tpr=tpr.tolist(),
        thresholds_sweep=sweep.tolist(),
        far_sweep=far_list,
        frr_sweep=frr_list,
    )


def plot_roc_and_far_frr(report: BiometricEvalReport) -> plt.Figure:
    """Plot the ROC curve alongside FAR vs. FRR across cosine similarity thresholds."""
    c = config.THEME_COLORS
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.2))
    fig.patch.set_facecolor(c["card_bg"])

    for ax in (ax1, ax2):
        ax.set_facecolor(c["card_bg"])
        ax.tick_params(colors=c["primary_text"], labelsize=9)
        for spine in ax.spines.values():
            spine.set_color(c["border"])

    # ROC Curve
    ax1.plot(
        report.fpr,
        report.tpr,
        color=c["accent_blue"],
        linewidth=2.2,
        label=f"FaceNet ROC (AUC = {report.roc_auc:.4f})",
    )
    ax1.plot([0, 1], [0, 1], color=c["secondary_text"], linestyle="--", linewidth=1.0, label="Random Chance")
    ax1.set_xlabel("False Acceptance Rate (FAR)", color=c["primary_text"])
    ax1.set_ylabel("True Acceptance Rate (1 - FRR)", color=c["primary_text"])
    ax1.set_title("ROC Curve", color=c["primary_text"], fontweight="bold")
    ax1.legend(facecolor=c["card_bg"], edgecolor=c["border"], labelcolor=c["primary_text"])
    ax1.grid(color=c["border"], linestyle="--", alpha=0.8)

    # FAR & FRR vs Threshold + EER marker
    ax2.plot(
        report.thresholds_sweep,
        report.far_sweep,
        color=c["danger"],
        linewidth=2.0,
        label="FAR (Impostor Accepted)",
    )
    ax2.plot(
        report.thresholds_sweep,
        report.frr_sweep,
        color=c["accent_blue"],
        linewidth=2.0,
        label="FRR (Genuine Rejected)",
    )
    ax2.axvline(
        report.eer_threshold,
        color=c["warning"],
        linestyle="--",
        linewidth=1.5,
        label=f"EER = {report.eer:.2%} @ {report.eer_threshold:.2f}",
    )
    ax2.axvline(
        report.operating_threshold,
        color=c["success"],
        linestyle=":",
        linewidth=1.7,
        label=f"Active Thresh = {report.operating_threshold:.2f}",
    )
    ax2.set_xlabel("Cosine Similarity Threshold", color=c["primary_text"])
    ax2.set_ylabel("Error Rate", color=c["primary_text"])
    ax2.set_title("FAR vs. FRR & Equal Error Rate (EER)", color=c["primary_text"], fontweight="bold")
    ax2.legend(facecolor=c["card_bg"], edgecolor=c["border"], labelcolor=c["primary_text"], fontsize=8)
    ax2.grid(color=c["border"], linestyle="--", alpha=0.8)

    plt.tight_layout()
    return fig
