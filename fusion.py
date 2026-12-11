"""Modular fusion combining Blink Detection and LBP Texture Anti-Spoofing."""

from dataclasses import dataclass
from typing import Literal, Optional

from src.antispoof.blink_detector import BlinkChallengeResult
from src.antispoof.lbp_detector import LBPResult


LivenessMode = Literal["blink_only", "lbp_only", "combined"]


@dataclass
class LivenessFusionResult:
    """Unified liveness outcome for blink_only, lbp_only, or combined evaluation."""

    mode: LivenessMode
    passed: bool
    status: str
    total_processing_time_ms: float
    blink_passed: Optional[bool]
    lbp_passed: Optional[bool]
    reason: str


def evaluate_liveness_fusion(
    mode: LivenessMode,
    blink_result: Optional[BlinkChallengeResult] = None,
    lbp_result: Optional[LBPResult] = None,
) -> LivenessFusionResult:
    """Combine or select liveness decisions according to the requested strategy mode."""
    if mode == "blink_only":
        if blink_result is None:
            raise ValueError("blink_result is required for mode='blink_only'.")
        return LivenessFusionResult(
            mode="blink_only",
            passed=blink_result.passed,
            status=blink_result.status,
            total_processing_time_ms=blink_result.processing_time_ms,
            blink_passed=blink_result.passed,
            lbp_passed=None,
            reason=blink_result.reason,
        )

    if mode == "lbp_only":
        if lbp_result is None:
            raise ValueError("lbp_result is required for mode='lbp_only'.")
        return LivenessFusionResult(
            mode="lbp_only",
            passed=lbp_result.passed,
            status=lbp_result.status,
            total_processing_time_ms=lbp_result.processing_time_ms,
            blink_passed=None,
            lbp_passed=lbp_result.passed,
            reason=lbp_result.reason,
        )

    if mode == "combined":
        if blink_result is None or lbp_result is None:
            raise ValueError("Both blink_result and lbp_result are required for mode='combined'.")
        passed = bool(blink_result.passed and lbp_result.passed)
        total_ms = blink_result.processing_time_ms + lbp_result.processing_time_ms

        if passed:
            status = "LIVE_COMBINED_VERIFIED"
            reason = "Passed both natural blink challenge and LBP texture analysis."
        elif not blink_result.passed and not lbp_result.passed:
            status = "FAILED_BOTH"
            reason = f"Failed Blink ({blink_result.status}) and LBP ({lbp_result.status})."
        elif not blink_result.passed:
            status = f"FAILED_BLINK_{blink_result.status}"
            reason = f"LBP passed, but Blink failed: {blink_result.reason}"
        else:
            status = f"FAILED_LBP_{lbp_result.status}"
            reason = f"Blink passed, but LBP failed: {lbp_result.reason}"

        return LivenessFusionResult(
            mode="combined",
            passed=passed,
            status=status,
            total_processing_time_ms=total_ms,
            blink_passed=blink_result.passed,
            lbp_passed=lbp_result.passed,
            reason=reason,
        )

    raise ValueError(f"Unsupported liveness mode: {mode}")
