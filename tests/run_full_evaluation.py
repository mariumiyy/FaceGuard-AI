"""Reproducible experimental evaluation script generating real figures and metrics for the CCP report.

Executes:
1. Biometric recognition evaluation on cached real human faces (LFW subset):
   - Genuine & impostor cosine similarity distributions
   - FAR, FRR, EER, ROC curve + AUC, Precision, Recall, F1-score
2. Ablation study on the exact same LFW probes:
   - Eye-aligned MTCNN crops vs. unaligned crops
   - Threshold sweep (0.55, 0.60, 0.65, 0.70, 0.75, 0.80)
3. MediaPipe eye-landmark visibility & static-frame blink-rejection test on real LFW faces
4. Real per-stage latency (ms) and RSS memory (MB) benchmarking

Outputs are saved to `data/eval_samples/` without fabricating any metrics.
"""

import json
from pathlib import Path
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.datasets import fetch_lfw_people
from facenet_pytorch.models.mtcnn import extract_face, fixed_image_standardization

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config
from src.antispoof.blink_detector import BlinkDetector
from src.evaluation.benchmark import run_pipeline_benchmark
from src.evaluation.metrics import compute_biometric_evaluation, plot_roc_and_far_frr
from src.vision.detector import FaceDetector
from src.vision.embedder import FaceEmbedder
from src.vision.matcher import cosine_similarity


def _upscale_lfw(arr: np.ndarray) -> Image.Image:
    if arr.max() <= 1.0:
        arr = (arr * 255.0).astype(np.uint8)
    else:
        arr = arr.astype(np.uint8)
    face_pil = Image.fromarray(arr).resize((220, 280), Image.Resampling.BICUBIC)
    canvas = Image.new("RGB", (320, 360), (220, 225, 232))
    canvas.paste(face_pil, (50, 40))
    return canvas


def main() -> None:
    config.EVAL_DIR.mkdir(parents=True, exist_ok=True)
    lfw = fetch_lfw_people(
        data_home=str(config.EVAL_DIR / "sklearn_lfw_cache"),
        min_faces_per_person=15,
        resize=1.0,
        color=True,
    )

    detector = FaceDetector()
    embedder = FaceEmbedder()
    blink_detector = BlinkDetector()

    # Evaluate up to 8 subjects, 10 images per subject
    n_subjects = min(8, len(lfw.target_names))
    imgs_per_subj = 10

    aligned_embs: dict[str, list[np.ndarray]] = {}
    unaligned_embs: dict[str, list[np.ndarray]] = {}
    sample_canvases: list[Image.Image] = []
    eye_obs_records: list[dict] = []

    total_attempted = 0
    total_detected = 0

    for label_idx in range(n_subjects):
        person = str(lfw.target_names[label_idx]).replace("_", " ")
        indices = np.where(lfw.target == label_idx)[0][:imgs_per_subj]
        a_list: list[np.ndarray] = []
        u_list: list[np.ndarray] = []

        for img_idx in indices:
            total_attempted += 1
            canvas = _upscale_lfw(lfw.images[img_idx])
            if len(sample_canvases) < 12:
                sample_canvases.append(canvas)

            # Aligned detection + embedding
            faces = detector.detect_and_align(canvas, min_prob=0.85)
            if faces:
                total_detected += 1
                a_list.append(embedder.embed_single(faces[0].aligned_tensor))

                # Unaligned ablation crop (raw MTCNN bounding box without eye rotation)
                boxes, _ = detector.mtcnn.detect(canvas, landmarks=False)
                if boxes is not None and len(boxes) > 0:
                    raw_t = extract_face(
                        canvas,
                        boxes[0],
                        image_size=config.MTCNN_IMAGE_SIZE,
                        margin=config.MTCNN_MARGIN,
                        save_path=None,
                    )
                    raw_t = fixed_image_standardization(raw_t)
                    u_list.append(embedder.embed_single(raw_t))

            # MediaPipe eye-landmark & EAR measurement on real face
            obs = blink_detector.analyze_frame(canvas, frame_index=total_attempted - 1)
            eye_obs_records.append(
                {
                    "person": person,
                    "face_detected": obs.face_detected,
                    "eyes_detected": obs.eyes_detected,
                    "avg_ear": obs.avg_ear,
                }
            )

        if len(a_list) >= 2:
            aligned_embs[person] = a_list
        if len(u_list) >= 2:
            unaligned_embs[person] = u_list

    def _pair_scores(emb_dict: dict[str, list[np.ndarray]]) -> tuple[list[float], list[float], list[dict]]:
        gen_scores: list[float] = []
        imp_scores: list[float] = []
        error_cases: list[dict] = []
        people = list(emb_dict.keys())
        for p in people:
            es = emb_dict[p]
            for i in range(len(es)):
                for j in range(i + 1, len(es)):
                    s = cosine_similarity(es[i], es[j])
                    gen_scores.append(s)
                    if s < 0.65:
                        error_cases.append({"pair_type": "genuine_low", "p1": p, "p2": p, "similarity": round(s, 4)})
        for i in range(len(people)):
            for j in range(i + 1, len(people)):
                for e1 in emb_dict[people[i]]:
                    for e2 in emb_dict[people[j]]:
                        s = cosine_similarity(e1, e2)
                        imp_scores.append(s)
                        if s >= 0.55:
                            error_cases.append({"pair_type": "impostor_high", "p1": people[i], "p2": people[j], "similarity": round(s, 4)})
        return gen_scores, imp_scores, error_cases

    gen_aligned, imp_aligned, err_aligned = _pair_scores(aligned_embs)
    gen_unaligned, imp_unaligned, _ = _pair_scores(unaligned_embs)

    report_aligned = compute_biometric_evaluation(gen_aligned, imp_aligned, operating_threshold=0.65)
    report_unaligned = compute_biometric_evaluation(gen_unaligned, imp_unaligned, operating_threshold=0.65)

    # Save ROC & FAR/FRR Figure
    fig_roc = plot_roc_and_far_frr(report_aligned)
    fig_roc.savefig(config.EVAL_DIR / "report_roc_far_frr.png", dpi=180)
    plt.close(fig_roc)

    # Threshold Ablation Table (real sweep at key thresholds)
    ablation_rows = []
    for thresh in (0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80):
        rep_t = compute_biometric_evaluation(gen_aligned, imp_aligned, operating_threshold=thresh)
        ablation_rows.append(
            {
                "threshold": thresh,
                "far": round(rep_t.far_at_threshold, 4),
                "frr": round(rep_t.frr_at_threshold, 4),
                "precision": round(rep_t.precision, 4),
                "recall": round(rep_t.recall, 4),
                "f1_score": round(rep_t.f1_score, 4),
            }
        )
    df_ablation = pd.DataFrame(ablation_rows)
    df_ablation.to_csv(config.EVAL_DIR / "report_threshold_ablation.csv", index=False)

    # Static-photo blink challenge test (repeating each static LFW image 6 times to test static photo rejection)
    static_photo_sequences = 0
    static_photo_false_accepts = 0
    for canvas in sample_canvases:
        static_photo_sequences += 1
        res = blink_detector.evaluate_sequence([canvas] * 6)
        if res.passed:
            static_photo_false_accepts += 1

    # Pipeline latency & memory benchmark
    bench = run_pipeline_benchmark(
        sample_images=sample_canvases,
        detector=detector,
        embedder=embedder,
        blink_detector=blink_detector,
        enrolled_embeddings=[v[0] for v in aligned_embs.values()],
    )

    # Save Latency Breakdown Figure
    c = config.THEME_COLORS
    fig_lat, ax = plt.subplots(figsize=(8.0, 3.8))
    fig_lat.patch.set_facecolor(c["navy_bg"])
    ax.set_facecolor(c["navy_card"])
    stages = ["MTCNN\nDetect", "FaceNet\nEmbed", "Cosine\nMatch", "MediaPipe\nEAR", "LBP\nExtract"]
    vals = [
        bench.mtcnn_detect_ms,
        bench.facenet_embed_ms,
        bench.cosine_match_ms,
        bench.mediapipe_ear_ms,
        bench.lbp_extract_ms,
    ]
    bars = ax.bar(stages, vals, color=[c["accent_blue"], c["accent_sky"], c["success"], c["warning"], "#60A5FA"])
    ax.set_ylabel("Mean Latency (ms / frame)", color=c["white"])
    ax.set_title("Measured Pipeline Stage Latency (CPU)", color=c["white"], fontweight="bold")
    ax.tick_params(colors=c["white"])
    for spine in ax.spines.values():
        spine.set_color(c["navy_border"])
    ax.grid(axis="y", color=c["navy_border"], linestyle="--", alpha=0.5)
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + max(vals) * 0.02, f"{h:.1f} ms", ha="center", color=c["white"], fontsize=8.5)
    plt.tight_layout()
    fig_lat.savefig(config.EVAL_DIR / "report_latency_benchmark.png", dpi=180)
    plt.close(fig_lat)

    blink_detector.close()

    eye_df = pd.DataFrame(eye_obs_records)
    valid_ears = eye_df["avg_ear"].dropna()

    summary = {
        "dataset": "LFW (sklearn.datasets.fetch_lfw_people, min_faces_per_person=15)",
        "subjects_evaluated": list(aligned_embs.keys()),
        "num_subjects": len(aligned_embs),
        "total_images_attempted": total_attempted,
        "mtcnn_faces_detected": total_detected,
        "mtcnn_detection_rate": round(total_detected / total_attempted, 4) if total_attempted else 0.0,
        "aligned_evaluation": {
            "num_genuine_pairs": report_aligned.num_genuine_pairs,
            "num_impostor_pairs": report_aligned.num_impostor_pairs,
            "genuine_similarity_mean": round(float(np.mean(gen_aligned)), 4),
            "genuine_similarity_std": round(float(np.std(gen_aligned)), 4),
            "impostor_similarity_mean": round(float(np.mean(imp_aligned)), 4),
            "impostor_similarity_std": round(float(np.std(imp_aligned)), 4),
            "operating_threshold": report_aligned.operating_threshold,
            "far": round(report_aligned.far_at_threshold, 4),
            "frr": round(report_aligned.frr_at_threshold, 4),
            "eer": round(report_aligned.eer, 4),
            "eer_threshold": round(report_aligned.eer_threshold, 4),
            "roc_auc": round(report_aligned.roc_auc, 4),
            "precision": round(report_aligned.precision, 4),
            "recall": round(report_aligned.recall, 4),
            "f1_score": round(report_aligned.f1_score, 4),
        },
        "unaligned_ablation": {
            "num_genuine_pairs": report_unaligned.num_genuine_pairs,
            "num_impostor_pairs": report_unaligned.num_impostor_pairs,
            "eer": round(report_unaligned.eer, 4),
            "eer_threshold": round(report_unaligned.eer_threshold, 4),
            "roc_auc": round(report_unaligned.roc_auc, 4),
            "f1_at_0_65": round(report_unaligned.f1_score, 4),
        },
        "threshold_ablation": ablation_rows,
        "error_analysis_outliers": err_aligned[:15],
        "error_counts": {
            "genuine_pairs_below_0_65": sum(1 for s in gen_aligned if s < 0.65),
            "impostor_pairs_at_or_above_0_55": sum(1 for s in imp_aligned if s >= 0.55),
            "impostor_pairs_at_or_above_0_65": sum(1 for s in imp_aligned if s >= 0.65),
        },
        "mediapipe_eye_analysis": {
            "frames_checked": len(eye_df),
            "faces_detected": int(eye_df["face_detected"].sum()),
            "eyes_detected": int(eye_df["eyes_detected"].sum()),
            "mean_open_ear": round(float(valid_ears.mean()), 4) if len(valid_ears) else None,
            "std_open_ear": round(float(valid_ears.std()), 4) if len(valid_ears) else None,
            "static_photo_sequences_tested": static_photo_sequences,
            "static_photo_false_accepts": static_photo_false_accepts,
        },
        "system_benchmark": bench.__dict__,
    }

    out_json = config.EVAL_DIR / "report_experimental_results.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
