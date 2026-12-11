"""End-to-end Phase 2 verification on real human face images (LFW subset).

Downloads/caches real face images via scikit-learn's `fetch_lfw_people`, enrolls
two subjects using >= 10 varied images each into an isolated SQLite DB with Fernet
encryption, tests single-face probes (enrolled + unknown) and a composed multi-face
image, and writes actual measured results to `data/eval_samples/`.
"""

import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.datasets import fetch_lfw_people

# Ensure project root is importable
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config
from src.database.db_manager import DatabaseManager
from src.security.encryption import TemplateEncryptor
from src.services.enrollment_service import EnrollmentService
from src.vision.detector import FaceDetector
from src.vision.embedder import FaceEmbedder
from src.vision.matcher import annotate_recognition_image


def _prepare_face_canvas(lfw_img: np.ndarray, size: tuple[int, int] = (240, 300)) -> Image.Image:
    """Upscale an LFW RGB face image cleanly so MTCNN detects facial landmarks reliably."""
    arr = lfw_img
    if arr.max() <= 1.0:
        arr = (arr * 255.0).astype(np.uint8)
    else:
        arr = arr.astype(np.uint8)
    face_pil = Image.fromarray(arr).resize(size, Image.Resampling.BICUBIC)
    canvas = Image.new("RGB", (340, 380), (220, 225, 232))
    canvas.paste(face_pil, (50, 40))
    return canvas


def main() -> None:
    print("Fetching LFW sample dataset (real human faces)...")
    lfw = fetch_lfw_people(
        data_home=str(config.EVAL_DIR / "sklearn_lfw_cache"),
        min_faces_per_person=15,
        resize=1.0,
        color=True,
    )

    target_names = list(lfw.target_names)
    if len(target_names) < 3:
        raise RuntimeError("Need at least 3 distinct subjects in LFW subset.")

    # Select first 2 subjects for enrollment and 3rd subject as unknown impostor
    enroll_subjects = [0, 1]
    unknown_subject = 2

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        db = DatabaseManager(tmp_path / "phase2_test.db")
        encryptor = TemplateEncryptor(key_path=tmp_path / "phase2.key", key_str="")
        detector = FaceDetector()
        embedder = FaceEmbedder()
        service = EnrollmentService(
            db=db,
            encryptor=encryptor,
            detector=detector,
            embedder=embedder,
        )

        enrollment_summaries = []
        test_probes: list[tuple[str, str, Image.Image]] = []

        for idx, subj_label in enumerate(enroll_subjects):
            name = str(target_names[subj_label]).replace("_", " ")
            student_id = f"LFW-{idx + 1:03d}"
            indices = np.where(lfw.target == subj_label)[0]

            valid_embeddings = []
            used_count = 0
            for img_idx in indices:
                if len(valid_embeddings) >= 10:
                    break
                canvas = _prepare_face_canvas(lfw.images[img_idx])
                ok, _, emb, _ = service.extract_single_face_embedding(canvas, min_prob=0.85)
                used_count += 1
                if ok and emb is not None:
                    valid_embeddings.append(emb)

            if len(valid_embeddings) < 10:
                raise RuntimeError(
                    f"Only extracted {len(valid_embeddings)} valid faces for {name}."
                )

            summary = service.enroll_student(
                student_id=student_id,
                full_name=name,
                course="BSCS-AI",
                consent_given=True,
                sample_embeddings=valid_embeddings,
            )
            enrollment_summaries.append(summary)

            # Remaining images become real unseen test probes for this enrolled student
            for img_idx in indices[used_count : used_count + 5]:
                test_probes.append((student_id, name, _prepare_face_canvas(lfw.images[img_idx])))

        # Unknown person probes
        unk_indices = np.where(lfw.target == unknown_subject)[0][:5]
        unk_name = str(target_names[unknown_subject]).replace("_", " ")
        for img_idx in unk_indices:
            test_probes.append(("UNKNOWN", f"Unknown ({unk_name})", _prepare_face_canvas(lfw.images[img_idx])))

        # Run single-image probe recognition
        recognition_threshold = 0.65
        review_threshold = 0.50
        probe_records = []

        for probe_idx, (true_id, true_label, probe_img) in enumerate(test_probes, start=1):
            results = service.recognize_image(
                probe_img,
                recognition_threshold=recognition_threshold,
                review_threshold=review_threshold,
                min_detection_prob=0.85,
                queue_manual_reviews=True,
            )
            if not results:
                probe_records.append(
                    {
                        "probe_id": probe_idx,
                        "true_id": true_id,
                        "true_label": true_label,
                        "detected_faces": 0,
                        "predicted_status": "NO_FACE",
                        "predicted_id": None,
                        "predicted_name": "No Face",
                        "similarity": 0.0,
                        "correct": False,
                    }
                )
            else:
                res = results[0]
                if true_id == "UNKNOWN":
                    is_correct = res.status == "UNKNOWN"
                else:
                    is_correct = res.status == "MATCHED" and res.student_id == true_id
                probe_records.append(
                    {
                        "probe_id": probe_idx,
                        "true_id": true_id,
                        "true_label": true_label,
                        "detected_faces": len(results),
                        "predicted_status": res.status,
                        "predicted_id": res.student_id,
                        "predicted_name": res.student_name,
                        "similarity": round(res.similarity, 4),
                        "correct": bool(is_correct),
                    }
                )

        # Compose a multi-face image containing Enrolled 1 + Enrolled 2 + Unknown 3
        p1_idx = np.where(lfw.target == enroll_subjects[0])[0][-1]
        p2_idx = np.where(lfw.target == enroll_subjects[1])[0][-1]
        p3_idx = np.where(lfw.target == unknown_subject)[0][-1]

        group_img = Image.new("RGB", (960, 380), (220, 225, 232))
        group_img.paste(_prepare_face_canvas(lfw.images[p1_idx], (220, 280)).crop((30, 20, 310, 360)), (20, 20))
        group_img.paste(_prepare_face_canvas(lfw.images[p2_idx], (220, 280)).crop((30, 20, 310, 360)), (340, 20))
        group_img.paste(_prepare_face_canvas(lfw.images[p3_idx], (220, 280)).crop((30, 20, 310, 360)), (660, 20))

        multi_results = service.recognize_image(
            group_img,
            recognition_threshold=recognition_threshold,
            review_threshold=review_threshold,
            min_detection_prob=0.85,
            queue_manual_reviews=True,
        )
        annotated_group = annotate_recognition_image(group_img, multi_results)

        config.EVAL_DIR.mkdir(parents=True, exist_ok=True)
        Image.fromarray(annotated_group).save(config.EVAL_DIR / "phase2_multiface_output.png")

        df_probes = pd.DataFrame(probe_records)
        df_probes.to_csv(config.EVAL_DIR / "phase2_probe_details.csv", index=False)

        total_probes = len(df_probes)
        correct_probes = int(df_probes["correct"].sum())
        detected_probes = int((df_probes["detected_faces"] > 0).sum())

        summary_payload = {
            "dataset": "LFW (sklearn.datasets.fetch_lfw_people, min_faces_per_person=15)",
            "recognition_threshold": recognition_threshold,
            "review_threshold": review_threshold,
            "enrolled_students": enrollment_summaries,
            "total_single_probes": total_probes,
            "faces_detected_in_probes": detected_probes,
            "exact_probe_accuracy": round(correct_probes / total_probes, 4) if total_probes else 0.0,
            "correct_probes": correct_probes,
            "manual_review_flagged_count": len(db.get_manual_review_items("PENDING")),
            "multiface_test": {
                "expected_faces": 3,
                "detected_faces": len(multi_results),
                "results": [
                    {
                        "status": r.status,
                        "student_id": r.student_id,
                        "student_name": r.student_name,
                        "similarity": round(r.similarity, 4),
                        "box": list(r.box),
                    }
                    for r in multi_results
                ],
            },
        }

        results_path = config.EVAL_DIR / "phase2_test_results.json"
        results_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

        print(json.dumps(summary_payload, indent=2))


if __name__ == "__main__":
    main()
