# Dataset Description

This project uses two distinct data categories: (1) a public benchmark human-face dataset for reproducible recognition verification and FAR/FRR/EER/ROC evaluation, and (2) a structured local collection protocol for labelled live vs. spoof presentation-attack evaluation.

---

## 1. Face Recognition Evaluation Dataset (LFW Subset)

- **Source:** Labeled Faces in the Wild (LFW), retrieved reproducibly via `scikit-learn`'s `sklearn.datasets.fetch_lfw_people(min_faces_per_person=15, resize=1.0, color=True)` and cached locally under `data/eval_samples/sklearn_lfw_cache/`.
- **Why Used:** LFW provides unconstrained real human photographs with natural variations in pose, expression, illumination, camera quality, and background, making it an objective benchmark for FaceNet embedding separability without fabricating synthetic face data.
- **Preprocessing Applied in Pipeline:**
  - Original LFW color crops (`125 x 94` RGB) are bicubic-upscaled onto a `320 x 360` neutral canvas (`_upscale_lfw`) so MTCNN (`min_face_size=40`) can localize 5 facial landmarks reliably.
  - MTCNN detects bounding boxes and rotates each face around the eye midpoint (for eye tilts between `1.5°` and `45°`) before extracting `160 x 160` standardized tensors (`(pixel - 127.5) / 128.0`) for `InceptionResnetV1(pretrained='vggface2')`.
- **Subsets Used in Project Scripts:**
  1. **Phase 2 End-to-End Enrollment & Probe Test (`tests/run_phase2_sample_test.py`):**
     - 2 enrolled subjects (`LFW-001`, `LFW-002`) with 10 varied images each (20 enrollment images total).
     - 15 unseen single-face probes (5 per enrolled subject + 5 from an unenrolled subject `LFW` class 2 as `UNKNOWN`).
     - 1 composed 3-face group image combining both enrolled subjects and 1 unknown subject.
  2. **Phase 5 Biometric & Ablation Evaluation (`tests/run_full_evaluation.py`):**
     - Up to 8 LFW subjects × 10 images per subject (`80` total images), generating all intra-subject genuine pairs and cross-subject impostor pairs for FAR, FRR, EER, ROC, Precision, Recall, F1, alignment ablation, and latency/memory measurements.

---

## 2. Anti-Spoofing / Liveness Dataset Structure & Collection Protocol

Physical presentation-attack datasets (printed photographs and smartphone/monitor replay clips) cannot be generated synthetically without misleading texture statistics. Therefore, the application provides a dedicated, properly labelled directory hierarchy and UI uploader under `data/eval_samples/liveness/`:

```text
data/eval_samples/liveness/
├── train/
│   ├── real/       # Labelled live camera frames (bona fide = 1) for LBP training
│   └── spoof/      # Labelled print/screen attack frames (attack = 0) for LBP training
└── test/
    ├── real/       # Held-out live videos/sequences for Blink, LBP & Combined evaluation
    └── spoof/      # Held-out print & screen replay videos/sequences for APCER evaluation
```

### Recommended Classroom Collection Protocol (For Full Physical PAD Testing)
1. **Bona Fide (`real`) Samples:** Record short 2–4 second webcam clips (`15–30 FPS`) of consenting participants looking at the camera and performing at least one natural blink under normal classroom lighting. Extract individual frames into `train/real/` (disjoint subjects from `test/real/`) for LBP classifier fitting.
2. **Printed Photo Attacks (`spoof` — Print):** Print participant portraits on matte/glossy A4 paper and hold them before the same webcam under varying distances and angles.
3. **Screen / Video Replay Attacks (`spoof` — Replay):** Display both static photos and blinking video recordings of participants on a smartphone or laptop screen held before the webcam. Ensure subjects in `train/` and `test/` are strictly separated to avoid data leakage.
4. **Evaluation:** Run the **Anti-Spoofing Analysis → Strategy Comparison** tab in Streamlit to compute real **APCER**, **BPCER**, **ACER**, and processing latency (`ms`) across `Blink Only`, `LBP Only`, and `Combined`.

---

## 3. Privacy & Storage Policy for Datasets
- Operational student enrollment **never saves raw images** to SQLite or disk; only Fernet-encrypted 512-D embeddings are persisted.
- Evaluation scripts and caches under `data/eval_samples/` are excluded from version control via `.gitignore`.
