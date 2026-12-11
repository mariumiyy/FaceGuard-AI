# Demo Presentation Outline

**Title:** Automated Attendance via Face Recognition with Anti-Spoofing  
**Target Duration:** 10–12 Minutes (7 min slides + 4 min live demo + Q&A)

---

## Slide-by-Slide Outline

1. **Title & Problem Statement (1 min)**
   - Manual roll-call inefficiency and proxy attendance vulnerability.
   - Project goal: Accurate, privacy-preserving automated classroom attendance with dual liveness defenses.
2. **Complex Computing Problem (CCP) Mapping (1 min)**
   - Why this is a CCP: Conflicting requirements (accuracy vs. CPU speed vs. spoof resistance vs. biometric privacy), multi-stakeholder governance, and ISO/IEC 30107-3 evaluation.
3. **System Architecture & Technology Stack (1 min)**
   - Modular layered architecture: Streamlit UI (8 pages) → Services → Vision (MTCNN + FaceNet) & Anti-Spoofing (MediaPipe EAR + LBP) → Security (Fernet + RBAC + Audit Logs) → SQLite.
4. **Recognition & Privacy Design (1.5 min)**
   - MTCNN 5-point eye alignment + 512-D `InceptionResnetV1` (`vggface2`) embeddings + cosine similarity (Accept / Manual Review / Unknown).
   - Privacy-by-design: Informed consent gate, no raw images persisted, Fernet-encrypted embeddings, right-to-be-forgotten deletion.
5. **Dual Anti-Spoofing Strategies & Limitations (1.5 min)**
   - Strategy 1: MediaPipe Face Mesh Eye Aspect Ratio (EAR) natural blink challenge.
   - Strategy 2: Multi-scale/multi-channel uniform LBP texture classifier for print/screen artifacts.
   - Honest limitation: Blink alone does not stop video replay attacks; hardware depth/IR sensors would be required for high-security deployments.
6. **Empirical Evaluation Results (1 min)**
   - Show actual FAR, FRR, EER, ROC AUC, Precision/Recall/F1, threshold ablation, and per-stage latency/memory from `data/eval_samples/report_experimental_results.json`.
   - Show ROC & FAR/FRR plot (`report_roc_far_frr.png`) and latency chart (`report_latency_benchmark.png`).
7. **Conclusion & Future Work (0.5 min)**
   - Summary of working deliverables and realistic roadmap (hardware depth cameras, rPPG pulse liveness, central LMS integration).

---

## Live Application Demo Script (4 Minutes)

1. **Overview Dashboard (Page 1):** Highlight dark navy university theme, live KPI cards, recognition/liveness status badges, and manual review alerts.
2. **Student Enrollment (Page 2):** Show that webcam/upload stays locked until Informed Consent is checked; demonstrate >=10-sample progress validation and encrypted template confirmation.
3. **Live Face Recognition (Page 3):** Upload a multi-face image; show bounding boxes, student names, cosine similarity scores, unknown rejection, and manual review flagging.
4. **Anti-Spoofing Analysis (Page 5):** Show EAR blink trace plot and explain how LBP texture training + 3-way APCER/BPCER comparison work.
5. **Model Evaluation (Page 6):** Show live FAR/FRR/EER/ROC charts and latency/RAM benchmark.
6. **Attendance Records, Student Management & Admin Settings (Pages 4, 7, 8):** Sign in as `admin`, filter attendance, export CSV, inspect audit logs, and demonstrate biometric template deletion.
