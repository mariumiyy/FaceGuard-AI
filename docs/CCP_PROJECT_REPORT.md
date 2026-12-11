# Automated Attendance via Face Recognition with Anti-Spoofing

**Artificial Intelligence Complex Computing Problem (CCP) — Project Report**  
**Program:** Bachelor of Science in Computer Science (BSCS)  
**Runtime Platform:** Python 3.11 | PyTorch | FaceNet | MTCNN | MediaPipe | OpenCV | Streamlit | SQLite  

---

## Table of Contents

1. [Introduction](#1-introduction)  
2. [Formal Problem Definition](#2-formal-problem-definition)  
3. [Objectives and Success Metrics](#3-objectives-and-success-metrics)  
4. [Stakeholder Analysis](#4-stakeholder-analysis)  
5. [Threat Modelling](#5-threat-modelling)  
6. [Dataset Collection and Preparation](#6-dataset-collection-and-preparation)  
7. [Consent and Ethical Considerations](#7-consent-and-ethical-considerations)  
8. [System Architecture](#8-system-architecture)  
9. [Face Detection and Recognition Methodology](#9-face-detection-and-recognition-methodology)  
10. [Face Embedding and Matching](#10-face-embedding-and-matching)  
11. [Liveness Strategy 1: Blink Detection](#11-liveness-strategy-1-blink-detection)  
12. [Liveness Strategy 2: LBP Texture Analysis](#12-liveness-strategy-2-lbp-texture-analysis)  
13. [Database Design](#13-database-design)  
14. [Frontend and Backend Implementation](#14-frontend-and-backend-implementation)  
15. [Experimental Setup](#15-experimental-setup)  
16. [FAR, FRR and EER Results](#16-far-frr-and-eer-results)  
17. [ROC Curves](#17-roc-curves)  
18. [APCER and BPCER Results](#18-apcer-and-bpcer-results)  
19. [Robustness and Fairness Analysis](#19-robustness-and-fairness-analysis)  
20. [Ablation Study](#20-ablation-study)  
21. [Error Analysis](#21-error-analysis)  
22. [Accuracy-Speed-Security Trade-offs](#22-accuracy-speed-security-trade-offs)  
23. [Privacy and Data Protection](#23-privacy-and-data-protection)  
24. [Critical Discussion](#24-critical-discussion)  
25. [Deployment Recommendation](#25-deployment-recommendation)  
26. [Limitations and Future Improvements](#26-limitations-and-future-improvements)  
27. [Conclusion](#27-conclusion)  
28. [References](#28-references)  
Appendix A: [Mapping to Complex Computing Problem (CCP) Attributes](#appendix-a-mapping-to-complex-computing-problem-ccp-attributes)

---

## 1. Introduction

Classroom attendance tracking is a routine yet consequential administrative process in higher education. Manual paper roll-call consumes valuable lecture time in large undergraduate classes, introduces transcription errors during manual entry into spreadsheets, and leaves institutions vulnerable to proxy attendance. RFID smart cards and PIN-based portals reduce manual roll-call latency, yet they verify possession of a token or secret rather than the physical presence of the student.

Computer vision and deep metric learning offer a contactless alternative through automated facial recognition. However, deploying face recognition in an academic environment introduces three intertwined engineering challenges that turn a straightforward model inference script into an Artificial Intelligence Complex Computing Problem (CCP):

1. **Biometric Reliability Under Unconstrained Conditions:** Classroom cameras encounter variations in head pose, facial expression, partial occlusion, and ambient lighting. Both false rejections (legitimate students marked absent) and false acceptances (impostors or wrong students marked present) degrade trust.
2. **Presentation Attack Vulnerability (Spoofing):** Standard 2D face recognition models extract embeddings equally well from a live person or from a printed photograph or smartphone screen held in front of a webcam. Without liveness detection (Presentation Attack Detection, PAD), an automated system is easier to spoof than a human instructor calling roll.
3. **Biometric Privacy and Data Governance:** Facial biometrics are sensitive personal identifiers that cannot be reissued like passwords if leaked. Storing unencrypted raw student photographs or plain-text feature vectors violates modern data-minimization and privacy principles.

This project addresses all three challenges through an end-to-end, modular Python 3.11 web application titled **Automated Attendance via Face Recognition with Anti-Spoofing**. The system integrates multi-face detection and 5-point eye alignment via **MTCNN** (Zhang et al., 2016), 512-dimensional identity embeddings via pretrained **FaceNet (`InceptionResnetV1`)** (Schroff et al., 2015), dual modular anti-spoofing defenses—**Eye Aspect Ratio (EAR) blink detection** via MediaPipe Face Mesh (Soukupová & Čech, 2016; Lugaresi et al., 2019) and **Local Binary Pattern (LBP) texture analysis** (Ojala et al., 2002)—Fernet-encrypted template storage in **SQLite**, role-based administrative governance, and an 8-page interactive **Streamlit** dashboard.

---

## 2. Formal Problem Definition

Let $\mathcal{S} = \{s_1, s_2, \dots, s_M\}$ denote the set of $M$ enrolled students in a university course. During enrollment, student $s_i$ provides $K \ge 10$ varied facial images $\{I_{i,1}, \dots, I_{i,K}\}$ after granting explicit informed consent $c_i = 1$. Let:

- $D(I) \rightarrow \{(b_j, p_j, L_j, X_j)\}_{j=1}^{N}$ be the face detector and aligner, mapping an input RGB image $I$ to $N \ge 0$ detected faces with bounding boxes $b_j \in \mathbb{R}^4$, detection probabilities $p_j \in [0, 1]$, facial landmarks $L_j \in \mathbb{R}^{5 \times 2}$, and aligned face crops $X_j \in \mathbb{R}^{3 \times 160 \times 160}$.
- $f_\theta(X_j) \in \mathbb{R}^{512}$ be the L2-normalized FaceNet embedding function ($\|f_\theta(X_j)\|_2 = 1$).
- $\mathbf{e}_i = \frac{\frac{1}{K}\sum_{k=1}^{K} f_\theta(X_{i,k})}{\left\|\frac{1}{K}\sum_{k=1}^{K} f_\theta(X_{i,k})\right\|_2}$ be the enrolled centroid biometric template for student $s_i$, stored encrypted as $E_k(\mathbf{e}_i)$.

Given an attendance capture sequence $\mathcal{V} = (I_1, I_2, \dots, I_T)$ of $T$ sequential frames for course $C$ and session $\sigma$ on date $d$:

1. **Liveness Verification Gate:** A liveness function $\Phi_m(\mathcal{V}) \in \{0, 1\}$ under strategy $m \in \{\text{blink\_only}, \text{lbp\_only}, \text{combined}\}$ determines whether $\mathcal{V}$ originates from a bona fide live human presentation ($\Phi_m = 1$) or a presentation attack / missing-eye failure ($\Phi_m = 0$). Attendance marking is blocked whenever $\Phi_m(\mathcal{V}) = 0$.
2. **Cosine Similarity Identification:** For each detected face $j$ in the reference frame $I_{\text{ref}} \in \mathcal{V}$ with query embedding $\mathbf{q}_j = f_\theta(X_j)$, compute:
   $$s_{j}^* = \max_{i \in \{1, \dots, M\}} \langle \mathbf{q}_j, \mathbf{e}_i \rangle, \quad i^* = \arg\max_{i \in \{1, \dots, M\}} \langle \mathbf{q}_j, \mathbf{e}_i \rangle$$
3. **Three-Way Decision Rule:** Using configurable thresholds $0 \le \tau_{\text{rev}} \le \tau_{\text{rec}} \le 1$:
   $$\text{Decision}(j) = \begin{cases} \text{MATCHED}(s_{i^*}), & \text{if } s_j^* \ge \tau_{\text{rec}} \\ \text{MANUAL\_REVIEW}(s_{i^*}), & \text{if } \tau_{\text{rev}} \le s_j^* < \tau_{\text{rec}} \\ \text{UNKNOWN (Reject)}, & \text{if } s_j^* < \tau_{\text{rev}} \end{cases}$$
4. **Duplicate-Safe Persistence:** If $\text{Decision}(j) = \text{MATCHED}(s_{i^*})$ and $\Phi_m(\mathcal{V}) = 1$, record attendance if and only if $(s_{i^*}, C, d, \sigma)$ does not already exist in the attendance table.

---

## 3. Objectives and Success Metrics

| Objective ID | Engineering / AI Objective | Quantitative / Functional Success Metric | Target / Verification Method |
| :--- | :--- | :--- | :--- |
| **O1** | Consent-gated multi-sample biometric enrollment | $K \ge 10$ valid faces enforced; raw images discarded; encrypted template persisted | Verified via `EnrollmentService` unit & LFW tests |
| **O2** | Accurate multi-face recognition & unknown rejection | **FAR**, **FRR**, **EER**, **ROC AUC**, **Precision**, **Recall**, **F1-score** | Computed empirically on real LFW pairs (`metrics.py`) |
| **O3** | Uncertain match handling | Band $[\tau_{\text{rev}}, \tau_{\text{rec}})$ queued in `manual_review_queue` | Verified via `test_attendance_admin.py` |
| **O4** | Modular dual anti-spoofing | Independent & fused evaluation of Blink (EAR) & LBP via **APCER**, **BPCER**, **ACER** | ISO/IEC 30107-3 metric engine (`comparison.py`) |
| **O5** | Duplicate-safe attendance & admin governance | SQLite `UNIQUE(student_id, course, attendance_date, session_label)` + RBAC + CSV export + deletion | Verified via SQLite constraint & service tests |
| **O6** | Practical CPU execution on standard laptops | End-to-end latency (`ms/frame`) and process memory (`MB`) | Measured via `time.perf_counter()` and `psutil` |
| **O7** | Complete 8-page web dashboard | All 8 pages functional without dead buttons | Verified via `streamlit.testing.v1.AppTest` & HTTP 200 probe |

---

## 4. Stakeholder Analysis

| Stakeholder | Primary Goals | Concerns / Pain Points | How the System Addresses Their Needs |
| :--- | :--- | :--- | :--- |
| **Students** | Fast, non-intrusive attendance; protection against false absence or biometric misuse | Privacy of facial photos; anxiety over false rejection | Informed consent mandatory; raw photos discarded; uncertain matches flagged for manual review; right-to-deletion |
| **Course Instructors / Faculty** | Accurate attendance without wasting lecture minutes; prevent proxy attendance | Multi-student queues; proxy spoofing with phone photos | Multi-face recognition; liveness challenge gate; duplicate prevention per session; clean CSV exports |
| **System Administrators** | Full visibility into errors, review queues, user roles, and system health | Unauthorized tampering with attendance or templates | PBKDF2-authenticated `admin` role; manual review resolution; manual attendance correction with reason logs |
| **University IT / Data Governance** | Regulatory/ethical compliance, auditability, maintainable stack | Storing plain-text biometrics; opaque black-box errors | Fernet template encryption at rest; immutable `access_logs`; modular Python 3.11 codebase; empirical evaluation |

---

## 5. Threat Modelling

To evaluate system security systematically, threats are analyzed across biometric, software, and privacy vectors:

| Threat ID | Threat Vector | Attacker Goal | Likelihood | Mitigations Implemented | Residual Risk / Honest Gap |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **T1** | **Printed Photo Attack** | Hold a printed portrait of an enrolled student before the webcam | High | Strategy 1 (Blink EAR rejects static frames) + Strategy 2 (LBP detects paper/ink micro-texture) | High-resolution cutouts with real eyes behind the paper could pass blink-only; requires LBP + human proctoring |
| **T2** | **Static Screen Attack** | Display a student's photo on a smartphone/tablet screen | High | Blink EAR rejects static displays + LBP captures pixel-grid/moiré artifacts | High-DPI OLED displays at optimal distance weaken LBP cues |
| **T3** | **Video Replay Attack** | Play a pre-recorded video of a student blinking on a phone/laptop | Medium | LBP texture detector checks screen texture when trained on real/screen samples | **Blink detection alone fails against video replay** because recorded video contains real blinks |
| **T4** | **Impostor / Zero-Effort Attack** | Unenrolled person or different student attempts recognition | High | High cosine threshold ($\tau_{\text{rec}} = 0.65\text{–}0.70$) rejects unknowns (`FAR = 0.0` at $\ge 0.65$ on LFW test) | Threshold too low increases FAR; threshold too high increases FRR |
| **T5** | **Database Theft / Template Leakage** | Read SQLite file directly to steal biometric data or raw photos | Medium | No raw enrollment/attendance images stored; 512-D embeddings encrypted with Fernet | Local dev key stored in `data/keys/biometric.key` must be moved to env/KMS in production |
| **T6** | **Privilege Escalation / Tampering** | Operator or guest modifies attendance or deletes records | Medium | Role-based auth (`admin` vs `operator`), PBKDF2-SHA256 hashes, `access_logs` audit trail | Local demo defaults (`ChangeMe123!`) must be changed before deployment |

---

## 6. Dataset Collection and Preparation

Two dataset tiers are defined in this project (detailed further in [DATASET_DESCRIPTION.md](file:///d:/Face_Recognition_Attendance/docs/DATASET_DESCRIPTION.md)):

1. **Public Real-Face Recognition Benchmark (LFW Subset):**  
   To evaluate face detection, alignment, embedding separability, and thresholding without fabricating synthetic faces, real unconstrained human face photographs were retrieved via `scikit-learn`'s `fetch_lfw_people(min_faces_per_person=15, resize=1.0, color=True)`.
   - **Phase 2 End-to-End Enrollment Test (`tests/run_phase2_sample_test.py`):** 2 enrolled subjects (`LFW-001`, `LFW-002`) with 10 varied images each, 15 unseen single-face probes (10 enrolled + 5 unknown from subject 3), and 1 composed 3-face group image.
   - **Phase 5 Biometric Evaluation (`tests/run_full_evaluation.py`):** 8 distinct subjects × 10 real images each = 80 real face images, producing $8 \times \binom{10}{2} = 360$ genuine pairs and $\binom{8}{2} \times 10 \times 10 = 2,800$ impostor pairs.
   - **Preprocessing:** Original `125 × 94` RGB crops were bicubic-upscaled onto a `320 × 360` neutral canvas so MTCNN (`min_face_size=40`) reliably localizes 5 facial landmarks before eye-level rotation alignment and `160 × 160` fixed image standardization.

2. **Labelled Anti-Spoofing Dataset Protocol (`data/eval_samples/liveness/`):**  
   Because physical print and screen-replay artifacts depend on real printer halftone/paper grain and display subpixel grids, physical attack samples cannot be simulated mathematically without creating misleading results. The repository provides structured `train/{real,spoof}` and `test/{real,spoof}` folders plus an interactive UI uploader for properly labelled camera-captured bona fide and attack videos/frames.

---

## 7. Consent and Ethical Considerations

Biometric deployment in universities requires strict ethical safeguards:
- **Informed Voluntary Consent:** Enrollment is programmatically blocked at both the UI layer (`pages_enroll.py`) and database layer (`DatabaseManager.upsert_student_with_template`, enforced via `CHECK (consent_given IN (0, 1))` and `consent_records` ledger) unless explicit consent is recorded with a UTC timestamp. Students who decline consent can be marked manually without penalty.
- **Data Minimization:** Raw facial images captured during enrollment or attendance scanning are processed strictly in RAM and never written to SQLite or disk. Only the averaged, L2-normalized, Fernet-encrypted 512-D embedding is persisted.
- **Right to Erasure (Deletion):** Administrators can revoke consent and delete a student's encrypted facial template alone (`delete_biometric_template`, preserving historical course attendance) or cascade-delete the entire student record (`delete_student`). Every deletion is logged in `access_logs`.
- **Human-in-the-Loop Fairness:** Low-confidence matches ($\tau_{\text{rev}} \le s < \tau_{\text{rec}}$) are never silently rejected; they are routed to `manual_review_queue` for human verification.
- A ready-to-use academic consent form is provided in [CONSENT_FORM_TEMPLATE.md](file:///d:/Face_Recognition_Attendance/docs/CONSENT_FORM_TEMPLATE.md).

---

## 8. System Architecture

The application follows a clean, layered modular architecture separating presentation, business orchestration, AI vision, anti-spoofing, security, and persistence:

```mermaid
flowchart TD
    UI["Streamlit Frontend (8 Pages, Dark Navy / White / Blue Theme)"]
    Services["Service Layer: EnrollmentService | AttendanceService | AdminService"]
    Vision["Vision Pipeline: MTCNN Detector & Eye Aligner -> FaceNet (512-D) -> Cosine Matcher"]
    Liveness["Anti-Spoofing Pipeline: Strategy 1 (MediaPipe EAR Blink) + Strategy 2 (LBP Texture)"]
    Security["Security Layer: Fernet Encryption | PBKDF2 RBAC Auth | Audit Logger"]
    DB["SQLite Database (students, face_templates, courses, attendance, consent_records, access_logs)"]

    UI --> Services
    Services --> Vision
    Services --> Liveness
    Services --> Security
    Security --> DB
    Services --> DB
```

### Key Design Decisions
- **Modular Separation:** Vision (`src/vision/`), Anti-Spoofing (`src/antispoof/`), Security (`src/security/`), Persistence (`src/database/`), Services (`src/services/`), Evaluation (`src/evaluation/`), and UI (`src/ui/`) are strictly decoupled. Each module can be unit-tested independently via `pytest`.
- **Single Deep-Learning Stack:** Using `facenet-pytorch` provides both PyTorch-native `MTCNN` and `InceptionResnetV1` without mixing TensorFlow and PyTorch runtimes, keeping Python 3.11 dependencies deterministic and CPU inference lightweight.

---

## 9. Face Detection and Recognition Methodology

### Why MTCNN Was Selected
Multi-Task Cascaded Convolutional Networks (**MTCNN**, Zhang et al., 2016) were chosen over Haar cascades and single-stage HOG detectors because:
1. Haar/HOG detectors fail frequently on tilted faces or non-frontal classroom poses.
2. MTCNN jointly predicts bounding boxes, confidence scores, and **5 facial landmarks** (left eye, right eye, nose tip, left mouth corner, right mouth corner) through a 3-stage coarse-to-fine cascade (P-Net → R-Net → O-Net).
3. It natively supports **multi-face detection** (`keep_all=True`) in group/classroom frames.

### Implementation (`src/vision/detector.py`)
1. `load_pil_rgb()` standardizes inputs (webcam snapshots, uploaded files, NumPy arrays) and applies EXIF orientation correction (`ImageOps.exif_transpose`) so mobile uploads are never rotated.
2. `MTCNN.detect(pil_image, landmarks=True)` extracts bounding boxes, probabilities, and 5 landmarks, filtering detections below `min_prob` (default `0.90`).
3. `_align_image_by_eyes()` computes the inter-ocular angle $\theta = \operatorname{atan2}(y_R - y_L, x_R - x_L)$ and performs an affine rotation around the eye midpoint whenever $1.5^\circ \le |\theta| \le 45^\circ$, transforming bounding box corners accordingly.
4. `extract_face()` crops with `margin=20` and resizes to `160 × 160`, followed by `fixed_image_standardization`: $x_{\text{norm}} = (x - 127.5) / 128.0$.

---

## 10. Face Embedding and Matching

### Why Pretrained FaceNet (`InceptionResnetV1`, `vggface2`) Was Selected
Training a deep face recognition backbone from scratch requires millions of labeled images and multi-GPU clusters—infeasible for a university CCP. Pretrained **FaceNet (`InceptionResnetV1`)** trained with triplet loss on **VGGFace2** maps aligned `160 × 160` faces directly onto a compact 512-dimensional unit hypersphere where Euclidean distance and cosine similarity correspond directly to facial identity similarity (Schroff et al., 2015).

### Enrollment Centroid & Cosine Matching (`src/vision/embedder.py`, `src/vision/matcher.py`)
- During enrollment, `EnrollmentService` validates at least **10 single-face images** (`MIN_ENROLLMENT_IMAGES = 10`), rejecting images with 0 faces or $>1$ face so templates are never contaminated.
- Individual L2-normalized embeddings are averaged into a single unit-norm centroid template $\mathbf{e}_i$, smoothing out single-frame pose/lighting noise while tracking intra-sample cosine consistency.
- At recognition time, `FaceMatcher` computes cosine similarity $\langle \mathbf{q}, \mathbf{e}_i \rangle \in [-1, 1]$ against all decrypted templates and classifies each face into `MATCHED` ($\ge \tau_{\text{rec}}$), `MANUAL_REVIEW` ($\in [\tau_{\text{rev}}, \tau_{\text{rec}})$), or `UNKNOWN` ($< \tau_{\text{rev}}$).

---

## 11. Liveness Strategy 1: Blink Detection

### Why Eye Aspect Ratio (EAR) Blink Detection Was Selected
Static printed photographs and static images displayed on phones lack temporal ocular motion. Following Soukupová & Čech (2016), **MediaPipe Face Mesh** (Lugaresi et al., 2019) extracts 468 dense facial landmarks per frame, from which 6 landmarks per eye are indexed (`LEFT_EYE_INDICES = (33, 160, 158, 133, 153, 144)`, `RIGHT_EYE_INDICES = (362, 385, 387, 263, 373, 380)`):

$$\text{EAR} = \frac{\|p_2 - p_6\|_2 + \|p_3 - p_5\|_2}{2 \|p_1 - p_4\|_2}$$

### State Machine & Edge-Case Handling (`src/antispoof/blink_detector.py`)
- **Natural Blink Transition:** A valid blink requires an explicit **open → closed (`avg_ear < 0.21` for $\ge 2$ consecutive frames) → open** cycle. Permanently closed eyes or single static images never trigger a blink.
- **Missing / Occluded Eyes Handling:** If MediaPipe fails to detect a face, if any eye landmark falls outside normalized frame bounds $[0, 1]$, or if eye width $\|p_1 - p_4\|_2 < 4.0$ pixels, `eyes_detected` is marked `False`, the closed-frame streak resets (preventing missing eyes from faking a blink), and if eye visibility falls below `50%` of frames, the sequence fails explicitly with `EYES_NOT_DETECTED`.
- **Honest Limitation:** Blink detection is a **challenge-response temporal check**, not a texture check; therefore, **blink detection alone does NOT defeat video replay attacks** where an attacker plays a pre-recorded video of a blinking student.

---

## 12. Liveness Strategy 2: LBP Texture Analysis

### Why Local Binary Patterns (LBP) Was Selected
Printed photographs and digital screens alter high-frequency surface micro-texture and color-channel noise (halftone dots, paper fiber scatter, LCD/OLED subpixel grids, moiré fringes). **Uniform Local Binary Patterns** (Ojala et al., 2002) encode local pixel intensity transitions invariant to monotonic illumination shifts while remaining fast enough for CPU execution.

### Multi-Channel, Multi-Scale Feature Design (`src/antispoof/lbp_detector.py`)
From a `128 × 128` standardized face ROI (cropped via MTCNN when available), `extract_lbp_features()` constructs an **88-dimensional L1-normalized texture descriptor**:
1. Grayscale uniform LBP ($P=8, R=1$): 10 bins
2. Grayscale uniform LBP ($P=16, R=2$): 18 bins
3. Grayscale $2 \times 2$ spatial grid uniform LBP ($P=8, R=1$): $4 \times 10 = 40$ bins
4. YCrCb chrominance `Cr`-channel uniform LBP ($P=8, R=1$): 10 bins (sensitive to printer/display chroma distortions)
5. HSV saturation `S`-channel uniform LBP ($P=8, R=1$): 10 bins

A baseline `StandardScaler` + balanced `LogisticRegression` classifier (`LBPSpoofDetector`) is trained strictly on properly labelled real (`y=1`) vs. spoof (`y=0`) samples and persisted via `joblib`. If untrained, `LBPSpoofDetector.predict()` returns `MODEL_NOT_TRAINED` (`passed=False`) rather than guessing.

### Fusion & Strategy Comparison (`src/antispoof/fusion.py`, `src/antispoof/comparison.py`)
Three modes are exposed symmetrically—`blink_only`, `lbp_only`, and `combined` (`blink_passed AND lbp_passed`)—and evaluated on identical labelled sequences using ISO/IEC 30107-3 **APCER** and **BPCER**.

---

## 13. Database Design

Persistence is implemented in SQLite (`src/database/db_manager.py`) with `PRAGMA foreign_keys = ON`, explicit `CHECK` constraints, `UNIQUE` indexes, and parameterized `?` queries to eliminate SQL injection.

```mermaid
erDiagram
    COURSES ||--o{ ATTENDANCE : "referenced_by"
    STUDENTS ||--|| FACE_TEMPLATES : "has_encrypted_template"
    STUDENTS ||--o{ CONSENT_RECORDS : "records_consent"
    STUDENTS ||--o{ ATTENDANCE : "marks"

    STUDENTS {
        TEXT student_id PK
        TEXT full_name
        TEXT course
        INTEGER consent_given
        TEXT consent_timestamp
        INTEGER num_samples
    }
    FACE_TEMPLATES {
        INTEGER id PK
        TEXT student_id UK
        BLOB encrypted_embedding
        INTEGER embedding_dim
        TEXT model_name
    }
    ATTENDANCE {
        INTEGER id PK
        TEXT student_id FK
        TEXT course
        TEXT session_label
        TEXT attendance_date
        REAL confidence
        TEXT status
        TEXT liveness_method
        INTEGER liveness_passed
    }
    CONSENT_RECORDS {
        INTEGER id PK
        TEXT student_id FK
        INTEGER consent_given
        TEXT consent_text
        TEXT revoked_at
    }
    MANUAL_REVIEW_QUEUE {
        INTEGER id PK
        TEXT candidate_student_id
        REAL similarity_score
        TEXT status
        TEXT reviewer
    }
    USERS {
        TEXT username PK
        TEXT password_hash
        TEXT salt
        TEXT role
    }
    ACCESS_LOGS {
        INTEGER id PK
        TEXT timestamp
        TEXT actor
        TEXT role
        TEXT action
        TEXT target_id
    }
```

Duplicate attendance for the same student in the same lecture session is prevented at both the service layer and database schema level via `UNIQUE(student_id, course, attendance_date, session_label)`.

---

## 14. Frontend and Backend Implementation

The Streamlit frontend (`app.py` and `src/ui/`) implements a cohesive **dark navy (`#0A192F`), slate-navy card (`#112240`), white (`#FFFFFF`), and academic blue (`#2563EB` / `#38BDF8`)** university dashboard across **8 live, backend-connected pages**:

1. **Overview Dashboard (`pages_home.py`):** Displays Total Enrolled Students, Present Students, Absent Students, Attendance Percentage, daily attendance trend chart, recent attendance activity, Recognition & Liveness status cards, and Manual Review notifications.
2. **Student Enrollment (`pages_enroll.py`):** Enforces informed consent gate, webcam or multi-image upload ($\ge 10$ valid samples), live MTCNN face checks, and Fernet-encrypted template storage.
3. **Live Face Recognition (`pages_recognition.py`):** Supports both Recognition Preview and Liveness-Gated Attendance Marking, multi-face bounding boxes, confidence scores, configurable thresholds, unknown rejection, and manual review queuing.
4. **Attendance Records (`pages_attendance_records.py`):** Search/filter by course, student ID/name, status, and date range; status breakdown chart; Admin-protected CSV export, manual attendance correction, and manual review queue resolution.
5. **Anti-Spoofing Analysis (`pages_antispoof.py`):** Interactive Strategy 1 EAR trace chart, Strategy 2 LBP trainer/tester on labelled real vs. spoof datasets, and 3-way APCER/BPCER comparison plots.
6. **Model Evaluation (`pages_evaluation.py`):** Real FAR, FRR, EER, ROC AUC, Precision, Recall, F1 computation, PAD results viewer, and live latency & RSS memory benchmarking.
7. **Student Management (`pages_students.py`):** Roster search, course management, consent audit ledger, and Admin-protected biometric-template-only or full-student deletion.
8. **Admin Settings (`pages_admin_settings.py`):** Role-based sign in/out, Admin/Operator user creation, runtime threshold tuning, audit log filtering/CSV export, and DB/encryption diagnostics.

All 8 pages and automated backend workflows were verified with **14 / 14 passing `pytest` tests** (including `streamlit.testing.v1.AppTest` across all 8 pages) and live HTTP `200 ok` server probing.

---

## 15. Experimental Setup

- **Hardware / Runtime Environment:** Windows 64-bit workstation running **Python 3.11.9**, `torch 2.5.1+cpu`, `facenet-pytorch 2.5.3`, `mediapipe 0.10.18`, `opencv-python 4.10.0.84` / `opencv-contrib-python 4.11.0.86`, `scikit-learn 1.6.1`, `scikit-image 0.25.2`, `numpy 1.26.4`.
- **Reproducible Evaluation Scripts:**
  - `tests/run_phase2_sample_test.py` → outputs saved in `data/eval_samples/phase2_test_results.json` and `phase2_probe_details.csv`.
  - `tests/run_full_evaluation.py` → outputs saved in `data/eval_samples/report_experimental_results.json`, `report_threshold_ablation.csv`, `report_roc_far_frr.png`, and `report_latency_benchmark.png`.
- **Note on Metric Integrity:** Every metric reported in Sections 16–22 is directly observed from these executed runs. Where physical attack samples were not present in the local repository (physical print/screen replay videos), no synthetic numbers are fabricated; exact static-frame test outcomes and physical-collection requirements are reported transparently.

---

## 16. FAR, FRR and EER Results

### A. Phase 2 End-to-End Enrollment & Probe Test (10-Image Centroid Templates)
In `tests/run_phase2_sample_test.py`, 2 LFW subjects (`LFW-001` Abdullah Gul, intra-sample consistency `0.9316`; `LFW-002` Alejandro Toledo, consistency `0.8663`) were enrolled with 10 images each into an encrypted SQLite database and evaluated on 15 unseen probes (10 enrolled + 5 unknown) plus a 3-face group image at $\tau_{\text{rec}} = 0.65, \tau_{\text{rev}} = 0.50$:
- **Single-Probe Recognition Accuracy:** **15 / 15 (`100.0%`)** (0 false accepts, 0 false rejects, 0 manual reviews triggered).
- **Multi-Face Group Image:** Detected all **3 / 3** faces simultaneously — `Abdullah Gul` (`0.8708`, `MATCHED`), `Alejandro Toledo` (`0.7259`, `MATCHED`), and `Unknown` (`0.2335`, `UNKNOWN` rejected).

![Multi-Face Recognition Output on LFW Sample](file:///d:/Face_Recognition_Attendance/data/eval_samples/phase2_multiface_output.png)

### B. Pairwise Biometric Evaluation Across 8 LFW Subjects (360 Genuine, 2,800 Impostor Pairs)
In `tests/run_full_evaluation.py`, MTCNN detected **80 / 80 (`100.0%`)** faces across 8 LFW subjects (10 images each). Pairwise single-image cosine similarity distributions exhibited strong separation:
- **Genuine Pair Similarity:** Mean = `0.7548`, Std = `0.1017`
- **Impostor Pair Similarity:** Mean = `0.0427`, Std = `0.1710`

| Metric (8-Subject Single-Image Pairwise Evaluation) | Observed Value |
| :--- | :--- |
| Genuine Pairs Evaluated | 360 |
| Impostor Pairs Evaluated | 2,800 |
| **ROC AUC** | **0.9996** |
| **Equal Error Rate (EER)** | **0.86% (`0.0086`)** |
| **EER Crossing Threshold** | **0.505** |
| FAR at Operating Threshold `0.65` | **0.00% (`0.0000`)** |
| FRR at Operating Threshold `0.65` | **18.33% (`0.1833`)** |
| Precision / Recall / F1 at `0.65` | `1.0000` / `0.8167` / `0.8991` |
| Precision / Recall / F1 at `0.55` | `0.9750` / `0.9750` / `0.9750` |

*Key Engineering Observation:* On single-to-single unconstrained LFW image pairs, raising $\tau_{\text{rec}}$ to `0.65–0.70` drives `FAR` to `0.0%` at the expense of higher `FRR` (`18.33%–30.28%`). However, averaging **10 enrollment images into a centroid template** (Section 16A) significantly stabilizes intra-class similarity, yielding `100%` accuracy on the 15-probe enrollment test at `0.65`.

---

## 17. ROC Curves

Figure 1 below presents the actual measured **ROC Curve** (`AUC = 0.9996`) and the **FAR vs. FRR** tradeoff curves generated from `360` genuine and `2,800` impostor LFW pairs (`data/eval_samples/report_roc_far_frr.png`).

![ROC Curve and FAR/FRR Tradeoff](file:///d:/Face_Recognition_Attendance/data/eval_samples/report_roc_far_frr.png)

---

## 18. APCER and BPCER Results

Under ISO/IEC 30107-3, Presentation Attack Detection is evaluated using:
- **APCER (Attack Presentation Classification Error Rate):** Proportion of spoof presentations falsely accepted as bona fide.
- **BPCER (Bona Fide Presentation Classification Error Rate):** Proportion of genuine live presentations falsely rejected as spoof attacks.

### Observed Anti-Spoofing Measurements & Honest Scope
1. **MediaPipe Eye Visibility & Static-Photo Challenge (`tests/run_full_evaluation.py`):**
   - Across `80` real LFW face images, MediaPipe Face Mesh detected faces and eyes in **80 / 80 (`100.0%`)** frames, with mean open-eye $\text{EAR} = 0.2612$ ($\text{std} = 0.0537$), well above the closed-eye threshold $\tau_{\text{EAR}} = 0.21$.
   - Across `12` static-photo frame sequences (`6` repeated frames each, simulating static photo attacks), `BlinkDetector` achieved **0 / 12 false accepts (`APCER = 0.0%` for static photos)**.
2. **Physical Print & Screen Replay Datasets:**
   - The `comparison.py` and `lbp_detector.py` modules are fully implemented and mathematically verified (`test_antispoof.py`: `compute_pad_metrics` exact APCER/BPCER/ACER checks and `LBPSpoofDetector` training/prediction checks).
   - Because physical printed photos and smartphone/monitor replay video clips were not captured inside this offline workspace, **full cross-attack APCER and BPCER values for LBP-Only and Combined (`Blink + LBP`) are not fabricated here**. They are designed to be populated directly by placing labelled physical recordings into `data/eval_samples/liveness/{train,test}/{real,spoof}` and running the **Anti-Spoofing Analysis → Strategy Comparison** tab.
   - Analytically, for a **video replay attack containing natural blinks**:
     - `Blink Only` is expected to fail (`APCER` approaching 100% on blinking replay clips),
     - `LBP Only` provides texture discrimination against screen moiré/color shifts but may degrade on high-DPI displays, and
     - `Combined (Blink + LBP)` reduces false accepts compared to either method alone while increasing BPCER slightly if either check misses under poor lighting.

---

## 19. Robustness and Fairness Analysis

1. **Pose, Expression & Lighting Sensitivity:** LFW images exhibit substantial natural pose and lighting variation. Genuine single-image outliers (Section 21) occurred primarily when comparing frontal vs. turned/smiling portraits of the same subject (`similarity = 0.5402` to `0.6346`). Multi-image enrollment (`>= 10` varied angles/expressions) directly mitigates single-pose sensitivity.
2. **Eye Detection Robustness:** If sunglasses, extreme head yaw, or poor webcam focus hide the eyes, `BlinkDetector` explicitly avoids failing silently into a false positive; instead it returns `EYES_NOT_DETECTED`, ensuring fairness via manual review fallback rather than silent misattribution.
3. **Demographic & Skin-Tone Fairness Considerations:** Pretrained `VGGFace2` FaceNet models can exhibit uneven error rates across demographic groups or lighting conditions depending on training set balance. Using a configurable review band (`[0.55, 0.70)`) ensures borderline genuine matches for underrepresented appearances or uneven classroom lighting are flagged for human review rather than automatically marked absent.

---

## 20. Ablation Study

Two empirical ablation studies were executed on the exact same 8-subject LFW dataset (`360` genuine, `2,800` impostor pairs):

### Ablation 1: Eye-Landmark Affine Alignment vs. Unaligned MTCNN Crops (at $\tau_{\text{rec}} = 0.65$)

| Pipeline Variant | ROC AUC | EER | EER Threshold | F1-Score at `0.65` |
| :--- | :---: | :---: | :---: | :---: |
| **Without Eye Alignment (Raw MTCNN Crop)** | `0.9996` | `0.0083` | `0.475` | `0.8906` |
| **With 5-Point Eye Alignment (`_align_image_by_eyes`)** | `0.9996` | `0.0086` | `0.505` | **`0.8991` (+0.85%)** |

Eye-landmark alignment improved F1-score at the strict `0.65` operating threshold (`0.8991` vs. `0.8906`) and shifted the genuine/impostor separation threshold higher (`0.505` vs. `0.475`), making strict thresholding safer.

### Ablation 2: Cosine Similarity Threshold Sweep (Aligned FaceNet Embeddings)

| Threshold $\tau_{\text{rec}}$ | FAR | FRR | Precision | Recall | F1-Score |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `0.50` | `0.0093` | `0.0083` | `0.9321` | `0.9917` | `0.9610` |
| `0.55` | `0.0032` | `0.0250` | `0.9750` | `0.9750` | **`0.9750`** |
| `0.60` | `0.0014` | `0.0861` | `0.9880` | `0.9139` | `0.9495` |
| `0.65` | **`0.0000`** | `0.1833` | **`1.0000`** | `0.8167` | `0.8991` |
| `0.70` | **`0.0000`** | `0.3028` | **`1.0000`** | `0.6972` | `0.8216` |
| `0.75` | `0.0000` | `0.4333` | `1.0000` | `0.5667` | `0.7234` |
| `0.80` | `0.0000` | `0.5972` | `1.0000` | `0.4028` | `0.5743` |

This ablation empirically justifies the system's **dual-threshold design** (`review_threshold = 0.55`, `recognition_threshold = 0.65–0.70`): scores $\ge 0.65$ achieve `0.00%` FAR, while borderline genuine matches in `[0.55, 0.65)` are routed to `MANUAL_REVIEW` rather than discarded.

---

## 21. Error Analysis

Inspecting individual pair failures at $\tau_{\text{rec}} = 0.65$ (`report_experimental_results.json`):
- **Impostor Errors:** `0 / 2,800` impostor pairs exceeded `0.65`. Only `9 / 2,800` (`0.32%`) reached `[0.55, 0.65)`, meaning the `MANUAL_REVIEW` band intercepts virtually all near-impostor cases for human inspection without auto-marking them present.
- **Genuine Low-Similarity Outliers:** `66 / 360` single-image genuine pairs scored below `0.65` (e.g., `Alejandro Toledo` pairs at `0.5402`–`0.6292`, `Alvaro Uribe` pairs at `0.5904`–`0.6346`). Inspection confirms these occur in single-image-to-single-image comparisons across extreme yaw/lighting shifts; **centroid averaging over 10 enrollment photos** resolved all 10 unseen enrolled probes for `Alejandro Toledo` and `Abdullah Gul` in Phase 2 (`100%` accuracy).

---

## 22. Accuracy-Speed-Security Trade-offs

Real CPU latency and memory consumption were measured across `12` LFW face frames (`tests/run_full_evaluation.py`):

| Pipeline Stage | Mean Latency (ms / frame) | Share of Pipeline Time |
| :--- | :---: | :---: |
| **MTCNN Detection & Eye Alignment** | `82.23 ms` | `31.2%` |
| **FaceNet 512-D Embedding** | `105.47 ms` | `40.1%` |
| **Cosine Similarity Matching (8 templates)** | `0.43 ms` | `0.2%` |
| **MediaPipe FaceMesh EAR** | `18.80 ms` | `7.1%` |
| **LBP Texture Feature Extraction** | `56.31 ms` | `21.4%` |
| **Total End-to-End Pipeline** | **`263.24 ms`** (~`3.8 FPS` CPU) | **`100.0%`** |

- **Memory Footprint:** Live Python process RSS memory measured via `psutil` was **`1,123.34 MB` (~`1.10 GB`)** with PyTorch, MTCNN, FaceNet, MediaPipe, and OpenCV loaded.
- **Trade-off Summary:** Running MTCNN + FaceNet + MediaPipe + LBP on every frame at `~263 ms` is completely practical for per-student check-in bursts (a 6-frame blink sequence completes liveness + recognition in `< 0.5 s` when FaceNet runs only on the reference frame and MediaPipe runs on all 6 frames: $6 \times 18.8 + 82.2 + 105.5 + 56.3 \approx 357\text{ ms}$!). Raising `recognition_threshold` strengthens security (`FAR = 0`) at the cost of routing more legitimate students to manual review.

![Pipeline Stage Latency Benchmark](file:///d:/Face_Recognition_Attendance/data/eval_samples/report_latency_benchmark.png)

---

## 23. Privacy and Data Protection

| Privacy Principle | Implementation in Code |
| :--- | :--- |
| **Informed Consent** | Consent checkbox + DB constraint (`consent_given = 1`) + timestamped `consent_records` table |
| **Data Minimization** | Raw images kept in RAM only during capture; zero raw face photos written to DB or disk |
| **Encryption at Rest** | 512-D `float32` embeddings serialized and encrypted with Fernet (`AES-128-CBC + HMAC-SHA256`) |
| **Right to Deletion** | `delete_biometric_template()` deletes template & revokes consent; `delete_student()` cascades all data |
| **Role-Based Access Control** | PBKDF2-HMAC-SHA256 (`200,000` iterations, 16-byte salt) separating `admin` and `operator` roles |
| **Auditability** | Every enrollment, recognition scan, attendance mark, correction, CSV export, and deletion logged in `access_logs` |

---

## 24. Critical Discussion

While the implemented system satisfies all functional, security, and privacy objectives for a university CCP, critical evaluation highlights two essential lessons:
1. **Software-Only Anti-Spoofing Has Fundamental Bounds:** Combining EAR blink detection with LBP micro-texture defends well against casual static photo and simple print attacks, yet high-resolution smartphone video replays and 3D masks remain challenging for RGB-only webcams. System design must treat software liveness as **defense-in-depth**, not absolute cryptographic proof.
2. **Manual Review Band Is Essential for Operational Fairness:** Rigid binary thresholds force an uncomfortable choice between proxy vulnerability (`FAR > 0`) and student frustration (`FRR > 15%`). Introducing the `[0.55, 0.70)` `MANUAL_REVIEW` queue bridges this gap gracefully by deferring ambiguous cases to the instructor/admin.

---

## 25. Deployment Recommendation

For pilot deployment in a BSCS classroom or lab:
1. **Recommended Mode:** Operate in **Kiosk / Check-In Burst Mode** (`6–10` sequential frames per student, running MediaPipe EAR on all frames and MTCNN + FaceNet + LBP on the sharpest reference frame) with `recognition_threshold = 0.65`, `review_threshold = 0.55`, and **Combined (`Blink + LBP`)** liveness enabled after training LBP on 30+ real and 30+ physical print/screen photos from the target classroom webcam.
2. **Production Hardening Checklist:**
   - Replace default `.env` credentials (`DEFAULT_ADMIN_PASSWORD`) and move `BIOMETRIC_ENCRYPTION_KEY` out of `data/keys/` into OS secrets/environment injection.
   - Serve Streamlit behind institutional HTTPS reverse proxy (e.g., Nginx/IIS) so webcam permissions (`getUserMedia`) work across campus browsers.
   - Schedule automated encrypted backups of `data/db/attendance.db`.

---

## 26. Limitations and Future Improvements

### Current Limitations
- **Video Replay Vulnerability:** Blink detection alone cannot defeat recorded video replays; LBP performance depends on collecting representative local print/screen training samples for the specific classroom camera.
- **CPU Throughput (`~3.8 FPS`):** Simultaneous multi-student continuous video tracking on CPU is slower than single check-in bursts.
- **RGB-Only Sensing:** No infrared (IR) or depth sensing to detect 3D silicone masks or high-end OLED displays.
- **Local Single-Node SQLite:** Suitable for department/lab scale rather than university-wide concurrent writes across dozens of lecture halls.

### Future Improvements
1. **Deep Passive Anti-Spoofing (e.g., MiniFASNet / Silent-Face-Anti-Spoofing) & rPPG:** Replace/augment LBP with CNN-based Fourier/depth spoof detectors or remote photoplethysmography (rPPG) pulse detection.
2. **Active Random Challenge-Response:** Randomized prompts ("turn head left", "smile", "blink twice") to defeat pre-recorded static replay clips.
3. **Hardware Upgrade:** Intel RealSense depth/IR camera integration or GPU acceleration (`CUDA`) for real-time classroom-wide multi-face tracking.
4. **PostgreSQL + LMS Integration:** Migrate SQLite to PostgreSQL and integrate directly with university LMS/ERP attendance APIs.

---

## 27. Conclusion

This project successfully delivered a complete, modular, privacy-preserving **Automated Attendance via Face Recognition with Anti-Spoofing** web application in Python 3.11. By integrating MTCNN 5-point eye-aligned detection, pretrained FaceNet 512-D embeddings, cosine similarity matching with a manual-review band, dual liveness verification (MediaPipe EAR blink detection and multi-channel LBP texture analysis), Fernet template encryption, role-based access control, and an 8-page Streamlit university dashboard, the system resolves the conflicting engineering demands of accuracy, spoof resistance, speed, and student privacy. Empirical evaluation on real human faces (`LFW`) demonstrated `0.9996` ROC AUC, `0.86%` EER, `0.00%` FAR at threshold `0.65`, `100%` accuracy on 10-sample centroid enrollment probes, and `263.24 ms/frame` total CPU pipeline latency—while transparently documenting anti-spoofing scope and physical dataset requirements.

---

## 28. References

1. Schroff, F., Kalenichenko, D., & Philbin, J. (2015). **FaceNet: A Unified Embedding for Face Recognition and Clustering.** *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 815–823.
2. Zhang, K., Zhang, Z., Li, Z., & Qiao, Y. (2016). **Joint Face Detection and Alignment Using Multitask Cascaded Convolutional Networks.** *IEEE Signal Processing Letters*, 23(10), 1499–1503.
3. Soukupová, T., & Čech, J. (2016). **Real-Time Eye Blink Detection using Facial Landmarks.** *21st Computer Vision Winter Workshop (CVWW)*.
4. Ojala, T., Pietikäinen, M., & Mäenpää, T. (2002). **Multiresolution Gray-Scale and Rotation Invariant Texture Classification with Local Binary Patterns.** *IEEE Transactions on Pattern Analysis and Machine Intelligence (TPAMI)*, 24(7), 971–987.
5. Lugaresi, C., Tang, J., Nash, H., McClanahan, C., Uboweja, E., Hays, M., Zhang, F., Chang, C.-L., Yong, M. G., Lee, J., Chang, W.-T., Hua, W., Georg, M., & Grundmann, M. (2019). **MediaPipe: A Framework for Building Perception Pipelines.** *arXiv preprint arXiv:1906.08172*.
6. Huang, G. B., Ramesh, M., Berg, T., & Learned-Miller, E. (2007). **Labeled Faces in the Wild: A Database for Studying Face Recognition in Unconstrained Environments.** *University of Massachusetts, Amherst, Technical Report 07-49*.
7. International Organization for Standardization. (2017). **ISO/IEC 30107-3: Information Technology — Biometric Presentation Attack Detection — Part 3: Testing and Reporting.**

---

## Appendix A: Mapping to Complex Computing Problem (CCP) Attributes

*(Aligned with the standard Washington Accord / BSCS WP1–WP7 Complex Computing Problem framework; adapt attribute codes if your specific course rubric uses custom numbering.)*

| CCP Attribute | Description | How This Project Satisfies the Attribute |
| :--- | :--- | :--- |
| **WP1: Depth of Knowledge Required** | Requires deep theoretical and engineering principles beyond routine programming | Combines deep metric learning (FaceNet triplet embeddings), cascaded CNNs (MTCNN), facial landmark geometry (EAR), texture descriptors (multi-scale LBP), and symmetric cryptography (Fernet) |
| **WP2: Range of Conflicting Requirements** | Must balance competing operational, security, performance, and ethical demands | Balances low FAR vs. low FRR, CPU speed (`263 ms/frame`) vs. dual liveness security, and biometric utility vs. strict privacy (no raw images stored) |
| **WP3: Depth of Analysis** | No obvious single-formula solution; requires empirical analysis and modeling | Performed threshold sweep ablation (`0.50–0.80`), alignment ablation, ROC/EER computation, and separate vs. fused APCER/BPCER evaluation design |
| **WP4: Familiarity of Issues** | Addresses non-trivial real-world variations and adversarial conditions | Handles unconstrained pose/lighting, multi-face classroom scenes, missing/occluded eyes, print/screen presentation attacks, and duplicate session checks |
| **WP5: Extent of Applicable Codes / Standards** | Adheres to recognized technical and privacy standards | Implements ISO/IEC 30107-3 PAD metrics (APCER, BPCER, ACER), biometric consent, template encryption at rest, right to erasure, and audit trails |
| **WP6: Stakeholder Involvement & Conflicting Needs** | Serves multiple stakeholders with distinct expectations | Balances students (consent/privacy/fair manual review), instructors (speed/anti-proxy), and admins (RBAC overrides, CSV reports, deletion controls) |
| **WP7: Interdependence** | Consists of tightly coupled, interdependent subsystems | Integrates 7 modular layers (UI, Services, Vision, Anti-Spoofing, Security, Evaluation, SQLite DB) where threshold or liveness decisions directly govern downstream attendance state |
