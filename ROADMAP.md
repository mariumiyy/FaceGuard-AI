# Development Roadmap

This project follows an incremental, test-driven build plan. Each phase must pass its verification tests before moving to the next phase.

---

## Phase 0: Project Architecture & Environment Setup *(Current Phase)*
- [x] Inspect empty workspace directory
- [x] Create modular directory structure (`src/`, `tests/`, `data/`)
- [x] Create `requirements.txt` pinned for Python 3.11 compatibility
- [x] Document architecture, components, and setup in `README.md`
- [x] Define phased roadmap in `ROADMAP.md`
- **Gate:** User confirms architecture and Python 3.11 environment readiness.

---

## Phase 1: Configuration, Database & Security Foundation
- **Files:** `config.py`, `src/database/models.py`, `src/database/db_manager.py`, `src/security/encryption.py`, `src/security/auth.py`, `src/security/audit_logger.py`
- **Capabilities:**
  - SQLite schema for `students`, `face_templates`, `attendance`, `manual_review_queue`, `users`, and `access_logs`.
  - Fernet encryption/decryption for NumPy face embeddings (no raw biometric photos stored in DB).
  - Role-based authentication (`admin`, `operator`) with salted PBKDF2 password hashing.
  - Access/audit logging for all biometric and admin operations.
- **Test Gate:** `tests/test_database_security.py` — verify schema creation, template round-trip encryption/decryption, wrong-key rejection, password verification, and audit log insertion.

---

## Phase 2: Face Detection, FaceNet Embeddings & Matching
- **Files:** `src/vision/detector.py`, `src/vision/embedder.py`, `src/vision/matcher.py`
- **Capabilities:**
  - `MTCNN` multi-face detection returning bounding boxes, confidence scores, and aligned RGB face crops.
  - Pretrained `InceptionResnetV1` (`vggface2`) generating normalized 512-D embeddings.
  - Cosine similarity matcher with configurable `recognition_threshold` and `uncertain_margin` (Accepted / Flagged for Manual Review / Unknown Rejected).
- **Test Gate:** `tests/test_vision.py` — verify multi-face detection, embedding shape `(512,)` & L2 norm, same-person vs. different-person similarity behavior, unknown rejection, and uncertain-band flagging.

---

## Phase 3: Anti-Spoofing Strategies (Blink EAR + LBP Texture)
- **Files:** `src/antispoof/blink_detector.py`, `src/antispoof/lbp_detector.py`, `src/antispoof/fusion.py`
- **Capabilities:**
  - **Strategy A (Blink Detection):** MediaPipe Face Mesh eye landmarks + Eye Aspect Ratio (EAR) calculation across a frame sequence to count natural blinks.
  - **Strategy B (LBP Texture Analysis):** Multi-scale uniform Local Binary Pattern histogram extraction + calibrated classifier/scoring for print & screen texture artifacts.
  - **Fusion Mode:** Supports `blink_only`, `lbp_only`, and `combined` evaluation modes.
- **Test Gate:** `tests/test_antispoof.py` — verify EAR geometry on synthetic/real eye states, blink counter state machine, LBP feature vector invariance/dimension, and fusion rules.

---

## Phase 4: Core Application Services (Enrollment, Attendance & Admin)
- **Files:** `src/services/enrollment_service.py`, `src/services/attendance_service.py`, `src/services/admin_service.py`
- **Capabilities:**
  - Consent-enforced student enrollment from multiple images (averaged normalized embedding stored encrypted).
  - Attendance marking with date/timestamp, duplicate prevention per student/course/day, and uncertain-match review queue.
  - Admin operations: search/filter, manual attendance correction, CSV export, and full student biometric deletion.
- **Test Gate:** `tests/test_services.py` — verify enrollment blocks without consent, duplicate attendance is prevented, manual review resolves cleanly, and deletion removes biometric templates + logs audit events.

---

## Phase 5: Experimental Evaluation & Benchmarking Engine
- **Files:** `src/evaluation/metrics.py`, `src/evaluation/benchmark.py`
- **Capabilities:**
  - Real experimental computation (no synthetic/hardcoded fake metrics) over labeled genuine, impostor, and spoof datasets:
    - Biometric recognition: **FAR**, **FRR**, **EER**, **ROC curve**, **Precision**, **Recall**, **F1-score**.
    - Presentation attack detection: **APCER** and **BPCER** reported separately for Blink-only, LBP-only, and Combined fusion.
    - System performance: **Processing latency (ms/frame)** per stage and **Memory usage (MB)** via `psutil`.
- **Test Gate:** `tests/test_evaluation.py` — verify mathematical correctness of FAR/FRR/EER/APCER/BPCER against known confusion-matrix ground truth and verify benchmark timing/memory outputs.

---

## Phase 6: Streamlit University Dashboard UI & End-to-End Verification
- **Files:** `app.py`, `src/ui/styles.py`, `src/ui/pages_home.py`, `src/ui/pages_enroll.py`, `src/ui/pages_attendance.py`, `src/ui/pages_admin.py`, `src/ui/pages_evaluation.py`
- **Capabilities:**
  - Dark navy, white, and blue academic theme with sidebar navigation, KPI cards, interactive charts, and clear status badges.
  - Interactive pages for Overview, Student Enrollment, Attendance Capture & Liveness Check, Role-Protected Admin Dashboard, and Experimental Evaluation.
- **Test Gate:** Full `pytest` suite pass + live Streamlit app verification across all pages, login roles, CSV export, and evaluation charts.
