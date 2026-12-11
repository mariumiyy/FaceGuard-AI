# Individual Contribution Statement Template

**Project Title:** Automated Attendance via Face Recognition with Anti-Spoofing  
**Course:** Artificial Intelligence — Complex Computing Problem (CCP)  
**Submission Date:** *[Insert Date]*  

> *Instructions: If completed individually, complete Row 1 with 100% ownership. If completed as a team, fill one row per member and ensure contributions sum to 100% with specific module/testing ownership.*

---

## Team / Student Details

| Student Name | Roll / Registration No. | Primary Role | Contribution (%) |
| :--- | :--- | :--- | :--- |
| *[Member 1 Full Name]* | *[BSCS-XXXX-XXX]* | *[e.g., AI Pipeline, Architecture & UI]* | *[100% / XX%]* |
| *[Member 2 Full Name (if applicable)]* | *[BSCS-XXXX-XXX]* | *[e.g., Anti-Spoofing & Evaluation]* | *[XX%]* |

---

## Detailed Module-by-Module Contribution Breakdown

| Component / Deliverable | Responsible Member(s) | Specific Tasks Completed |
| :--- | :--- | :--- |
| **Environment & Architecture** | *[Name]* | Python 3.11 `.venv` setup, dependency pinning (`requirements.txt`), modular package layout |
| **Database & Privacy Security** | *[Name]* | SQLite schema & constraints (`src/database/db_manager.py`), Fernet embedding encryption (`src/security/encryption.py`), RBAC auth (`src/security/auth.py`), audit logging |
| **Face Detection & Recognition** | *[Name]* | MTCNN detection & eye-landmark alignment (`src/vision/detector.py`), FaceNet embedding (`src/vision/embedder.py`), cosine similarity matcher (`src/vision/matcher.py`) |
| **Anti-Spoofing Modules** | *[Name]* | MediaPipe EAR blink detector (`src/antispoof/blink_detector.py`), LBP texture classifier (`src/antispoof/lbp_detector.py`), fusion & APCER/BPCER comparison (`src/antispoof/comparison.py`) |
| **Services & Streamlit UI** | *[Name]* | Enrollment, attendance & admin services (`src/services/`), 8-page dark navy/blue Streamlit dashboard (`app.py`, `src/ui/`) |
| **Testing & Empirical Evaluation** | *[Name]* | `pytest` unit/integration/AppTest suite (`tests/`), LFW FAR/FRR/EER/ROC evaluation, latency & RAM benchmarking (`src/evaluation/`) |
| **CCP Report & Documentation** | *[Name]* | Formal CCP report, consent template, dataset documentation, README, and demo slides |

---

## Declaration of Academic Integrity
I/We confirm that the code, experimental metrics, and documentation submitted in this project represent our own work, that all evaluation metrics reported were generated directly from executed project scripts without fabrication, and that all external pretrained models and libraries are properly cited.

| Student Name | Signature | Date |
| :--- | :--- | :--- |
| *[Member 1 Full Name]* | \_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_ | \_\_\_\_\_\_\_\_\_\_\_\_ |
| *[Member 2 Full Name (if applicable)]* | \_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_ | \_\_\_\_\_\_\_\_\_\_\_\_ |
