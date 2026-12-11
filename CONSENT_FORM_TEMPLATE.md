# Informed Biometric Consent Form Template

**Project Title:** Automated Attendance via Face Recognition with Anti-Spoofing  
**Course / Program:** BS Computer Science — Artificial Intelligence Complex Computing Problem (CCP)  
**Institution:** *[Insert University / Department Name]*  
**Data Controller / Instructor:** *[Insert Course Instructor / Lab Supervisor Name]*  

---

## 1. Purpose of Data Collection
This system records classroom attendance automatically using computer-vision face recognition and liveness verification (eye-blink detection and surface-texture analysis). Your participation helps verify attendance accurately and evaluate system fairness and performance.

## 2. What Biometric & Personal Data Are Collected
If you choose to participate, the following data will be collected during enrollment:
1. **Academic Profile:** Student ID, Full Name, and Enrolled Course Code.
2. **Temporary Facial Images:** At least 10 facial snapshots (varied angles/expressions) captured via webcam or uploaded solely in volatile memory (RAM) during enrollment.
3. **Encrypted Biometric Template:** A 512-dimensional numerical feature vector (FaceNet embedding) derived from your facial images, encrypted using Fernet (AES-128-CBC + HMAC-SHA256) and stored in the local SQLite database.

**Data Minimization Guarantee:** Raw facial photographs from enrollment and attendance scans are **not stored** in the database or disk after embedding extraction.

## 3. How Your Data Will Be Used & Protected
- Your encrypted facial embedding is used **strictly for classroom attendance verification** and authorized academic evaluation of the AI system.
- Biometric templates are **encrypted at rest** and accessed only in memory during matching.
- Administrative corrections, CSV exports, and data deletions are restricted to **authenticated Admin accounts** and recorded in an immutable audit log (`access_logs`).
- Your biometric template will **never** be sold, shared with external third parties, or used for commercial profiling.

## 4. Known System Limitations & Manual Review
- Automated recognition may occasionally fail under poor lighting or occlusion. Low-confidence matches (scores between the review threshold and acceptance threshold) are flagged for **manual instructor/admin review** rather than silently marked absent.
- Anti-spoofing checks (blink detection and texture analysis) mitigate basic photo spoofs but are not infallible; manual verification remains available.

## 5. Voluntary Participation & Right to Deletion
- Participation is **voluntary**. If you decline consent, the enrollment system will block biometric collection and you may use manual instructor attendance instead without academic penalty.
- You may request **deletion of your encrypted biometric template** (or full removal of your profile) at any time via the Student Management / Admin interface. Deletion is logged and takes effect immediately.

---

## 6. Participant Consent Declaration

Please read and check all boxes before signing:

- [ ] I have read and understood the purpose, data-minimization policy, and security safeguards described above.
- [ ] I understand that raw enrollment images are discarded after generating my encrypted 512-D facial embedding.
- [ ] I understand that I may withdraw consent and request deletion of my biometric template at any time.
- [ ] **I voluntarily give my informed consent** to enroll in the Automated Attendance System.

| Field | Entry |
| :--- | :--- |
| **Student Full Name** | \_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_ |
| **Student ID** | \_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_ |
| **Course / Section** | \_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_ |
| **Signature** | \_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_ |
| **Date** | \_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_ |

**System Verification Record (Recorded Automatically in `consent_records`):**
- Consent Flag (`consent_given`): `1` (True)
- UTC Timestamp (`consent_timestamp`): `YYYY-MM-DD HH:MM:SS UTC`
- Revocation Timestamp (`revoked_at`): Blank unless deleted/revoked
