"""FastAPI backend server wrapping all FaceGuard AI vision, liveness, database, and admin services."""

import base64
from datetime import date
import io
import json
from pathlib import Path
import secrets
from typing import Optional
import uuid

import cv2
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
from pydantic import BaseModel
import torch

import config
from src.antispoof.blink_detector import BlinkDetector
from src.antispoof.comparison import LabeledLivenessSample, compare_antispoof_strategies
from src.antispoof.lbp_detector import LBPSpoofDetector, extract_lbp_features
from src.antispoof.video_utils import extract_frames_from_video_bytes
from src.database.db_manager import DatabaseManager
from src.evaluation.benchmark import get_process_memory_mb, run_pipeline_benchmark
from src.evaluation.metrics import compute_biometric_evaluation
from src.security.auth import AuthenticatedUser, AuthManager
from src.security.encryption import TemplateEncryptor
from src.services.admin_service import AdminService
from src.services.attendance_service import AttendanceService
from src.services.enrollment_service import EnrollmentService
from src.vision.detector import FaceDetector, load_pil_rgb
from src.vision.embedder import FaceEmbedder
from src.vision.matcher import annotate_recognition_image, cosine_similarity


# ---------------------------------------------------------------------------
# Helpers: Base64 image encoding/decoding & Fast LFW loader
# ---------------------------------------------------------------------------
def _decode_b64_image(data_uri: str) -> Image.Image:
    raw = data_uri.split(",", 1)[1] if "," in data_uri else data_uri
    img_bytes = base64.b64decode(raw)
    return load_pil_rgb(img_bytes)


def _encode_pil_jpeg_b64(img: Image.Image, quality: int = 86) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _load_fast_lfw_subjects(max_subjects: int, imgs_per_subj: int) -> dict[str, list[Image.Image]]:
    lfw_root = config.EVAL_DIR / "sklearn_lfw_cache" / "lfw_home" / "lfw_funneled"
    subjects: dict[str, list[Image.Image]] = {}
    if not lfw_root.exists():
        return subjects
    for person_dir in sorted(lfw_root.iterdir()):
        if not person_dir.is_dir():
            continue
        jpgs = sorted(person_dir.glob("*.jpg"))
        if len(jpgs) < max(imgs_per_subj, 5):
            continue
        subjects[person_dir.name.replace("_", " ")] = [
            Image.open(p).convert("RGB") for p in jpgs[:imgs_per_subj]
        ]
        if len(subjects) >= max_subjects:
            break
    return subjects


def _apply_degradation(img: Image.Image, mode: str) -> Image.Image:
    if mode == "Low Light (45% Brightness)":
        return ImageEnhance.Brightness(img).enhance(0.45)
    if mode == "Motion / Defocus Blur":
        return img.filter(ImageFilter.GaussianBlur(radius=2.2))
    if mode == "Lower-Face Mask Occlusion":
        arr = np.array(img.convert("RGB")).copy()
        h, w = arr.shape[:2]
        cv2.rectangle(arr, (int(w * 0.18), int(h * 0.58)), (int(w * 0.82), int(h * 0.90)), (56, 130, 180), -1)
        return Image.fromarray(arr)
    return img


# ---------------------------------------------------------------------------
# Pydantic Request Schemas
# ---------------------------------------------------------------------------
class LoginRequest(BaseModel):
    username: str
    password: str


class CreateUserRequest(BaseModel):
    username: str
    password: str
    role: str = "operator"


class ValidateFrameRequest(BaseModel):
    image_b64: str
    min_prob: float = config.DEFAULT_MIN_DETECTION_PROB


class CompleteEnrollmentRequest(BaseModel):
    student_id: str
    full_name: str
    course: str
    consent_given: bool
    embedding_ids: list[str]


class ScanFramesRequest(BaseModel):
    frames_b64: list[str]
    mark_attendance: bool = True
    course: str = "BSCS-AI-101"
    session_label: str = "Lecture-01"
    attendance_date: Optional[str] = None
    liveness_mode: str = "combined"
    recognition_threshold: Optional[float] = None
    review_threshold: Optional[float] = None
    lbp_threshold: Optional[float] = None
    min_detection_prob: Optional[float] = None


class CorrectAttendanceRequest(BaseModel):
    status: str
    notes: str = "Verified by instructor"


class ResolveReviewRequest(BaseModel):
    decision: str
    notes: str = "Confirmed visually by Admin"


class CourseRequest(BaseModel):
    course_code: str
    course_name: str
    instructor: str = ""


class SettingsUpdateRequest(BaseModel):
    recognition_threshold: float
    review_threshold: float
    ear_threshold: float
    lbp_threshold: float
    min_detection_prob: float = config.DEFAULT_MIN_DETECTION_PROB
    retention_days: int = config.DEFAULT_RETENTION_DAYS


class PurgeRequest(BaseModel):
    retention_days: int = config.DEFAULT_RETENTION_DAYS


class BlinkFramesRequest(BaseModel):
    frames_b64: list[str]
    ear_threshold: float = config.DEFAULT_EAR_THRESHOLD
    consec_frames: int = config.DEFAULT_EAR_CONSEC_FRAMES
    min_blinks: int = config.DEFAULT_MIN_BLINKS


class BiometricEvalRequest(BaseModel):
    operating_threshold: float = config.DEFAULT_RECOGNITION_THRESHOLD
    max_subjects: int = 5
    imgs_per_subj: int = 6


# ---------------------------------------------------------------------------
# Core Service Container (Lazy / Singleton)
# ---------------------------------------------------------------------------
class ServiceContainer:
    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.db = DatabaseManager(db_path or config.DATABASE_PATH)
        self.auth = AuthManager(self.db)
        self.encryptor = TemplateEncryptor(
            key_path=config.KEY_FILE_PATH,
            key_str=config.BIOMETRIC_ENCRYPTION_KEY,
        )
        self.detector = FaceDetector()
        self.embedder = FaceEmbedder()
        self.enrollment = EnrollmentService(
            db=self.db,
            encryptor=self.encryptor,
            detector=self.detector,
            embedder=self.embedder,
        )
        self.blink = BlinkDetector()
        self.lbp = LBPSpoofDetector(config.LBP_MODEL_PATH)
        self.attendance = AttendanceService(
            db=self.db,
            enrollment_service=self.enrollment,
            blink_detector=self.blink,
            lbp_detector=self.lbp,
        )
        self.admin = AdminService(db=self.db)
        # In-memory session tokens & temporary enrollment embeddings (never written as raw images)
        self.sessions: dict[str, AuthenticatedUser] = {}
        self.temp_embeddings: dict[str, np.ndarray] = {}


def create_app(db_path: Optional[Path] = None) -> FastAPI:
    app = FastAPI(
        title=f"{config.APP_NAME} API",
        version="2.0.0",
        description="Automated Attendance via Face Recognition with Anti-Spoofing",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    services = ServiceContainer(db_path=db_path)
    app.state.services = services

    def get_current_user(authorization: Optional[str] = Header(default=None)) -> Optional[AuthenticatedUser]:
        if not authorization:
            return None
        token = authorization.replace("Bearer ", "").strip()
        return services.sessions.get(token)

    def require_admin_user(user: Optional[AuthenticatedUser] = Depends(get_current_user)) -> AuthenticatedUser:
        if user is None or user.role != "admin":
            raise HTTPException(status_code=403, detail="Administrator privileges are required.")
        return user

    # -----------------------------------------------------------------------
    # Health & Dashboard
    # -----------------------------------------------------------------------
    @app.get("/api/health")
    def health():
        db_kb = config.DATABASE_PATH.stat().st_size / 1024.0 if config.DATABASE_PATH.exists() else 0.0
        key_present = bool(config.BIOMETRIC_ENCRYPTION_KEY) or config.KEY_FILE_PATH.exists()
        return {
            "status": "ok",
            "app_name": config.APP_NAME,
            "model": f"FaceNet ({config.FACENET_PRETRAINED})",
            "device": "CUDA GPU" if torch.cuda.is_available() else "CPU",
            "lbp_trained": services.lbp.is_trained,
            "db_size_kb": round(db_kb, 1),
            "key_active": key_present,
            "rss_memory_mb": round(get_process_memory_mb(), 1),
        }

    @app.get("/api/dashboard")
    def dashboard(attendance_date: Optional[str] = None, course: str = "ALL"):
        sel_date = attendance_date or date.today().strftime("%Y-%m-%d")
        students = services.db.get_all_students()
        counts = services.db.get_summary_counts()
        all_courses = services.db.get_all_courses()
        thresholds = services.db.get_active_thresholds()

        relevant_students = students if course == "ALL" else [s for s in students if s.course == course]
        total_enrolled = len(relevant_students)

        day_rows = services.db.query_attendance(course=course, date_from=sel_date, date_to=sel_date)
        present_ids = {r["student_id"] for r in day_rows if r["status"] in ("PRESENT", "LATE")}
        explicit_absent = {r["student_id"] for r in day_rows if r["status"] == "ABSENT"}
        present_count = len(present_ids)
        absent_count = max(len(explicit_absent), max(0, total_enrolled - present_count))
        attendance_pct = round((present_count / total_enrolled * 100.0), 1) if total_enrolled > 0 else 0.0

        course_stats = []
        target_courses = [c["course_code"] for c in all_courses] if course == "ALL" else [course]
        for c_code in target_courses[:10]:
            c_enr = [s for s in students if s.course == c_code]
            c_rows = [r for r in day_rows if r["course"] == c_code]
            c_pres = len({r["student_id"] for r in c_rows if r["status"] in ("PRESENT", "LATE")})
            denom = max(len(c_enr), len({r["student_id"] for r in c_rows}))
            pct = round((c_pres / denom * 100.0), 1) if denom > 0 else 0.0
            course_stats.append(
                {"course": c_code, "present_pct": pct, "absent_pct": round(max(0.0, 100.0 - pct), 1) if denom > 0 else 0.0}
            )

        return {
            "date": sel_date,
            "course_filter": course,
            "counts": counts,
            "total_enrolled": total_enrolled,
            "present_count": present_count,
            "absent_count": absent_count,
            "attendance_pct": attendance_pct,
            "courses": all_courses,
            "course_stats": course_stats,
            "pending_reviews": services.db.get_manual_review_items(status="PENDING")[:10],
            "recent_attendance": services.db.query_attendance(course=course)[:8],
            "recent_logs": services.db.get_access_logs(limit=6),
            "thresholds": thresholds,
            "lbp_trained": services.lbp.is_trained,
            "device": "CUDA GPU" if torch.cuda.is_available() else "CPU",
        }

    # -----------------------------------------------------------------------
    # Authentication & Users
    # -----------------------------------------------------------------------
    @app.post("/api/auth/login")
    def login(req: LoginRequest):
        authed = services.auth.authenticate(req.username, req.password)
        if authed is None:
            raise HTTPException(status_code=401, detail="Invalid username or password.")
        token = secrets.token_urlsafe(32)
        services.sessions[token] = authed
        return {"token": token, "username": authed.username, "role": authed.role}

    @app.post("/api/auth/logout")
    def logout(authorization: Optional[str] = Header(default=None)):
        if authorization:
            token = authorization.replace("Bearer ", "").strip()
            services.sessions.pop(token, None)
        return {"ok": True}

    @app.get("/api/auth/me")
    def auth_me(user: Optional[AuthenticatedUser] = Depends(get_current_user)):
        if user is None:
            return {"authenticated": False, "username": None, "role": "guest"}
        return {"authenticated": True, "username": user.username, "role": user.role}

    @app.post("/api/auth/users")
    def create_user(req: CreateUserRequest, admin: AuthenticatedUser = Depends(require_admin_user)):
        try:
            services.auth.create_user(
                username=req.username,
                password=req.password,
                role=req.role,
                actor=admin.username,
                actor_role=admin.role,
            )
            return {"ok": True, "username": req.username, "role": req.role}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    # -----------------------------------------------------------------------
    # Student Enrollment
    # -----------------------------------------------------------------------
    @app.post("/api/enroll/validate-frame")
    def validate_enrollment_frame(req: ValidateFrameRequest):
        try:
            pil_img = _decode_b64_image(req.image_b64)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid image data: {exc}")

        ok, msg, emb, box = services.enrollment.extract_single_face_embedding(
            pil_img, min_prob=req.min_prob
        )
        if not ok or emb is None:
            return {"ok": False, "message": msg, "box": None, "embedding_id": None, "crop_b64": None}

        emb_id = str(uuid.uuid4())
        services.temp_embeddings[emb_id] = emb
        crop = pil_img.crop(box).resize((120, 120)) if box else pil_img.resize((120, 120))
        return {
            "ok": True,
            "message": msg,
            "box": list(box) if box else None,
            "embedding_id": emb_id,
            "crop_b64": _encode_pil_jpeg_b64(crop, quality=84),
        }

    @app.post("/api/enroll/complete")
    def complete_enrollment(
        req: CompleteEnrollmentRequest,
        user: Optional[AuthenticatedUser] = Depends(get_current_user),
    ):
        embeddings = []
        for eid in req.embedding_ids:
            vec = services.temp_embeddings.get(eid)
            if vec is not None:
                embeddings.append(vec)
        try:
            summary = services.enrollment.enroll_student(
                student_id=req.student_id,
                full_name=req.full_name,
                course=req.course,
                consent_given=req.consent_given,
                sample_embeddings=embeddings,
                actor=user.username if user else "operator",
                role=user.role if user else "operator",
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

        for eid in req.embedding_ids:
            services.temp_embeddings.pop(eid, None)
        return summary

    # -----------------------------------------------------------------------
    # Live Face Recognition & Attendance Marking
    # -----------------------------------------------------------------------
    @app.post("/api/recognize/scan")
    def recognize_scan(
        req: ScanFramesRequest,
        user: Optional[AuthenticatedUser] = Depends(get_current_user),
    ):
        if not req.frames_b64:
            raise HTTPException(status_code=400, detail="At least one frame is required.")

        frames = [_decode_b64_image(b) for b in req.frames_b64]
        return _execute_scan(
            services=services,
            frames=frames,
            mark_attendance=req.mark_attendance,
            course=req.course,
            session_label=req.session_label,
            attendance_date=req.attendance_date,
            liveness_mode=req.liveness_mode,
            recognition_threshold=req.recognition_threshold,
            review_threshold=req.review_threshold,
            lbp_threshold=req.lbp_threshold,
            min_detection_prob=req.min_detection_prob,
            user=user,
        )

    @app.post("/api/recognize/upload")
    async def recognize_upload(
        files: list[UploadFile] = File(...),
        mark_attendance: bool = Form(True),
        course: str = Form("BSCS-AI-101"),
        session_label: str = Form("Lecture-01"),
        attendance_date: Optional[str] = Form(None),
        liveness_mode: str = Form("combined"),
        recognition_threshold: Optional[float] = Form(None),
        review_threshold: Optional[float] = Form(None),
        lbp_threshold: Optional[float] = Form(None),
        min_detection_prob: Optional[float] = Form(None),
        user: Optional[AuthenticatedUser] = Depends(get_current_user),
    ):
        frames: list[Image.Image] = []
        for f in files:
            raw = await f.read()
            suffix = Path(f.filename or "img.jpg").suffix.lower()
            if suffix in {".mp4", ".avi", ".mov", ".mkv"}:
                frames.extend(extract_frames_from_video_bytes(raw, suffix=suffix, max_frames=36))
            else:
                frames.append(load_pil_rgb(raw))
        if not frames:
            raise HTTPException(status_code=400, detail="Could not decode any frames from uploaded file(s).")

        return _execute_scan(
            services=services,
            frames=frames,
            mark_attendance=mark_attendance,
            course=course,
            session_label=session_label,
            attendance_date=attendance_date,
            liveness_mode=liveness_mode,
            recognition_threshold=recognition_threshold,
            review_threshold=review_threshold,
            lbp_threshold=lbp_threshold,
            min_detection_prob=min_detection_prob,
            user=user,
        )

    # -----------------------------------------------------------------------
    # Attendance Records, Reviews & CSV Export
    # -----------------------------------------------------------------------
    @app.get("/api/attendance")
    def list_attendance(
        course: str = "ALL",
        student: str = "",
        status: str = "ALL",
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
    ):
        rows = services.db.query_attendance(
            course=course,
            student_id=student.strip() or None,
            status=status,
            date_from=date_from or None,
            date_to=date_to or None,
        )
        return {"records": rows, "total": len(rows)}

    @app.patch("/api/attendance/{attendance_id}")
    def correct_attendance(
        attendance_id: int,
        req: CorrectAttendanceRequest,
        admin: AuthenticatedUser = Depends(require_admin_user),
    ):
        try:
            ok = services.admin.correct_attendance(admin, attendance_id, req.status, req.notes)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        if not ok:
            raise HTTPException(status_code=404, detail="Attendance record not found.")
        return {"ok": True}

    @app.get("/api/attendance/export")
    def export_attendance(
        course: str = "ALL",
        student: str = "",
        status: str = "ALL",
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
        admin: AuthenticatedUser = Depends(require_admin_user),
    ):
        df = services.admin.get_attendance_dataframe(
            course=course,
            student_query=student.strip() or None,
            status=status,
            date_from=date_from or None,
            date_to=date_to or None,
        )
        csv_bytes, out_path = services.admin.export_attendance_csv(admin, df)
        return Response(
            content=csv_bytes,
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="{out_path.name}"'},
        )

    @app.get("/api/reviews")
    def list_reviews(status: str = "PENDING"):
        items = services.db.get_manual_review_items(status=None if status == "ALL" else status)
        return {"reviews": items}

    @app.post("/api/reviews/{review_id}/resolve")
    def resolve_review(
        review_id: int,
        req: ResolveReviewRequest,
        admin: AuthenticatedUser = Depends(require_admin_user),
    ):
        ok, msg = services.admin.resolve_manual_review(admin, review_id, req.decision, req.notes)
        if not ok:
            raise HTTPException(status_code=404, detail=msg)
        return {"ok": True, "message": msg}

    # -----------------------------------------------------------------------
    # Students, Courses & Consents
    # -----------------------------------------------------------------------
    @app.get("/api/students")
    def list_students():
        students = services.db.get_all_students()
        active_ids = {t["student_id"] for t in services.db.get_all_encrypted_templates()}
        return {
            "students": [
                {
                    "student_id": s.student_id,
                    "full_name": s.full_name,
                    "course": s.course,
                    "consent_given": s.consent_given,
                    "consent_timestamp": s.consent_timestamp,
                    "num_samples": s.num_samples,
                    "has_template": s.student_id in active_ids,
                    "updated_at": s.updated_at,
                }
                for s in students
            ]
        }

    @app.delete("/api/students/{student_id}/template")
    def delete_template_only(student_id: str, admin: AuthenticatedUser = Depends(require_admin_user)):
        ok = services.admin.delete_biometric_data_only(admin, student_id)
        return {"ok": ok}

    @app.delete("/api/students/{student_id}")
    def delete_student(student_id: str, admin: AuthenticatedUser = Depends(require_admin_user)):
        ok = services.admin.delete_student_record(admin, student_id)
        return {"ok": ok}

    @app.get("/api/courses")
    def list_courses():
        return {"courses": services.db.get_all_courses()}

    @app.post("/api/courses")
    def upsert_course(req: CourseRequest):
        try:
            services.db.upsert_course(req.course_code, req.course_name, req.instructor)
            return {"ok": True}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.get("/api/consents")
    def list_consents():
        return {"consents": services.db.get_consent_records()}

    # -----------------------------------------------------------------------
    # Anti-Spoofing Analysis
    # -----------------------------------------------------------------------
    @app.post("/api/antispoof/blink")
    def antispoof_blink(req: BlinkFramesRequest):
        if not req.frames_b64:
            raise HTTPException(status_code=400, detail="Provide at least 3 frames.")
        frames = [_decode_b64_image(b) for b in req.frames_b64]
        services.blink.ear_threshold = req.ear_threshold
        services.blink.consec_frames = req.consec_frames
        services.blink.min_blinks = req.min_blinks
        res = services.blink.evaluate_sequence(frames)
        return {
            "passed": res.passed,
            "status": res.status,
            "blink_count": res.blink_count,
            "total_frames": res.total_frames,
            "eyes_detected_frames": res.eyes_detected_frames,
            "eye_detection_rate": round(res.eye_detection_rate, 3),
            "min_ear": round(res.min_ear_observed, 4) if res.min_ear_observed is not None else None,
            "max_ear": round(res.max_ear_observed, 4) if res.max_ear_observed is not None else None,
            "ear_threshold": res.ear_threshold,
            "processing_time_ms": round(res.processing_time_ms, 2),
            "reason": res.reason,
            "observations": [
                {
                    "frame": o.frame_index,
                    "avg_ear": round(o.avg_ear, 4) if o.avg_ear is not None else None,
                    "eyes_detected": o.eyes_detected,
                    "reason": o.reason,
                }
                for o in res.observations
            ],
        }

    @app.post("/api/antispoof/lbp/test")
    async def antispoof_lbp_test(
        file: UploadFile = File(...),
        threshold: float = Form(config.DEFAULT_LBP_THRESHOLD),
        crop_face: bool = Form(True),
    ):
        raw = await file.read()
        pil_img = load_pil_rgb(raw)
        box = None
        if crop_face:
            faces = services.detector.detect_and_align(pil_img, min_prob=config.DEFAULT_MIN_DETECTION_PROB)
            if faces:
                box = faces[0].box
        res = services.lbp.predict(pil_img, face_box=box, threshold=threshold)
        return {
            "passed": res.passed,
            "status": res.status,
            "live_probability": round(res.live_probability, 4),
            "spoof_probability": round(res.spoof_probability, 4),
            "threshold": res.threshold,
            "processing_time_ms": round(res.processing_time_ms, 2),
            "reason": res.reason,
            "face_cropped": box is not None,
        }

    @app.post("/api/antispoof/lbp/train")
    async def antispoof_lbp_train(
        real_files: list[UploadFile] = File(...),
        spoof_files: list[UploadFile] = File(...),
        crop_face: bool = Form(True),
    ):
        feats, labels = [], []
        for label, flist in ((1, real_files), (0, spoof_files)):
            for f in flist:
                img = load_pil_rgb(await f.read())
                box = None
                if crop_face:
                    faces = services.detector.detect_and_align(img, min_prob=config.DEFAULT_MIN_DETECTION_PROB)
                    if faces:
                        box = faces[0].box
                feats.append(extract_lbp_features(img, face_box=box))
                labels.append(label)
        summary = services.lbp.fit(np.stack(feats), np.asarray(labels, dtype=np.int64))
        services.lbp.save()
        return summary

    @app.post("/api/antispoof/compare")
    async def antispoof_compare(
        real_videos: list[UploadFile] = File(default=[]),
        spoof_videos: list[UploadFile] = File(default=[]),
    ):
        if not services.lbp.is_trained:
            raise HTTPException(status_code=400, detail="LBP classifier is not trained yet.")
        samples: list[LabeledLivenessSample] = []
        for v in real_videos:
            raw = await v.read()
            frames = extract_frames_from_video_bytes(raw, suffix=Path(v.filename or ".mp4").suffix.lower(), max_frames=36)
            if frames:
                samples.append(LabeledLivenessSample(v.filename or "real", False, "bona_fide_live", frames))
        for v in spoof_videos:
            raw = await v.read()
            frames = extract_frames_from_video_bytes(raw, suffix=Path(v.filename or ".mp4").suffix.lower(), max_frames=36)
            if frames:
                samples.append(LabeledLivenessSample(v.filename or "spoof", True, "presentation_attack", frames))
        if not samples:
            raise HTTPException(status_code=400, detail="Upload at least one real or spoof video.")

        metrics, detail_df = compare_antispoof_strategies(
            samples=samples,
            blink_detector=services.blink,
            lbp_detector=services.lbp,
            lbp_threshold=config.DEFAULT_LBP_THRESHOLD,
            face_detector=services.detector,
        )
        config.EVAL_DIR.mkdir(parents=True, exist_ok=True)
        detail_df.to_csv(config.EVAL_DIR / "phase3_antispoof_details.csv", index=False)
        (config.EVAL_DIR / "phase3_antispoof_comparison.json").write_text(
            json.dumps([m.__dict__ for m in metrics], indent=2), encoding="utf-8"
        )
        return {
            "metrics": [m.__dict__ for m in metrics],
            "details": detail_df.to_dict(orient="records"),
        }

    # -----------------------------------------------------------------------
    # Model Evaluation & Benchmarking
    # -----------------------------------------------------------------------
    @app.post("/api/evaluation/biometric")
    def eval_biometric(req: BiometricEvalRequest):
        lfw_subjects = _load_fast_lfw_subjects(req.max_subjects, req.imgs_per_subj)
        embeddings_by_label: dict[str, list[np.ndarray]] = {}
        for person, imgs in lfw_subjects.items():
            embs = []
            for img in imgs:
                faces = services.detector.detect_and_align(img, min_prob=config.DEFAULT_MIN_DETECTION_PROB)
                if faces:
                    embs.append(services.embedder.embed_single(faces[0].aligned_tensor))
            if len(embs) >= 2:
                embeddings_by_label[person] = embs

        if len(embeddings_by_label) < 2:
            raise HTTPException(status_code=400, detail="Need at least 2 LFW subjects in data/eval_samples/sklearn_lfw_cache.")

        genuine, impostor = [], []
        people = list(embeddings_by_label.keys())
        for p in people:
            embs = embeddings_by_label[p]
            for i in range(len(embs)):
                for j in range(i + 1, len(embs)):
                    genuine.append(cosine_similarity(embs[i], embs[j]))
        for i in range(len(people)):
            for j in range(i + 1, len(people)):
                for e1 in embeddings_by_label[people[i]]:
                    for e2 in embeddings_by_label[people[j]]:
                        impostor.append(cosine_similarity(e1, e2))

        rep = compute_biometric_evaluation(genuine, impostor, operating_threshold=req.operating_threshold)
        # Subsample curves cleanly for smooth charting
        roc_pts = [
            {"fpr": round(rep.fpr[i], 4), "tpr": round(rep.tpr[i], 4)}
            for i in range(len(rep.fpr))
        ]
        sweep_pts = [
            {
                "threshold": round(rep.thresholds_sweep[i], 3),
                "far": round(rep.far_sweep[i], 4),
                "frr": round(rep.frr_sweep[i], 4),
            }
            for i in range(0, len(rep.thresholds_sweep), 4)
        ]
        return {
            "subjects": people,
            "num_genuine_pairs": rep.num_genuine_pairs,
            "num_impostor_pairs": rep.num_impostor_pairs,
            "operating_threshold": rep.operating_threshold,
            "far": round(rep.far_at_threshold, 4),
            "frr": round(rep.frr_at_threshold, 4),
            "eer": round(rep.eer, 4),
            "eer_threshold": round(rep.eer_threshold, 3),
            "roc_auc": round(rep.roc_auc, 4),
            "precision": round(rep.precision, 4),
            "recall": round(rep.recall, 4),
            "f1_score": round(rep.f1_score, 4),
            "roc_curve": roc_pts,
            "far_frr_curve": sweep_pts,
        }

    @app.post("/api/evaluation/robustness")
    def eval_robustness():
        lfw_subjects = _load_fast_lfw_subjects(max_subjects=4, imgs_per_subj=6)
        if not lfw_subjects:
            raise HTTPException(status_code=400, detail="Cached LFW dataset not found.")
        conditions = [
            "Clean Baseline",
            "Low Light (45% Brightness)",
            "Motion / Defocus Blur",
            "Lower-Face Mask Occlusion",
        ]
        centroids: dict[str, np.ndarray] = {}
        probes: list[tuple[str, Image.Image]] = []
        for person, imgs in lfw_subjects.items():
            c_embs = []
            for img in imgs[:3]:
                fcs = services.detector.detect_and_align(img, min_prob=config.DEFAULT_MIN_DETECTION_PROB)
                if fcs:
                    c_embs.append(services.embedder.embed_single(fcs[0].aligned_tensor))
            if c_embs:
                centroids[person] = services.embedder.l2_normalize(np.mean(np.stack(c_embs), axis=0))
                for p_img in imgs[3:]:
                    probes.append((person, p_img))

        rows = []
        for cond in conditions:
            detected, matched, sims = 0, 0, []
            for person, p_img in probes:
                test_img = _apply_degradation(p_img, cond)
                fcs = services.detector.detect_and_align(test_img, min_prob=config.DEFAULT_MIN_DETECTION_PROB)
                if fcs:
                    detected += 1
                    emb = services.embedder.embed_single(fcs[0].aligned_tensor)
                    sim = cosine_similarity(emb, centroids[person])
                    sims.append(sim)
                    if sim >= config.DEFAULT_RECOGNITION_THRESHOLD:
                        matched += 1
            total_p = max(1, len(probes))
            rows.append(
                {
                    "condition": cond,
                    "probes": len(probes),
                    "detection_rate": round(detected / total_p * 100.0, 1),
                    "match_rate": round(matched / total_p * 100.0, 1),
                    "mean_cosine": round(float(np.mean(sims)), 4) if sims else 0.0,
                }
            )
        return {"results": rows}

    @app.post("/api/evaluation/benchmark")
    def eval_benchmark():
        lfw_subjects = _load_fast_lfw_subjects(max_subjects=2, imgs_per_subj=3)
        sample_imgs = [img for imgs in lfw_subjects.values() for img in imgs][:5]
        if not sample_imgs:
            sample_imgs = [Image.new("RGB", (240, 240), (140, 140, 140))]
        bench = run_pipeline_benchmark(
            sample_images=sample_imgs,
            detector=services.detector,
            embedder=services.embedder,
            blink_detector=services.blink,
        )
        return bench.__dict__

    @app.get("/api/evaluation/pad-summary")
    def pad_summary():
        cmp_json = config.EVAL_DIR / "phase3_antispoof_comparison.json"
        base_json = config.EVAL_DIR / "phase3_lbp_baseline_eval.json"
        if cmp_json.exists():
            return {"source": "3-way_comparison", "rows": json.loads(cmp_json.read_text(encoding="utf-8"))}
        if base_json.exists():
            data = json.loads(base_json.read_text(encoding="utf-8"))
            return {"source": "lbp_baseline", "rows": [data.get("held_out_pad_metrics", {})], "note": data.get("note", "")}
        return {"source": "none", "rows": []}

    # -----------------------------------------------------------------------
    # Settings, Retention Policy & Audit Logs
    # -----------------------------------------------------------------------
    @app.get("/api/settings")
    def get_settings():
        return services.db.get_active_thresholds()

    @app.put("/api/settings")
    def update_settings(
        req: SettingsUpdateRequest,
        user: Optional[AuthenticatedUser] = Depends(get_current_user),
    ):
        services.db.save_active_thresholds(
            recognition_threshold=req.recognition_threshold,
            review_threshold=req.review_threshold,
            ear_threshold=req.ear_threshold,
            lbp_threshold=req.lbp_threshold,
            min_detection_prob=req.min_detection_prob,
            retention_days=req.retention_days,
            actor=user.username if user else "operator",
            role=user.role if user else "operator",
        )
        return {"ok": True, "settings": services.db.get_active_thresholds()}

    @app.post("/api/settings/purge")
    def purge_retention(
        req: PurgeRequest,
        admin: AuthenticatedUser = Depends(require_admin_user),
    ):
        return services.db.purge_expired_data(
            retention_days=req.retention_days,
            actor=admin.username,
            role=admin.role,
        )

    @app.get("/api/logs")
    def get_logs(
        limit: int = 200,
        action: str = "ALL",
        admin: AuthenticatedUser = Depends(require_admin_user),
    ):
        logs = services.db.get_access_logs(limit=limit)
        if action != "ALL":
            logs = [l for l in logs if l["action"] == action]
        return {"logs": logs}

    # -----------------------------------------------------------------------
    # Static React Frontend Mounting (when frontend/dist is built)
    # -----------------------------------------------------------------------
    dist_dir = config.BASE_DIR / "frontend" / "dist"
    if dist_dir.exists() and (dist_dir / "index.html").exists():
        assets_dir = dist_dir / "assets"
        if assets_dir.exists():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        @app.get("/{full_path:path}")
        def serve_spa(full_path: str):
            if full_path.startswith("api/"):
                raise HTTPException(status_code=404, detail="API route not found.")
            candidate = dist_dir / full_path
            if full_path and candidate.exists() and candidate.is_file():
                return FileResponse(str(candidate))
            return FileResponse(str(dist_dir / "index.html"))

    return app


def _execute_scan(
    services: ServiceContainer,
    frames: list[Image.Image],
    mark_attendance: bool,
    course: str,
    session_label: str,
    attendance_date: Optional[str],
    liveness_mode: str,
    recognition_threshold: Optional[float],
    review_threshold: Optional[float],
    lbp_threshold: Optional[float],
    min_detection_prob: Optional[float],
    user: Optional[AuthenticatedUser],
) -> dict:
    persisted = services.db.get_active_thresholds()
    rec_t = recognition_threshold if recognition_threshold is not None else persisted["recognition_threshold"]
    rev_t = review_threshold if review_threshold is not None else persisted["review_threshold"]
    lbp_t = lbp_threshold if lbp_threshold is not None else persisted["lbp_threshold"]
    det_p = min_detection_prob if min_detection_prob is not None else persisted["min_detection_prob"]
    services.blink.ear_threshold = persisted["ear_threshold"]

    actor = user.username if user else "operator"
    role = user.role if user else "operator"

    if mark_attendance:
        effective_mode = liveness_mode
        mode_note = ""
        if len(frames) == 1 and liveness_mode in ("blink_only", "combined") and services.lbp.is_trained:
            effective_mode = "lbp_only"
            mode_note = "Single static photo detected — automatically used LBP Texture liveness."

        session_res = services.attendance.process_attendance_sequence(
            frames=frames,
            course=course,
            session_label=session_label,
            attendance_date=attendance_date,
            liveness_mode=effective_mode,  # type: ignore[arg-type]
            recognition_threshold=rec_t,
            review_threshold=rev_t,
            lbp_threshold=lbp_t,
            min_detection_prob=det_p,
            actor=actor,
            role=role,
        )
        ref_img = load_pil_rgb(frames[session_res.reference_frame_index])
        if session_res.liveness.passed and session_res.outcomes:
            annotated = Image.fromarray(
                annotate_recognition_image(ref_img, [o.recognition for o in session_res.outcomes])
            )
        else:
            annotated = ref_img

        faces_detected = (
            len(session_res.outcomes)
            if session_res.liveness.passed
            else len(services.detector.detect_and_align(ref_img, min_prob=det_p))
        )

        return {
            "mode": "attendance",
            "effective_liveness_mode": effective_mode,
            "mode_note": mode_note,
            "reference_frame_index": session_res.reference_frame_index,
            "faces_detected": faces_detected,
            "liveness": {
                "passed": session_res.liveness.passed,
                "status": session_res.liveness.status,
                "reason": session_res.liveness.reason,
                "blink_passed": session_res.liveness.blink_passed,
                "lbp_passed": session_res.liveness.lbp_passed,
                "processing_time_ms": round(session_res.liveness.total_processing_time_ms, 1),
            },
            "annotated_image_b64": _encode_pil_jpeg_b64(annotated),
            "outcomes": [
                {
                    "action": o.action,
                    "message": o.message,
                    "attendance_id": o.attendance_id,
                    "status": o.recognition.status,
                    "student_id": o.recognition.student_id,
                    "student_name": o.recognition.student_name,
                    "course": o.recognition.course,
                    "similarity": round(o.recognition.similarity, 4),
                    "second_best_similarity": round(o.recognition.second_best_similarity, 4),
                    "detection_prob": round(o.recognition.detection_prob, 4),
                }
                for o in session_res.outcomes
            ],
        }

    # Preview / Multi-Face Recognition Only
    ref_idx = services.attendance._select_best_reference_frame(frames)
    ref_img = load_pil_rgb(frames[ref_idx])
    results = services.enrollment.recognize_image(
        ref_img,
        recognition_threshold=rec_t,
        review_threshold=rev_t,
        min_detection_prob=det_p,
        queue_manual_reviews=True,
        actor=actor,
        role=role,
    )
    annotated = Image.fromarray(annotate_recognition_image(ref_img, results)) if results else ref_img
    return {
        "mode": "preview",
        "effective_liveness_mode": "none",
        "mode_note": "",
        "reference_frame_index": ref_idx,
        "faces_detected": len(results),
        "liveness": None,
        "annotated_image_b64": _encode_pil_jpeg_b64(annotated),
        "outcomes": [
            {
                "action": r.status,
                "message": f"{r.student_name} (cosine={r.similarity:.3f})",
                "attendance_id": None,
                "status": r.status,
                "student_id": r.student_id,
                "student_name": r.student_name,
                "course": r.course,
                "similarity": round(r.similarity, 4),
                "second_best_similarity": round(r.second_best_similarity, 4),
                "detection_prob": round(r.detection_prob, 4),
            }
            for r in results
        ],
    }

