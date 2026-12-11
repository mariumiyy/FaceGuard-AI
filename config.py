"""Central configuration for FaceGuard AI — Automated Attendance with Anti-Spoofing."""

from pathlib import Path
import os
import matplotlib
from dotenv import load_dotenv

# Ensure headless-safe Matplotlib rendering (avoids Tcl/Tk dependency in .venv/servers)
matplotlib.use("Agg")

# Product Branding
APP_NAME: str = "FaceGuard AI"
APP_TAGLINE: str = "Smarter Attendance. Safer Classrooms."
APP_SUBTITLE: str = "Intelligent Attendance Platform"

# Base project directories
BASE_DIR: Path = Path(__file__).resolve().parent
DATA_DIR: Path = BASE_DIR / "data"
DB_DIR: Path = DATA_DIR / "db"
KEYS_DIR: Path = DATA_DIR / "keys"
EVAL_DIR: Path = DATA_DIR / "eval_samples"
EXPORTS_DIR: Path = DATA_DIR / "exports"

# Load optional .env overrides
load_dotenv(BASE_DIR / ".env")

# Database & Encryption Key Paths
DATABASE_PATH: Path = Path(
    os.getenv("DATABASE_PATH", str(DB_DIR / "attendance.db"))
)
if not DATABASE_PATH.is_absolute():
    DATABASE_PATH = BASE_DIR / DATABASE_PATH

KEY_FILE_PATH: Path = KEYS_DIR / "biometric.key"
BIOMETRIC_ENCRYPTION_KEY: str = os.getenv("BIOMETRIC_ENCRYPTION_KEY", "").strip()

# Face Detection & Recognition Parameters
MIN_ENROLLMENT_IMAGES: int = 10
MTCNN_IMAGE_SIZE: int = 160
MTCNN_MARGIN: int = 20
MTCNN_MIN_FACE_SIZE: int = 24
MTCNN_THRESHOLDS: tuple[float, float, float] = (0.55, 0.65, 0.65)
DEFAULT_MIN_DETECTION_PROB: float = 0.80
FACENET_PRETRAINED: str = "vggface2"
EMBEDDING_DIM: int = 512

# Configurable Cosine Similarity Matching Thresholds (calibrated from empirical LFW ROC/EER)
DEFAULT_RECOGNITION_THRESHOLD: float = 0.64
DEFAULT_REVIEW_THRESHOLD: float = 0.48

# Anti-Spoofing Defaults
DEFAULT_EAR_THRESHOLD: float = 0.21
DEFAULT_EAR_CONSEC_FRAMES: int = 1
DEFAULT_MIN_BLINKS: int = 1
DEFAULT_LBP_THRESHOLD: float = 0.50
LBP_MODEL_PATH: Path = DATA_DIR / "keys" / "lbp_spoof_model.joblib"
LIVENESS_DATA_DIR: Path = EVAL_DIR / "liveness"

# Data Retention Policy (Privacy-by-Design)
DEFAULT_RETENTION_DAYS: int = 180

# Default Admin Bootstrap Credentials
DEFAULT_ADMIN_USERNAME: str = os.getenv("DEFAULT_ADMIN_USERNAME", "admin")
DEFAULT_ADMIN_PASSWORD: str = os.getenv("DEFAULT_ADMIN_PASSWORD", "ChangeMe123!")

# FaceGuard AI University Portal Color Palette (Sage Green, Clean White & Navy)
THEME_COLORS: dict[str, str] = {
    "header_sage": "#82977F",
    "sidebar_sage": "#788B75",
    "sidebar_hover": "#889B85",
    "page_bg": "#F7F8FA",
    "card_bg": "#FFFFFF",
    "primary_text": "#243247",
    "secondary_text": "#6B7280",
    "border": "#E7EAE7",
    "accent_blue": "#0875BE",
    "accent_sky": "#0875BE",
    "success": "#2FA76A",
    "warning": "#D97706",
    "danger": "#EF4444",
    "white": "#FFFFFF",
    "navy_bg": "#FFFFFF",
    "navy_card": "#FFFFFF",
    "navy_border": "#E7EAE7",
    "slate_text": "#4B5563",
    "muted_text": "#6B7280",
}
