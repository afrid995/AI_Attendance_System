import os
from pathlib import Path

# Paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models_cache"
DB_PATH = DATA_DIR / "attendance.db"

# Create directories if missing
DATA_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# Video
CAMERA_INDEX = int(os.getenv("CAMERA_INDEX", "0"))
FRAME_WIDTH = int(os.getenv("FRAME_WIDTH", "1280"))
FRAME_HEIGHT = int(os.getenv("FRAME_HEIGHT", "720"))
DISPLAY_WINDOW_NAME = "Attendance"

# Recognition
SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", "0.35"))  # cosine similarity threshold
MIN_FRAMES_CONFIRM = int(os.getenv("MIN_FRAMES_CONFIRM", "2"))  # consecutive frames to confirm identity

# Models (InsightFace)
ONNXRUNTIME_PROVIDERS = (
    ["CUDAExecutionProvider", "CPUExecutionProvider"]
    if os.getenv("USE_CUDA", "0") == "1"
    else ["CPUExecutionProvider"]
)
RETINAFACE_MODEL = os.getenv("RETINAFACE_MODEL", "retinaface_r50_v1")
ARCFACE_MODEL = os.getenv("ARCFACE_MODEL", "arcface_r100_v1")

# Attendance
UNIQUE_PER_DAY = True  # avoid duplicate attendance within the same calendar day

# FAISS
USE_FAISS = os.getenv("USE_FAISS", "0") == "1"
FAISS_INDEX_PATH = DATA_DIR / "faiss.index"
