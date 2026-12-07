"""Global configuration, resolved from environment variables with sane defaults."""
from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"
STATIC_DIR = Path(__file__).resolve().parent / "static"
TRACKER_CONFIG = Path(__file__).resolve().parent / "bytetrack_custom.yaml"


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


# Model
MODEL_PATH = Path(os.getenv("FISH_MODEL_PATH", str(MODEL_DIR / "fish_yolov8n.pt")))
DEVICE = os.getenv("FISH_DEVICE", "auto")
IMG_SIZE = _env_int("FISH_IMGSZ", 640)
CONF_THRESHOLD = _env_float("FISH_CONF", 0.25)
IOU_THRESHOLD = _env_float("FISH_IOU", 0.45)
# Only these classes are treated as fish. Matched case-insensitively as substring.
FISH_CLASSES = [c.strip().lower() for c in os.getenv("FISH_CLASSES", "fish,small_fish").split(",") if c.strip()]
# If the loaded model has no recognisable fish class, fall back to "detect everything".
FALLBACK_ALL_CLASSES = os.getenv("FISH_FALLBACK_ALL", "1") == "1"

# Tracker
MAX_FISH_PER_TANK = _env_int("FISH_MAX_FISH", 20)          # 单个鱼缸最多鱼数，超过则判定跟踪失败并重启
OVERFLOW_CONFIRM_FRAMES = _env_int("FISH_OVERFLOW_FRAMES", 3)  # 连续超上限帧数才触发重启（避免单帧误检）
OVERFLOW_COOLDOWN_SEC = _env_float("FISH_OVERFLOW_COOLDOWN", 3.0)  # 重启后冷却时间，避免反复重启
MAX_MISSING_FRAMES = _env_int("FISH_MAX_MISSING", 45)      # frames before a track is retired
MAX_REID_AGE_SEC = _env_float("FISH_REID_AGE", 6.0)        # how long a retired track can be reused
REID_HIST_THRESHOLD = _env_float("FISH_REID_THRESH", 0.32) # Bhattacharyya distance threshold
REID_MAX_PIXEL_DIST_RATIO = _env_float("FISH_REID_DIST", 0.18)  # of image diagonal

# Distance
MAX_STEP_CM = _env_float("FISH_MAX_STEP_CM", 60.0)         # ignore implausible jumps per frame
SPEED_SMOOTHING = _env_float("FISH_SPEED_SMOOTH", 0.3)     # EMA alpha
TRAIL_LENGTH = _env_int("FISH_TRAIL_LEN", 180)

# Video
TARGET_FPS = _env_float("FISH_TARGET_FPS", 20.0)
JPEG_QUALITY = _env_int("FISH_JPEG_QUALITY", 82)

HOST = os.getenv("FISH_HOST", "0.0.0.0")
PORT = _env_int("FISH_PORT", 8000)
