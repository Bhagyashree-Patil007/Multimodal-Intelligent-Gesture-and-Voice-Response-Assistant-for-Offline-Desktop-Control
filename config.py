"""Application configuration loaded from project .env and process environment."""
from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env", override=False)


def _read_int(name: str, default: int, minimum: int) -> int:
    raw_value = os.getenv(name, str(default))
    try:
        value = int(raw_value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer.") from exc
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}.")
    return value


def _read_float(name: str, default: float) -> float:
    raw_value = os.getenv(name, str(default))
    try:
        value = float(raw_value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number.") from exc
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number.")
    return value


def _read_confidence(name: str, default: float) -> float:
    value = _read_float(name, default)
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be between 0 and 1.")
    return value


def _read_pinch_threshold() -> float:
    value = _read_float("PINCH_THRESHOLD", 0.045)
    if not 0.0 < value <= 1.0:
        raise ValueError("PINCH_THRESHOLD must be greater than 0 and at most 1.")
    return value


def _read_vosk_model_path() -> Path:
    raw_value = os.getenv(
        "VOSK_MODEL_PATH",
        "models/vosk-model-small-en-us-0.15",
    ).strip()
    if not raw_value:
        raise ValueError("VOSK_MODEL_PATH must not be empty.")

    path = Path(raw_value).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


@dataclass(frozen=True)
class Settings:
    camera_index: int
    vosk_model_path: Path
    pinch_threshold: float
    voice_confidence: float
    gesture_confidence: float


def load_settings() -> Settings:
    return Settings(
        camera_index=_read_int("CAMERA_INDEX", 0, minimum=0),
        vosk_model_path=_read_vosk_model_path(),
        pinch_threshold=_read_pinch_threshold(),
        voice_confidence=_read_confidence("VOICE_CONFIDENCE", 0.62),
        gesture_confidence=_read_confidence("GESTURE_CONFIDENCE", 0.70),
    )


SETTINGS = load_settings()
