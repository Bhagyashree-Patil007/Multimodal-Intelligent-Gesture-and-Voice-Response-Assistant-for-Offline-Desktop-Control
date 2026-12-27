"""Application configuration loaded from project .env and process environment."""
from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env", override=False)

_VALID_LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")
_VALID_THEMES = ("dark", "light")
_VALID_PROFILES = ("default", "presentation", "media", "accessibility")
_VALID_MODES = ("multimodal", "gesture_only", "voice_only")


def _read_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    val = raw.strip().lower()
    if val in {"1", "true", "yes", "on"}:
        return True
    if val in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean (true/false, 1/0, yes/no, on/off).")


def _read_int(name: str, default: int, minimum: int, maximum: int | None = None) -> int:
    raw_value = os.getenv(name, str(default)).strip()
    try:
        value = int(raw_value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer.") from exc
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}.")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be at most {maximum}.")
    return value


def _read_optional_int(name: str, minimum: int = 0) -> int | None:
    raw_value = os.getenv(name)
    if raw_value is None or raw_value.strip() == "":
        return None
    try:
        value = int(raw_value.strip())
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer or empty.") from exc
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}.")
    return value


def _read_float(name: str, default: float) -> float:
    raw_value = os.getenv(name, str(default)).strip()
    try:
        value = float(raw_value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number.") from exc
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number.")
    return value


def _read_positive_float(name: str, default: float, maximum: float | None = None) -> float:
    value = _read_float(name, default)
    if value <= 0.0:
        raise ValueError(f"{name} must be greater than 0.")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be at most {maximum}.")
    return value


def _read_confidence(name: str, default: float) -> float:
    value = _read_float(name, default)
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be between 0 and 1.")
    return value


def _read_pinch_threshold() -> float:
    return _read_positive_float("PINCH_THRESHOLD", 0.045, maximum=1.0)


def _read_choice(name: str, default: str, allowed: tuple[str, ...]) -> str:
    raw_value = os.getenv(name, default).strip().lower()
    if raw_value not in allowed:
        raise ValueError(f"{name} must be one of: {', '.join(allowed)}.")
    return raw_value


def _read_log_level() -> str:
    raw_value = os.getenv("LOG_LEVEL", "INFO").strip().upper()
    if raw_value not in _VALID_LOG_LEVELS:
        allowed = ", ".join(_VALID_LOG_LEVELS)
        raise ValueError(f"LOG_LEVEL must be one of: {allowed}.")
    return raw_value


def _resolve_project_path(raw_value: str) -> Path:
    path = Path(raw_value).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def _read_vosk_model_path() -> Path:
    raw_value = os.getenv(
        "VOSK_MODEL_PATH",
        "models/vosk-model-small-en-us-0.15",
    ).strip()
    if not raw_value:
        raise ValueError("VOSK_MODEL_PATH must not be empty.")
    return _resolve_project_path(raw_value)


def _read_gesture_model_path() -> Path:
    raw_value = os.getenv(
        "GESTURE_MODEL_PATH",
        "models/gesture_classifier.joblib",
    ).strip()
    if not raw_value:
        return _resolve_project_path("models/gesture_classifier.joblib")
    return _resolve_project_path(raw_value)


def validate_vosk_model_dir(model_path: Path) -> tuple[bool, str]:
    """Check whether model_path looks like an extracted Vosk model directory."""
    if not model_path.exists():
        return False, f"Offline voice model not found at {model_path}."
    if not model_path.is_dir():
        return False, f"VOSK_MODEL_PATH is not a directory: {model_path}."
    required = ("am", "conf", "graph")
    missing = [name for name in required if not (model_path / name).exists()]
    if missing:
        return (
            False,
            f"Vosk model directory {model_path} is missing expected entries: "
            f"{', '.join(missing)}. Check for an extra nested folder.",
        )
    return True, f"Vosk model found at {model_path}."


@dataclass(frozen=True)
class Settings:
    camera_index: int
    vosk_model_path: Path
    pinch_threshold: float
    voice_confidence: float
    gesture_confidence: float
    cursor_smoothing: float = 0.28
    gesture_cooldown: float = 0.55
    gesture_stability_frames: int = 3
    voice_sample_rate: int = 16000
    fusion_dedup_window: float = 0.65
    fusion_group_window: float = 1.20
    tts_rate: int = 175
    log_level: str = "INFO"
    # V3 additions (all optional with safe defaults)
    microphone_index: int | None = None
    wake_word: str = "assistant"
    wake_word_enabled: bool = False
    gesture_profile: str = "default"
    dynamic_gesture_enabled: bool = True
    gesture_model_path: Path = PROJECT_ROOT / "models" / "gesture_classifier.joblib"
    gesture_enabled: bool = True
    voice_enabled: bool = True
    tts_enabled: bool = True
    gui_theme: str = "dark"
    interaction_mode: str = "multimodal"
    confirm_destructive: bool = True


def load_settings() -> Settings:
    return Settings(
        camera_index=_read_int("CAMERA_INDEX", 0, minimum=0),
        vosk_model_path=_read_vosk_model_path(),
        pinch_threshold=_read_pinch_threshold(),
        voice_confidence=_read_confidence("VOICE_CONFIDENCE", 0.62),
        gesture_confidence=_read_confidence("GESTURE_CONFIDENCE", 0.70),
        cursor_smoothing=_read_positive_float("CURSOR_SMOOTHING", 0.28, maximum=1.0),
        gesture_cooldown=_read_positive_float("GESTURE_COOLDOWN", 0.55, maximum=10.0),
        gesture_stability_frames=_read_int("GESTURE_STABILITY_FRAMES", 3, minimum=1, maximum=30),
        voice_sample_rate=_read_int("VOICE_SAMPLE_RATE", 16000, minimum=8000, maximum=48000),
        fusion_dedup_window=_read_positive_float("FUSION_DEDUP_WINDOW", 0.65, maximum=10.0),
        fusion_group_window=_read_positive_float("FUSION_GROUP_WINDOW", 1.20, maximum=10.0),
        tts_rate=_read_int("TTS_RATE", 175, minimum=80, maximum=350),
        log_level=_read_log_level(),
        microphone_index=_read_optional_int("MICROPHONE_INDEX", minimum=0),
        wake_word=os.getenv("WAKE_WORD", "assistant").strip().lower() or "assistant",
        wake_word_enabled=_read_bool("WAKE_WORD_ENABLED", False),
        gesture_profile=_read_choice("GESTURE_PROFILE", "default", _VALID_PROFILES),
        dynamic_gesture_enabled=_read_bool("DYNAMIC_GESTURE_ENABLED", True),
        gesture_model_path=_read_gesture_model_path(),
        gesture_enabled=_read_bool("GESTURE_ENABLED", True),
        voice_enabled=_read_bool("VOICE_ENABLED", True),
        tts_enabled=_read_bool("TTS_ENABLED", True),
        gui_theme=_read_choice("GUI_THEME", "dark", _VALID_THEMES),
        interaction_mode=_read_choice("INTERACTION_MODE", "multimodal", _VALID_MODES),
        confirm_destructive=_read_bool("CONFIRM_DESTRUCTIVE", True),
    )


SETTINGS = load_settings()
