"""Multimodal Intelligent Gesture and Voice Response Assistant — V3 Entry Point.

Launches the modern desktop GUI by default. Pass `--cli` for headless terminal mode.
All heavy subsystems live in the modular `assistant/` package; compatibility helpers
are re-exported so existing V2 scripts and tests remain working.
"""
from __future__ import annotations

import argparse
import logging
import threading

import pyautogui
import pyttsx3  # Re-exported for compatibility with V2 tests that patch main.pyttsx3.init.

from assistant.actions import DesktopActions, open_application, sanitize_website
from assistant.gesture import RuleBasedGestureClassifier, fingers_up
from assistant.tts import SpeechManager
from assistant.voice import VoiceEngine, extract_vosk_confidence
from config import SETTINGS
from intent_parser import normalize_command, parse_intent

APP_NAME = "Multimodal Intelligent Gesture and Voice Response Assistant"

logging.basicConfig(
    level=getattr(logging, SETTINGS.log_level, logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("assistant")

# Backward-compatible runtime hooks for V2 callers and unit tests.
stop_event = threading.Event()
DB = None
FUSION = None
speech_manager = SpeechManager(rate=SETTINGS.tts_rate, enabled=SETTINGS.tts_enabled)

_sanitize_website = sanitize_website
_extract_vosk_confidence = extract_vosk_confidence


def speak(text: str) -> None:
    """Queue spoken feedback safely without blocking callers."""
    speech_manager.say(text)


def emergency_stop(reason: str = "Emergency stop activated.") -> None:
    """Trigger immediate pause/stop across automation threads."""
    logger.warning("Emergency stop triggered: %s", reason)
    if FUSION is not None:
        FUSION.emergency_stop()
    stop_event.set()
    speak(reason)


_compat_actions = DesktopActions(
    speak=lambda msg: speak(msg),
    on_stop=lambda: stop_event.set(),
    on_emergency_stop=lambda msg: emergency_stop(msg),
)


def handle_command(raw_text: str) -> str:
    """Backward-compatible helper that parses and executes a supported command."""
    text = str(raw_text or "").strip()
    if not text:
        return "Ignored empty command"
    print(f"You: {text}")
    parsed, _ = parse_intent(text)
    target = parsed if parsed is not None else normalize_command(text)
    return _compat_actions.execute(target)


def execute_fused_command(command: str) -> str:
    """Central executor used by V2 FusionEngine compatibility paths."""
    return _compat_actions.execute(command)


def voice_worker() -> None:
    """Compatibility wrapper running VoiceEngine using module-level SETTINGS/FUSION."""
    engine = VoiceEngine(
        on_command=lambda src, cmd, conf: (
            FUSION.submit(src, cmd, conf) if FUSION is not None else speak("Fusion engine is not initialized.")
        ),
        on_status=lambda msg: speak(msg),
        settings=SETTINGS,
    )
    engine.run(stop_event)


def gesture_worker() -> bool:
    """Compatibility wrapper running GestureEngine with OpenCV preview window."""
    from assistant.gesture import GestureEngine

    engine = GestureEngine(
        on_gesture=lambda src, cmd, conf: (
            FUSION.submit(src, cmd, conf) if FUSION is not None else _compat_actions.execute(cmd)
        ),
        on_cursor_activity=lambda: FUSION.record_cursor_activity() if FUSION is not None else None,
        on_drag=_compat_actions.set_drag_state,
        on_emergency_stop=emergency_stop,
        is_paused=lambda: FUSION.paused if FUSION is not None else False,
        settings=SETTINGS,
    )
    return engine.run(stop_event, show_cv_window=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=APP_NAME)
    parser.add_argument(
        "--cli",
        "--no-gui",
        action="store_true",
        help="Run in headless CLI/OpenCV window mode instead of launching the desktop GUI.",
    )
    parser.add_argument(
        "--mode",
        choices=("multimodal", "gesture_only", "voice_only"),
        default=None,
        help="Override initial interaction mode.",
    )
    parser.add_argument("--camera-index", type=int, default=None, help="Override camera index.")
    parser.add_argument("--mic-index", type=int, default=None, help="Override microphone device index.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    from assistant.controller import AssistantController

    args = parse_args(argv)
    controller = AssistantController(settings=SETTINGS)

    overrides = {}
    if args.mode is not None:
        overrides["interaction_mode"] = args.mode
    if args.camera_index is not None:
        overrides["camera_index"] = args.camera_index
    if args.mic_index is not None:
        overrides["microphone_index"] = args.mic_index
    if overrides:
        controller.apply_preferences(overrides, persist=False)

    if args.cli:
        controller.run_cli_loop()
        return

    from assistant.gui import AssistantGUI

    gui = AssistantGUI(controller)
    gui.run()


if __name__ == "__main__":
    main()
