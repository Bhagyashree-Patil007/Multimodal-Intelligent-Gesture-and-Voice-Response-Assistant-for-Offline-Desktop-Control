"""Application controller coordinating workers, fusion, actions, DB, and UI state."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import logging
import threading
import time
from typing import Any

from assistant.actions import DesktopActions
from assistant.devices import ComputeReport, DeviceInfo, detect_compute_backend, list_cameras, list_microphones
from assistant.gesture import GestureEngine, GestureSnapshot
from assistant.tts import SpeechManager
from assistant.voice import VoiceEngine, VoiceEvent
from config import SETTINGS, Settings
from database import Database
from fusion_engine import FusionEngine

logger = logging.getLogger("assistant.controller")


@dataclass(frozen=True)
class RuntimeSnapshot:
    assistant_state: str
    camera_status: str
    mic_status: str
    voice_status: str
    gesture_status: str
    interaction_mode: str
    listening_enabled: bool
    paused: bool
    gesture_label: str
    gesture_confidence: float
    cursor_state: str
    hand_detected: bool
    gesture_profile: str
    model_source: str
    fps: float
    last_phrase: str
    last_command: str
    last_voice_conf: float
    last_voice_status: str
    last_response: str
    compute_summary: str


class AssistantController:
    """Owns all runtime subsystems and exposes a clean thread-safe API for GUI & CLI."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        db: Database | None = None,
        enable_gui_preview: bool = True,
    ) -> None:
        self.settings = settings or SETTINGS
        self.db = db if db is not None else Database()
        self._owns_db = db is None
        self.enable_gui_preview = bool(enable_gui_preview)

        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._voice_stop = threading.Event()
        self._gesture_stop = threading.Event()

        self._voice_thread: threading.Thread | None = None
        self._gesture_thread: threading.Thread | None = None
        self._running = False
        self._latest_frame: Any = None
        self._frame_seq = 0
        self._transcript_log: deque[VoiceEvent] = deque(maxlen=40)

        self._assistant_state = "Stopped"
        self._camera_status = "Idle"
        self._mic_status = "Idle"
        self._voice_status = "Idle"
        self._gesture_status = "Idle"
        self._last_response = "Ready."
        self._last_phrase = ""
        self._last_command = ""
        self._last_voice_conf = 0.0
        self._last_voice_status = "Idle"
        self._last_gesture_snap = GestureSnapshot(
            running=False,
            camera_ok=False,
            hand_detected=False,
            gesture="—",
            confidence=0.0,
            cursor_state="Idle",
            profile=self.settings.gesture_profile,
            model_source="Rule-based",
            fps=0.0,
        )

        self.compute_report: ComputeReport = detect_compute_backend()
        self.speech = SpeechManager(
            rate=self.settings.tts_rate,
            enabled=self.settings.tts_enabled,
            on_message=self._on_speech_message,
        )
        self.actions = DesktopActions(
            speak=self.speech.say,
            on_stop=self.stop,
            on_emergency_stop=self.emergency_stop,
            on_error=self._record_error,
            on_mode_change=self.set_mode,
            on_listening_toggle=self.set_listening,
        )
        self.fusion = FusionEngine(
            self.db,
            self.speech.say,
            self.actions.execute,
            settings=self.settings,
        )
        self.gesture = GestureEngine(
            on_gesture=self._on_gesture_event,
            on_cursor_activity=self.fusion.record_cursor_activity,
            on_drag=self.actions.set_drag_state,
            on_emergency_stop=self.emergency_stop,
            on_frame=self._on_camera_frame,
            on_status=self._on_gesture_status,
            on_error=self._record_error,
            is_paused=lambda: self.fusion.paused,
            settings=self.settings,
        )
        self.voice = VoiceEngine(
            on_command=self._on_voice_command,
            on_transcript=self._on_voice_transcript,
            on_status=self._on_voice_status,
            on_error=self._record_error,
            settings=self.settings,
        )

        self._runtime_prefs: dict[str, Any] = self._load_initial_prefs()
        self.apply_preferences(self._runtime_prefs, persist=False)

    def _load_initial_prefs(self) -> dict[str, Any]:
        saved = self.db.all_settings()
        cal = self.db.calibration()
        if "microphone_index" in saved:
            raw_mic = saved["microphone_index"].strip()
            mic_pref: int | None = int(raw_mic) if raw_mic.isdigit() else None
        else:
            mic_pref = self.settings.microphone_index

        prefs: dict[str, Any] = {
            "camera_index": int(saved.get("camera_index", self.settings.camera_index)),
            "microphone_index": mic_pref,
            "gesture_confidence": float(saved.get("gesture_confidence", self.settings.gesture_confidence)),
            "voice_confidence": float(saved.get("voice_confidence", self.settings.voice_confidence)),
            "pinch_threshold": float(saved.get("pinch_threshold", cal.get("pinch", self.settings.pinch_threshold))),
            "cursor_smoothing": float(saved.get("cursor_smoothing", self.settings.cursor_smoothing)),
            "tts_rate": int(saved.get("tts_rate", self.settings.tts_rate)),
            "tts_enabled": saved.get("tts_enabled", str(self.settings.tts_enabled)).lower() == "true",
            "gesture_enabled": saved.get("gesture_enabled", str(self.settings.gesture_enabled)).lower() == "true",
            "voice_enabled": saved.get("voice_enabled", str(self.settings.voice_enabled)).lower() == "true",
            "dynamic_gesture_enabled": saved.get("dynamic_gesture_enabled", str(self.settings.dynamic_gesture_enabled)).lower() == "true",
            "wake_word_enabled": saved.get("wake_word_enabled", str(self.settings.wake_word_enabled)).lower() == "true",
            "wake_word": saved.get("wake_word", self.settings.wake_word),
            "gesture_profile": saved.get("gesture_profile", self.settings.gesture_profile),
            "interaction_mode": saved.get("interaction_mode", self.settings.interaction_mode),
            "gui_theme": saved.get("gui_theme", self.settings.gui_theme),
            "confirm_destructive": saved.get("confirm_destructive", str(self.settings.confirm_destructive)).lower() == "true",
        }
        return prefs

    def get_preferences(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._runtime_prefs)

    def apply_preferences(self, updates: dict[str, Any], *, persist: bool = True) -> None:
        with self._lock:
            self._runtime_prefs.update(updates)
            prefs = dict(self._runtime_prefs)

        self.fusion.set_thresholds(
            gesture_confidence=prefs["gesture_confidence"],
            voice_confidence=prefs["voice_confidence"],
        )
        self.fusion.set_mode(prefs["interaction_mode"])
        self.fusion.set_confirm_destructive(prefs["confirm_destructive"])
        self.speech.set_enabled(prefs["tts_enabled"])
        self.speech.set_rate(int(prefs["tts_rate"]))
        self.gesture.configure(
            camera_index=int(prefs["camera_index"]),
            pinch_threshold=float(prefs["pinch_threshold"]),
            cursor_smoothing=float(prefs["cursor_smoothing"]),
            gesture_confidence=float(prefs["gesture_confidence"]),
            profile=str(prefs["gesture_profile"]),
            dynamic_enabled=bool(prefs["dynamic_gesture_enabled"]),
        )
        mic_idx = prefs.get("microphone_index")
        self.voice.configure(
            microphone_index=-1 if mic_idx is None else int(mic_idx),
            wake_word=str(prefs["wake_word"]),
            wake_word_enabled=bool(prefs["wake_word_enabled"]),
        )

        # If running, reconcile active workers with live enable/mode toggles.
        with self._lock:
            is_running = self._running
            vt = self._voice_thread
            gt = self._gesture_thread
        if is_running and any(k in updates for k in ("gesture_enabled", "voice_enabled", "interaction_mode")):
            want_voice = bool(prefs.get("voice_enabled", True)) and prefs.get("interaction_mode") != "gesture_only"
            want_gesture = bool(prefs.get("gesture_enabled", True)) and prefs.get("interaction_mode") != "voice_only"
            if want_voice and (vt is None or not vt.is_alive()):
                self.start_voice()
            elif not want_voice and vt is not None and vt.is_alive():
                self._voice_stop.set()
            if want_gesture and (gt is None or not gt.is_alive()):
                self.start_gesture(show_cv_window=False)
            elif not want_gesture and gt is not None and gt.is_alive():
                self._gesture_stop.set()

        if persist:
            for key, value in updates.items():
                self.db.set_setting(key, "" if value is None else value)
            if "pinch_threshold" in updates or "cursor_smoothing" in updates:
                try:
                    self.db.save_calibration(
                        float(prefs["pinch_threshold"]),
                        max(0.1, float(prefs["cursor_smoothing"]) / 0.28),
                    )
                except ValueError:
                    pass

    def list_hardware(self) -> tuple[list[DeviceInfo], list[DeviceInfo]]:
        return list_cameras(), list_microphones()

    def _on_speech_message(self, message: str) -> None:
        with self._lock:
            self._last_response = message

    def _on_gesture_event(self, source: str, command: str, confidence: float) -> None:
        self.fusion.submit(source, command, confidence)

    def _on_voice_command(self, source: str, command: str, confidence: float) -> None:
        self.fusion.submit(source, command, confidence)

    def _on_voice_transcript(self, event: VoiceEvent) -> None:
        with self._lock:
            self._transcript_log.append(event)
            self._last_phrase = event.phrase
            self._last_command = event.command or "—"
            self._last_voice_conf = event.confidence
            self._last_voice_status = event.status

    def _on_voice_status(self, message: str) -> None:
        with self._lock:
            self._voice_status = message
            if "ready" in message.lower():
                self._mic_status = "Listening" if self.voice.listening_enabled else "Paused"
            elif "could not" in message.lower() or "not found" in message.lower() or "missing" in message.lower():
                self._mic_status = "Unavailable"
        self.speech.say(message)

    def _on_gesture_status(self, message: str) -> None:
        with self._lock:
            self._gesture_status = message
            if "ready" in message.lower():
                self._camera_status = "Active"
            elif "unavailable" in message.lower() or "lost" in message.lower():
                self._camera_status = "Unavailable"

    def _on_camera_frame(self, frame: Any, snapshot: GestureSnapshot) -> None:
        with self._lock:
            self._latest_frame = frame
            self._frame_seq += 1
            self._last_gesture_snap = snapshot
            self._camera_status = "Active" if snapshot.camera_ok else "Unavailable"

    def _record_error(self, context: str, exc: Exception | str) -> None:
        self.db.log_error(context, str(exc))

    def start(self, *, show_cv_window: bool = False) -> None:
        """Start enabled voice and gesture workers without blocking the caller."""
        with self._lock:
            if self._running:
                return
            self._running = True
            self._stop_event.clear()
            self._voice_stop.clear()
            self._gesture_stop.clear()
            self.fusion.set_paused(False)
            self._assistant_state = "Running"
            prefs = dict(self._runtime_prefs)

        self.speech.start()

        if prefs.get("voice_enabled", True) and prefs.get("interaction_mode") != "gesture_only":
            self.start_voice()
        if prefs.get("gesture_enabled", True) and prefs.get("interaction_mode") != "voice_only":
            self.start_gesture(show_cv_window=show_cv_window)

    def start_voice(self) -> None:
        with self._lock:
            if self._voice_thread is not None and self._voice_thread.is_alive():
                return
            self._voice_stop.clear()
            self._mic_status = "Starting"
            self._voice_status = "Starting offline Vosk..."
            self._voice_thread = threading.Thread(
                target=self._run_voice_thread, name="voice-worker", daemon=True
            )
            self._voice_thread.start()

    def _run_voice_thread(self) -> None:
        ok = self.voice.run(self._voice_stop)
        with self._lock:
            if not ok and self._mic_status not in {"Unavailable"}:
                self._mic_status = "Unavailable"
            elif ok:
                self._mic_status = "Stopped"

    def start_gesture(self, *, show_cv_window: bool = False) -> None:
        with self._lock:
            if self._gesture_thread is not None and self._gesture_thread.is_alive():
                return
            self._gesture_stop.clear()
            self._camera_status = "Starting"
            self._gesture_status = "Starting camera..."
            self._gesture_thread = threading.Thread(
                target=self._run_gesture_thread,
                kwargs={"show_cv_window": show_cv_window},
                name="gesture-worker",
                daemon=True,
            )
            self._gesture_thread.start()

    def _run_gesture_thread(self, *, show_cv_window: bool = False) -> None:
        ok = self.gesture.run(self._gesture_stop, show_cv_window=show_cv_window)
        with self._lock:
            if not ok:
                self._camera_status = "Unavailable"
            else:
                self._camera_status = "Stopped"
            self._last_gesture_snap = GestureSnapshot(
                running=False,
                camera_ok=ok,
                hand_detected=False,
                gesture="—",
                confidence=0.0,
                cursor_state="Idle",
                profile=self.gesture.classifier.profile,
                model_source=self.gesture.model_source,
                fps=0.0,
            )

    def pause(self) -> None:
        self.actions.release_inputs()
        self.fusion.set_paused(True)
        with self._lock:
            self._assistant_state = "Paused"
        self.speech.say("Assistant paused.")

    def resume(self) -> None:
        self.fusion.set_paused(False)
        with self._lock:
            self._assistant_state = "Running" if self._running else "Stopped"
        self.speech.say("Assistant resumed.")

    def set_listening(self, enabled: bool) -> None:
        self.voice.set_listening(enabled)
        with self._lock:
            if self._voice_thread is not None and self._voice_thread.is_alive():
                self._mic_status = "Listening" if enabled else "Paused"

    def set_mode(self, mode: str) -> None:
        self.fusion.set_mode(mode)
        with self._lock:
            self._runtime_prefs["interaction_mode"] = mode

    def emergency_stop(self, reason: str = "Emergency stop activated.") -> None:
        with self._lock:
            if self._assistant_state == "Emergency Stop" and not self._running:
                return
            self._assistant_state = "Emergency Stop"
        logger.warning("Emergency stop: %s", reason)
        self.actions.release_inputs()
        self.fusion.emergency_stop()
        self.speech.say(reason)
        self.stop()

    def stop(self) -> None:
        self._stop_event.set()
        self._voice_stop.set()
        self._gesture_stop.set()
        self.actions.release_inputs()

        with self._lock:
            vt = self._voice_thread
            gt = self._gesture_thread
            self._running = False
            if self._assistant_state != "Emergency Stop":
                self._assistant_state = "Stopped"

        if vt is not None and vt is not threading.current_thread():
            vt.join(timeout=1.5)
        if gt is not None and gt is not threading.current_thread():
            gt.join(timeout=1.5)

    def shutdown(self) -> None:
        """Stop all threads, flush speech briefly, and close owned DB."""
        self.stop()
        self.speech.stop(timeout=1.5)
        if self._owns_db:
            self.db.close()

    def is_running(self) -> bool:
        with self._lock:
            return self._running

    def latest_frame(self) -> tuple[int, Any]:
        with self._lock:
            return self._frame_seq, self._latest_frame

    def recent_transcripts(self) -> list[VoiceEvent]:
        with self._lock:
            return list(reversed(self._transcript_log))

    def snapshot(self) -> RuntimeSnapshot:
        with self._lock:
            snap = self._last_gesture_snap
            return RuntimeSnapshot(
                assistant_state=self._assistant_state,
                camera_status=self._camera_status,
                mic_status=self._mic_status,
                voice_status=self._voice_status,
                gesture_status=self._gesture_status,
                interaction_mode=self.fusion.interaction_mode,
                listening_enabled=self.voice.listening_enabled,
                paused=self.fusion.paused,
                gesture_label=snap.gesture,
                gesture_confidence=snap.confidence,
                cursor_state=snap.cursor_state,
                hand_detected=snap.hand_detected,
                gesture_profile=self.gesture.classifier.profile,
                model_source=self.gesture.model_source,
                fps=snap.fps,
                last_phrase=self._last_phrase or "—",
                last_command=self._last_command or "—",
                last_voice_conf=self._last_voice_conf,
                last_voice_status=self._last_voice_status,
                last_response=self._last_response,
                compute_summary=self.compute_report.summary,
            )

    def run_cli_loop(self) -> None:
        """Headless CLI lifecycle (no GUI window required)."""
        print("\n" + "=" * 68)
        print("Multimodal Intelligent Gesture and Voice Response Assistant (V3 CLI)")
        print("=" * 68)
        print(self.compute_report.summary)
        print("Voice: offline English Vosk model (no cloud speech service).")
        print("Press Q in camera window, say 'stop assistant', or press Ctrl+C to quit.\n")
        self.start(show_cv_window=True)
        try:
            while not self._stop_event.is_set():
                vt_alive = self._voice_thread is not None and self._voice_thread.is_alive()
                gt_alive = self._gesture_thread is not None and self._gesture_thread.is_alive()
                if not vt_alive and not gt_alive:
                    break
                time.sleep(0.25)
        except KeyboardInterrupt:
            pass
        finally:
            self.shutdown()
            print("Assistant closed.")
