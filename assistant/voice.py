"""Offline Vosk voice recognition engine with wake word and device selection."""
from __future__ import annotations

from dataclasses import dataclass
import json
import logging
import math
import queue
import threading
import time
from typing import Callable

from config import SETTINGS, Settings, validate_vosk_model_dir
from intent_parser import parse_intent, strip_wake_word

logger = logging.getLogger("assistant.voice")

_UNKNOWN_FEEDBACK_COOLDOWN = 4.0


def extract_vosk_confidence(result_payload: dict) -> float | None:
    """Compute mean word confidence from a Vosk JSON result payload, if present."""
    words = result_payload.get("result")
    if not isinstance(words, list) or not words:
        return None
    confs: list[float] = []
    for entry in words:
        if isinstance(entry, dict) and "conf" in entry:
            try:
                value = float(entry["conf"])
                if math.isfinite(value) and 0.0 <= value <= 1.0:
                    confs.append(value)
            except (TypeError, ValueError):
                continue
    if not confs:
        return None
    return sum(confs) / len(confs)


@dataclass(frozen=True)
class VoiceEvent:
    timestamp: float
    phrase: str
    command: str | None
    confidence: float
    status: str


class VoiceEngine:
    """Continuous offline English voice recognition worker using Vosk."""

    def __init__(
        self,
        *,
        on_command: Callable[[str, str, float], None],
        on_transcript: Callable[[VoiceEvent], None] | None = None,
        on_status: Callable[[str], None] | None = None,
        on_error: Callable[[str, Exception | str], None] | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or SETTINGS
        self._on_command = on_command
        self._on_transcript = on_transcript
        self._on_status = on_status
        self._on_error = on_error

        self._lock = threading.Lock()
        self.microphone_index: int | None = getattr(self.settings, "microphone_index", None)
        self.wake_word: str = getattr(self.settings, "wake_word", "assistant")
        self.wake_word_enabled: bool = bool(getattr(self.settings, "wake_word_enabled", False))
        self.listening_enabled: bool = True

    def configure(
        self,
        *,
        microphone_index: int | None = None,
        wake_word: str | None = None,
        wake_word_enabled: bool | None = None,
        listening_enabled: bool | None = None,
    ) -> None:
        with self._lock:
            if microphone_index is not None:
                self.microphone_index = int(microphone_index) if int(microphone_index) >= 0 else None
            if wake_word is not None:
                cleaned = wake_word.strip().lower()
                if cleaned:
                    self.wake_word = cleaned
            if wake_word_enabled is not None:
                self.wake_word_enabled = bool(wake_word_enabled)
            if listening_enabled is not None:
                self.listening_enabled = bool(listening_enabled)

    def set_listening(self, enabled: bool) -> None:
        with self._lock:
            self.listening_enabled = bool(enabled)

    def _emit_status(self, message: str) -> None:
        if self._on_status is not None:
            try:
                self._on_status(message)
            except Exception:
                pass

    def _emit_transcript(self, event: VoiceEvent) -> None:
        if self._on_transcript is not None:
            try:
                self._on_transcript(event)
            except Exception:
                pass

    def _emit_error(self, context: str, exc: Exception | str) -> None:
        logger.error("%s: %s", context, exc)
        if self._on_error is not None:
            try:
                self._on_error(context, exc)
            except Exception:
                pass

    def run(self, stop_event: threading.Event) -> bool:
        """Listen continuously until stop_event is set. Returns False if unavailable."""
        model_path = self.settings.vosk_model_path
        ok, msg = validate_vosk_model_dir(model_path)
        if not ok:
            logger.warning("%s Gesture-only mode will continue.", msg)
            self._emit_status(f"{msg} Gesture control can still run.")
            return False

        try:
            import sounddevice as sd
            from vosk import KaldiRecognizer, Model
        except ImportError as exc:
            self._emit_error("voice_import", exc)
            self._emit_status("Voice dependencies missing. Gesture control can still run.")
            return False

        sample_rate = int(self.settings.voice_sample_rate)
        audio_q: queue.Queue[bytes] = queue.Queue(maxsize=32)
        last_unknown_at = 0.0
        last_phrase = ""
        last_phrase_at = 0.0

        def audio_callback(indata, frames, time_info, status) -> None:
            if status:
                logger.debug("Microphone status: %s", status)
            chunk = bytes(indata)
            try:
                audio_q.put_nowait(chunk)
            except queue.Full:
                try:
                    audio_q.get_nowait()
                except queue.Empty:
                    pass
                try:
                    audio_q.put_nowait(chunk)
                except queue.Full:
                    pass

        try:
            logger.info("Loading Vosk English model from %s", model_path)
            model = Model(str(model_path))
            recognizer = KaldiRecognizer(model, sample_rate)
            if hasattr(recognizer, "SetWords"):
                recognizer.SetWords(True)
        except Exception as exc:
            self._emit_error("vosk_model_load", exc)
            self._emit_status("Could not load offline Vosk model. Gesture control can still run.")
            return False

        with self._lock:
            device = self.microphone_index

        try:
            with sd.RawInputStream(
                samplerate=sample_rate,
                blocksize=max(1024, sample_rate // 2),
                dtype="int16",
                channels=1,
                device=device,
                callback=audio_callback,
            ):
                logger.info("Offline voice input started (%d Hz, device=%s).", sample_rate, device)
                self._emit_status("Offline voice control is ready. Say a command.")
                was_listening = True

                while not stop_event.is_set():
                    try:
                        data = audio_q.get(timeout=0.3)
                    except queue.Empty:
                        continue

                    with self._lock:
                        listening = self.listening_enabled
                        wake_enabled = self.wake_word_enabled
                        wake_word = self.wake_word

                    if not listening:
                        was_listening = False
                        continue
                    if not was_listening:
                        if hasattr(recognizer, "Reset"):
                            recognizer.Reset()
                        was_listening = True

                    if not recognizer.AcceptWaveform(data):
                        continue

                    try:
                        payload = json.loads(recognizer.Result())
                    except (json.JSONDecodeError, TypeError):
                        continue

                    phrase = str(payload.get("text", "")).strip()
                    if not phrase:
                        continue

                    now = time.monotonic()
                    if phrase == last_phrase and (now - last_phrase_at) < 0.8:
                        continue
                    last_phrase, last_phrase_at = phrase, now

                    print(f"You: {phrase}")

                    # Optional wake-word gating (always allow "start listening").
                    utterance = phrase
                    if wake_enabled:
                        matched, remainder = strip_wake_word(phrase, wake_word)
                        if not matched:
                            self._emit_transcript(
                                VoiceEvent(time.time(), phrase, None, 0.0, "ignored: no wake word")
                            )
                            continue
                        if not remainder:
                            self._emit_transcript(
                                VoiceEvent(time.time(), phrase, None, 1.0, "wake word heard")
                            )
                            self._emit_status("Yes, I am listening.")
                            continue
                        utterance = remainder

                    command, intent_conf = parse_intent(utterance)
                    acoustic_conf = extract_vosk_confidence(payload)
                    if acoustic_conf is not None and command is not None:
                        confidence = round(min(intent_conf, acoustic_conf), 3)
                    else:
                        confidence = intent_conf

                    if command:
                        self._emit_transcript(
                            VoiceEvent(time.time(), phrase, command, confidence, "dispatched")
                        )
                        self._on_command("voice", command, confidence)
                    else:
                        self._emit_transcript(
                            VoiceEvent(
                                time.time(),
                                phrase,
                                None,
                                acoustic_conf or 0.0,
                                "unrecognized",
                            )
                        )
                        if (now - last_unknown_at) >= _UNKNOWN_FEEDBACK_COOLDOWN:
                            self._emit_status(
                                "I did not understand that command. Say help for examples."
                            )
                            last_unknown_at = now
        except Exception as exc:
            self._emit_error("voice_stream", exc)
            self._emit_status(
                "Microphone could not be opened. Check permissions/device. Gesture control can still run."
            )
            return False

        return True
