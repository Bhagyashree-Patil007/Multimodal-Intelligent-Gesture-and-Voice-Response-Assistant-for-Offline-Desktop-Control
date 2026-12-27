"""Non-blocking pyttsx3 text-to-speech manager with duplicate suppression."""
from __future__ import annotations

import logging
import queue
import threading
import time
from typing import Callable

import pyttsx3

from config import SETTINGS

logger = logging.getLogger("assistant.tts")


class SpeechManager:
    """Single-worker TTS manager that never blocks callers or overlaps speech."""

    def __init__(
        self,
        rate: int = SETTINGS.tts_rate,
        dedup_seconds: float = 2.5,
        enabled: bool = SETTINGS.tts_enabled,
        on_message: Callable[[str], None] | None = None,
    ) -> None:
        self._rate = int(rate)
        self._dedup_seconds = float(dedup_seconds)
        self._enabled = bool(enabled)
        self._on_message = on_message
        self._queue: queue.Queue[str] = queue.Queue(maxsize=24)
        self._lock = threading.Lock()
        self._last_message = ""
        self._last_queued_at = 0.0
        self._worker: threading.Thread | None = None
        self._running = threading.Event()

    @property
    def enabled(self) -> bool:
        with self._lock:
            return self._enabled

    def set_enabled(self, enabled: bool) -> None:
        with self._lock:
            self._enabled = bool(enabled)

    def set_rate(self, rate: int) -> None:
        with self._lock:
            self._rate = max(80, min(350, int(rate)))

    def set_callback(self, callback: Callable[[str], None] | None) -> None:
        self._on_message = callback

    def start(self) -> None:
        if self._worker is not None and self._worker.is_alive():
            return
        self._running.set()
        self._worker = threading.Thread(
            target=self._run, name="speech-output", daemon=True
        )
        self._worker.start()

    def say(self, text: str) -> bool:
        """Record assistant response and enqueue it for speech if enabled."""
        message = str(text or "").strip()
        if not message:
            return False
        now = time.monotonic()
        with self._lock:
            if (
                message.lower() == self._last_message.lower()
                and (now - self._last_queued_at) < self._dedup_seconds
            ):
                return False
            self._last_message = message
            self._last_queued_at = now
            speak_audio = self._enabled

        print(f"Assistant: {message}")
        if self._on_message is not None:
            try:
                self._on_message(message)
            except Exception:
                pass

        if not speak_audio:
            return True

        try:
            self._queue.put_nowait(message)
        except queue.Full:
            try:
                self._queue.get_nowait()
                self._queue.task_done()
            except queue.Empty:
                pass
            try:
                self._queue.put_nowait(message)
            except queue.Full:
                return False
        return True

    def _run(self) -> None:
        engine = None
        try:
            engine = pyttsx3.init()
            engine.setProperty("rate", self._rate)
        except Exception as exc:
            logger.warning(
                "TTS initialization failed; continuing with text output only: %s", exc
            )
            engine = None

        while self._running.is_set() or not self._queue.empty():
            try:
                message = self._queue.get(timeout=0.25)
            except queue.Empty:
                continue
            try:
                if engine is not None:
                    with self._lock:
                        rate = self._rate
                    engine.setProperty("rate", rate)
                    engine.say(message)
                    engine.runAndWait()
            except Exception as exc:
                logger.warning("Speech output error: %s", exc)
            finally:
                self._queue.task_done()

        if engine is not None:
            try:
                engine.stop()
            except Exception:
                pass

    def stop(self, timeout: float = 2.0) -> None:
        self._running.clear()
        deadline = time.time() + max(0.2, timeout)
        while not self._queue.empty() and time.time() < deadline:
            time.sleep(0.05)
        if self._worker is not None:
            self._worker.join(timeout=max(0.2, deadline - time.time()))
