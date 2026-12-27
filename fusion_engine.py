"""Thread-safe deterministic rule-based multimodal command fusion (V3).

Coordinates voice commands, static gestures, dynamic gestures, confidence
scores, timestamps, interaction modes, and confirmation state.

Note: This is an explainable, deterministic rule-based fusion engine — not a
trained neural or probabilistic AI fusion model.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import logging
import math
import threading
import time
from typing import Callable

from config import SETTINGS, Settings
from intent_parser import normalize_command

logger = logging.getLogger(__name__)

_SUPPORTED_SOURCES = {"gesture", "dynamic_gesture", "voice", "system"}
_GESTURE_SOURCES = {"gesture", "dynamic_gesture"}

# Always blocked regardless of confirmation.
_ALWAYS_BLOCKED_COMMANDS = {"shutdown"}
# Require explicit confirmation before executing.
_CONFIRM_REQUIRED_COMMANDS = {"close_window", "lock_computer"}
_HIGH_PRIORITY_COMMANDS = {"stop_assistant", "cancel", "pause_assistant", "resume_assistant"}

_CONFLICT_PAIRS: dict[str, set[str]] = {
    "scroll_up": {"scroll_down"},
    "scroll_down": {"scroll_up"},
    "volume_up": {"volume_down"},
    "volume_down": {"volume_up"},
    "go_back": {"go_forward"},
    "go_forward": {"go_back"},
    "next_slide": {"prev_slide"},
    "prev_slide": {"next_slide"},
    "minimize_window": {"maximize_window"},
    "maximize_window": {"minimize_window"},
}

_POINTER_VOICE_COMMANDS = {"left_click", "right_click", "double_click"}
_VALID_MODES = {"multimodal", "gesture_only", "voice_only"}
_PENDING_CONFIRM_TIMEOUT = 15.0


@dataclass(frozen=True)
class FusionEvent:
    timestamp: float
    source: str
    command: str
    confidence: float
    status: str


class FusionEngine:
    """Coordinates voice, static gesture, and dynamic gesture events safely."""

    def __init__(
        self,
        db,
        notify: Callable[[str], None],
        executor: Callable[[str], str],
        *,
        settings: Settings | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.db = db
        self.notify = notify
        self.executor = executor
        self.settings = settings or SETTINGS
        self._clock = clock
        self._lock = threading.RLock()

        self.gesture_confidence: float = float(self.settings.gesture_confidence)
        self.voice_confidence: float = float(self.settings.voice_confidence)
        self.interaction_mode: str = (
            self.settings.interaction_mode
            if self.settings.interaction_mode in _VALID_MODES
            else "multimodal"
        )
        self.confirm_destructive: bool = bool(self.settings.confirm_destructive)

        self.last_command: str | None = None
        self.last_source: str | None = None
        self.last_at: float = 0.0
        self.last_cursor_at: float = 0.0
        self.pending: str | None = None
        self.pending_at: float = 0.0
        self._pending_scroll_at: float = 0.0
        self.paused: bool = False
        self._recent_events: deque[FusionEvent] = deque(maxlen=64)

    def _safe_log(self, source: str, command: str, confidence: float, result: str) -> None:
        if self.db is None:
            return
        try:
            self.db.log(source, command, confidence, result)
        except Exception as exc:
            logger.error("Database logging failed: %s", exc)

    def _safe_notify(self, message: str) -> None:
        if self.notify is None:
            return
        try:
            self.notify(message)
        except Exception as exc:
            logger.error("Notification failed: %s", exc)

    def _threshold_for(self, source: str) -> float:
        if source in _GESTURE_SOURCES:
            return self.gesture_confidence
        if source == "voice":
            return self.voice_confidence
        return 0.0

    def _is_modality_allowed(self, source: str, command: str) -> bool:
        if source == "system" or command in _HIGH_PRIORITY_COMMANDS:
            return True
        if self.interaction_mode == "gesture_only":
            return source in _GESTURE_SOURCES
        if self.interaction_mode == "voice_only":
            return source == "voice"
        return True

    def _prune_old_events(self, now: float) -> None:
        horizon = max(
            float(self.settings.fusion_group_window),
            float(self.settings.fusion_dedup_window),
        ) * 2.5
        while self._recent_events and (now - self._recent_events[0].timestamp) > horizon:
            self._recent_events.popleft()
        if self.pending is not None and (now - self.pending_at) > _PENDING_CONFIRM_TIMEOUT:
            self.pending = None
            self.pending_at = 0.0

    def set_thresholds(
        self, gesture_confidence: float | None = None, voice_confidence: float | None = None
    ) -> None:
        with self._lock:
            if gesture_confidence is not None and 0.0 <= float(gesture_confidence) <= 1.0:
                self.gesture_confidence = float(gesture_confidence)
            if voice_confidence is not None and 0.0 <= float(voice_confidence) <= 1.0:
                self.voice_confidence = float(voice_confidence)

    def set_mode(self, mode: str) -> None:
        clean = str(mode or "").strip().lower()
        if clean not in _VALID_MODES:
            raise ValueError(f"Unsupported mode: {mode}")
        with self._lock:
            self.interaction_mode = clean
        self._safe_log("system", f"mode:{clean}", 1.0, f"interaction mode set to {clean}")

    def set_confirm_destructive(self, enabled: bool) -> None:
        with self._lock:
            self.confirm_destructive = bool(enabled)

    def record_cursor_activity(self) -> None:
        """Record recent hand cursor positioning for complementary voice+cursor clicks."""
        with self._lock:
            self.last_cursor_at = float(self._clock())

    def set_paused(self, paused: bool) -> None:
        with self._lock:
            self.paused = bool(paused)
            state = "paused" if self.paused else "resumed"
        self._safe_log("system", state, 1.0, f"assistant {state}")

    def emergency_stop(self) -> None:
        """Clear pending actions and pause execution immediately."""
        with self._lock:
            self.pending = None
            self.pending_at = 0.0
            self._pending_scroll_at = 0.0
            self.paused = True
        self._safe_log("system", "emergency_stop", 1.0, "emergency stop activated")

    def recent_events(self) -> list[FusionEvent]:
        with self._lock:
            return list(self._recent_events)

    def _same_modality_group(self, a: str, b: str) -> bool:
        if a in _GESTURE_SOURCES and b in _GESTURE_SOURCES:
            return True
        return a == b

    def submit(self, source: str, command: str | None, confidence: float) -> str:
        """Validate, filter, synchronize, resolve conflicts, and dispatch an event."""
        now = float(self._clock())
        norm_source = str(source or "").strip().lower()
        norm_cmd = normalize_command(command)

        if norm_source not in _SUPPORTED_SOURCES:
            self._safe_log(norm_source or "unknown", norm_cmd or "", 0.0, "rejected: unsupported source")
            return "rejected: unsupported source"

        if not norm_cmd:
            self._safe_log(norm_source, "", 0.0, "rejected: empty command")
            return "rejected: empty command"

        try:
            conf_value = float(confidence)
        except (TypeError, ValueError):
            self._safe_log(norm_source, norm_cmd, 0.0, "rejected: invalid confidence")
            return "rejected: invalid confidence"

        if not math.isfinite(conf_value) or not 0.0 <= conf_value <= 1.0:
            self._safe_log(norm_source, norm_cmd, 0.0, "rejected: invalid confidence")
            return "rejected: invalid confidence"

        threshold = self._threshold_for(norm_source)
        if conf_value < threshold:
            reason = f"rejected: low confidence ({conf_value:.2f} < {threshold:.2f})"
            self._safe_log(norm_source, norm_cmd, conf_value, reason)
            self._safe_notify(f"Low-confidence {norm_source} command ignored ({conf_value:.2f}).")
            return "rejected: low confidence"

        multimodal_note = ""
        execute_cmd = norm_cmd

        with self._lock:
            self._prune_old_events(now)

            if not self._is_modality_allowed(norm_source, norm_cmd):
                status = f"ignored: disabled in {self.interaction_mode} mode"
                self._safe_log(norm_source, norm_cmd, conf_value, status)
                return status

            if norm_cmd == "pause_assistant":
                self.paused = True
                self._safe_log(norm_source, norm_cmd, conf_value, "assistant paused")
                self._safe_notify("Assistant paused.")
                return "paused"

            if norm_cmd == "resume_assistant":
                self.paused = False
                self._safe_log(norm_source, norm_cmd, conf_value, "assistant resumed")
                self._safe_notify("Assistant resumed.")
                return "resumed"

            if self.paused and norm_cmd not in _HIGH_PRIORITY_COMMANDS and norm_cmd != "help":
                self._safe_log(norm_source, norm_cmd, conf_value, "ignored: assistant paused")
                return "ignored: assistant paused"

            # Always-blocked dangerous OS commands.
            if norm_cmd in _ALWAYS_BLOCKED_COMMANDS:
                self.pending = norm_cmd
                self.pending_at = now
                self._recent_events.append(
                    FusionEvent(now, norm_source, norm_cmd, conf_value, "blocked")
                )
                self._safe_log(norm_source, norm_cmd, conf_value, "blocked: confirmation required")
                self._safe_notify(
                    "Potentially disruptive action blocked. This assistant does not execute it; "
                    "say cancel to clear."
                )
                return "blocked: confirmation required"

            # Confirmable potentially disruptive actions.
            if norm_cmd in _CONFIRM_REQUIRED_COMMANDS and self.confirm_destructive:
                self.pending = norm_cmd
                self.pending_at = now
                self._recent_events.append(
                    FusionEvent(now, norm_source, norm_cmd, conf_value, "pending_confirmation")
                )
                readable = norm_cmd.replace("_", " ")
                self._safe_log(norm_source, norm_cmd, conf_value, "confirmation required")
                self._safe_notify(
                    f"Say confirm or show a confirmation gesture to {readable}, or say cancel."
                )
                return "confirmation required"

            if norm_cmd == "cancel":
                self.pending = None
                self.pending_at = 0.0
                self._pending_scroll_at = 0.0
                self._recent_events.append(
                    FusionEvent(now, norm_source, norm_cmd, conf_value, "cancelled")
                )
                self._safe_log(norm_source, norm_cmd, conf_value, "pending action cancelled")
                self._safe_notify("Pending action cancelled.")
                return "cancelled"

            dedup_window = float(self.settings.fusion_dedup_window)
            group_window = float(self.settings.fusion_group_window)

            if norm_cmd == "confirm":
                if self.pending is not None:
                    pending_cmd = self.pending
                    self.pending = None
                    self.pending_at = 0.0
                    if pending_cmd in _ALWAYS_BLOCKED_COMMANDS:
                        self._safe_log(
                            norm_source,
                            norm_cmd,
                            conf_value,
                            f"blocked command not executed: {pending_cmd}",
                        )
                        self._safe_notify(f"{pending_cmd.replace('_', ' ')} remains blocked for safety.")
                        return "blocked: safety policy"
                    # Execute the explicitly confirmed action.
                    execute_cmd = pending_cmd
                    multimodal_note = " [confirmed]"
                else:
                    # Complementary confirmation gesture/word right after another command:
                    # acknowledge without duplicate execution!
                    for prev in reversed(self._recent_events):
                        if (now - prev.timestamp) <= group_window and prev.status.startswith("executed"):
                            if prev.source != norm_source:
                                status = f"multimodal agreement: confirmed {prev.command}"
                                self._recent_events.append(
                                    FusionEvent(now, norm_source, norm_cmd, conf_value, status)
                                )
                                self._safe_log(norm_source, norm_cmd, conf_value, status)
                                return status

            # Complementary scroll combining: voice "scroll" + gesture direction.
            if norm_cmd == "scroll_pending":
                for prev in reversed(self._recent_events):
                    if (
                        (now - prev.timestamp) <= group_window
                        and prev.command in {"scroll_up", "scroll_down"}
                        and prev.status.startswith("executed")
                    ):
                        status = f"combined with recent {prev.command}"
                        self._safe_log(norm_source, norm_cmd, conf_value, status)
                        return status
                self._pending_scroll_at = now
                self._recent_events.append(
                    FusionEvent(now, norm_source, norm_cmd, conf_value, "awaiting_direction")
                )
                self._safe_log(norm_source, norm_cmd, conf_value, "awaiting scroll direction gesture")
                self._safe_notify("Show an up or down hand gesture to scroll.")
                return "awaiting scroll direction"

            if (
                norm_source in _GESTURE_SOURCES
                and execute_cmd in {"scroll_up", "scroll_down"}
                and self._pending_scroll_at > 0.0
                and (now - self._pending_scroll_at) <= group_window
            ):
                self._pending_scroll_at = 0.0
                multimodal_note = " [multimodal: voice+gesture combined]"

            # Temporal grouping: deduplication, multimodal agreement, and conflict checks.
            if execute_cmd not in _HIGH_PRIORITY_COMMANDS and not multimodal_note.startswith(" [confirmed]"):
                conflicts = _CONFLICT_PAIRS.get(execute_cmd, set())
                for prev in reversed(self._recent_events):
                    age = now - prev.timestamp
                    if age > group_window:
                        break

                    if prev.command == execute_cmd and prev.status.startswith("executed"):
                        if not self._same_modality_group(prev.source, norm_source):
                            status = "deduplicated: multimodal agreement"
                            self._recent_events.append(
                                FusionEvent(now, norm_source, execute_cmd, conf_value, status)
                            )
                            self._safe_log(norm_source, execute_cmd, conf_value, status)
                            return status
                        if age < dedup_window:
                            status = "deduplicated: duplicate event"
                            self._safe_log(norm_source, execute_cmd, conf_value, status)
                            return status

                    if prev.command in conflicts and prev.status.startswith("executed") and age < dedup_window:
                        # Higher confidence from the other modality? Keep deterministic safety:
                        # reject the opposing second command to avoid accidental oscillation.
                        status = f"rejected: conflict with {prev.source} {prev.command}"
                        self._recent_events.append(
                            FusionEvent(now, norm_source, execute_cmd, conf_value, status)
                        )
                        self._safe_log(norm_source, execute_cmd, conf_value, status)
                        return status

            # Complementary pointer+voice click context.
            if (
                norm_source == "voice"
                and execute_cmd in _POINTER_VOICE_COMMANDS
                and self.last_cursor_at > 0.0
                and (now - self.last_cursor_at) <= group_window
            ):
                multimodal_note = " [multimodal: voice+cursor]"

            self.last_command = execute_cmd
            self.last_source = norm_source
            self.last_at = now
            self._recent_events.append(
                FusionEvent(now, norm_source, execute_cmd, conf_value, "executed")
            )

        try:
            result = str(self.executor(execute_cmd))
            if multimodal_note:
                result += multimodal_note
        except Exception as exc:
            result = f"Action failed: {exc}"
            logger.error("Executor error for %s (%s): %s", execute_cmd, norm_source, exc)
            self._safe_log(norm_source, execute_cmd, conf_value, result)
            return result

        self._safe_log(norm_source, execute_cmd, conf_value, result)
        return result
