"""Advanced MediaPipe gesture tracking: static, dynamic, drag-and-drop & profiles.

Supports:
- 21-landmark smoothing (EMA) and hand-loss recovery
- Rule-based static gestures & edge-triggered pinches (left, right, double click)
- Drag-and-drop on sustained thumb+index pinch hold
- Velocity-based dynamic swipe gestures (left, right, up, down)
- Configurable profiles (default, presentation, media, accessibility)
- Optional trained scikit-learn classifier with rule-based fallback
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import logging
import platform
import threading
import time
from typing import Callable

import cv2
import mediapipe as mp
import pyautogui

from assistant.ml_pipeline import TrainedGestureModel, load_trained_gesture_model
from config import SETTINGS, Settings

logger = logging.getLogger("assistant.gesture")

_MAX_CONSECUTIVE_FRAME_FAILS = 15
_DRAG_HOLD_SECONDS = 0.45
_SWIPE_WINDOW_SEC = 0.45
_SWIPE_MIN_DISTANCE = 0.22
_SWIPE_COOLDOWN_SEC = 0.90

# Maps (profile, gesture_name) -> canonical command.
GESTURE_PROFILES: dict[str, dict[str, str]] = {
    "default": {
        "open_palm": "scroll_up",
        "fist": "scroll_down",
        "peace": "pause_media",
        "three_fingers": "take_screenshot",
        "pinky_up": "volume_up",
        "swipe_left": "go_back",
        "swipe_right": "go_forward",
        "swipe_up": "scroll_up",
        "swipe_down": "scroll_down",
    },
    "presentation": {
        "open_palm": "next_slide",
        "fist": "prev_slide",
        "peace": "start_presentation",
        "three_fingers": "end_presentation",
        "pinky_up": "take_screenshot",
        "swipe_left": "prev_slide",
        "swipe_right": "next_slide",
        "swipe_up": "volume_up",
        "swipe_down": "volume_down",
    },
    "media": {
        "open_palm": "play_music",
        "fist": "pause_music",
        "peace": "mute",
        "three_fingers": "next_track",
        "pinky_up": "prev_track",
        "swipe_left": "prev_track",
        "swipe_right": "next_track",
        "swipe_up": "volume_up",
        "swipe_down": "volume_down",
    },
    "accessibility": {
        "open_palm": "scroll_up",
        "fist": "scroll_down",
        "peace": "confirm",
        "three_fingers": "switch_window",
        "pinky_up": "minimize_window",
        "swipe_left": "go_back",
        "swipe_right": "go_forward",
        "swipe_up": "scroll_up",
        "swipe_down": "scroll_down",
    },
}


def fingers_up(hand_landmarks) -> tuple[bool, bool, bool, bool, bool]:
    """Estimate whether each finger is extended (thumb, index, middle, ring, pinky)."""
    lm = hand_landmarks.landmark
    thumb = abs(lm[4].x - lm[2].x) > 0.055 and abs(lm[4].x - lm[17].x) > abs(lm[3].x - lm[17].x)
    index = lm[8].y < lm[6].y
    middle = lm[12].y < lm[10].y
    ring = lm[16].y < lm[14].y
    pinky = lm[20].y < lm[18].y
    return (thumb, index, middle, ring, pinky)


def _landmark_distance(a, b) -> float:
    return ((a.x - b.x) ** 2 + (a.y - b.y) ** 2) ** 0.5


@dataclass(frozen=True)
class GestureSnapshot:
    running: bool
    camera_ok: bool
    hand_detected: bool
    gesture: str
    confidence: float
    cursor_state: str
    profile: str
    model_source: str
    fps: float


class DynamicSwipeDetector:
    """Velocity/displacement detector for left, right, up, and down hand swipes."""

    def __init__(
        self,
        window_sec: float = _SWIPE_WINDOW_SEC,
        min_distance: float = _SWIPE_MIN_DISTANCE,
        cooldown_sec: float = _SWIPE_COOLDOWN_SEC,
    ) -> None:
        self._window_sec = float(window_sec)
        self._min_distance = float(min_distance)
        self._cooldown_sec = float(cooldown_sec)
        self._points: deque[tuple[float, float, float]] = deque(maxlen=24)
        self._last_swipe_at = 0.0

    def reset(self) -> None:
        self._points.clear()

    def update(self, x: float, y: float, now: float) -> tuple[str | None, float]:
        self._points.append((now, float(x), float(y)))
        while self._points and (now - self._points[0][0]) > self._window_sec:
            self._points.popleft()

        if len(self._points) < 4 or (now - self._last_swipe_at) < self._cooldown_sec:
            return None, 0.0

        t0, x0, y0 = self._points[0]
        dt = now - t0
        if dt < 0.08:
            return None, 0.0

        dx = x - x0
        dy = y - y0
        abs_x = abs(dx)
        abs_y = abs(dy)

        if abs_x < self._min_distance and abs_y < self._min_distance:
            return None, 0.0

        # Require a clear dominant axis so diagonal hand jitter is ignored.
        if abs_x > abs_y * 1.35 and abs_x >= self._min_distance:
            gesture = "swipe_right" if dx > 0 else "swipe_left"
            strength = min(1.0, abs_x / (self._min_distance * 1.8))
        elif abs_y > abs_x * 1.35 and abs_y >= self._min_distance:
            gesture = "swipe_down" if dy > 0 else "swipe_up"
            strength = min(1.0, abs_y / (self._min_distance * 1.8))
        else:
            return None, 0.0

        self._last_swipe_at = now
        self._points.clear()
        return gesture, round(0.76 + 0.18 * strength, 3)


class RuleBasedGestureClassifier:
    """Modular rule-based static gesture classifier over 21 MediaPipe landmarks.

    Designed with a clean interface so trained ML models can be used seamlessly
    with rule-based fallback.
    """

    def __init__(self, profile: str = "default") -> None:
        self.profile = profile if profile in GESTURE_PROFILES else "default"

    def set_profile(self, profile: str) -> None:
        if profile in GESTURE_PROFILES:
            self.profile = profile

    def classify_pinches(
        self, hand_landmarks, pinch_threshold: float
    ) -> dict[str, tuple[bool, float]]:
        lm = hand_landmarks.landmark
        thumb = lm[4]
        targets = {
            "left_click": lm[8],     # thumb + index
            "right_click": lm[12],   # thumb + middle
            "double_click": lm[16],  # thumb + ring
        }
        results: dict[str, tuple[bool, float]] = {}
        for command, tip in targets.items():
            dist = _landmark_distance(thumb, tip)
            active = dist < pinch_threshold
            if active:
                closeness = max(
                    0.0, min(1.0, (pinch_threshold - dist) / max(pinch_threshold, 1e-6))
                )
                conf = round(0.78 + 0.18 * closeness, 3)
            else:
                conf = 0.0
            results[command] = (active, conf)
        return results

    def classify_pose_name(self, hand_landmarks) -> tuple[str | None, float]:
        """Return raw static pose label and rule-based confidence."""
        _, idx_up, mid_up, ring_up, pinky_up = fingers_up(hand_landmarks)
        pose = (idx_up, mid_up, ring_up, pinky_up)
        if pose == (True, True, True, True):
            return "open_palm", 0.85
        if pose == (False, False, False, False):
            return "fist", 0.85
        if pose == (True, True, False, False):
            return "peace", 0.86
        if pose == (True, True, True, False):
            return "three_fingers", 0.84
        if pose == (False, False, False, True):
            return "pinky_up", 0.82
        return None, 0.0

    def map_gesture(self, gesture_name: str | None) -> str | None:
        if not gesture_name:
            return None
        profile_map = GESTURE_PROFILES.get(self.profile, GESTURE_PROFILES["default"])
        return profile_map.get(gesture_name, gesture_name)

    def classify_pose(self, hand_landmarks) -> tuple[str | None, float]:
        """Classify static pose into a profile-mapped canonical command."""
        pose_name, conf = self.classify_pose_name(hand_landmarks)
        if pose_name is None:
            return None, 0.0
        return self.map_gesture(pose_name), conf


class GestureEngine:
    """Thread-safe webcam hand-tracking and gesture engine for CLI or GUI."""

    def __init__(
        self,
        *,
        on_gesture: Callable[[str, str, float], None],
        on_cursor_activity: Callable[[], None] | None = None,
        on_drag: Callable[[bool], None] | None = None,
        on_emergency_stop: Callable[[str], None] | None = None,
        on_frame: Callable[[object, GestureSnapshot], None] | None = None,
        on_status: Callable[[str], None] | None = None,
        on_error: Callable[[str, Exception | str], None] | None = None,
        is_paused: Callable[[], bool] | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or SETTINGS
        self._on_gesture = on_gesture
        self._on_cursor_activity = on_cursor_activity
        self._on_drag = on_drag
        self._on_emergency_stop = on_emergency_stop
        self._on_frame = on_frame
        self._on_status = on_status
        self._on_error = on_error
        self._is_paused = is_paused or (lambda: False)

        self._lock = threading.Lock()
        self.camera_index = int(self.settings.camera_index)
        self.pinch_threshold = float(self.settings.pinch_threshold)
        self.cursor_smoothing = float(self.settings.cursor_smoothing)
        self.gesture_confidence = float(self.settings.gesture_confidence)
        self.dynamic_enabled = bool(self.settings.dynamic_gesture_enabled)
        self.classifier = RuleBasedGestureClassifier(self.settings.gesture_profile)
        self.ml_model: TrainedGestureModel | None = load_trained_gesture_model(
            self.settings.gesture_model_path
        )
        self.swipe_detector = DynamicSwipeDetector()
        self.model_source = "ML+RuleFallback" if self.ml_model is not None else "Rule-based"

    def configure(
        self,
        *,
        camera_index: int | None = None,
        pinch_threshold: float | None = None,
        cursor_smoothing: float | None = None,
        gesture_confidence: float | None = None,
        profile: str | None = None,
        dynamic_enabled: bool | None = None,
    ) -> None:
        with self._lock:
            if camera_index is not None and int(camera_index) >= 0:
                self.camera_index = int(camera_index)
            if pinch_threshold is not None and 0.0 < float(pinch_threshold) <= 1.0:
                self.pinch_threshold = float(pinch_threshold)
            if cursor_smoothing is not None and 0.05 <= float(cursor_smoothing) <= 1.0:
                self.cursor_smoothing = float(cursor_smoothing)
            if gesture_confidence is not None and 0.0 <= float(gesture_confidence) <= 1.0:
                self.gesture_confidence = float(gesture_confidence)
            if profile is not None:
                self.classifier.set_profile(profile)
            if dynamic_enabled is not None:
                self.dynamic_enabled = bool(dynamic_enabled)

    def _open_camera(self, camera_index: int):
        backend = cv2.CAP_DSHOW if platform.system() == "Windows" else 0
        camera = cv2.VideoCapture(camera_index, backend)
        if not camera.isOpened():
            camera.release()
            camera = cv2.VideoCapture(camera_index)
        return camera

    def _notify_status(self, message: str) -> None:
        if self._on_status is not None:
            try:
                self._on_status(message)
            except Exception:
                pass

    def _notify_error(self, context: str, exc: Exception | str) -> None:
        logger.error("%s: %s", context, exc)
        if self._on_error is not None:
            try:
                self._on_error(context, exc)
            except Exception:
                pass

    def run(self, stop_event: threading.Event, *, show_cv_window: bool = False) -> bool:
        """Run webcam gesture loop until stop_event is set.

        Returns True if camera started and ran normally, False otherwise.
        """
        with self._lock:
            cam_index = self.camera_index

        try:
            camera = self._open_camera(cam_index)
            if not camera.isOpened():
                camera.release()
                self._notify_status(
                    f"Webcam index {cam_index} unavailable. Voice-only mode can continue."
                )
                return False
        except Exception as exc:
            self._notify_error("camera_open", exc)
            return False

        mp_hands = mp.solutions.hands
        mp_draw = mp.solutions.drawing_utils
        screen_w, screen_h = pyautogui.size()
        smooth_x: float | None = None
        smooth_y: float | None = None
        smoothed_landmarks: list[tuple[float, float]] | None = None
        cooldown = float(self.settings.gesture_cooldown)
        stability_needed = int(self.settings.gesture_stability_frames)

        was_pinches = {"left_click": False, "right_click": False, "double_click": False}
        index_pinch_started_at: float | None = None
        dragging_active = False
        last_pose_emitted: str | None = None
        candidate_pose: str | None = None
        candidate_frames = 0
        last_gesture_at = 0.0
        consecutive_failures = 0
        last_frame_time = time.monotonic()
        fps = 0.0

        try:
            with mp_hands.Hands(
                static_image_mode=False,
                max_num_hands=1,
                model_complexity=0,
                min_detection_confidence=0.65,
                min_tracking_confidence=0.60,
            ) as hands:
                logger.info(
                    "GestureEngine started on CPU (camera=%d, profile=%s, model=%s).",
                    cam_index,
                    self.classifier.profile,
                    self.model_source,
                )
                self._notify_status("Gesture control ready.")

                while not stop_event.is_set():
                    ok, frame = camera.read()
                    if not ok:
                        consecutive_failures += 1
                        if consecutive_failures >= _MAX_CONSECUTIVE_FRAME_FAILS:
                            self._notify_status("Webcam feed lost.")
                            break
                        time.sleep(0.05)
                        continue
                    consecutive_failures = 0

                    now_mono = time.monotonic()
                    dt = max(1e-4, now_mono - last_frame_time)
                    last_frame_time = now_mono
                    fps = fps * 0.85 + (1.0 / dt) * 0.15

                    with self._lock:
                        pinch_threshold = self.pinch_threshold
                        smoothing = self.cursor_smoothing
                        ml_conf_threshold = self.gesture_confidence
                        dynamic_enabled = self.dynamic_enabled
                        active_profile = self.classifier.profile

                    frame = cv2.flip(frame, 1)
                    h, w = frame.shape[:2]
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    results = hands.process(rgb)

                    paused = bool(self._is_paused())
                    if paused:
                        if dragging_active and self._on_drag is not None:
                            self._on_drag(False)
                        dragging_active = False
                        index_pinch_started_at = None
                        candidate_pose = None
                        candidate_frames = 0
                        self.swipe_detector.reset()
                    hand_detected = bool(results.multi_hand_landmarks)
                    gesture_label = "PAUSED" if paused else "Show one hand"
                    gesture_conf = 0.0
                    cursor_state = "Paused" if paused else "Idle"

                    if hand_detected:
                        hand = results.multi_hand_landmarks[0]
                        mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)
                        lm = hand.landmark

                        # Smooth index fingertip for jitter-free cursor movement.
                        if smoothed_landmarks is None:
                            smoothed_landmarks = [(p.x, p.y) for p in lm]
                        else:
                            alpha = min(1.0, max(0.08, smoothing))
                            smoothed_landmarks = [
                                (
                                    px + (p.x - px) * alpha,
                                    py + (p.y - py) * alpha,
                                )
                                for (px, py), p in zip(smoothed_landmarks, lm)
                            ]

                        ix_raw, iy_raw = smoothed_landmarks[8]
                        ix = min(max(ix_raw, 0.08), 0.92)
                        iy = min(max(iy_raw, 0.08), 0.92)
                        target_x = (ix - 0.08) / 0.84 * screen_w
                        target_y = (iy - 0.08) / 0.84 * screen_h

                        if smooth_x is None or smooth_y is None:
                            smooth_x, smooth_y = target_x, target_y
                        else:
                            smooth_x += (target_x - smooth_x) * smoothing
                            smooth_y += (target_y - smooth_y) * smoothing

                        if not paused:
                            try:
                                pyautogui.moveTo(int(smooth_x), int(smooth_y), duration=0)
                                cursor_state = "Dragging" if dragging_active else f"Moving ({int(smooth_x)}, {int(smooth_y)})"
                                if self._on_cursor_activity is not None:
                                    self._on_cursor_activity()
                            except pyautogui.FailSafeException:
                                if dragging_active and self._on_drag is not None:
                                    self._on_drag(False)
                                dragging_active = False
                                if self._on_emergency_stop is not None:
                                    self._on_emergency_stop("Emergency stop activated.")
                                break

                        now = time.time()
                        pinch_states = self.classifier.classify_pinches(hand, pinch_threshold)
                        idx_pinch, idx_conf = pinch_states["left_click"]
                        any_pinching = any(active for active, _ in pinch_states.values())

                        # Sustained index pinch triggers drag-and-drop.
                        if not paused:
                            if idx_pinch:
                                if index_pinch_started_at is None:
                                    index_pinch_started_at = now
                                elif (now - index_pinch_started_at) >= _DRAG_HOLD_SECONDS and not dragging_active:
                                    if self._on_drag is not None:
                                        self._on_drag(True)
                                    dragging_active = True
                                    gesture_label = "DRAG"
                                    gesture_conf = idx_conf
                                    cursor_state = "Dragging"
                            else:
                                if dragging_active and self._on_drag is not None:
                                    self._on_drag(False)
                                dragging_active = False
                                index_pinch_started_at = None

                            # Edge-triggered clicks (avoid duplicating when dragging).
                            if not dragging_active and (now - last_gesture_at) > cooldown:
                                for cmd, (active, conf) in pinch_states.items():
                                    if active and not was_pinches[cmd]:
                                        self._on_gesture("gesture", cmd, conf)
                                        gesture_label = cmd.replace("_", " ").upper()
                                        gesture_conf = conf
                                        last_gesture_at = now
                                        break

                        for cmd, (active, _) in pinch_states.items():
                            was_pinches[cmd] = active

                        # Dynamic swipe gestures (palm center landmark 9).
                        if dynamic_enabled and not any_pinching and not dragging_active and not paused:
                            palm_x, palm_y = smoothed_landmarks[9]
                            swipe_name, swipe_conf = self.swipe_detector.update(
                                palm_x, palm_y, now
                            )
                            if swipe_name is not None:
                                mapped = self.classifier.map_gesture(swipe_name)
                                if mapped:
                                    self._on_gesture("dynamic_gesture", mapped, swipe_conf)
                                    gesture_label = f"{swipe_name} -> {mapped}"
                                    gesture_conf = swipe_conf
                                    last_gesture_at = now
                        else:
                            self.swipe_detector.reset()

                        # Static pose classification (optional ML model -> rule fallback).
                        if not any_pinching and not dragging_active and not paused:
                            pose_cmd: str | None = None
                            pose_conf = 0.0
                            if self.ml_model is not None:
                                pred_label, pred_conf = self.ml_model.predict(hand)
                                if pred_label and pred_conf >= ml_conf_threshold:
                                    pose_cmd = self.classifier.map_gesture(pred_label)
                                    pose_conf = pred_conf
                            if pose_cmd is None:
                                pose_cmd, pose_conf = self.classifier.classify_pose(hand)

                            if pose_cmd is None:
                                candidate_pose = None
                                candidate_frames = 0
                                last_pose_emitted = None
                            else:
                                gesture_label = pose_cmd.replace("_", " ").upper()
                                gesture_conf = pose_conf
                                if pose_cmd == candidate_pose:
                                    candidate_frames += 1
                                else:
                                    candidate_pose = pose_cmd
                                    candidate_frames = 1

                                if (
                                    candidate_frames >= stability_needed
                                    and pose_cmd != last_pose_emitted
                                    and (now - last_gesture_at) > cooldown
                                ):
                                    self._on_gesture("gesture", pose_cmd, pose_conf)
                                    last_gesture_at = now
                                    last_pose_emitted = pose_cmd
                        elif any_pinching:
                            candidate_pose = None
                            candidate_frames = 0
                    else:
                        # Full hand-loss recovery.
                        smooth_x = None
                        smooth_y = None
                        smoothed_landmarks = None
                        was_pinches = {k: False for k in was_pinches}
                        index_pinch_started_at = None
                        if dragging_active and self._on_drag is not None:
                            self._on_drag(False)
                        dragging_active = False
                        candidate_pose = None
                        candidate_frames = 0
                        last_pose_emitted = None
                        self.swipe_detector.reset()

                    # Overlay on frame for both GUI preview and OpenCV window.
                    cv2.rectangle(frame, (8, 8), (min(w - 8, 520), 78), (20, 24, 34), -1)
                    cv2.putText(
                        frame,
                        f"Profile: {active_profile} | FPS: {fps:.0f}",
                        (18, 32),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (230, 236, 245),
                        1,
                    )
                    overlay_color = (0, 200, 255) if paused else (95, 240, 140)
                    cv2.putText(
                        frame,
                        f"{gesture_label}" + (f" ({gesture_conf:.2f})" if gesture_conf > 0 else ""),
                        (18, 62),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.58,
                        overlay_color,
                        2,
                    )

                    if self._on_frame is not None:
                        snap = GestureSnapshot(
                            running=True,
                            camera_ok=True,
                            hand_detected=hand_detected,
                            gesture=gesture_label,
                            confidence=gesture_conf,
                            cursor_state=cursor_state,
                            profile=active_profile,
                            model_source=self.model_source,
                            fps=fps,
                        )
                        try:
                            self._on_frame(frame, snap)
                        except Exception:
                            pass

                    if show_cv_window:
                        cv2.imshow("Gesture Control - Q quit | P pause | Esc stop", frame)
                        key = cv2.waitKey(1) & 0xFF
                        if key == ord("q"):
                            stop_event.set()
                            break
                        if key == 27 and self._on_emergency_stop is not None:
                            self._on_emergency_stop("Emergency stop activated via Escape key.")
                            break
        except AttributeError as exc:
            self._notify_error("mediapipe_api", exc)
            return False
        except Exception as exc:
            self._notify_error("gesture_worker", exc)
            return False
        finally:
            if dragging_active and self._on_drag is not None:
                self._on_drag(False)
            camera.release()
            if show_cv_window:
                cv2.destroyAllWindows()

        return True
