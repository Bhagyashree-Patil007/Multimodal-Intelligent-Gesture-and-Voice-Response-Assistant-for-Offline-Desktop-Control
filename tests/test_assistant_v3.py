"""V3 unit tests covering new gesture profiles, dynamic swipes, wake word,
V3 multimodal fusion combining, desktop actions, ML pipeline, DB migrations,
controller lifecycle, and GUI initialization/shutdown.
"""
from __future__ import annotations

import csv
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from assistant.actions import DesktopActions
from assistant.controller import AssistantController
from assistant.devices import detect_compute_backend
from assistant.gesture import (
    DynamicSwipeDetector,
    RuleBasedGestureClassifier,
    fingers_up,
)
from assistant.ml_pipeline import (
    FEATURE_COUNT,
    load_and_validate_dataset,
    load_trained_gesture_model,
    normalize_landmarks,
)
import config
from database import Database
from fusion_engine import FusionEngine
from intent_parser import parse_intent, strip_wake_word


def _make_landmarks(overrides: dict[int, tuple[float, float, float]] | None = None):
    coords = [(0.5, 0.9, 0.0)] * 21
    coords[2] = (0.42, 0.76, 0.0)
    coords[3] = (0.37, 0.73, 0.0)
    coords[4] = (0.30, 0.70, 0.0)
    coords[17] = (0.68, 0.75, 0.0)
    coords[6] = (0.40, 0.60, 0.0)
    coords[8] = (0.40, 0.40, 0.0)
    coords[10] = (0.50, 0.60, 0.0)
    coords[12] = (0.50, 0.38, 0.0)
    coords[14] = (0.60, 0.60, 0.0)
    coords[16] = (0.60, 0.42, 0.0)
    coords[18] = (0.70, 0.62, 0.0)
    coords[20] = (0.70, 0.46, 0.0)
    if overrides:
        for idx, xyz in overrides.items():
            coords[idx] = xyz
    return SimpleNamespace(
        landmark=[SimpleNamespace(x=x, y=y, z=z) for x, y, z in coords]
    )


class V3IntentAndWakeWordTests(unittest.TestCase):
    def test_wake_word_stripping(self) -> None:
        self.assertEqual(strip_wake_word("hey assistant open chrome", "assistant"), (True, "open chrome"))
        self.assertEqual(strip_wake_word("assistant, volume up", "assistant"), (True, "volume up"))
        self.assertEqual(strip_wake_word("assistant", "assistant"), (True, ""))
        self.assertEqual(strip_wake_word("open calculator", "assistant"), (False, "open calculator"))

    def test_v3_commands_parsed(self) -> None:
        cases = {
            "open chrome": "open_chrome",
            "play music": "play_music",
            "pause music": "pause_music",
            "resume music": "resume_music",
            "switch window": "switch_window",
            "minimize window": "minimize_window",
            "maximize window": "maximize_window",
            "close current window": "close_window",
            "lock computer": "lock_computer",
            "stop listening": "stop_listening",
            "start listening": "start_listening",
            "next slide": "next_slide",
            "previous slide": "prev_slide",
            "scroll": "scroll_pending",
            "gesture mode": "gesture_mode",
            "voice mode": "voice_mode",
            "multimodal mode": "multimodal_mode",
        }
        for phrase, expected in cases.items():
            cmd, conf = parse_intent(phrase)
            self.assertEqual(cmd, expected, f"Failed for {phrase!r}")
            self.assertGreaterEqual(conf, 0.7)


class V3GestureTests(unittest.TestCase):
    def test_profiles_and_pinky_gesture(self) -> None:
        clf = RuleBasedGestureClassifier("presentation")
        open_palm = _make_landmarks()
        self.assertEqual(clf.classify_pose(open_palm)[0], "next_slide")

        clf.set_profile("media")
        self.assertEqual(clf.classify_pose(open_palm)[0], "play_music")

        pinky_only = _make_landmarks({
            8: (0.40, 0.75, 0.0),
            12: (0.50, 0.75, 0.0),
            16: (0.60, 0.75, 0.0),
            20: (0.70, 0.45, 0.0),
        })
        clf.set_profile("default")
        self.assertEqual(clf.classify_pose(pinky_only)[0], "volume_up")
        thumb, idx, mid, ring, pinky = fingers_up(pinky_only)
        self.assertTrue(pinky)
        self.assertFalse(idx or mid or ring)

    def test_dynamic_swipe_detector(self) -> None:
        det = DynamicSwipeDetector(window_sec=0.5, min_distance=0.2, cooldown_sec=0.5)
        self.assertEqual(det.update(0.2, 0.5, 1.0), (None, 0.0))
        self.assertEqual(det.update(0.3, 0.5, 1.05), (None, 0.0))
        self.assertEqual(det.update(0.4, 0.5, 1.10), (None, 0.0))
        swipe, conf = det.update(0.55, 0.5, 1.15)
        self.assertEqual(swipe, "swipe_right")
        self.assertGreaterEqual(conf, 0.76)

        # Reset and test swipe up
        det_up = DynamicSwipeDetector(window_sec=0.5, min_distance=0.2, cooldown_sec=0.5)
        for t, y in ((1.0, 0.8), (1.05, 0.7), (1.10, 0.6)):
            det_up.update(0.5, y, t)
        self.assertEqual(det_up.update(0.5, 0.45, 1.15)[0], "swipe_up")


class V3FusionTests(unittest.TestCase):
    def _make(self):
        t = [100.0]
        executed = []
        notes = []
        db = Database(":memory:")
        engine = FusionEngine(
            db,
            notes.append,
            lambda c: (executed.append(c) or f"ok:{c}"),
            clock=lambda: t[0],
        )
        return engine, t, executed, notes, db

    def test_scroll_voice_plus_gesture_combines(self) -> None:
        engine, t, executed, _, db = self._make()
        try:
            self.assertEqual(engine.submit("voice", "scroll", 0.90), "awaiting scroll direction")
            t[0] += 0.4
            res = engine.submit("dynamic_gesture", "swipe_up", 0.88)
            self.assertIn("voice+gesture combined", res)
            self.assertEqual(executed, ["scroll_up"])

            # A rejected low-confidence scroll must NOT satisfy a subsequent "scroll" prompt.
            t[0] += 5.0
            self.assertEqual(engine.submit("gesture", "scroll_up", 0.30), "rejected: low confidence")
            t[0] += 0.2
            self.assertEqual(engine.submit("voice", "scroll", 0.90), "awaiting scroll direction")
        finally:
            db.close()

    def test_command_followed_by_confirm_gesture_no_duplicate(self) -> None:
        engine, t, executed, _, db = self._make()
        try:
            engine.submit("voice", "open_chrome", 0.92)
            t[0] += 0.4
            res = engine.submit("gesture", "confirm", 0.88)
            self.assertIn("multimodal agreement: confirmed open_chrome", res)
            self.assertEqual(executed, ["open_chrome"])
        finally:
            db.close()

    def test_close_window_confirm_executes_when_confirmed(self) -> None:
        engine, t, executed, _, db = self._make()
        try:
            self.assertEqual(engine.submit("voice", "close_window", 0.92), "confirmation required")
            self.assertEqual(executed, [])
            t[0] += 0.5
            res = engine.submit("gesture", "confirm", 0.90)
            self.assertIn("[confirmed]", res)
            self.assertEqual(executed, ["close_window"])
        finally:
            db.close()

    def test_mode_filtering(self) -> None:
        engine, _, executed, _, db = self._make()
        try:
            engine.set_mode("voice_only")
            self.assertIn("disabled", engine.submit("gesture", "left_click", 0.95))
            self.assertEqual(engine.submit("voice", "open_chrome", 0.95), "ok:open_chrome")
            engine.set_mode("gesture_only")
            self.assertIn("disabled", engine.submit("voice", "open_notepad", 0.95))
            self.assertEqual(engine.submit("gesture", "left_click", 0.95), "ok:left_click")
            self.assertEqual(executed, ["open_chrome", "left_click"])
        finally:
            db.close()


class V3ActionsTests(unittest.TestCase):
    def test_window_media_presentation_and_drag_actions(self) -> None:
        spoken = []
        stopped = []
        listening_states = []
        modes = []
        actions = DesktopActions(
            speak=spoken.append,
            on_stop=lambda: stopped.append(True),
            on_emergency_stop=lambda m: stopped.append(m),
            on_mode_change=modes.append,
            on_listening_toggle=listening_states.append,
        )
        with patch("assistant.actions.pyautogui.hotkey") as mock_hk, patch(
            "assistant.actions.pyautogui.press"
        ) as mock_press, patch("assistant.actions.pyautogui.mouseDown") as mock_down, patch(
            "assistant.actions.pyautogui.mouseUp"
        ) as mock_up:
            self.assertEqual(actions.execute("switch_window"), "Switched window")
            mock_hk.assert_any_call("alt", "tab")
            self.assertEqual(actions.execute("minimize_window"), "Minimized window")
            self.assertEqual(actions.execute("maximize_window"), "Maximized window")
            self.assertEqual(actions.execute("next_slide"), "Next slide")
            mock_press.assert_any_call("right")
            self.assertEqual(actions.execute("play_music"), "Media command: play_music")
            mock_press.assert_any_call("playpause")
            self.assertEqual(actions.execute("stop_listening"), "Voice listening paused")
            self.assertEqual(listening_states, [False])
            self.assertEqual(actions.execute("voice_mode"), "Mode changed: voice_only")
            self.assertEqual(modes, ["voice_only"])

            actions.set_drag_state(True)
            self.assertTrue(actions.is_dragging)
            mock_down.assert_called_once()
            actions.release_inputs()
            self.assertFalse(actions.is_dragging)
            mock_up.assert_called_once()

    def test_release_drag_failsafe_does_not_recurse(self) -> None:
        import pyautogui

        estop_calls = []
        actions = DesktopActions(
            speak=lambda _m: None,
            on_stop=lambda: None,
            on_emergency_stop=estop_calls.append,
        )
        with patch("assistant.actions.pyautogui.mouseDown"), patch(
            "assistant.actions.pyautogui.mouseUp",
            side_effect=pyautogui.FailSafeException("corner"),
        ):
            actions.set_drag_state(True)
            actions.set_drag_state(False)
            self.assertFalse(actions.is_dragging)
            self.assertEqual(estop_calls, [])


class V3MLAndDBTests(unittest.TestCase):
    def test_dataset_validation_and_missing_model(self) -> None:
        lm = _make_landmarks()
        vec = normalize_landmarks(lm.landmark)
        self.assertEqual(len(vec), FEATURE_COUNT)

        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "ds.csv"
            with csv_path.open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["label"] + [f"v{i}" for i in range(FEATURE_COUNT)])
                for i in range(6):
                    w.writerow(["open_palm"] + vec)
                    w.writerow(["fist"] + vec)
                # Invalid row to test skipping
                w.writerow(["bad"] + ["nan"] * FEATURE_COUNT)

            summary = load_and_validate_dataset(csv_path)
            self.assertEqual(summary.total_samples, 12)
            self.assertEqual(summary.skipped_rows, 1)
            self.assertEqual(summary.class_counts, {"fist": 6, "open_palm": 6})

            self.assertIsNone(load_trained_gesture_model(Path(tmp) / "does_not_exist.joblib"))

    def test_db_additive_settings_search_and_backup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "v3_test.db"
            db = Database(db_path)
            try:
                self.assertEqual(db.schema_version(), 2)
                db.set_setting("gui_theme", "light")
                self.assertEqual(db.get_setting("gui_theme"), "light")
                db.log("voice", "open_chrome", 0.91, "Opened Chrome")
                db.log("gesture", "left_click", 0.88, "Left click")
                self.assertEqual(len(db.search_history(query="chrome")), 1)
                self.assertEqual(db.stats()["voice"], 1)
                self.assertEqual(db.stats()["gesture"], 1)
                backup = db.backup_database(Path(tmp) / "backup.db")
                self.assertIsNotNone(backup)
                self.assertTrue(backup.exists())
            finally:
                db.close()

    def test_compute_backend_report(self) -> None:
        report = detect_compute_backend()
        self.assertIn(report.backend, {"CPU", "CUDA"})
        self.assertTrue(len(report.summary) > 0)


class V3ControllerAndGUITests(unittest.TestCase):
    def test_controller_lifecycle_mocked(self) -> None:
        db = Database(":memory:")
        ctrl = AssistantController(db=db)
        try:
            with patch.object(ctrl.voice, "run", return_value=True), patch.object(
                ctrl.gesture, "run", return_value=True
            ), patch.object(ctrl.speech, "start"), patch.object(ctrl.speech, "stop"):
                ctrl.start()
                self.assertTrue(ctrl.is_running())
                ctrl.pause()
                self.assertTrue(ctrl.fusion.paused)
                ctrl.resume()
                self.assertFalse(ctrl.fusion.paused)
                ctrl.set_listening(False)
                self.assertFalse(ctrl.voice.listening_enabled)
                ctrl.stop()
                self.assertFalse(ctrl.is_running())
        finally:
            ctrl.shutdown()
            db.close()

    def test_gui_init_theme_switch_and_clean_exit(self) -> None:
        from assistant.gui import AssistantGUI

        db = Database(":memory:")
        ctrl = AssistantController(db=db)
        try:
            gui = AssistantGUI(ctrl)
            for page_key in ("dashboard", "camera", "voice", "history", "settings"):
                gui._show_page(page_key)
                self.assertEqual(gui._active_page, page_key)
            gui._apply_theme("light")
            self.assertEqual(gui.theme_name, "light")
            gui._apply_theme("dark")
            self.assertEqual(gui.theme_name, "dark")
            gui.root.update_idletasks()
            gui.on_exit()
        finally:
            ctrl.shutdown()
            db.close()

    def test_saved_empty_mic_overrides_env_default(self) -> None:
        from types import SimpleNamespace

        db = Database(":memory:")
        db.set_setting("microphone_index", "")
        fake_settings = SimpleNamespace(
            camera_index=0,
            vosk_model_path=config.SETTINGS.vosk_model_path,
            pinch_threshold=0.045,
            voice_confidence=0.62,
            gesture_confidence=0.70,
            cursor_smoothing=0.28,
            gesture_cooldown=0.55,
            gesture_stability_frames=3,
            voice_sample_rate=16000,
            fusion_dedup_window=0.65,
            fusion_group_window=1.20,
            tts_rate=175,
            log_level="INFO",
            microphone_index=2,
            wake_word="assistant",
            wake_word_enabled=False,
            gesture_profile="default",
            dynamic_gesture_enabled=True,
            gesture_model_path=config.SETTINGS.gesture_model_path,
            gesture_enabled=True,
            voice_enabled=True,
            tts_enabled=False,
            gui_theme="dark",
            interaction_mode="multimodal",
            confirm_destructive=True,
        )
        ctrl = AssistantController(settings=fake_settings, db=db)
        try:
            self.assertIsNone(ctrl.get_preferences()["microphone_index"])
            self.assertIsNone(ctrl.voice.microphone_index)
            ctrl.apply_preferences({"gesture_confidence": 0.55}, persist=False)
            self.assertAlmostEqual(ctrl.gesture.gesture_confidence, 0.55)
        finally:
            ctrl.shutdown()
            db.close()


if __name__ == "__main__":
    unittest.main()
