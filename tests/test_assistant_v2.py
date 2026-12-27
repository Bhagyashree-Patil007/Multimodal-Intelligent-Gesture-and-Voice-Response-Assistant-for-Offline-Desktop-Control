"""Comprehensive V2 unit tests using mocked hardware and temporary databases.

Run with:
    .venv\\Scripts\\python.exe -m unittest discover -s tests -v
"""
from __future__ import annotations

import os
from pathlib import Path
import sqlite3
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import config
from database import Database
from fusion_engine import FusionEngine
from intent_parser import normalize_command, parse_intent
import main


def _make_landmarks(overrides: dict[int, tuple[float, float, float]] | None = None):
    """Build 21 default extended-finger landmarks with optional overrides."""
    coords = [(0.5, 0.9, 0.0)] * 21
    # Thumb
    coords[4] = (0.30, 0.70, 0.0)
    # Index (tip 8 above pip 6)
    coords[6] = (0.40, 0.60, 0.0)
    coords[8] = (0.40, 0.40, 0.0)
    # Middle (tip 12 above pip 10)
    coords[10] = (0.50, 0.60, 0.0)
    coords[12] = (0.50, 0.38, 0.0)
    # Ring (tip 16 above pip 14)
    coords[14] = (0.60, 0.60, 0.0)
    coords[16] = (0.60, 0.42, 0.0)
    # Pinky (tip 20 above pip 18)
    coords[18] = (0.70, 0.62, 0.0)
    coords[20] = (0.70, 0.46, 0.0)
    if overrides:
        for idx, xyz in overrides.items():
            coords[idx] = xyz
    return SimpleNamespace(
        landmark=[SimpleNamespace(x=x, y=y, z=z) for x, y, z in coords]
    )


class ConfigTests(unittest.TestCase):
    def test_env_overrides_and_relative_model_path(self) -> None:
        env = {
            "CAMERA_INDEX": "2",
            "VOSK_MODEL_PATH": "models/custom-vosk-model",
            "GESTURE_CONFIDENCE": "0.85",
            "VOICE_CONFIDENCE": "0.55",
            "PINCH_THRESHOLD": "0.06",
            "GESTURE_STABILITY_FRAMES": "4",
            "LOG_LEVEL": "debug",
        }
        with patch.dict(os.environ, env, clear=False):
            s = config.load_settings()
        self.assertEqual(s.camera_index, 2)
        self.assertEqual(
            s.vosk_model_path,
            (config.PROJECT_ROOT / "models" / "custom-vosk-model").resolve(),
        )
        self.assertAlmostEqual(s.gesture_confidence, 0.85)
        self.assertAlmostEqual(s.voice_confidence, 0.55)
        self.assertAlmostEqual(s.pinch_threshold, 0.06)
        self.assertEqual(s.gesture_stability_frames, 4)
        self.assertEqual(s.log_level, "DEBUG")

    def test_invalid_config_values_raise(self) -> None:
        with patch.dict(os.environ, {"GESTURE_CONFIDENCE": "1.5"}, clear=False):
            with self.assertRaises(ValueError):
                config.load_settings()
        with patch.dict(os.environ, {"PINCH_THRESHOLD": "0"}, clear=False):
            with self.assertRaises(ValueError):
                config.load_settings()
        with patch.dict(os.environ, {"CAMERA_INDEX": "-1"}, clear=False):
            with self.assertRaises(ValueError):
                config.load_settings()
        with patch.dict(os.environ, {"LOG_LEVEL": "NOPE"}, clear=False):
            with self.assertRaises(ValueError):
                config.load_settings()

    def test_validate_vosk_model_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ok, msg = config.validate_vosk_model_dir(root / "missing")
            self.assertFalse(ok)
            self.assertIn("not found", msg.lower())

            incomplete = root / "incomplete"
            incomplete.mkdir()
            (incomplete / "am").mkdir()
            ok, msg = config.validate_vosk_model_dir(incomplete)
            self.assertFalse(ok)
            self.assertIn("missing", msg.lower())

            complete = root / "complete"
            for name in ("am", "conf", "graph"):
                (complete / name).mkdir(parents=True)
            ok, _ = config.validate_vosk_model_dir(complete)
            self.assertTrue(ok)


class IntentParserTests(unittest.TestCase):
    def test_empty_and_noise_rejected(self) -> None:
        for text in ("", "   ", "a", "uh", "hmm", "the"):
            cmd, conf = parse_intent(text)
            self.assertIsNone(cmd, f"Expected None for {text!r}")
            self.assertEqual(conf, 0.0)

    def test_false_positive_regressions(self) -> None:
        self.assertEqual(parse_intent("shutdown computer")[0], "shutdown")
        self.assertEqual(parse_intent("close window")[0], "close_window")
        self.assertEqual(parse_intent("press backspace")[0], "press_backspace")
        self.assertEqual(parse_intent("type scroll down")[0], "type:scroll down")
        self.assertEqual(parse_intent("type hello word")[0], "type:hello word")
        self.assertEqual(
            parse_intent("search for youtube tutorials")[0],
            "search:youtube tutorials",
        )
        self.assertEqual(
            parse_intent("search google for python")[0],
            "search:google for python",
        )
        self.assertEqual(parse_intent("setup")[0], None)
        self.assertEqual(parse_intent("download")[0], None)
        self.assertEqual(parse_intent("background")[0], None)

    def test_core_commands_and_normalization(self) -> None:
        self.assertEqual(parse_intent("open calculator")[0], "open_calculator")
        self.assertEqual(parse_intent("open settings")[0], "open_settings")
        self.assertEqual(parse_intent("exit assistant")[0], "stop_assistant")
        self.assertEqual(parse_intent("take screenshot")[0], "take_screenshot")
        self.assertEqual(parse_intent("screenshot")[0], "take_screenshot")
        self.assertEqual(parse_intent("save document")[0], "shortcut:save")
        self.assertEqual(parse_intent("make it bold")[0], "format:bold")
        self.assertEqual(parse_intent("change font size to 16")[0], "set_font_size:16")
        self.assertEqual(parse_intent("go to insert tab")[0], "tab:insert")
        self.assertEqual(parse_intent("open example.com")[0], "open website:example.com")
        self.assertEqual(normalize_command("screenshot"), "take_screenshot")
        self.assertEqual(normalize_command("type_text:hello"), "type:hello")
        self.assertEqual(normalize_command("ribbon_tab:home"), "tab:home")


class DatabaseTests(unittest.TestCase):
    def test_temp_db_crud_and_thread_safety(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Database(Path(tmp) / "test.db")
            try:
                def worker(prefix: str) -> None:
                    for i in range(15):
                        db.log(prefix, f"cmd_{i}", 0.9, "ok")

                threads = [
                    threading.Thread(target=worker, args=("voice",)),
                    threading.Thread(target=worker, args=("gesture",)),
                ]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join()

                db.log_error("unit_test", "simulated error")
                self.assertEqual(len(db.voice_history(50)), 15)
                self.assertEqual(len(db.gesture_history(50)), 15)
                self.assertEqual(len(db.error_history(10)), 1)

                db.save_calibration(0.052, 1.25, "alice")
                cal = db.calibration("alice")
                self.assertAlmostEqual(cal["pinch"], 0.052)
                self.assertAlmostEqual(cal["sensitivity"], 1.25)

                with self.assertRaises(ValueError):
                    db.save_calibration(0.0, 1.0, "alice")
                with self.assertRaises(ValueError):
                    db.save_calibration(0.05, -2.0, "alice")
            finally:
                db.close()
                db.close()  # Idempotent close.

    def test_existing_project_db_schema_read_only(self) -> None:
        real_db = config.PROJECT_ROOT / "data" / "assistant.db"
        if not real_db.exists():
            self.skipTest("data/assistant.db does not exist")
        conn = sqlite3.connect(f"file:{real_db.as_posix()}?mode=ro", uri=True)
        try:
            tables = {
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
            self.assertIn("history", tables)
            self.assertIn("calibration", tables)
        finally:
            conn.close()


class FusionEngineTests(unittest.TestCase):
    def _make_engine(self):
        clock_val = [100.0]
        executed = []
        notes = []
        db = Database(":memory:")

        def clock():
            return clock_val[0]

        def executor(cmd):
            executed.append(cmd)
            return f"ok:{cmd}"

        engine = FusionEngine(db, notes.append, executor, clock=clock)
        return engine, clock_val, executed, notes, db

    def test_confidence_and_validation(self) -> None:
        engine, _, executed, notes, db = self._make_engine()
        try:
            self.assertEqual(engine.submit("voice", "open_notepad", 0.40), "rejected: low confidence")
            self.assertEqual(engine.submit("gesture", "left_click", 0.65), "rejected: low confidence")
            self.assertEqual(engine.submit("invalid", "left_click", 0.99), "rejected: unsupported source")
            self.assertEqual(engine.submit("voice", "", 0.99), "rejected: empty command")
            self.assertEqual(engine.submit("voice", "help", float("nan")), "rejected: invalid confidence")
            self.assertEqual(executed, [])
            self.assertEqual(len(notes), 2)
        finally:
            db.close()

    def test_dedup_multimodal_agreement_and_conflict(self) -> None:
        engine, clock_val, executed, _, db = self._make_engine()
        try:
            # Same-source duplicate suppressed.
            engine.submit("gesture", "left_click", 0.90)
            clock_val[0] += 0.20
            status = engine.submit("gesture", "left_click", 0.90)
            self.assertEqual(status, "deduplicated: duplicate event")
            self.assertEqual(executed, ["left_click"])

            # Cross-source multimodal agreement suppressed within group window.
            clock_val[0] += 0.50  # Total 0.70s since gesture click (< 1.2s group window)
            status = engine.submit("voice", "click", 0.90)
            self.assertEqual(status, "deduplicated: multimodal agreement")
            self.assertEqual(executed, ["left_click"])

            # Opposing command conflict rejected within dedup window.
            clock_val[0] += 5.0
            engine.submit("voice", "scroll_up", 0.90)
            clock_val[0] += 0.20
            status = engine.submit("gesture", "scroll_down", 0.85)
            self.assertIn("conflict", status)
            self.assertEqual(executed, ["left_click", "scroll_up"])

            # Complementary cursor + voice click annotation.
            clock_val[0] += 5.0
            engine.record_cursor_activity()
            clock_val[0] += 0.30
            status = engine.submit("voice", "left_click", 0.90)
            self.assertIn("[multimodal: voice+cursor]", status)
        finally:
            db.close()

    def test_disruptive_commands_blocked_and_pause_control(self) -> None:
        engine, _, executed, notes, db = self._make_engine()
        try:
            self.assertEqual(engine.submit("voice", "shutdown", 0.95), "blocked: confirmation required")
            self.assertEqual(engine.pending, "shutdown")
            self.assertEqual(engine.submit("voice", "confirm", 0.95), "blocked: safety policy")
            self.assertIsNone(engine.pending)
            self.assertEqual(executed, [])

            engine.submit("voice", "close_window", 0.95)
            self.assertEqual(engine.submit("voice", "cancel", 0.95), "cancelled")
            self.assertIsNone(engine.pending)

            engine.set_paused(True)
            self.assertEqual(engine.submit("voice", "open_notepad", 0.95), "ignored: assistant paused")
            self.assertEqual(executed, [])
            engine.set_paused(False)
            self.assertEqual(engine.submit("voice", "open_notepad", 0.95), "ok:open_notepad")
            self.assertTrue(any("blocked" in n.lower() for n in notes))
        finally:
            db.close()


class MainModuleTests(unittest.TestCase):
    def tearDown(self) -> None:
        main.stop_event.clear()

    def test_open_settings_and_website_sanitizer(self) -> None:
        with patch("assistant.actions.platform.system", return_value="Windows"), patch(
            "assistant.actions.os.startfile", create=True
        ) as mock_startfile:
            self.assertTrue(main.open_application("settings"))
            mock_startfile.assert_called_once_with("ms-settings:")

        self.assertEqual(main._sanitize_website("example.com"), "https://example.com")
        self.assertEqual(main._sanitize_website("github"), "https://github.com")
        self.assertIsNone(main._sanitize_website("javascript:alert(1)"))
        self.assertIsNone(main._sanitize_website("file:///c:/windows/system32"))
        self.assertIsNone(main._sanitize_website("not a domain"))

    def test_exit_assistant_and_repeat_command(self) -> None:
        with patch("main.speak"), patch("main.pyautogui.scroll") as mock_scroll:
            main.handle_command("scroll up")
            self.assertEqual(mock_scroll.call_count, 1)
            main.handle_command("repeat")
            self.assertEqual(mock_scroll.call_count, 2)
            main.handle_command("exit assistant")
            self.assertTrue(main.stop_event.is_set())

    def test_speech_manager_dedup_and_init_failure(self) -> None:
        mgr = main.SpeechManager(rate=175, dedup_seconds=2.0)
        with patch("main.pyttsx3.init", side_effect=RuntimeError("no audio driver")):
            mgr.start()
            self.assertTrue(mgr.say("Hello test"))
            self.assertFalse(mgr.say("hello test"))  # Duplicate suppressed.
            mgr.stop(timeout=1.0)

    def test_gesture_classifier_pinches_and_poses(self) -> None:
        clf = main.RuleBasedGestureClassifier()

        # Open palm -> scroll_up
        open_palm = _make_landmarks()
        self.assertEqual(clf.classify_pose(open_palm)[0], "scroll_up")

        # Fist -> scroll_down
        fist = _make_landmarks({
            8: (0.40, 0.75, 0.0),
            12: (0.50, 0.75, 0.0),
            16: (0.60, 0.75, 0.0),
            20: (0.70, 0.75, 0.0),
        })
        self.assertEqual(clf.classify_pose(fist)[0], "scroll_down")

        # Peace -> pause_media
        peace = _make_landmarks({
            16: (0.60, 0.75, 0.0),
            20: (0.70, 0.75, 0.0),
        })
        self.assertEqual(clf.classify_pose(peace)[0], "pause_media")

        # Three fingers -> take_screenshot
        three = _make_landmarks({20: (0.70, 0.75, 0.0)})
        self.assertEqual(clf.classify_pose(three)[0], "take_screenshot")

        # Thumb + index pinch -> left_click
        pinch = _make_landmarks({4: (0.40, 0.40, 0.0), 8: (0.41, 0.40, 0.0)})
        pinch_states = clf.classify_pinches(pinch, 0.045)
        self.assertTrue(pinch_states["left_click"][0])
        self.assertGreaterEqual(pinch_states["left_click"][1], 0.78)
        self.assertFalse(pinch_states["right_click"][0])

    def test_voice_worker_missing_model_graceful(self) -> None:
        fake_settings = SimpleNamespace(
            vosk_model_path=Path("/nonexistent/vosk-model-xyz"),
            voice_sample_rate=16000,
        )
        with patch("main.SETTINGS", fake_settings), patch("main.speak") as mock_speak:
            main.voice_worker()
            mock_speak.assert_called_once()
            self.assertIn("gesture control", mock_speak.call_args[0][0].lower())

    def test_vosk_confidence_extraction(self) -> None:
        payload = {
            "text": "open calculator",
            "result": [
                {"word": "open", "conf": 0.90},
                {"word": "calculator", "conf": 0.80},
            ],
        }
        self.assertAlmostEqual(main._extract_vosk_confidence(payload), 0.85)
        self.assertIsNone(main._extract_vosk_confidence({"text": "open"}))

    def test_main_startup_and_shutdown_mocked(self) -> None:
        fake_ctrl = MagicMock()
        with patch("assistant.controller.AssistantController", return_value=fake_ctrl):
            main.main(["--cli"])
            fake_ctrl.run_cli_loop.assert_called_once()


if __name__ == "__main__":
    unittest.main()
