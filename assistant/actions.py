"""Centralized, allowlisted desktop automation with PyAutoGUI fail-safe protection."""
from __future__ import annotations

import ctypes
import datetime
import logging
import os
from pathlib import Path
import platform
import re
import subprocess
import threading
import time
from typing import Callable
import urllib.parse
import webbrowser

import pyautogui

from intent_parser import normalize_command

logger = logging.getLogger("assistant.actions")

pyautogui.FAILSAFE = True  # Move cursor to top-left corner to abort actions.
pyautogui.PAUSE = 0.06

_WINDOWS_APPS: dict[str, list[str] | str] = {
    "notepad": ["notepad.exe"],
    "calculator": ["calc.exe"],
    "paint": ["mspaint.exe"],
    "file explorer": ["explorer.exe"],
    "explorer": ["explorer.exe"],
    "chrome": ["cmd.exe", "/c", "start", "", "chrome"],
    "word": ["cmd.exe", "/c", "start", "", "winword"],
    "excel": ["cmd.exe", "/c", "start", "", "excel"],
    "powerpoint": ["cmd.exe", "/c", "start", "", "powerpnt"],
    "task manager": ["taskmgr.exe"],
    "settings": "ms-settings:",
}

_KNOWN_WEBSITES: dict[str, str] = {
    "open_chatgpt": "https://chatgpt.com",
    "open_wikipedia": "https://www.wikipedia.org",
    "open_maps": "https://maps.google.com",
    "open_youtube": "https://www.youtube.com",
    "open_browser": "https://www.google.com",
    "open_gmail": "https://mail.google.com",
    "open_github": "https://github.com",
}

_RIBBON_TAB_KEYS: dict[str, str] = {
    "home": "h",
    "insert": "n",
    "page layout": "p",
    "layout": "p",
    "references": "s",
    "mailings": "m",
    "review": "r",
    "view": "w",
    "design": "g",
    "formulas": "m",
    "formula": "m",
    "data": "a",
    "draw": "j",
    "help": "y",
}

_SHORTCUT_KEYS: dict[str, tuple[str, ...]] = {
    "select_all": ("ctrl", "a"),
    "save": ("ctrl", "s"),
    "undo": ("ctrl", "z"),
    "redo": ("ctrl", "y"),
    "copy": ("ctrl", "c"),
    "paste": ("ctrl", "v"),
    "cut": ("ctrl", "x"),
    "beginning": ("ctrl", "home"),
    "end": ("ctrl", "end"),
    "font_up": ("ctrl", "shift", ">"),
    "font_down": ("ctrl", "shift", "<"),
    "align_center": ("ctrl", "e"),
    "align_left": ("ctrl", "l"),
    "align_right": ("ctrl", "r"),
    "justify": ("ctrl", "j"),
}

_NON_REPEATABLE_COMMANDS = {
    "repeat",
    "stop_assistant",
    "stop_listening",
    "start_listening",
    "pause_assistant",
    "resume_assistant",
    "cancel",
    "confirm",
    "close_window",
    "lock_computer",
    "shutdown",
}

_DOMAIN_PATTERN = re.compile(
    r"^(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}(?:/[^\s]*)?$"
)


def sanitize_website(site: str) -> str | None:
    """Validate and normalize a domain string into a safe https URL."""
    candidate = str(site or "").strip().lower()
    if not candidate:
        return None
    if candidate.startswith(("http://", "https://")):
        parsed = urllib.parse.urlparse(candidate)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            return None
        host_and_path = parsed.netloc + (parsed.path or "")
    else:
        if ":" in candidate:
            return None
        host_and_path = candidate if "." in candidate else f"{candidate}.com"
    if not _DOMAIN_PATTERN.fullmatch(host_and_path):
        return None
    return "https://" + host_and_path


def open_application(name: str) -> bool:
    """Launch an allowlisted Windows application; return False if unavailable."""
    system = platform.system().lower()
    key = str(name or "").strip().lower()
    target = _WINDOWS_APPS.get(key)
    if target is None:
        return False
    if system != "windows":
        logger.info("Application launch '%s' is only supported on Windows.", key)
        return False
    try:
        if isinstance(target, str):
            os.startfile(target)  # type: ignore[attr-defined]
        else:
            subprocess.Popen(target, shell=False)
        return True
    except (OSError, subprocess.SubprocessError) as exc:
        logger.error("Failed to launch %s: %s", key, exc)
        return False


class DesktopActions:
    """Executes explicitly allowlisted desktop automation actions safely."""

    def __init__(
        self,
        speak: Callable[[str], None],
        on_stop: Callable[[], None],
        on_emergency_stop: Callable[[str], None],
        *,
        on_error: Callable[[str, Exception | str], None] | None = None,
        on_mode_change: Callable[[str], None] | None = None,
        on_listening_toggle: Callable[[bool], None] | None = None,
    ) -> None:
        self._speak = speak
        self._on_stop = on_stop
        self._on_emergency_stop = on_emergency_stop
        self._on_error = on_error
        self._on_mode_change = on_mode_change
        self._on_listening_toggle = on_listening_toggle
        self._last_repeatable: str | None = None
        self._lock = threading.Lock()
        self._dragging = False

    def _record_error(self, context: str, exc: Exception | str) -> None:
        logger.error("%s: %s", context, exc)
        if self._on_error is not None:
            try:
                self._on_error(context, exc)
            except Exception:
                pass

    def _save_repeatable(self, cmd: str) -> None:
        if cmd and cmd not in _NON_REPEATABLE_COMMANDS:
            with self._lock:
                self._last_repeatable = cmd

    def _take_screenshot(self, prefix: str = "assistant") -> tuple[bool, str]:
        folder = Path.home() / "Pictures" / "AssistantScreenshots"
        try:
            folder.mkdir(parents=True, exist_ok=True)
            filename = (
                folder
                / f"{prefix}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
            )
            pyautogui.screenshot().save(filename)
            return True, f"Screenshot saved to {filename.name}."
        except pyautogui.FailSafeException:
            self._on_emergency_stop("Emergency stop activated.")
            return False, "Emergency stop activated."
        except Exception as exc:
            self._record_error("screenshot", exc)
            return False, f"I could not take the screenshot: {exc}"

    def _lock_workstation(self) -> tuple[bool, str]:
        if platform.system().lower() != "windows":
            return False, "Lock computer is only supported on Windows."
        try:
            ctypes.windll.user32.LockWorkStation()  # type: ignore[attr-defined]
            return True, "Workstation locked."
        except Exception as exc:
            self._record_error("lock_computer", exc)
            return False, f"Could not lock workstation: {exc}"

    def set_drag_state(self, active: bool) -> None:
        """Start or finish a mouse left-button drag safely."""
        try:
            if active and not self._dragging:
                pyautogui.mouseDown(button="left")
                self._dragging = True
            elif not active and self._dragging:
                pyautogui.mouseUp(button="left")
                self._dragging = False
        except pyautogui.FailSafeException:
            self._dragging = False
            if active:
                self._on_emergency_stop("Emergency stop activated.")
            else:
                logger.warning("Mouse release encountered PyAutoGUI fail-safe; drag flag cleared.")
        except Exception as exc:
            self._dragging = False
            self._record_error("drag_state", exc)

    @property
    def is_dragging(self) -> bool:
        return self._dragging

    def release_inputs(self) -> None:
        """Ensure any held mouse button is released on shutdown/pause."""
        if self._dragging:
            self.set_drag_state(False)

    def execute(self, command: str) -> str:
        """Execute a normalized, explicitly allowlisted desktop command."""
        cmd = normalize_command(command)
        if not cmd:
            return "Ignored empty command"

        try:
            if cmd == "repeat":
                with self._lock:
                    prev = self._last_repeatable
                if not prev:
                    self._speak("There is no previous command to repeat.")
                    return "No previous command"
                return self.execute(prev)

            if cmd == "stop_assistant":
                self.release_inputs()
                self._speak("Stopping the assistant.")
                self._on_stop()
                return "Assistant stop requested"

            if cmd == "stop_listening":
                if self._on_listening_toggle is not None:
                    self._on_listening_toggle(False)
                self._speak("Voice listening paused.")
                return "Voice listening paused"

            if cmd == "start_listening":
                if self._on_listening_toggle is not None:
                    self._on_listening_toggle(True)
                self._speak("Voice listening resumed.")
                return "Voice listening resumed"

            if cmd in {"gesture_mode", "voice_mode", "multimodal_mode"}:
                mode_map = {
                    "gesture_mode": "gesture_only",
                    "voice_mode": "voice_only",
                    "multimodal_mode": "multimodal",
                }
                mode = mode_map[cmd]
                if self._on_mode_change is not None:
                    self._on_mode_change(mode)
                self._speak(f"Switched to {mode.replace('_', ' ')} mode.")
                return f"Mode changed: {mode}"

            if cmd == "help":
                self._speak(
                    "Try open Chrome, open calculator, open notepad, open settings, "
                    "search for Python, scroll up, scroll down, volume up, play music, "
                    "switch window, minimize window, take screenshot, next slide, or stop assistant."
                )
                return "Displayed help"

            if cmd == "greeting":
                self._speak("Hello! I am ready for voice and gesture commands.")
                return "Greeted user"

            if cmd == "thanks":
                self._speak("You're welcome.")
                return "Responded to thanks"

            if cmd == "what_time":
                self._speak("The time is " + datetime.datetime.now().strftime("%I:%M %p"))
                return "Announced time"

            if cmd == "what_date":
                self._speak("Today is " + datetime.datetime.now().strftime("%A, %d %B %Y"))
                return "Announced date"

            if cmd == "confirm":
                self._speak("No pending action to confirm.")
                return "Nothing to confirm"

            if cmd == "cancel":
                self._speak("Cancelled.")
                return "Cancelled"

            # Pointer / mouse actions
            if cmd == "left_click":
                pyautogui.click()
                self._save_repeatable(cmd)
                return "Left click"
            if cmd == "right_click":
                pyautogui.rightClick()
                self._save_repeatable(cmd)
                return "Right click"
            if cmd == "double_click":
                pyautogui.doubleClick(interval=0.12)
                self._save_repeatable(cmd)
                return "Double click"

            # Scroll & browser navigation
            if cmd == "scroll_up":
                pyautogui.scroll(4)
                self._save_repeatable(cmd)
                return "Scrolled up"
            if cmd == "scroll_down":
                pyautogui.scroll(-4)
                self._save_repeatable(cmd)
                return "Scrolled down"
            if cmd == "go_back":
                pyautogui.hotkey("alt", "left")
                self._save_repeatable(cmd)
                return "Navigated back"
            if cmd == "go_forward":
                pyautogui.hotkey("alt", "right")
                self._save_repeatable(cmd)
                return "Navigated forward"
            if cmd == "refresh_page":
                pyautogui.hotkey("ctrl", "r")
                self._save_repeatable(cmd)
                return "Refreshed page"

            # Window management
            if cmd == "switch_window":
                pyautogui.hotkey("alt", "tab")
                self._speak("Switching window.")
                self._save_repeatable(cmd)
                return "Switched window"
            if cmd == "minimize_window":
                pyautogui.hotkey("win", "down")
                self._speak("Minimizing window.")
                self._save_repeatable(cmd)
                return "Minimized window"
            if cmd == "maximize_window":
                pyautogui.hotkey("win", "up")
                self._speak("Maximizing window.")
                self._save_repeatable(cmd)
                return "Maximized window"
            if cmd == "close_window":
                pyautogui.hotkey("alt", "f4")
                self._speak("Closed current window.")
                return "Closed window"
            if cmd == "lock_computer":
                ok, msg = self._lock_workstation()
                self._speak(msg)
                return msg

            # Presentation controls
            if cmd == "next_slide":
                pyautogui.press("right")
                self._save_repeatable(cmd)
                return "Next slide"
            if cmd == "prev_slide":
                pyautogui.press("left")
                self._save_repeatable(cmd)
                return "Previous slide"
            if cmd == "start_presentation":
                pyautogui.press("f5")
                self._speak("Starting presentation.")
                return "Started presentation"
            if cmd == "end_presentation":
                pyautogui.press("esc")
                self._speak("Ending presentation.")
                return "Ended presentation"

            # Media & volume controls
            if cmd == "volume_up":
                pyautogui.press("volumeup")
                self._speak("Volume up.")
                self._save_repeatable(cmd)
                return "Volume up"
            if cmd == "volume_down":
                pyautogui.press("volumedown")
                self._speak("Volume down.")
                self._save_repeatable(cmd)
                return "Volume down"
            if cmd == "mute":
                pyautogui.press("volumemute")
                self._speak("Toggled mute.")
                self._save_repeatable(cmd)
                return "Toggled mute"
            if cmd in {"play_music", "pause_music", "resume_music", "pause_media"}:
                pyautogui.press("playpause") if cmd != "pause_media" else pyautogui.press("space")
                self._save_repeatable(cmd)
                return f"Media command: {cmd}"
            if cmd == "next_track":
                pyautogui.press("nexttrack")
                self._save_repeatable(cmd)
                return "Next track"
            if cmd == "prev_track":
                pyautogui.press("prevtrack")
                self._save_repeatable(cmd)
                return "Previous track"

            # Screenshot
            if cmd == "take_screenshot":
                ok, msg = self._take_screenshot("assistant")
                self._speak(msg)
                if ok:
                    self._save_repeatable(cmd)
                return msg

            # Clipboard & editing
            if cmd in {"copy", "paste", "cut", "undo", "redo"}:
                pyautogui.hotkey(*_SHORTCUT_KEYS[cmd])
                self._speak(cmd.capitalize() + ".")
                self._save_repeatable(cmd)
                return f"Executed {cmd}"

            key_press_map = {
                "press_tab": "tab",
                "press_escape": "esc",
                "press_backspace": "backspace",
                "press_delete": "delete",
                "press_space": "space",
            }
            if cmd in key_press_map:
                pyautogui.press(key_press_map[cmd])
                self._save_repeatable(cmd)
                return f"Pressed {key_press_map[cmd]}"

            if cmd.startswith("type:"):
                content = cmd.split(":", 1)[1]
                if not content:
                    self._speak("Please say the text after type.")
                    return "Empty dictation text"
                pyautogui.write(content, interval=0.015)
                self._speak("Typing text.")
                self._save_repeatable(cmd)
                return "Typed text"

            if cmd.startswith("set_font:"):
                font = cmd.split(":", 1)[1].strip()
                if not re.fullmatch(r"[a-z0-9 ]{2,40}", font):
                    self._speak("Invalid font name.")
                    return "Rejected invalid font name"
                pyautogui.hotkey("ctrl", "shift", "f")
                time.sleep(0.25)
                pyautogui.write(font, interval=0.04)
                pyautogui.press("enter")
                self._speak("Font changed to " + font)
                self._save_repeatable(cmd)
                return f"Font set to {font}"

            if cmd.startswith("set_font_size:"):
                size = cmd.split(":", 1)[1].strip()
                if size.isdigit() and 1 <= int(size) <= 200:
                    pyautogui.hotkey("ctrl", "shift", "p")
                    time.sleep(0.25)
                    pyautogui.write(size)
                    pyautogui.press("enter")
                    self._speak("Font size changed to " + size)
                    self._save_repeatable(cmd)
                    return f"Font size set to {size}"
                self._speak("Say a font size from 1 to 200.")
                return "Invalid font size"

            if cmd.startswith("tab:"):
                tab = cmd.split(":", 1)[1].strip().lower()
                key = _RIBBON_TAB_KEYS.get(tab)
                if key:
                    pyautogui.press("esc")
                    pyautogui.hotkey("alt", key)
                    self._speak(f"Opening {tab} tab.")
                    self._save_repeatable(cmd)
                    return f"Opened tab {tab}"
                self._speak(
                    "Unknown tab. Try Home, Insert, Layout, Review, View, Data or Formulas."
                )
                return f"Unsupported tab: {tab}"

            if cmd.startswith("format:"):
                fmt = cmd.split(":", 1)[1].strip()
                key = {"bold": "b", "italic": "i", "underline": "u"}.get(fmt)
                if key:
                    pyautogui.hotkey("ctrl", key)
                    self._speak(f"{fmt.capitalize()} toggled.")
                    self._save_repeatable(cmd)
                    return f"Toggled {fmt}"
                return f"Unsupported format: {fmt}"

            if cmd.startswith("shortcut:"):
                action = cmd.split(":", 1)[1].strip()
                if action == "enter":
                    pyautogui.press("enter")
                    self._save_repeatable(cmd)
                    return "Pressed enter"
                keys = _SHORTCUT_KEYS.get(action)
                if keys:
                    pyautogui.hotkey(*keys)
                    self._speak("Done.")
                    self._save_repeatable(cmd)
                    return f"Executed shortcut {action}"
                return f"Unsupported shortcut: {action}"

            if cmd.startswith("find:"):
                query = cmd.split(":", 1)[1].strip()
                if not query:
                    return "Empty find query"
                pyautogui.hotkey("ctrl", "f")
                pyautogui.write(query, interval=0.02)
                self._speak("Searching in the current application.")
                self._save_repeatable(cmd)
                return f"Searched in app for {query}"

            if cmd.startswith("search:"):
                query = cmd.split(":", 1)[1].strip()
                if not query:
                    self._speak("Please say what you want to search for.")
                    return "Empty search query"
                url = "https://www.google.com/search?q=" + urllib.parse.quote_plus(query)
                webbrowser.open(url)
                self._speak("Searching for " + query)
                self._save_repeatable(cmd)
                return f"Web search: {query}"

            if cmd.startswith("open website:"):
                safe_url = sanitize_website(cmd.split(":", 1)[1])
                if not safe_url:
                    self._speak("That website address is not supported.")
                    return "Rejected unsafe/invalid website"
                webbrowser.open(safe_url)
                self._speak("Opening " + safe_url.removeprefix("https://"))
                self._save_repeatable(cmd)
                return f"Opened website {safe_url}"

            if cmd in _KNOWN_WEBSITES:
                webbrowser.open(_KNOWN_WEBSITES[cmd])
                label = cmd.removeprefix("open_").replace("browser", "Google").capitalize()
                self._speak(f"Opening {label}.")
                self._save_repeatable(cmd)
                return f"Opened {label}"

            if cmd.startswith("open_"):
                app_name = cmd.removeprefix("open_").replace("_", " ").strip()
                if open_application(app_name):
                    self._speak(f"Opening {app_name}.")
                    self._save_repeatable(cmd)
                    return f"Opened {app_name}"
                self._speak(
                    "I cannot open that application yet. "
                    "Try Chrome, Notepad, Calculator, Paint, Settings, or File Explorer."
                )
                return f"Unsupported application: {app_name}"

            if cmd.startswith("open "):
                app_name = cmd.removeprefix("open ").strip()
                if open_application(app_name):
                    self._speak(f"Opening {app_name}.")
                    self._save_repeatable(cmd)
                    return f"Opened {app_name}"
                self._speak("I cannot open that application yet.")
                return f"Unsupported application: {app_name}"

            self._speak("Sorry, I did not understand that command.")
            return f"Unsupported command: {cmd}"

        except pyautogui.FailSafeException:
            self.release_inputs()
            self._on_emergency_stop("Emergency stop activated.")
            return "Emergency stop activated"
        except Exception as exc:
            self.release_inputs()
            self._record_error(f"execute:{cmd}", exc)
            self._speak("I could not complete that action.")
            return f"Action failed: {exc}"
