"""Modern, non-blocking Desktop GUI for the V3 Multimodal Assistant.

Built with Python stdlib `tkinter`/`ttk` and `Pillow` (`ImageTk`) so it runs
immediately in the existing virtual environment with zero extra installations.
All camera capture, speech recognition, and desktop automation run on worker
threads; the UI polls thread-safe snapshots on the main thread via `after()`.
"""
from __future__ import annotations

import datetime
import logging
import threading
import tkinter as tk
from tkinter import messagebox, ttk
from typing import Any

import cv2
from PIL import Image, ImageTk

from assistant.controller import AssistantController

logger = logging.getLogger("assistant.gui")

THEMES: dict[str, dict[str, str]] = {
    "dark": {
        "bg": "#0F141E",
        "sidebar": "#151C2A",
        "card": "#1A2333",
        "card_alt": "#222E42",
        "border": "#2B3850",
        "text": "#ECF2FA",
        "muted": "#9AA8BE",
        "accent": "#3B82F6",
        "accent_hover": "#2563EB",
        "success": "#22C55E",
        "warning": "#F59E0B",
        "danger": "#EF4444",
        "input_bg": "#111827",
    },
    "light": {
        "bg": "#F3F6FB",
        "sidebar": "#FFFFFF",
        "card": "#FFFFFF",
        "card_alt": "#EBF0F8",
        "border": "#D1DBE8",
        "text": "#162032",
        "muted": "#5C6B82",
        "accent": "#2563EB",
        "accent_hover": "#1D4ED8",
        "success": "#16A34A",
        "warning": "#D97706",
        "danger": "#DC2626",
        "input_bg": "#F8FAFC",
    },
}

NAV_ITEMS = (
    ("dashboard", "Dashboard"),
    ("camera", "Live Camera"),
    ("voice", "Voice Assistant"),
    ("history", "Command History"),
    ("settings", "Settings"),
)


class AssistantGUI:
    """Polished multi-screen desktop UI backed by AssistantController."""

    def __init__(self, controller: AssistantController | None = None) -> None:
        self.controller = controller if controller is not None else AssistantController()
        self._owns_controller = controller is None
        self.root = tk.Tk()
        self.root.title("Multimodal Gesture & Voice Assistant — V3")
        self.root.geometry("1120x720")
        self.root.minsize(920, 620)

        prefs = self.controller.get_preferences()
        self.theme_name = prefs.get("gui_theme", "dark")
        if self.theme_name not in THEMES:
            self.theme_name = "dark"
        self.colors = THEMES[self.theme_name]

        self._active_page = "dashboard"
        self._last_frame_seq = -1
        self._photo_image: ImageTk.PhotoImage | None = None
        self._closing = False
        self._after_id: str | None = None
        self._history_refresh_tick = 0

        self.pages: dict[str, tk.Frame] = {}
        self.nav_buttons: dict[str, tk.Button] = {}
        self.status_labels: dict[str, tk.Label] = {}

        # Dynamic Tk variables
        self._var_cam = tk.StringVar(value=str(prefs["camera_index"]))
        self._var_mic = tk.StringVar(
            value="" if prefs.get("microphone_index") is None else str(prefs["microphone_index"])
        )
        self._var_mode = tk.StringVar(value=str(prefs["interaction_mode"]))
        self._var_profile = tk.StringVar(value=str(prefs["gesture_profile"]))
        self._var_theme = tk.StringVar(value=str(self.theme_name))
        self._var_wake_word = tk.StringVar(value=str(prefs["wake_word"]))
        self._var_wake_enabled = tk.BooleanVar(value=bool(prefs["wake_word_enabled"]))
        self._var_gesture_enabled = tk.BooleanVar(value=bool(prefs["gesture_enabled"]))
        self._var_voice_enabled = tk.BooleanVar(value=bool(prefs["voice_enabled"]))
        self._var_dynamic_enabled = tk.BooleanVar(value=bool(prefs["dynamic_gesture_enabled"]))
        self._var_tts_enabled = tk.BooleanVar(value=bool(prefs["tts_enabled"]))
        self._var_confirm_destructive = tk.BooleanVar(value=bool(prefs["confirm_destructive"]))
        self._var_gesture_conf = tk.DoubleVar(value=float(prefs["gesture_confidence"]))
        self._var_voice_conf = tk.DoubleVar(value=float(prefs["voice_confidence"]))
        self._var_pinch = tk.DoubleVar(value=float(prefs["pinch_threshold"]))
        self._var_smoothing = tk.DoubleVar(value=float(prefs["cursor_smoothing"]))
        self._var_tts_rate = tk.IntVar(value=int(prefs["tts_rate"]))

        self._var_history_search = tk.StringVar(value="")
        self._var_history_source = tk.StringVar(value="all")

        self._cam_map: dict[str, int] = {}
        self._mic_map: dict[str, int | None] = {}

        self._build_layout()
        self._apply_theme(self.theme_name)
        self._refresh_history()
        self._show_page("dashboard")

        self.root.protocol("WM_DELETE_WINDOW", self.on_exit)
        self._schedule_tick()

    def _build_layout(self) -> None:
        self.root.grid_rowconfigure(0, weight=1)
        self.root.grid_rowconfigure(1, weight=0)
        self.root.grid_columnconfigure(0, weight=0)
        self.root.grid_columnconfigure(1, weight=1)

        # Sidebar navigation
        self.sidebar = tk.Frame(self.root, width=220)
        self.sidebar.grid(row=0, column=0, sticky="nsew")
        self.sidebar.grid_propagate(False)

        self.brand_title = tk.Label(
            self.sidebar,
            text="MM Assistant",
            font=("Segoe UI", 16, "bold"),
            anchor="w",
        )
        self.brand_title.pack(fill="x", padx=20, pady=(22, 2))
        self.brand_sub = tk.Label(
            self.sidebar,
            text="Offline Gesture & Voice • V3",
            font=("Segoe UI", 9),
            anchor="w",
        )
        self.brand_sub.pack(fill="x", padx=20, pady=(0, 18))

        for key, label in NAV_ITEMS:
            btn = tk.Button(
                self.sidebar,
                text=f"  {label}",
                anchor="w",
                bd=0,
                relief="flat",
                font=("Segoe UI", 10, "bold"),
                cursor="hand2",
                padx=16,
                pady=11,
                command=lambda k=key: self._show_page(k),
            )
            btn.pack(fill="x", padx=12, pady=3)
            self.nav_buttons[key] = btn

        self.sidebar_footer = tk.Label(
            self.sidebar,
            text="PyAutoGUI Fail-Safe:\nMove cursor to top-left",
            font=("Segoe UI", 8),
            justify="left",
            anchor="w",
        )
        self.sidebar_footer.pack(side="bottom", fill="x", padx=18, pady=18)

        # Main content host
        self.content = tk.Frame(self.root)
        self.content.grid(row=0, column=1, sticky="nsew")
        self.content.grid_rowconfigure(0, weight=1)
        self.content.grid_columnconfigure(0, weight=1)

        self._build_dashboard_page()
        self._build_camera_page()
        self._build_voice_page()
        self._build_history_page()
        self._build_settings_page()

        # Bottom persistent control bar
        self.control_bar = tk.Frame(self.root, height=62)
        self.control_bar.grid(row=1, column=0, columnspan=2, sticky="ew")
        self.control_bar.grid_propagate(False)

        self.ctrl_state_lbl = tk.Label(
            self.control_bar, text="● Stopped", font=("Segoe UI", 10, "bold")
        )
        self.ctrl_state_lbl.pack(side="left", padx=20)

        self.btn_exit = self._make_action_btn(self.control_bar, "Exit", self.on_exit)
        self.btn_exit.pack(side="right", padx=(6, 16), pady=12)

        self.btn_estop = self._make_action_btn(
            self.control_bar, "Emergency Stop", self.on_emergency_stop
        )
        self.btn_estop.pack(side="right", padx=6, pady=12)

        self.btn_stop = self._make_action_btn(self.control_bar, "Stop", self.on_stop)
        self.btn_stop.pack(side="right", padx=6, pady=12)

        self.btn_pause = self._make_action_btn(
            self.control_bar, "Pause", self.on_toggle_pause
        )
        self.btn_pause.pack(side="right", padx=6, pady=12)

        self.btn_start = self._make_action_btn(
            self.control_bar, "Start Assistant", self.on_start
        )
        self.btn_start.pack(side="right", padx=6, pady=12)

    def _make_action_btn(self, parent, text: str, cmd) -> tk.Button:
        return tk.Button(
            parent,
            text=text,
            command=cmd,
            bd=0,
            relief="flat",
            font=("Segoe UI", 9, "bold"),
            cursor="hand2",
            padx=14,
            pady=7,
        )

    def _make_card(self, parent: tk.Widget, title: str) -> tuple[tk.Frame, tk.Label]:
        card = tk.Frame(parent, bd=1, relief="solid")
        lbl = tk.Label(card, text=title, font=("Segoe UI", 9), anchor="w")
        lbl.pack(fill="x", padx=14, pady=(10, 2))
        return card, lbl

    def _build_dashboard_page(self) -> None:
        page = tk.Frame(self.content)
        page.grid(row=0, column=0, sticky="nsew")
        self.pages["dashboard"] = page

        hdr = tk.Label(page, text="Dashboard", font=("Segoe UI", 18, "bold"), anchor="w")
        hdr.pack(fill="x", padx=24, pady=(20, 4))
        sub = tk.Label(
            page,
            text="Offline-first Multimodal Gesture & Voice Control Center",
            font=("Segoe UI", 10),
            anchor="w",
        )
        sub.pack(fill="x", padx=24, pady=(0, 14))

        grid = tk.Frame(page)
        grid.pack(fill="x", padx=20)
        for col in range(3):
            grid.grid_columnconfigure(col, weight=1, uniform="dash")

        cards = [
            ("assistant", "Assistant Status"),
            ("camera", "Camera Status"),
            ("mic", "Microphone Status"),
            ("voice", "Voice Recognition"),
            ("gesture", "Gesture Recognition"),
            ("mode", "Interaction Mode"),
        ]
        for idx, (key, title) in enumerate(cards):
            card, _ = self._make_card(grid, title)
            card.grid(row=idx // 3, column=idx % 3, sticky="nsew", padx=6, pady=6)
            val = tk.Label(card, text="—", font=("Segoe UI", 12, "bold"), anchor="w", wraplength=240, justify="left")
            val.pack(fill="x", padx=14, pady=(2, 12))
            self.status_labels[key] = val

        # Compute & metrics card
        sys_card, _ = self._make_card(page, "Compute Backend & Hardware")
        sys_card.pack(fill="x", padx=26, pady=(10, 6))
        self.status_labels["compute"] = tk.Label(
            sys_card, text="—", font=("Segoe UI", 10), anchor="w"
        )
        self.status_labels["compute"].pack(fill="x", padx=14, pady=(2, 10))

        # Counters row
        stats_row = tk.Frame(page)
        stats_row.pack(fill="x", padx=20, pady=4)
        for col in range(4):
            stats_row.grid_columnconfigure(col, weight=1, uniform="stat")
        for idx, (key, label) in enumerate(
            [("stat_total", "Total Commands"), ("stat_voice", "Voice Events"), ("stat_gesture", "Gesture Events"), ("stat_error", "Errors Logged")]
        ):
            card, _ = self._make_card(stats_row, label)
            card.grid(row=0, column=idx, sticky="nsew", padx=6, pady=6)
            val = tk.Label(card, text="0", font=("Segoe UI", 18, "bold"), anchor="w")
            val.pack(fill="x", padx=14, pady=(0, 10))
            self.status_labels[key] = val

        # Last assistant response
        resp_card, _ = self._make_card(page, "Latest Assistant Response")
        resp_card.pack(fill="x", padx=26, pady=(8, 12))
        self.status_labels["response"] = tk.Label(
            resp_card, text="Ready.", font=("Segoe UI", 11), anchor="w", wraplength=760, justify="left"
        )
        self.status_labels["response"].pack(fill="x", padx=14, pady=(2, 12))

    def _build_camera_page(self) -> None:
        page = tk.Frame(self.content)
        page.grid(row=0, column=0, sticky="nsew")
        self.pages["camera"] = page

        hdr = tk.Label(page, text="Live Camera & Gestures", font=("Segoe UI", 18, "bold"), anchor="w")
        hdr.pack(fill="x", padx=24, pady=(20, 8))

        body = tk.Frame(page)
        body.pack(fill="both", expand=True, padx=24, pady=(0, 16))
        body.grid_columnconfigure(0, weight=3)
        body.grid_columnconfigure(1, weight=1)
        body.grid_rowconfigure(0, weight=1)

        preview_card = tk.Frame(body, bd=1, relief="solid")
        preview_card.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        self.camera_canvas = tk.Label(
            preview_card,
            text="Start the assistant to view the live camera preview.\nHand landmarks and gesture telemetry will appear here.",
            font=("Segoe UI", 10),
            justify="center",
        )
        self.camera_canvas.pack(fill="both", expand=True, padx=8, pady=8)

        info_col = tk.Frame(body)
        info_col.grid(row=0, column=1, sticky="nsew")

        for key, title in (
            ("cam_gesture", "Detected Gesture"),
            ("cam_conf", "Gesture Confidence"),
            ("cam_cursor", "Cursor State"),
            ("cam_profile", "Gesture Profile"),
            ("cam_model", "Classifier Engine"),
            ("cam_fps", "Frame Rate"),
        ):
            card, _ = self._make_card(info_col, title)
            card.pack(fill="x", pady=(0, 8))
            lbl = tk.Label(card, text="—", font=("Segoe UI", 11, "bold"), anchor="w", wraplength=200)
            lbl.pack(fill="x", padx=14, pady=(0, 10))
            self.status_labels[key] = lbl

        self.cam_conf_bar = ttk.Progressbar(info_col, maximum=100, value=0)
        self.cam_conf_bar.pack(fill="x", pady=(4, 0))

    def _build_voice_page(self) -> None:
        page = tk.Frame(self.content)
        page.grid(row=0, column=0, sticky="nsew")
        self.pages["voice"] = page

        hdr = tk.Label(page, text="Offline Voice Assistant", font=("Segoe UI", 18, "bold"), anchor="w")
        hdr.pack(fill="x", padx=24, pady=(20, 4))

        top = tk.Frame(page)
        top.pack(fill="x", padx=24, pady=(6, 10))

        self.btn_listen_toggle = self._make_action_btn(
            top, "Pause Listening", self.on_toggle_listening
        )
        self.btn_listen_toggle.pack(side="left")

        self.status_labels["voice_badge"] = tk.Label(
            top, text="Mic: Idle", font=("Segoe UI", 10, "bold")
        )
        self.status_labels["voice_badge"].pack(side="left", padx=16)

        cards_row = tk.Frame(page)
        cards_row.pack(fill="x", padx=20, pady=4)
        for col in range(3):
            cards_row.grid_columnconfigure(col, weight=1, uniform="vc")
        for idx, (key, title) in enumerate(
            [
                ("v_phrase", "Recognized Speech"),
                ("v_command", "Parsed Command"),
                ("v_conf", "Recognition Confidence"),
            ]
        ):
            card, _ = self._make_card(cards_row, title)
            card.grid(row=0, column=idx, sticky="nsew", padx=6, pady=6)
            lbl = tk.Label(card, text="—", font=("Segoe UI", 11, "bold"), anchor="w", wraplength=240)
            lbl.pack(fill="x", padx=14, pady=(0, 10))
            self.status_labels[key] = lbl

        resp_card, _ = self._make_card(page, "Assistant Response")
        resp_card.pack(fill="x", padx=26, pady=6)
        self.status_labels["v_response"] = tk.Label(
            resp_card, text="Ready.", font=("Segoe UI", 11), anchor="w", wraplength=760
        )
        self.status_labels["v_response"].pack(fill="x", padx=14, pady=(2, 10))

        # Transcript table
        list_card, _ = self._make_card(page, "Recent Speech Transcripts")
        list_card.pack(fill="both", expand=True, padx=26, pady=(6, 16))
        cols = ("time", "phrase", "command", "conf", "status")
        self.transcript_tree = ttk.Treeview(list_card, columns=cols, show="headings", height=10)
        for col, heading, width in (
            ("time", "Time", 80),
            ("phrase", "Recognized Speech", 250),
            ("command", "Parsed Command", 170),
            ("conf", "Conf", 70),
            ("status", "Status", 180),
        ):
            self.transcript_tree.heading(col, text=heading)
            self.transcript_tree.column(col, width=width, anchor="w")
        self.transcript_tree.pack(fill="both", expand=True, padx=12, pady=(4, 12))

    def _build_history_page(self) -> None:
        page = tk.Frame(self.content)
        page.grid(row=0, column=0, sticky="nsew")
        self.pages["history"] = page

        hdr = tk.Label(page, text="Command History", font=("Segoe UI", 18, "bold"), anchor="w")
        hdr.pack(fill="x", padx=24, pady=(20, 8))

        bar = tk.Frame(page)
        bar.pack(fill="x", padx=24, pady=(0, 10))

        tk.Label(bar, text="Search:", font=("Segoe UI", 9)).pack(side="left")
        search_entry = tk.Entry(bar, textvariable=self._var_history_search, width=28, font=("Segoe UI", 9))
        search_entry.pack(side="left", padx=(6, 14))
        search_entry.bind("<Return>", lambda _e: self._refresh_history())

        tk.Label(bar, text="Source:", font=("Segoe UI", 9)).pack(side="left")
        src_combo = ttk.Combobox(
            bar,
            textvariable=self._var_history_source,
            values=("all", "voice", "gesture", "dynamic_gesture", "system", "error"),
            state="readonly",
            width=16,
        )
        src_combo.pack(side="left", padx=(6, 14))
        src_combo.bind("<<ComboboxSelected>>", lambda _e: self._refresh_history())

        btn_ref = self._make_action_btn(bar, "Refresh", self._refresh_history)
        btn_ref.pack(side="left")
        self._history_refresh_btn = btn_ref

        table_wrap = tk.Frame(page, bd=1, relief="solid")
        table_wrap.pack(fill="both", expand=True, padx=24, pady=(0, 16))
        cols = ("time", "source", "command", "conf", "result")
        self.history_tree = ttk.Treeview(table_wrap, columns=cols, show="headings")
        for col, heading, width in (
            ("time", "Timestamp", 145),
            ("source", "Source", 110),
            ("command", "Command", 190),
            ("conf", "Conf", 70),
            ("result", "Execution Result / Error", 280),
        ):
            self.history_tree.heading(col, text=heading)
            self.history_tree.column(col, width=width, anchor="w")
        sb = ttk.Scrollbar(table_wrap, orient="vertical", command=self.history_tree.yview)
        self.history_tree.configure(yscrollcommand=sb.set)
        self.history_tree.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")

    def _build_settings_page(self) -> None:
        page = tk.Frame(self.content)
        page.grid(row=0, column=0, sticky="nsew")
        self.pages["settings"] = page

        hdr = tk.Label(page, text="Settings & Customization", font=("Segoe UI", 18, "bold"), anchor="w")
        hdr.pack(fill="x", padx=24, pady=(20, 8))

        form = tk.Frame(page, bd=1, relief="solid")
        form.pack(fill="both", expand=True, padx=24, pady=(0, 12))
        form.grid_columnconfigure(1, weight=1)
        form.grid_columnconfigure(3, weight=1)

        def row_label(r: int, c: int, text: str) -> tk.Label:
            lbl = tk.Label(form, text=text, font=("Segoe UI", 9, "bold"), anchor="w")
            lbl.grid(row=r, column=c, sticky="w", padx=(18, 8), pady=8)
            return lbl

        row_label(0, 0, "Camera Device")
        self.cam_combo = ttk.Combobox(form, textvariable=self._var_cam, state="readonly", width=26)
        self.cam_combo.grid(row=0, column=1, sticky="ew", padx=(0, 12), pady=8)

        row_label(0, 2, "Microphone Device")
        self.mic_combo = ttk.Combobox(form, textvariable=self._var_mic, state="readonly", width=26)
        self.mic_combo.grid(row=0, column=3, sticky="ew", padx=(0, 18), pady=8)

        self.btn_refresh_devs = self._make_action_btn(
            form, "Scan Cameras / Microphones", self._scan_devices
        )
        self.btn_refresh_devs.grid(row=1, column=1, sticky="w", pady=(0, 10))

        row_label(2, 0, "Interaction Mode")
        ttk.Combobox(
            form,
            textvariable=self._var_mode,
            values=("multimodal", "gesture_only", "voice_only"),
            state="readonly",
        ).grid(row=2, column=1, sticky="ew", padx=(0, 12), pady=8)

        row_label(2, 2, "Gesture Profile")
        ttk.Combobox(
            form,
            textvariable=self._var_profile,
            values=("default", "presentation", "media", "accessibility"),
            state="readonly",
        ).grid(row=2, column=3, sticky="ew", padx=(0, 18), pady=8)

        row_label(3, 0, "UI Theme")
        ttk.Combobox(
            form, textvariable=self._var_theme, values=("dark", "light"), state="readonly"
        ).grid(row=3, column=1, sticky="ew", padx=(0, 12), pady=8)

        row_label(3, 2, "Wake Word")
        tk.Entry(form, textvariable=self._var_wake_word, font=("Segoe UI", 9)).grid(
            row=3, column=3, sticky="ew", padx=(0, 18), pady=8
        )

        # Sliders
        row_label(4, 0, "Gesture Confidence")
        tk.Scale(
            form, from_=0.2, to=0.98, resolution=0.02, orient="horizontal",
            variable=self._var_gesture_conf, showvalue=True, length=180
        ).grid(row=4, column=1, sticky="ew", padx=(0, 12), pady=4)

        row_label(4, 2, "Voice Confidence")
        tk.Scale(
            form, from_=0.2, to=0.98, resolution=0.02, orient="horizontal",
            variable=self._var_voice_conf, showvalue=True, length=180
        ).grid(row=4, column=3, sticky="ew", padx=(0, 18), pady=4)

        row_label(5, 0, "Pinch Threshold")
        tk.Scale(
            form, from_=0.02, to=0.12, resolution=0.005, orient="horizontal",
            variable=self._var_pinch, showvalue=True, length=180
        ).grid(row=5, column=1, sticky="ew", padx=(0, 12), pady=4)

        row_label(5, 2, "Cursor Smoothing")
        tk.Scale(
            form, from_=0.08, to=0.90, resolution=0.02, orient="horizontal",
            variable=self._var_smoothing, showvalue=True, length=180
        ).grid(row=5, column=3, sticky="ew", padx=(0, 18), pady=4)

        row_label(6, 0, "Speech Rate (WPM)")
        tk.Scale(
            form, from_=100, to=260, resolution=5, orient="horizontal",
            variable=self._var_tts_rate, showvalue=True, length=180
        ).grid(row=6, column=1, sticky="ew", padx=(0, 12), pady=4)

        # Feature checkboxes
        checks = tk.Frame(form)
        checks.grid(row=7, column=0, columnspan=4, sticky="w", padx=18, pady=(12, 6))
        for text, var in (
            ("Enable Gesture Control", self._var_gesture_enabled),
            ("Enable Voice Control", self._var_voice_enabled),
            ("Dynamic Swipes", self._var_dynamic_enabled),
            ("Speech Feedback (TTS)", self._var_tts_enabled),
            ("Require Wake Word", self._var_wake_enabled),
            ("Confirm Close/Lock", self._var_confirm_destructive),
        ):
            tk.Checkbutton(checks, text=text, variable=var, font=("Segoe UI", 9)).pack(
                side="left", padx=(0, 14)
            )

        self.btn_save_settings = self._make_action_btn(
            form, "Apply & Save Settings", self.on_save_settings
        )
        self.btn_save_settings.grid(row=8, column=0, columnspan=2, sticky="w", padx=18, pady=(14, 16))

        # Populate initial device labels without slow camera probing on startup.
        self._cam_map = {f"[{self._var_cam.get()}] Camera {self._var_cam.get()}": int(self._var_cam.get() or 0)}
        self.cam_combo["values"] = list(self._cam_map.keys())
        self.cam_combo.set(list(self._cam_map.keys())[0])
        self._mic_map = {"System Default": None}
        cur_mic = self._var_mic.get().strip()
        if cur_mic.isdigit():
            label = f"[{cur_mic}] Microphone {cur_mic}"
            self._mic_map[label] = int(cur_mic)
            self.mic_combo["values"] = list(self._mic_map.keys())
            self.mic_combo.set(label)
        else:
            self.mic_combo["values"] = ["System Default"]
            self.mic_combo.set("System Default")

    def _scan_devices(self) -> None:
        self.btn_refresh_devs.configure(state="disabled", text="Scanning...")
        prev_cam_idx = self._cam_map.get(self.cam_combo.get(), 0)
        prev_mic_idx = self._mic_map.get(self.mic_combo.get(), None)

        def worker() -> None:
            cams, mics = self.controller.list_hardware()
            if not self._closing:
                self.root.after(0, lambda: self._apply_scanned_devices(cams, mics, prev_cam_idx, prev_mic_idx))

        threading.Thread(target=worker, name="device-scan", daemon=True).start()

    def _apply_scanned_devices(self, cams, mics, prev_cam_idx: int, prev_mic_idx: int | None) -> None:
        if self._closing:
            return
        self.btn_refresh_devs.configure(state="normal", text="Scan Cameras / Microphones")
        self._cam_map = {d.name: d.index for d in cams} or {"[0] Camera 0": 0}
        self.cam_combo["values"] = list(self._cam_map.keys())
        cam_label = next((k for k, v in self._cam_map.items() if v == prev_cam_idx), list(self._cam_map.keys())[0])
        self.cam_combo.set(cam_label)

        self._mic_map = {"System Default": None}
        for d in mics:
            self._mic_map[d.name] = d.index
        self.mic_combo["values"] = list(self._mic_map.keys())
        mic_label = next((k for k, v in self._mic_map.items() if v == prev_mic_idx), "System Default")
        self.mic_combo.set(mic_label)
        messagebox.showinfo(
            "Devices Scanned",
            f"Found {len(cams)} camera(s) and {len(mics)} microphone(s).",
        )

    def _apply_theme(self, theme_name: str) -> None:
        self.theme_name = theme_name if theme_name in THEMES else "dark"
        c = THEMES[self.theme_name]
        self.colors = c

        self.root.configure(bg=c["bg"])
        self.sidebar.configure(bg=c["sidebar"])
        self.content.configure(bg=c["bg"])
        self.control_bar.configure(bg=c["sidebar"], highlightbackground=c["border"], highlightthickness=1)
        self.brand_title.configure(bg=c["sidebar"], fg=c["text"])
        self.brand_sub.configure(bg=c["sidebar"], fg=c["muted"])
        self.sidebar_footer.configure(bg=c["sidebar"], fg=c["muted"])
        self.ctrl_state_lbl.configure(bg=c["sidebar"], fg=c["text"])

        def recolor(widget: tk.Widget) -> None:
            cls = widget.winfo_class()
            if widget in (self.sidebar, self.control_bar, self.brand_title, self.brand_sub, self.sidebar_footer, self.ctrl_state_lbl):
                return
            if widget in self.nav_buttons.values():
                return
            if cls == "Frame":
                parent_cls = widget.master.winfo_class()
                is_card = str(widget.cget("bd")) == "1"
                parent_is_card = parent_cls == "Frame" and str(widget.master.cget("bd")) == "1"
                bg = c["card"] if (is_card or parent_is_card) else c["bg"]
                widget.configure(bg=bg, highlightbackground=c["border"])
            elif cls == "Label":
                parent_is_card = widget.master.winfo_class() == "Frame" and str(widget.master.cget("bd")) == "1"
                parent_bg = c["card"] if parent_is_card else c["bg"]
                font_str = str(widget.cget("font"))
                fg = c["muted"] if (font_str.endswith(" 9") and widget not in self.status_labels.values()) else c["text"]
                if widget in self.status_labels.values():
                    fg = c["text"]
                widget.configure(bg=parent_bg, fg=fg)
            elif cls == "Checkbutton":
                widget.configure(bg=c["card"], fg=c["text"], selectcolor=c["input_bg"], activebackground=c["card"], activeforeground=c["text"])
            elif cls == "Entry":
                widget.configure(bg=c["input_bg"], fg=c["text"], insertbackground=c["text"])
            elif cls == "Scale":
                widget.configure(bg=c["card"], fg=c["text"], troughcolor=c["input_bg"], highlightthickness=0)
            for child in widget.winfo_children():
                recolor(child)

        for page in self.pages.values():
            page.configure(bg=c["bg"])
            recolor(page)

        # Action button accents
        self.btn_start.configure(bg=c["success"], fg="#FFFFFF", activebackground="#15803D")
        self.btn_pause.configure(bg=c["warning"], fg="#111827", activebackground="#B45309")
        self.btn_stop.configure(bg=c["card_alt"], fg=c["text"], activebackground=c["border"])
        self.btn_estop.configure(bg=c["danger"], fg="#FFFFFF", activebackground="#B91C1C")
        self.btn_exit.configure(bg=c["card_alt"], fg=c["text"], activebackground=c["border"])
        self.btn_listen_toggle.configure(bg=c["accent"], fg="#FFFFFF", activebackground=c["accent_hover"])
        self.btn_save_settings.configure(bg=c["accent"], fg="#FFFFFF", activebackground=c["accent_hover"])
        self.btn_refresh_devs.configure(bg=c["card_alt"], fg=c["text"])
        self._history_refresh_btn.configure(bg=c["card_alt"], fg=c["text"])

        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure(
            "Treeview",
            background=c["card"],
            fieldbackground=c["card"],
            foreground=c["text"],
            rowheight=24,
            borderwidth=0,
        )
        style.configure("Treeview.Heading", background=c["card_alt"], foreground=c["text"], font=("Segoe UI", 9, "bold"))
        style.map("Treeview", background=[("selected", c["accent"])], foreground=[("selected", "#FFFFFF")])
        self._update_nav_styles()

    def _update_nav_styles(self) -> None:
        c = self.colors
        for key, btn in self.nav_buttons.items():
            if key == self._active_page:
                btn.configure(bg=c["accent"], fg="#FFFFFF", activebackground=c["accent_hover"])
            else:
                btn.configure(bg=c["sidebar"], fg=c["muted"], activebackground=c["card_alt"], activeforeground=c["text"])

    def _show_page(self, page_key: str) -> None:
        if page_key not in self.pages:
            return
        self._active_page = page_key
        self.pages[page_key].tkraise()
        self._update_nav_styles()
        if page_key == "history":
            self._refresh_history()

    def on_start(self) -> None:
        self.controller.start(show_cv_window=False)

    def on_stop(self) -> None:
        self.controller.stop()

    def on_toggle_pause(self) -> None:
        if self.controller.fusion.paused:
            self.controller.resume()
        else:
            self.controller.pause()

    def on_toggle_listening(self) -> None:
        self.controller.set_listening(not self.controller.voice.listening_enabled)

    def on_emergency_stop(self) -> None:
        self.controller.emergency_stop("Emergency stop triggered from GUI.")

    def on_save_settings(self) -> None:
        cam_idx = self._cam_map.get(self.cam_combo.get(), 0)
        mic_idx = self._mic_map.get(self.mic_combo.get(), None)
        updates: dict[str, Any] = {
            "camera_index": int(cam_idx),
            "microphone_index": mic_idx,
            "interaction_mode": self._var_mode.get(),
            "gesture_profile": self._var_profile.get(),
            "gui_theme": self._var_theme.get(),
            "wake_word": self._var_wake_word.get().strip().lower() or "assistant",
            "wake_word_enabled": bool(self._var_wake_enabled.get()),
            "gesture_enabled": bool(self._var_gesture_enabled.get()),
            "voice_enabled": bool(self._var_voice_enabled.get()),
            "dynamic_gesture_enabled": bool(self._var_dynamic_enabled.get()),
            "tts_enabled": bool(self._var_tts_enabled.get()),
            "confirm_destructive": bool(self._var_confirm_destructive.get()),
            "gesture_confidence": round(float(self._var_gesture_conf.get()), 2),
            "voice_confidence": round(float(self._var_voice_conf.get()), 2),
            "pinch_threshold": round(float(self._var_pinch.get()), 3),
            "cursor_smoothing": round(float(self._var_smoothing.get()), 2),
            "tts_rate": int(self._var_tts_rate.get()),
        }
        self.controller.apply_preferences(updates, persist=True)
        self._apply_theme(updates["gui_theme"])
        messagebox.showinfo("Settings Saved", "Settings applied and saved to SQLite.")

    def _refresh_history(self) -> None:
        rows = self.controller.db.search_history(
            query=self._var_history_search.get(),
            source=self._var_history_source.get(),
            limit=120,
        )
        for item in self.history_tree.get_children():
            self.history_tree.delete(item)
        for ts, src, cmd, conf, res in rows:
            ts_str = datetime.datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")
            self.history_tree.insert("", "end", values=(ts_str, src, cmd, f"{conf:.2f}", res))

    def _refresh_ui(self) -> None:
        if self._closing:
            return
        snap = self.controller.snapshot()
        c = self.colors

        state_color = {
            "Running": c["success"],
            "Paused": c["warning"],
            "Emergency Stop": c["danger"],
        }.get(snap.assistant_state, c["muted"])
        self.ctrl_state_lbl.configure(text=f"● {snap.assistant_state}", fg=state_color)
        self.btn_pause.configure(text="Resume" if snap.paused else "Pause")
        self.btn_listen_toggle.configure(
            text="Resume Listening" if not snap.listening_enabled else "Pause Listening"
        )

        # Dashboard labels
        self.status_labels["assistant"].configure(text=snap.assistant_state, fg=state_color)
        self.status_labels["camera"].configure(text=snap.camera_status)
        self.status_labels["mic"].configure(text=snap.mic_status)
        self.status_labels["voice"].configure(text=snap.voice_status)
        self.status_labels["gesture"].configure(text=snap.gesture_status)
        self.status_labels["mode"].configure(text=snap.interaction_mode.replace("_", " ").title())
        self.status_labels["compute"].configure(text=snap.compute_summary)
        self.status_labels["response"].configure(text=snap.last_response)

        # Live camera screen telemetry
        self.status_labels["cam_gesture"].configure(text=snap.gesture_label)
        self.status_labels["cam_conf"].configure(text=f"{snap.gesture_confidence:.2f}")
        self.cam_conf_bar["value"] = int(max(0.0, min(100.0, snap.gesture_confidence * 100)))
        self.status_labels["cam_cursor"].configure(text=snap.cursor_state)
        self.status_labels["cam_profile"].configure(text=snap.gesture_profile.title())
        self.status_labels["cam_model"].configure(text=snap.model_source)
        self.status_labels["cam_fps"].configure(text=f"{snap.fps:.1f} FPS")

        # Voice screen
        self.status_labels["voice_badge"].configure(text=f"Mic: {snap.mic_status}")
        self.status_labels["v_phrase"].configure(text=snap.last_phrase)
        self.status_labels["v_command"].configure(text=snap.last_command)
        self.status_labels["v_conf"].configure(text=f"{snap.last_voice_conf:.2f} ({snap.last_voice_status})")
        self.status_labels["v_response"].configure(text=snap.last_response)

        # Camera preview update only when camera page is visible and a new frame exists.
        if self._active_page == "camera":
            seq, frame = self.controller.latest_frame()
            if frame is not None and seq != self._last_frame_seq:
                self._last_frame_seq = seq
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(rgb)
                img.thumbnail((660, 480))
                self._photo_image = ImageTk.PhotoImage(image=img)
                self.camera_canvas.configure(image=self._photo_image, text="")

        # Refresh transcripts & counters periodically (~0.8s)
        self._history_refresh_tick += 1
        if self._history_refresh_tick % 16 == 0:
            stats = self.controller.db.stats()
            self.status_labels["stat_total"].configure(text=str(stats["total"]))
            self.status_labels["stat_voice"].configure(text=str(stats["voice"]))
            self.status_labels["stat_gesture"].configure(text=str(stats["gesture"]))
            self.status_labels["stat_error"].configure(text=str(stats["error"]))

            if self._active_page == "voice":
                for item in self.transcript_tree.get_children():
                    self.transcript_tree.delete(item)
                for ev in self.controller.recent_transcripts()[:20]:
                    t = datetime.datetime.fromtimestamp(ev.timestamp).strftime("%H:%M:%S")
                    self.transcript_tree.insert(
                        "", "end", values=(t, ev.phrase, ev.command or "—", f"{ev.confidence:.2f}", ev.status)
                    )

        self._schedule_tick()

    def _schedule_tick(self) -> None:
        if not self._closing:
            self._after_id = self.root.after(50, self._refresh_ui)

    def on_exit(self) -> None:
        if self._closing:
            return
        self._closing = True
        if self._after_id is not None:
            try:
                self.root.after_cancel(self._after_id)
            except Exception:
                pass
        if self._owns_controller:
            self.controller.shutdown()
        else:
            self.controller.stop()
        try:
            self.root.destroy()
        except Exception:
            pass

    def run(self) -> None:
        self.root.mainloop()
