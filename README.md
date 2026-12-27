# Multimodal Intelligent Gesture and Voice Response Assistant (V3)

An offline-first Windows desktop AI assistant combining real-time MediaPipe hand-gesture control (static + dynamic), offline English speech recognition (Vosk), spoken feedback (`pyttsx3`), explainable rule-based multimodal fusion, allowlisted desktop automation (`PyAutoGUI`), SQLite persistence, a lightweight ML training pipeline, and a modern dark/light desktop GUI.

## Implemented Features

### Desktop GUI (`assistant/gui.py`)
- Built with Python stdlib `tkinter`/`ttk` and `Pillow` (`ImageTk`) — runs immediately in the existing `.venv` with **zero extra package installations**. *(PySide6 is not installed in this environment; auto-installation is intentionally disabled.)*
- **Dark & Light themes**, switchable live from Settings and persisted in SQLite.
- **Dashboard:** Assistant, Camera, Microphone, Voice, Gesture, and Interaction Mode status cards, CPU/GPU backend report, live SQLite command counters, and latest assistant response.
- **Live Camera Screen:** Non-blocking embedded webcam preview with MediaPipe hand landmarks, detected gesture, confidence bar, cursor state, active profile, classifier source, and FPS.
- **Voice Assistant Screen:** Pause/Resume Listening button, microphone badge, live recognized speech, parsed command, confidence, assistant response, and transcript table.
- **Command History Screen:** Searchable, source-filterable history table (`all`, `voice`, `gesture`, `dynamic_gesture`, `system`, `error`).
- **Settings Screen:** Camera/microphone device scan & selection, interaction mode, gesture profile, theme, wake word, confidence/pinch/smoothing/TTS-rate sliders, feature toggles, and destructive-action confirmation toggle — all persisted in SQLite.
- **Persistent Control Bar:** Start Assistant, Pause/Resume, Stop, Emergency Stop, Exit.
- **Headless CLI fallback:** `python main.py --cli`.

### Gesture Recognition (`assistant/gesture.py`)
- MediaPipe 21-landmark hand tracking on CPU with EMA landmark smoothing and snap-on-entry cursor control (hand-loss recovery resets smoothing, drag state, pose stability, and swipe buffer).
- Edge-triggered pinches: thumb+index (left click), thumb+middle (right click), thumb+ring (double click).
- **Drag and drop:** Sustained thumb+index pinch hold initiates mouse down and releases on open or hand loss.
- **Static poses** with multi-frame stability debouncing & cooldown: open palm, fist, peace, three fingers, pinky up.
- **Dynamic gestures:** Velocity/displacement swipe left, right, up, and down with dominant-axis filtering and cooldown.
- **Gesture profiles:** `default`, `presentation` (slide navigation, start/end slideshow), `media` (play/pause, volume, prev/next track), and `accessibility` (confirm, switch/minimize window).
- **Optional ML classifier overlay:** Loads `models/gesture_classifier.joblib` when trained and falls back cleanly to rule-based classification otherwise.

### Offline Voice Assistant (`assistant/voice.py`, `intent_parser.py`)
- Continuous offline US English recognition via `vosk` + `sounddevice` with bounded audio queue and per-word acoustic confidence extraction.
- Independent Start/Stop Listening (`stop listening` / `start listening` or GUI button) without closing the assistant.
- Optional configurable **wake word** gating (`WAKE_WORD_ENABLED=true`, `WAKE_WORD=assistant`).
- Configurable microphone device index (`MICROPHONE_INDEX`).
- Supports apps (`open chrome`, `open calculator`, `open notepad`, `open file explorer`, `open settings`, `open word`, `open excel`, `open powerpoint`, `open paint`, `open task manager`), websites/search, dictation, Office shortcuts, media (`play music`, `pause music`, `resume music`, `next/previous track`, volume/mute), window control (`switch window`, `minimize window`, `maximize window`, `close current window`), presentation controls, `lock computer`, `what time is it`, `repeat`, `pause/resume assistant`, `gesture/voice/multimodal mode`, `stop listening`, and `exit assistant`.

### Multimodal Fusion (`fusion_engine.py`)
- Thread-safe, deterministic, explainable rule-based coordinator supporting `voice`, `gesture`, `dynamic_gesture`, and `system` inputs.
- Confidence filtering, normalization, same-source deduplication, cross-source multimodal agreement deduplication, and opposing-command conflict rejection (`scroll_up/down`, `volume_up/down`, `go_back/forward`, `next/prev_slide`, `minimize/maximize_window`).
- **Complementary combining:**
  - Saying `"scroll"` (`scroll_pending`) combines with an up/down hand gesture into `scroll_up` / `scroll_down`.
  - Saying a command (e.g. `"open chrome"`) followed by a confirmation gesture acknowledges without duplicating execution.
  - Saying `"click"` shortly after hand cursor positioning records `[multimodal: voice+cursor]`.
- **Confirmation & safety:** `shutdown` is always blocked; `close_window` and `lock_computer` require explicit confirmation when `CONFIRM_DESTRUCTIVE=true`.
- Live interaction modes (`multimodal`, `gesture_only`, `voice_only`), pause/resume, and emergency stop.

### Desktop Automation & Safety (`assistant/actions.py`)
- Centralized allowlisted Windows apps and validated `https://` website domains (never executes raw speech as shell/Python code).
- PyAutoGUI fail-safe enabled (move cursor to top-left corner).
- Safe `repeat` replay (excludes destructive/control commands).
- Automatic release of held mouse drags on pause, emergency stop, or exit.

### SQLite Database (`database.py`)
- Preserves existing `history` and `calibration` tables in `data/assistant.db`.
- Additive versioned `schema_migrations` and `settings` tables; creates a one-time pre-V3 backup copy (`data/assistant_pre_v3_backup.db`) before adding V3 tables to an existing populated on-disk DB.
- Thread-safe locking (`RLock`), `search_history()`, `stats()`, `log_error()`, `backup_database()`, and validated calibration storage.

### ML & Dataset Pipeline (`assistant/ml_pipeline.py`, `capture_dataset.py`, `evaluate_dataset.py`)
- Normalized 63-feature landmark capture to `data/gesture_dataset.csv`.
- Dataset validation (column check, non-finite row skipping, class counts).
- Train/test split with **SVM** (`--model svm`) or **Random Forest** (`--model rf`).
- Outputs holdout accuracy, weighted precision/recall/F1, confusion matrix, classification report, and saves model + `.meta.json`.
- Requires optional `requirements-ml.txt` (`scikit-learn`, `joblib`). Not installed by default; runtime cleanly uses rule-based fallback.

## Planned / Future Improvements (Not Yet Implemented)
- Pre-trained CNN or deep-learning temporal gesture model (no pre-trained model is bundled).
- Offline multilingual speech recognition for Hindi and Marathi (legacy text aliases remain in `intent_parser.py`, **but the bundled Vosk model is US English only**).
- Learned/probabilistic multimodal fusion model (current fusion is deterministic rule-based).
- Optional PySide6 UI frontend (requires installing `PySide6`, omitted here to avoid modifying `.venv`).
- Optional pluggable online LLM adapter (disabled/omitted to stay strictly offline-first).

## Architecture & Folder Structure

```text
.
├── assistant/
│   ├── __init__.py          # Package version (3.0.0)
│   ├── actions.py           # Allowlisted desktop automation & safety
│   ├── controller.py        # Runtime coordinator & thread-safe UI snapshots
│   ├── devices.py           # Camera/mic discovery & CPU/GPU backend probe
│   ├── gesture.py           # Static, dynamic, drag/drop, profiles & ML overlay
│   ├── gui.py               # Modern dark/light desktop GUI (tkinter + Pillow)
│   ├── ml_pipeline.py       # Dataset validation, SVM/RF training & model loader
│   ├── tts.py               # Non-blocking pyttsx3 speech manager
│   └── voice.py             # Offline Vosk listener, wake word & mic selection
├── config.py                # Centralized .env/env config & validation
├── database.py              # Thread-safe SQLite + safe additive migrations
├── fusion_engine.py         # Deterministic multimodal fusion & safety engine
├── intent_parser.py         # Wake-word stripping, parsing & normalization
├── main.py                  # Slim entry point (GUI default, --cli headless)
├── capture_dataset.py       # Landmark CSV dataset collector
├── evaluate_dataset.py      # SVM/RF trainer & evaluator CLI
├── tests/
│   ├── test_assistant_v2.py # V2 regression tests
│   └── test_assistant_v3.py # V3 module, fusion, ML & GUI tests
├── .env.example             # Synchronized configuration template
├── requirements.txt         # Core runtime dependencies (Python 3.10/3.11)
├── requirements-ml.txt      # Optional ML training dependencies
├── install_windows.bat      # Safe Windows venv installer
├── run_windows.bat          # Windows launcher (supports --cli)
├── data/                    # SQLite DB & optional collected CSV datasets
└── models/                  # Vosk English model & optional trained classifier
```

## Requirements & Setup (Windows 10/11)

- **Python:** 64-bit Python 3.11 (preferred) or 3.10.
- **Core packages (`requirements.txt`):** `opencv-contrib-python==4.11.0.86` (single OpenCV package — do not also install `opencv-python`), `mediapipe==0.10.21`, `numpy>=1.26,<2`, `PyAutoGUI==0.9.54`, `pyttsx3==2.98`, `vosk>=0.3.45`, `sounddevice>=0.4.6`, `python-dotenv>=1.0.1` (plus stdlib `tkinter` and `Pillow`).
- **Setup:** Run `install_windows.bat` (reuses an existing `.venv` and preserves `.env`, `data/`, and `models/`).
- **Vosk Model:** Extract `vosk-model-small-en-us-0.15` directly into `models/vosk-model-small-en-us-0.15/` so `am/`, `conf/`, and `graph/` are at the top level.

## Configuration

Copy `.env.example` to `.env` and adjust as needed. **Process environment variables always override `.env`.** See `.env.example` for all 25 documented keys, including `CAMERA_INDEX`, `MICROPHONE_INDEX`, `VOSK_MODEL_PATH`, `GESTURE_MODEL_PATH`, `GESTURE_CONFIDENCE`, `VOICE_CONFIDENCE`, `PINCH_THRESHOLD`, `CURSOR_SMOOTHING`, `GESTURE_COOLDOWN`, `GESTURE_STABILITY_FRAMES`, `VOICE_SAMPLE_RATE`, `FUSION_DEDUP_WINDOW`, `FUSION_GROUP_WINDOW`, `TTS_RATE`, `TTS_ENABLED`, `WAKE_WORD`, `WAKE_WORD_ENABLED`, `GESTURE_PROFILE`, `DYNAMIC_GESTURE_ENABLED`, `GESTURE_ENABLED`, `VOICE_ENABLED`, `GUI_THEME`, `INTERACTION_MODE`, `CONFIRM_DESTRUCTIVE`, and `LOG_LEVEL`.

## Running the Application

```powershell
# Launch V3 Desktop GUI (default)
.\run_windows.bat
# or
.\.venv\Scripts\python.exe main.py

# Headless CLI / OpenCV window mode
.\.venv\Scripts\python.exe main.py --cli
# Optional overrides: --mode gesture_only|voice_only|multimodal --camera-index 0 --mic-index 1
```

## Training a Gesture Classifier (Optional)

```powershell
# 1. Install optional ML dependencies
.\.venv\Scripts\python.exe -m pip install -r requirements-ml.txt

# 2. Capture samples for at least two gesture labels
.\.venv\Scripts\python.exe capture_dataset.py --label open_palm --count 100
.\.venv\Scripts\python.exe capture_dataset.py --label fist --count 100
.\.venv\Scripts\python.exe capture_dataset.py --label peace --count 100

# 3. Train, evaluate, and save model (SVM or Random Forest)
.\.venv\Scripts\python.exe evaluate_dataset.py --model svm --save models/gesture_classifier.joblib
# or
.\.venv\Scripts\python.exe evaluate_dataset.py --model rf --save models/gesture_classifier.joblib
```

When `models/gesture_classifier.joblib` exists and `joblib`/`scikit-learn` are installed, `GestureEngine` loads it automatically and falls back to rule-based recognition if confidence is below threshold or the model is missing.

## Running Automated Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## GPU & Performance Notes

Verified on this machine (`NVIDIA GeForce RTX 2050`, 4 GB VRAM, Driver `610.91`):
- `opencv-contrib-python==4.11.0.86` reports `cv2.cuda.getCudaEnabledDeviceCount() == 0`.
- `jax` defaults to CPU (`[CpuDevice(id=0)]`).
- `mediapipe==0.10.21` (`mp.solutions.hands`) and `vosk==0.3.45` run on **CPU** on Windows desktop Python.
- Therefore, the assistant uses CPU execution cleanly with no unnecessary CUDA/GPU packages.

## Known Limitations & Troubleshooting

- Offline voice recognition supports **US English only** with the bundled model.
- No trained ML gesture model is bundled until you collect data and run `evaluate_dataset.py`.
- Multimodal fusion is deterministic rule-based, not a trained neural model.
- Live hardware tests (camera, microphone, speaker, desktop automation) must be run manually on your desktop session.
- If the webcam or microphone is unavailable, the assistant logs a clear warning and allows the other modality to keep running.
- If `tkinter` cannot find a display (headless server), use `python main.py --cli`.
