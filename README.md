# Multimodal Intelligent Gesture and Voice Response Assistant for Offline Desktop Control

**Repository:** [Bhagyashree-Patil007/Multimodal-Intelligent-Gesture-and-Voice-Response-Assistant-for-Offline-Desktop-Control](https://github.com/Bhagyashree-Patil007/Multimodal-Intelligent-Gesture-and-Voice-Response-Assistant-for-Offline-Desktop-Control)

## 🧭 Project Overview

This is a Windows-oriented desktop assistant that combines webcam hand tracking and offline English speech recognition to control common desktop actions. MediaPipe recognizes hand landmarks, Vosk transcribes speech locally, and a deterministic fusion engine filters and coordinates commands before the allowlisted action layer executes them.

The application has a Tkinter desktop GUI and a terminal/OpenCV-preview mode. It can run with one modality if the other device or model is unavailable. Recognition is local; commands that open websites or perform web searches use the browser and need a network connection.

## ❗ Problem Statement

Desktop control commonly depends on a keyboard and mouse, which may be inconvenient or inaccessible in some situations. This project explores an alternative local interface using hand gestures and spoken commands while keeping desktop actions explicit and applying basic safety checks.

## 🎯 Project Objectives

- Provide local webcam gesture tracking and offline speech-to-command recognition.
- Support either modality independently as well as a combined interaction mode.
- Route recognized inputs through a confidence-aware, explainable command coordinator.
- Restrict desktop automation to implemented actions instead of executing arbitrary spoken text as code.
- Persist command history and user preferences locally.
- Offer an optional, small-data gesture-classifier training and evaluation workflow.

## ✨ Key Features

- Real-time MediaPipe tracking of one hand, cursor control, static poses, pinches, and optional swipe gestures.
- Offline US English speech recognition with Vosk and microphone selection.
- Optional wake-word gating and pause/resume listening controls.
- Rule-based multimodal command filtering, deduplication, conflict rejection, and selected complementary combinations.
- Configurable gesture profiles, thresholds, interaction modes, and destructive-action confirmation.
- Tkinter GUI with dashboard, camera preview, voice transcript, searchable history, settings, and dark/light themes.
- Non-blocking `pyttsx3` speech feedback with text output if speech initialization fails.
- SQLite persistence for history, calibration, and GUI settings.
- Optional SVM or Random Forest model training from collected MediaPipe landmarks.

## 🆕 What's New in the Latest V2/V3 Upgrade

The current package reports version **3.0.0**. V2 compatibility helpers remain exposed from `main.py`, and the V2 tests are retained. The following comparison describes code present in this repository; it is not a claim about an exhaustive release history.

| Area | Current implementation |
|---|---|
| Application structure | Runtime modules are organized in `assistant/`; `main.py` launches the GUI by default or the CLI/OpenCV preview with `--cli`. |
| Gesture input | Adds dynamic swipe detection, four selectable gesture profiles, drag-and-drop, pose stability filtering, and an optional trained-classifier overlay. |
| Voice input | Uses continuous offline Vosk recognition, word-confidence extraction, microphone configuration, optional wake-word gating, and listening controls. |
| Fusion and safety | Adds modality modes, duplicate and conflict filtering, voice-plus-gesture scroll combining, confirmation handling, and an always-blocked shutdown command. |
| User interface | Adds a multi-page Tkinter GUI, device scanning, live status and camera telemetry, settings controls, command history, and persisted themes/preferences. |
| Persistence and lifecycle | Adds settings/schema migration storage and coordinates worker, GUI, speech, and controller shutdown behavior. |
| ML workflow | Adds landmark CSV capture, dataset validation, SVM/Random Forest training and metrics, and optional model loading with rule-based fallback. |

These features are implemented. The future-enhancement section below lists ideas that are **not** implemented in the current repository.

## 🧩 System Architecture

`main.py` loads the settings and creates an `AssistantController`. The controller owns the database, fusion engine, desktop actions, speech manager, gesture worker, and voice worker. The GUI reads thread-safe controller snapshots and sends start/stop/settings requests back to the controller. In CLI mode the controller starts the enabled workers and shows the OpenCV camera window.

Gesture commands and parsed voice commands both reach `FusionEngine`. It validates source and confidence, applies interaction-mode and safety rules, logs decisions, then dispatches accepted commands to `DesktopActions`. The gesture worker also moves the cursor directly through PyAutoGUI. The optional dataset tools are a separate capture/train workflow; a trained model can be loaded by the gesture engine at runtime.

### Module responsibilities

| Module | Responsibility and integration |
|---|---|
| `main.py` | Loads `SETTINGS`, supports CLI options, and launches `AssistantController` with either `AssistantGUI` or the terminal/OpenCV-preview loop. It retains V2 compatibility helpers. |
| `config.py` | Loads `.env` without overriding existing process environment variables; validates values and resolves model paths relative to the project root. |
| `database.py` | Provides thread-safe SQLite history, calibration, settings, schema tracking, search/statistics, and backup operations. |
| `fusion_engine.py` | Normalizes incoming commands, checks confidence/mode/safety, deduplicates or rejects events, coordinates confirmations, and calls the action and notification callbacks. |
| `intent_parser.py` | Converts recognized speech into canonical command identifiers, handles optional wake-word stripping, dynamic text arguments, and phrase matching. Fusion also uses its normalization helper. |
| `assistant/actions.py` | Implements allowlisted desktop, keyboard, media, app, and website actions; handles PyAutoGUI fail-safe behavior and releases held drag inputs. |
| `assistant/controller.py` | Owns and coordinates runtime components, starts/stops worker threads, applies and persists preferences, and provides thread-safe status, frame, and transcript snapshots. |
| `assistant/devices.py` | Enumerates cameras and microphones and reports detected OpenCV CUDA/GPU and MediaPipe/Vosk backend information. |
| `assistant/gesture.py` | Captures webcam frames, tracks MediaPipe landmarks, moves the cursor, classifies pinches/poses/swipes, applies profiles and stability/cooldown rules, and optionally consults a trained model. |
| `assistant/gui.py` | Implements the dashboard, camera, voice, history, and settings views; polls controller snapshots on the Tkinter event loop and coordinates clean exit. |
| `assistant/ml_pipeline.py` | Normalizes 21 landmarks to 63 values, validates CSV data, trains/evaluates optional classifiers, and loads saved models. |
| `assistant/tts.py` | Queues and deduplicates spoken responses on a worker thread; also reports response text to the controller. |
| `assistant/voice.py` | Opens the selected microphone, runs the Vosk recognizer, handles listening/wake-word state, parses commands, and emits transcript/status events. |
| `capture_dataset.py` | Captures labeled hand landmarks from a webcam into the dataset CSV. |
| `evaluate_dataset.py` | Validates the dataset, trains and evaluates an SVM or Random Forest, and optionally saves a model and metadata. |

## 🔀 Architecture Diagram

```mermaid
flowchart LR
    Entry["main.py"] --> Controller["AssistantController"]
    Config["config.py / .env"] --> Controller
    Controller --> GUI["AssistantGUI"]
    GUI -->|"controls and preferences"| Controller
    Controller -->|"status, frames, transcripts"| GUI

    Controller -->|"starts and configures"| Gesture
    Controller -->|"starts and configures"| Voice
    Camera["Webcam"] --> Gesture["GestureEngine"]
    Microphone["Microphone"] --> Voice["VoiceEngine (Vosk)"]
    Voice --> Parser["intent_parser.py"]
    Parser -->|"parsed command"| Controller
    Gesture -->|"gesture event"| Controller
    Controller --> Fusion["FusionEngine"]

    Gesture -->|"cursor movement (PyAutoGUI)"| Desktop["Desktop / Windows actions"]
    Fusion -->|"accepted command"| Actions["DesktopActions"]
    Actions --> Desktop
    Fusion -->|"notifications"| Speech["SpeechManager (pyttsx3)"]
    Actions -->|"spoken feedback"| Speech
    Speech --> Speakers["System audio"]
    Speech -->|"latest response"| Controller

    Controller -->|"preferences and errors"| Database["SQLite database"]
    Fusion -->|"event results"| Database
    GUI -->|"history search"| Database
    Database -->|"saved preferences"| Controller

    DatasetCamera["Webcam (dataset capture)"] --> Capture["capture_dataset.py"]
    Capture -->|"normalized landmark samples"| CSV["data/gesture_dataset.csv"]
    CSV --> Evaluate["evaluate_dataset.py"]
    Evaluate -->|"optional model + metadata"| Model["models/gesture_classifier.joblib"]
    Model -->|"optional static-pose classifier"| Gesture
```

The gesture worker moves the cursor directly; discrete gesture events go through the controller and fusion engine. GUI history search accesses the controller's database. Website/search actions open a browser; no online language model or cloud speech service is part of the command-recognition flow.

## 🛠️ Technology Stack

| Component | Technology |
|---|---|
| Language/runtime | Python 3.10 or 3.11, 64-bit |
| Camera and hand tracking | OpenCV contrib and MediaPipe |
| Voice recognition | Vosk offline recognizer and `sounddevice` |
| Desktop automation | PyAutoGUI and Windows app/OS interfaces |
| Speech output | `pyttsx3` |
| Desktop interface | Python `tkinter`/`ttk`; GUI imports Pillow (`PIL`) |
| Persistence | SQLite via Python standard library |
| Configuration | `python-dotenv` and `.env` |
| Optional gesture ML | scikit-learn and joblib, listed in `requirements-ml.txt` |
| Automated tests | `unittest`-based tests runnable with pytest |

Pillow is a direct runtime dependency declared as `Pillow>=9,<13` in `requirements.txt`. The CLI avoids importing the GUI module, but `main.py` still requires the core runtime dependencies.

## 📁 Project Folder Structure

```text
.
├── assistant/
│   ├── __init__.py
│   ├── actions.py
│   ├── controller.py
│   ├── devices.py
│   ├── gesture.py
│   ├── gui.py
│   ├── ml_pipeline.py
│   ├── tts.py
│   └── voice.py
├── tests/
│   ├── test_assistant_v2.py
│   └── test_assistant_v3.py
├── data/                       # Local SQLite database and collected dataset
├── models/                     # Local Vosk model and optional trained classifier
├── main.py
├── config.py
├── database.py
├── fusion_engine.py
├── intent_parser.py
├── capture_dataset.py
├── evaluate_dataset.py
├── requirements.txt
├── requirements-ml.txt
├── .env.example
├── .gitignore
├── install_windows.bat
└── run_windows.bat
```

The local database, `.env`, virtual environment, and Vosk model directories are excluded by `.gitignore`. A clone may therefore need its own Vosk model and local runtime data.

## 💻 Prerequisites

- Windows 10/11 desktop session for the provided batch scripts and Windows-specific actions.
- 64-bit Python **3.11 preferred** or **3.10**. The installer checks for these versions; other versions are not certified by the repository scripts.
- Webcam for gesture tracking and dataset capture.
- Microphone for voice recognition; speakers/headphones for audible TTS.
- An extracted US English Vosk model for voice input.
- A graphical desktop session for the Tkinter GUI and desktop automation.

OpenCV, MediaPipe, Vosk, and `sounddevice` are installed from the core requirements. The project does not require CUDA: the backend report identifies OpenCV CUDA availability while MediaPipe and Vosk are reported as CPU backends.

## 🪟 Installation and Setup (Windows)

From the project directory, run the supplied installer:

```bat
install_windows.bat
```

The script selects an available 64-bit Python 3.11 or 3.10, creates `.venv` if needed, installs/upgrades packaging tools and core requirements, copies `.env.example` to `.env` only when `.env` does not already exist, and creates `data` and `models` directories. If `.venv` already exists, it is reused only when it uses Python 3.10 or 3.11. The script does not delete the environment or local project data.

The installer does **not** install the optional ML dependencies or download a Vosk model.

## 🧪 Virtual Environment Setup

To create and activate the environment manually in PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Use `py -3.10` instead if Python 3.11 is unavailable. If PowerShell does not allow activation, run commands using the environment's interpreter directly, for example:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 📦 Dependency Installation

With `.venv` activated, install runtime dependencies:

```powershell
python -m pip install -r requirements.txt
```

The manifest pins `opencv-contrib-python==4.11.0.86` and `mediapipe==0.10.21`, declares `Pillow>=9,<13`, and constrains NumPy to `>=1.26,<2`. Avoid installing `opencv-python` alongside `opencv-contrib-python`; the installer warns if it detects that duplicate package.

For gesture-model training/evaluation only, install:

```powershell
python -m pip install -r requirements-ml.txt
```

The optional manifest contains scikit-learn and joblib. The base app can use rule-based gestures without them.

## ⚙️ Environment Configuration

Copy `.env.example` to `.env` if the installer has not already done so. Relative model paths are resolved from the project root. Process environment variables take precedence over `.env`; GUI preferences saved in SQLite can override the initial values for settings the GUI persists.

| Variable | Default | Purpose |
|---|---:|---|
| `CAMERA_INDEX` | `0` | Webcam index used by gesture tracking and dataset capture by default. |
| `MICROPHONE_INDEX` | empty | Input device index; empty selects the system default microphone. |
| `VOSK_MODEL_PATH` | `models/vosk-model-small-en-us-0.15` | Vosk model directory; relative paths resolve from the project root. |
| `GESTURE_MODEL_PATH` | `models/gesture_classifier.joblib` | Optional trained classifier file; absent/unloadable models use rule-based recognition. |
| `GESTURE_CONFIDENCE` | `0.70` | Minimum gesture confidence accepted by fusion and the optional model-prediction threshold. |
| `VOICE_CONFIDENCE` | `0.62` | Minimum voice confidence accepted by fusion. |
| `PINCH_THRESHOLD` | `0.045` | Maximum normalized thumb-to-finger distance treated as a pinch; must be greater than `0` and at most `1`. |
| `CURSOR_SMOOTHING` | `0.28` | Cursor/landmark smoothing factor; greater values respond more quickly, within the accepted range. |
| `GESTURE_COOLDOWN` | `0.55` | Minimum interval between emitted gesture actions, in seconds. |
| `GESTURE_STABILITY_FRAMES` | `3` | Consecutive pose frames required before a static gesture is emitted. |
| `VOICE_SAMPLE_RATE` | `16000` | Mono audio sample rate passed to Vosk and `sounddevice`. |
| `FUSION_DEDUP_WINDOW` | `0.65` | Time window, in seconds, for same-command duplicate/conflict filtering. |
| `FUSION_GROUP_WINDOW` | `1.20` | Time window, in seconds, for grouping cross-modal agreement and complementary events. |
| `TTS_RATE` | `175` | Speech rate used by `pyttsx3` (accepted range: 80–350). |
| `LOG_LEVEL` | `INFO` | Python logging level: `DEBUG`, `INFO`, `WARNING`, `ERROR`, or `CRITICAL`. |
| `WAKE_WORD` | `assistant` | Word required at the start of a phrase when wake-word gating is enabled. |
| `WAKE_WORD_ENABLED` | `false` | Enables wake-word gating for voice commands. |
| `GESTURE_PROFILE` | `default` | Static/dynamic gesture mapping: `default`, `presentation`, `media`, or `accessibility`. |
| `DYNAMIC_GESTURE_ENABLED` | `true` | Enables velocity/displacement-based swipe detection. |
| `GESTURE_ENABLED` | `true` | Enables the gesture worker by default. |
| `VOICE_ENABLED` | `true` | Enables the voice worker by default. |
| `TTS_ENABLED` | `true` | Enables audible speech output; text responses are still reported if disabled. |
| `GUI_THEME` | `dark` | Initial GUI theme: `dark` or `light`. |
| `INTERACTION_MODE` | `multimodal` | Input mode: `multimodal`, `gesture_only`, or `voice_only`. |
| `CONFIRM_DESTRUCTIVE` | `true` | Requires explicit confirmation before `close_window` and `lock_computer`. `shutdown` remains blocked regardless. |

Boolean settings accept `true/false`, `1/0`, `yes/no`, or `on/off`. Numeric values are validated at startup; invalid values raise a configuration error.

### Vosk model setup

Voice recognition needs an extracted Vosk English model. Set `VOSK_MODEL_PATH` to its directory; the default expects:

```text
models/vosk-model-small-en-us-0.15/
├── am/
├── conf/
└── graph/
```

The repository does not include a model-download script or specify a download URL. Obtain a compatible English Vosk model separately and extract it so `am`, `conf`, and `graph` are directly inside the configured directory. Without a valid model, voice input reports unavailable while gesture control can continue.

## ▶️ How to Run the Application

The batch launcher activates `.venv` and forwards its arguments:

```bat
run_windows.bat
```

Or, from an activated environment:

```powershell
python main.py
```

The GUI starts by default. To run the terminal control loop with an OpenCV camera preview instead:

```powershell
python main.py --cli
```

`--no-gui` is an alias for `--cli`. Startup options can override the mode or device indexes:

```powershell
python main.py --mode voice_only --mic-index 1
python main.py --mode gesture_only --camera-index 0
```

Available modes are `multimodal`, `gesture_only`, and `voice_only`. `run_windows.bat` requires that `install_windows.bat` has created `.venv`.

## ✋ Gesture Recognition Features

`assistant/gesture.py` uses OpenCV and MediaPipe to track one hand with 21 landmarks. It smooths landmark and cursor movement and maps the index fingertip to the desktop cursor. Gesture operation includes:

- **Pinch actions:** thumb/index for left click, thumb/middle for right click, and thumb/ring for double click. Pinches are edge-triggered.
- **Drag-and-drop:** holding the index pinch initiates a drag; releasing the pinch or losing the hand releases it.
- **Static poses:** open palm, fist, peace, three fingers, and pinky up. Pose stability frames and cooldown reduce repeated detections.
- **Dynamic gestures:** left/right/up/down swipes use palm movement, dominant-axis filtering, and cooldown. These can be disabled.
- **Profiles:** `default`, `presentation`, `media`, and `accessibility` map poses/swipes to different commands.
- **Optional classifier:** an available trained model may classify static poses; low-confidence or unavailable model predictions fall back to rule-based classification. Pinches and swipes are detected separately.

The camera screen reports the detected gesture, confidence, cursor state, profile, classifier source, and approximate FPS.

## 🎙️ Voice Recognition Features

`assistant/voice.py` streams mono audio from the selected microphone to the local Vosk recognizer. The default sample rate is 16 kHz. There is no cloud speech-recognition dependency in this path. When Vosk provides per-word scores, the voice engine combines mean acoustic confidence with parser confidence before submitting a command.

Voice commands cover implemented app/site opening, web search, dictation, keyboard and Office-style shortcuts, media/volume, scrolling, window and presentation controls, screenshots, time/date, mode changes, listening controls, confirmation/cancellation, and assistant lifecycle actions. Examples include:

```text
open calculator
search for Python documentation
type meeting starts at ten
scroll up
switch window
next slide
stop listening
```

With `WAKE_WORD_ENABLED=true`, a configured leading wake word is required before the phrase is parsed. `start listening` and `stop listening` are command intents; listening can also be toggled in the GUI. Recognition language depends on the configured Vosk model; the included/default model path is US English.

## 🔗 Multimodal Fusion Engine

`fusion_engine.py` is deterministic and rule-based, not a learned fusion model. It accepts `voice`, `gesture`, `dynamic_gesture`, and `system` events and:

- Rejects invalid sources, empty commands, invalid confidence values, low-confidence commands, and inputs disabled by the active mode.
- Suppresses repeated same-source commands within the configured deduplication interval and suppresses matching cross-source commands in the grouping interval.
- Rejects selected opposing commands close together, including scroll direction, volume, browser navigation, slide navigation, and minimize/maximize pairs.
- Combines a voice `scroll` request with a subsequent up/down gesture; recognizes recent cursor movement as context for a voice click.
- Treats a confirmation gesture/word after an already-executed command as agreement rather than executing that command twice.
- Supports pause/resume and emergency stop. Emergency stop clears pending operations, pauses fusion, stops workers through the controller, and releases held drag input.

`close_window` and `lock_computer` require explicit confirmation when `CONFIRM_DESTRUCTIVE=true` (the default). `shutdown` is always blocked, including if a confirmation is offered.

## 🧠 Intent Recognition and Command Processing

Voice phrases are parsed by `intent_parser.py` into canonical command names and confidence scores. The parser supports exact phrase matches, whole-phrase matches, fuzzy phrase matching, and argument-bearing commands for dictation, search, websites, document search, font changes, and ribbon tabs. Empty, noise-only, or unrecognized speech is not dispatched.

The runtime flow is:

1. `VoiceEngine` recognizes speech and asks the parser for a command.
2. `GestureEngine` classifies a pose, pinch, or swipe and emits a command.
3. `AssistantController` forwards either event to `FusionEngine`.
4. Fusion applies validation, mode, confidence, deduplication, conflict, and confirmation rules.
5. Accepted commands reach `DesktopActions`, which executes the mapped action and returns a result for history and feedback.

Desktop actions are explicit implementations using PyAutoGUI, a small Windows application allowlist, and validated website URLs. The assistant does not execute raw speech as Python or shell commands. Voice dictionaries retain Hindi/Marathi aliases, but the bundled/default Vosk model is English-only; these aliases do not provide multilingual speech recognition.

## 🖥️ GUI and User Settings

`assistant/gui.py` uses Tkinter/ttk and Pillow. It provides:

- **Dashboard:** assistant, camera, microphone, voice, gesture, and mode status; compute-backend summary, history counters, and latest response.
- **Live Camera:** preview with landmarks and gesture/cursor/classifier telemetry.
- **Voice Assistant:** listening toggle, recognized phrase, parsed command, confidence, response, and recent transcript table.
- **Command History:** searchable history filtered by source.
- **Settings:** device selection/scanning, mode, profile, theme, wake word, confidence and gesture controls, speech rate, feature switches, and destructive confirmation.
- **Control bar:** start, pause/resume, stop, emergency stop, and exit.

Settings changed through the GUI are persisted in SQLite. Camera capture, speech recognition, and automation run on workers; the Tkinter main thread polls snapshots and updates the UI. CLI mode is not a GUI and shows an OpenCV preview window.

## 🔊 Text-to-Speech Functionality

`assistant/tts.py` uses `pyttsx3` on a queue-backed worker so response speech does not block gesture/voice event processing. It suppresses identical messages repeated within a short interval and applies `TTS_RATE`. If TTS is disabled or engine initialization fails, responses are still printed/reported as text; audible output depends on a working system speech driver and speakers.

## 🗃️ Database Management

`database.py` stores local data in `data/assistant.db` by default:

- `history`: command/event source, timestamp, confidence, and result.
- `calibration`: validated pinch and sensitivity values.
- `settings`: persisted GUI preferences.
- `schema_migrations`: schema-version tracking.

The SQLite connection is configured for cross-thread use and operations are guarded by a re-entrant lock. The module also supports history search/statistics, error logging, and consistent database backups. On an existing populated on-disk database, the additive settings migration creates a one-time `assistant_pre_v3_backup` copy before adding the new settings table if that backup is not already present. Local database and backup files are ignored by Git.

## 🤖 Machine Learning Pipeline

The default gesture behavior is rule-based. Optional model training uses scikit-learn and joblib from `requirements-ml.txt`; no trained gesture classifier is included by default. Each sample represents the 21 MediaPipe hand landmarks normalized to a 63-value vector. The pipeline validates the CSV header and finite values, skips invalid rows, and requires at least 10 valid samples across at least two labels.

`evaluate_dataset.py` trains either an SVM (`svm`) or Random Forest (`rf`) and reports holdout accuracy, weighted precision/recall/F1, confusion matrix, and classification report. Saved model metadata is written alongside the `.joblib` file as `.meta.json`. At runtime the gesture engine may use the saved classifier for static pose predictions and uses rule-based fallback when it is absent or does not meet the configured confidence threshold. This optional model does not replace the rule-based dynamic swipe or pinch detectors.

## 📊 Dataset Collection and Evaluation

With the webcam available and the virtual environment activated, collect samples for at least two gesture labels:

```powershell
python capture_dataset.py --label open_palm --count 100
python capture_dataset.py --label fist --count 100
python capture_dataset.py --label peace --count 100
```

The default output is `data/gesture_dataset.csv`; use `--output` to select another CSV and `--camera` to override the camera index. Press `Q` in the capture window to stop early.

Install optional ML dependencies as described above, then train/evaluate and save a model:

```powershell
python evaluate_dataset.py --model svm --save models/gesture_classifier.joblib
```

Use `--model rf` for Random Forest, `--dataset` for another CSV, or `--no-save` to evaluate without writing a model. The evaluation uses a holdout split; metrics depend on the collected samples and are not a guarantee of real-world recognition accuracy.

## ✅ Running Automated Tests

The repository's two test modules use Python `unittest` tests and mocks for many device-dependent paths. The current local development environment reports **34 automated tests passing**. In the activated virtual environment, install pytest and run:

```powershell
python -m pip install pytest
python -m pytest tests/ -v
```

Automated tests do not guarantee that a physical webcam, microphone, speaker, or desktop automation action will work on a particular computer. Those scenarios require manual testing on the target Windows desktop.

## 🧰 Troubleshooting

| Symptom | Checks |
|---|---|
| `run_windows.bat` says setup is required | Run `install_windows.bat` first and verify `.venv\Scripts\python.exe` exists. |
| Installer rejects Python | Use 64-bit Python 3.10 or 3.11; the installer prefers 3.11. |
| Voice says model unavailable | Check that `VOSK_MODEL_PATH` points to the extracted model directory and that its `am`, `conf`, and `graph` entries are directly inside it. |
| Camera is unavailable | Check `CAMERA_INDEX`, camera permissions, and whether another application is using the webcam. Voice can continue without gesture input. |
| Microphone is unavailable | Check device permissions and `MICROPHONE_INDEX`; an empty value selects the system default. Gesture input can continue without voice. |
| GUI fails while importing `PIL` | In the activated environment, run `python -m pip install -r requirements.txt`; the core manifest declares `Pillow>=9,<13`. |
| Speech is printed but not heard | Check `TTS_ENABLED`, the Windows speech driver, and the selected audio output. TTS initialization failure falls back to text feedback. |
| PyAutoGUI stops an action | Its fail-safe is enabled; moving the cursor to the upper-left corner aborts automation. |
| OpenCV package conflict warning | Avoid installing both `opencv-python` and the required `opencv-contrib-python` package in the same environment. |
| GUI cannot start in a non-desktop session | Use `python main.py --cli`; this mode still opens the OpenCV camera preview and is not a no-display/headless hardware mode. |

## ⚠️ Limitations

- Voice recognition is local and model-dependent; the default Vosk model is US English. Phrase aliases in the parser do not add Hindi or Marathi acoustic recognition.
- Camera, microphone, speaker, and application availability depend on the local Windows session and device permissions.
- Gesture classification is rule-based unless the user trains and supplies an optional model. The fusion engine is deterministic, not a learned AI model.
- MediaPipe and Vosk run on CPU according to the backend report. OpenCV CUDA detection does not imply that these components use a GPU.
- Website opening and web search invoke the browser and are not offline operations.
- No claim is made that the application is production-ready or that hardware behavior is covered by automated tests.

## 🚀 Future Enhancements

The following are not implemented in the current code:

- A pre-trained CNN or deep-learning temporal gesture model.
- Offline multilingual speech recognition for Hindi and Marathi.
- Learned or probabilistic multimodal fusion.
- An optional PySide6 frontend.
- An optional online LLM adapter.

## 🤝 Contributing

Contributions can be proposed through the repository's [GitHub page](https://github.com/Bhagyashree-Patil007/Multimodal-Intelligent-Gesture-and-Voice-Response-Assistant-for-Offline-Desktop-Control). Keep changes scoped, document user-facing behavior, and run the automated tests for code changes. Hardware-dependent behavior should be described separately from mocked test coverage. No project-specific contribution guide is present in this repository.

## 📄 License

No license file was found in the repository. No license is declared here; consult the repository owner before redistributing or reusing the project.
