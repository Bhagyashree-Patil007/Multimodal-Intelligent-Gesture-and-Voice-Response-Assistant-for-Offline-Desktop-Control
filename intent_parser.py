"""Command parsing, wake-word handling, and normalization for offline English voice commands.

Note: Phrase dictionaries retain legacy Hindi/Marathi alias entries for future
multilingual expansion, but the bundled Vosk model (vosk-model-small-en-us-0.15)
recognizes English speech only.
"""
from __future__ import annotations

import difflib
import re
import unicodedata

PHRASES: dict[str, list[str]] = {
    "open_chrome": [
        "open chrome",
        "start chrome",
        "launch chrome",
        "open google chrome",
        "chrome",
    ],
    "open_calculator": [
        "open calculator",
        "open the calculator",
        "calculator kholo",
        "कैलकुलेटर खोलो",
        "कॅल्क्युलेटर उघडा",
    ],
    "open_notepad": [
        "open notepad",
        "open the notepad",
        "notepad kholo",
        "नोटपैड खोलो",
        "नोटपॅड उघडा",
    ],
    "open_browser": [
        "open browser",
        "open the browser",
        "open google",
        "browser kholo",
        "ब्राउज़र खोलो",
        "ब्राउजर उघडा",
        "इंटरनेट खोलो",
        "इंटरनेट उघडा",
    ],
    "open_youtube": [
        "open youtube",
        "open you tube",
        "open u tube",
        "open youtub",
        "youtube kholo",
        "you tube kholo",
        "यूट्यूब खोलो",
        "यूट्यूब उघडा",
        "युट्युब उघडा",
        "यूट्यूब चालू करा",
        "यूट्यूब सुरू करा",
        "यूट्यूब शुरू करो",
    ],
    "open_gmail": ["open gmail", "open mail", "open email"],
    "open_github": ["open github", "open git hub"],
    "open_word": [
        "open word",
        "open microsoft word",
        "start word",
        "word kholo",
        "वर्ड खोलो",
        "वर्ड उघडा",
    ],
    "open_excel": [
        "open excel",
        "open microsoft excel",
        "start excel",
        "excel kholo",
        "एक्सेल खोलो",
        "एक्सेल उघडा",
    ],
    "open_powerpoint": [
        "open powerpoint",
        "open power point",
        "start powerpoint",
    ],
    "open_paint": [
        "open paint",
        "start paint",
        "paint kholo",
        "पेंट खोलो",
        "पेंट उघडा",
    ],
    "open_file_explorer": ["open file explorer", "open explorer"],
    "open_task_manager": ["open task manager", "start task manager"],
    "open_settings": ["open settings", "open windows settings"],
    "open_chatgpt": ["open chatgpt", "open chat gpt"],
    "open_wikipedia": ["open wikipedia"],
    "open_maps": ["open google maps", "open maps"],
    "scroll_up": [
        "scroll up",
        "page up",
        "upar scroll karo",
        "ऊपर स्क्रॉल करो",
        "वर स्क्रोल करा",
    ],
    "scroll_down": [
        "scroll down",
        "page down",
        "neeche scroll karo",
        "नीचे स्क्रॉल करो",
        "खाली स्क्रोल करा",
    ],
    "scroll_pending": ["scroll"],
    "go_back": ["go back", "navigate back", "previous page"],
    "go_forward": ["go forward", "navigate forward", "next page"],
    "refresh_page": ["refresh page", "reload page", "refresh", "reload"],
    "volume_up": [
        "volume up",
        "increase volume",
        "louder",
        "turn volume up",
        "आवाज बढ़ाओ",
        "आवाज वाढवा",
    ],
    "volume_down": [
        "volume down",
        "decrease volume",
        "quieter",
        "turn volume down",
        "आवाज कम करो",
        "आवाज कमी करा",
    ],
    "mute": [
        "mute",
        "mute volume",
        "unmute",
        "आवाज बंद करो",
        "आवाज बंद करा",
        "म्यूट करा",
    ],
    "play_music": ["play music", "start music", "play song"],
    "pause_music": ["pause music", "stop music", "pause song"],
    "resume_music": ["resume music", "continue music", "unpause music"],
    "pause_media": ["play pause", "pause media", "resume media"],
    "next_track": ["next track", "next song", "skip song"],
    "prev_track": ["previous track", "previous song", "last song"],
    "switch_window": ["switch window", "next window", "alt tab", "change window"],
    "minimize_window": ["minimize window", "minimize this window", "minimize"],
    "maximize_window": ["maximize window", "maximize this window", "maximize"],
    "lock_computer": ["lock computer", "lock screen", "lock pc"],
    "next_slide": ["next slide", "advance slide"],
    "prev_slide": ["previous slide", "prev slide", "last slide"],
    "start_presentation": ["start presentation", "start slideshow", "present"],
    "end_presentation": ["end presentation", "exit presentation", "stop slideshow"],
    "take_screenshot": [
        "take screenshot",
        "take a screenshot",
        "screenshot",
        "capture screen",
        "स्क्रीनशॉट लो",
        "स्क्रीनशॉट घ्या",
    ],
    "undo": ["undo that", "undo", "पूर्ववत करा"],
    "redo": ["redo that", "redo"],
    "copy": ["copy that", "copy"],
    "paste": ["paste that", "paste"],
    "cut": ["cut that", "cut"],
    "repeat": ["do it again", "repeat that", "repeat", "repeat last action", "पुन्हा करा"],
    "what_time": [
        "what time is it",
        "tell me the time",
        "current time",
        "time now",
        "time",
        "समय क्या है",
        "वेळ किती झाली",
    ],
    "what_date": [
        "what date is it",
        "what is the date",
        "today's date",
        "todays date",
        "date",
        "today",
    ],
    "stop_listening": ["stop listening", "pause listening", "mute microphone"],
    "start_listening": ["start listening", "resume listening"],
    "pause_assistant": ["pause assistant"],
    "resume_assistant": ["resume assistant"],
    "gesture_mode": ["gesture mode", "gesture only", "switch to gesture mode"],
    "voice_mode": ["voice mode", "voice only", "switch to voice mode"],
    "multimodal_mode": ["multimodal mode", "both modes", "combined mode"],
    "stop_assistant": [
        "stop assistant",
        "exit assistant",
        "quit assistant",
        "close assistant",
        "assistant stop",
        "बंद करो",
        "थांबा",
        "असिस्टंट बंद करा",
    ],
    "help": [
        "help",
        "what can you do",
        "commands",
        "show commands",
        "मदत",
        "मदत करा",
        "मदत चाहिए",
    ],
    "confirm": ["confirm", "yes", "ok", "okay", "हां", "हाँ", "हो"],
    "cancel": ["cancel", "no", "never mind", "नहीं", "नाही"],
    "greeting": ["hello", "hey assistant", "hi assistant"],
    "thanks": ["thank you", "thanks"],
    "left_click": ["left click", "click"],
    "right_click": ["right click"],
    "double_click": ["double click"],
}

# Filler/noise utterances that Vosk frequently emits from silence or clicks.
_NOISE_WORDS = {"huh", "uh", "um", "hmm", "er", "ah", "oh", "the", "a", "an"}

_COMMAND_CANONICAL_MAP: dict[str, str] = {
    "screenshot": "take_screenshot",
    "open google": "open_browser",
    "google": "open_browser",
    "chrome": "open_chrome",
    "youtube": "open_youtube",
    "gmail": "open_gmail",
    "github": "open_github",
    "chatgpt": "open_chatgpt",
    "wikipedia": "open_wikipedia",
    "maps": "open_maps",
    "save document": "shortcut:save",
    "save workbook": "shortcut:save",
    "save file": "shortcut:save",
    "save": "shortcut:save",
    "select all": "shortcut:select_all",
    "select everything": "shortcut:select_all",
    "undo that": "undo",
    "redo that": "redo",
    "copy that": "copy",
    "paste that": "paste",
    "cut that": "cut",
    "bold": "format:bold",
    "bold this": "format:bold",
    "make bold": "format:bold",
    "italic": "format:italic",
    "italic this": "format:italic",
    "make italic": "format:italic",
    "underline": "format:underline",
    "underline this": "format:underline",
    "increase font size": "shortcut:font_up",
    "make font bigger": "shortcut:font_up",
    "font size up": "shortcut:font_up",
    "decrease font size": "shortcut:font_down",
    "make font smaller": "shortcut:font_down",
    "font size down": "shortcut:font_down",
    "new line": "shortcut:enter",
    "next line": "shortcut:enter",
    "press enter": "shortcut:enter",
    "enter": "shortcut:enter",
    "press tab": "press_tab",
    "tab key": "press_tab",
    "press escape": "press_escape",
    "escape": "press_escape",
    "press backspace": "press_backspace",
    "backspace": "press_backspace",
    "press delete": "press_delete",
    "delete": "press_delete",
    "press space": "press_space",
    "space": "press_space",
    "scroll up": "scroll_up",
    "scroll down": "scroll_down",
    "scroll": "scroll_pending",
    "volume up": "volume_up",
    "volume down": "volume_down",
    "exit assistant": "stop_assistant",
    "quit assistant": "stop_assistant",
    "close assistant": "stop_assistant",
    "stop assistant": "stop_assistant",
    "close current window": "close_window",
    "time": "what_time",
    "date": "what_date",
    "today": "what_date",
    "hello": "greeting",
    "hey assistant": "greeting",
    "thank you": "thanks",
    "thanks": "thanks",
    "click": "left_click",
    "swipe_left": "go_back",
    "swipe_right": "go_forward",
    "swipe_up": "scroll_up",
    "swipe_down": "scroll_down",
}

_OFFICE_EXACT_COMMANDS: dict[str, str] = {
    "save": "shortcut:save",
    "save document": "shortcut:save",
    "save workbook": "shortcut:save",
    "save file": "shortcut:save",
    "select all": "shortcut:select_all",
    "select everything": "shortcut:select_all",
    "copy": "copy",
    "copy that": "copy",
    "paste": "paste",
    "paste that": "paste",
    "cut": "cut",
    "cut that": "cut",
    "undo": "undo",
    "undo that": "undo",
    "redo": "redo",
    "redo that": "redo",
    "bold": "format:bold",
    "bold this": "format:bold",
    "make bold": "format:bold",
    "make it bold": "format:bold",
    "make text bold": "format:bold",
    "italic": "format:italic",
    "italic this": "format:italic",
    "make italic": "format:italic",
    "make it italic": "format:italic",
    "make text italic": "format:italic",
    "underline": "format:underline",
    "underline this": "format:underline",
    "underline text": "format:underline",
    "increase font size": "shortcut:font_up",
    "make font bigger": "shortcut:font_up",
    "font size up": "shortcut:font_up",
    "decrease font size": "shortcut:font_down",
    "make font smaller": "shortcut:font_down",
    "font size down": "shortcut:font_down",
    "center align": "shortcut:align_center",
    "align center": "shortcut:align_center",
    "left align": "shortcut:align_left",
    "align left": "shortcut:align_left",
    "right align": "shortcut:align_right",
    "align right": "shortcut:align_right",
    "justify text": "shortcut:justify",
    "justify alignment": "shortcut:justify",
    "go to beginning": "shortcut:beginning",
    "start of document": "shortcut:beginning",
    "go to end": "shortcut:end",
    "end of document": "shortcut:end",
    "new line": "shortcut:enter",
    "next line": "shortcut:enter",
    "press enter": "shortcut:enter",
    "enter": "shortcut:enter",
    "press tab": "press_tab",
    "tab key": "press_tab",
    "press escape": "press_escape",
    "escape": "press_escape",
    "press backspace": "press_backspace",
    "backspace": "press_backspace",
    "press delete": "press_delete",
    "delete": "press_delete",
    "press space": "press_space",
    "space": "press_space",
}

_SINGLE_WORD_ALIASES: dict[str, set[str]] = {
    "open_browser": {"google", "browser"},
    "open_chrome": {"chrome"},
    "open_youtube": {"youtube"},
    "open_gmail": {"gmail"},
    "open_github": {"github"},
    "open_chatgpt": {"chatgpt"},
    "open_wikipedia": {"wikipedia"},
    "open_maps": {"maps"},
    "open_word": {"word"},
    "open_excel": {"excel"},
    "open_powerpoint": {"powerpoint"},
    "open_notepad": {"notepad"},
    "open_calculator": {"calculator"},
    "open_paint": {"paint"},
    "open_file_explorer": {"explorer"},
    "take_screenshot": {"screenshot"},
    "scroll_up": {"up"},
    "scroll_down": {"down"},
}

_SAFE_COMMANDS_REQUIRING_EXACT_OR_WORD = (
    ("stop_assistant", ("stop assistant", "exit assistant", "quit assistant", "close assistant", "assistant stop")),
    ("stop_listening", ("stop listening", "pause listening", "mute microphone")),
    ("shutdown", ("shutdown computer", "shut down computer", "turn off computer", "shutdown")),
    ("lock_computer", ("lock computer", "lock screen", "lock pc")),
    ("close_window", ("close current window", "close window", "close this window")),
)


def strip_wake_word(text: str | None, wake_word: str) -> tuple[bool, str]:
    """Check and strip a leading wake word from text.

    Returns (matched, remainder).
    """
    cleaned = " ".join(unicodedata.normalize("NFKC", str(text or "")).lower().strip().split())
    wake = " ".join(str(wake_word or "").lower().strip().split())
    if not cleaned or not wake:
        return False, cleaned
    pattern = rf"^(?:hey\s+|ok\s+|okay\s+|hi\s+)?{re.escape(wake)}[\s,:;-]*(.*)$"
    match = re.match(pattern, cleaned)
    if not match:
        return False, cleaned
    return True, match.group(1).strip()


def normalize_command(command: str | None) -> str:
    """Normalize a command string into its canonical identifier."""
    if not command:
        return ""
    cleaned = " ".join(unicodedata.normalize("NFKC", str(command)).lower().strip().split())
    if ":" in cleaned:
        prefix, value = cleaned.split(":", 1)
        prefix = prefix.strip()
        value = value.strip()
        if prefix == "type_text":
            return f"type:{value}"
        if prefix == "ribbon_tab":
            return f"tab:{value}"
        return f"{prefix}:{value}"
    return _COMMAND_CANONICAL_MAP.get(cleaned, cleaned)


def _normalize_voice_text(value: str | None) -> str:
    text = unicodedata.normalize("NFKC", str(value or "")).lower().strip()
    text = text.replace("-", " ")

    replacements = (
        (r"\byou\s+tube\b", "youtube"),
        (r"\bu\s+tube\b", "youtube"),
        (r"\byoo\s+tube\b", "youtube"),
        (r"\byou\s+toob\b", "youtube"),
        (r"\byoutub\b", "youtube"),
        (r"\byou\s+to\s+be\b", "youtube"),
        (r"\bchat\s*gpt\b", "chatgpt"),
        (r"\bpower\s+point\b", "powerpoint"),
        (r"\bgit\s+hub\b", "github"),
        (r"\bg\s+mail\b", "gmail"),
        (r"\bplease\b", " "),
        (r"\bthe\b", " "),
        (r"\bhey assistant\b", " "),
    )
    for pattern, replacement in replacements:
        text = re.sub(pattern, replacement, text)

    return " ".join(text.split())


def _has_phrase(text: str, phrase: str) -> bool:
    """Return True if phrase appears as whole word(s) inside text."""
    if not phrase:
        return False
    if not phrase.isascii():
        return phrase in text
    return re.search(rf"(?<![a-z0-9]){re.escape(phrase)}(?![a-z0-9])", text) is not None


def _parse_dynamic_command(raw_clean: str, normalized: str) -> tuple[str | None, float] | None:
    """Parse commands carrying arguments (dictation, search, fonts, tabs, sites)."""
    # 1. Dictation FIRST so "type scroll down" types literal words instead of scrolling.
    for prefix in ("type this ", "enter text ", "type:", "type ", "write:", "write ", "dictate:", "dictate "):
        if raw_clean.startswith(prefix):
            value = raw_clean[len(prefix):].strip()
            return (f"type:{value}", 0.91) if value else (None, 0.0)

    # 2. Font size and font family.
    match = re.fullmatch(r"(?:change|set) font size(?: to)? (\d{1,3})", normalized)
    if match:
        return f"set_font_size:{match.group(1)}", 0.92

    match = re.fullmatch(r"(?:change|set) font(?: to)? ([a-z0-9 ]{2,40})", normalized)
    if match:
        return f"set_font:{match.group(1).strip()}", 0.90

    # 3. Office ribbon tabs.
    match = re.fullmatch(
        r"(?:go to|open|switch to|select) (home|insert|page layout|layout|references|mailings|review|view|design|formulas|formula|data|draw|help)(?: tab)?",
        normalized,
    )
    if match:
        return f"tab:{match.group(1)}", 0.90

    # 4. In-app find.
    match = re.fullmatch(r"(?:search in document|find in document|find) (.+)", raw_clean)
    if match and match.group(1).strip():
        return f"find:{match.group(1).strip()}", 0.86

    # 5. Web search BEFORE single-word aliases so "search for youtube tutorials" searches.
    for pattern in (r"^(?:search for|search|google|खोजो|शोधा)\s+(.+)$",):
        match = re.match(pattern, normalized)
        if match:
            query = match.group(1).strip()
            if query and query not in {"google", "youtube", "browser"}:
                return f"search:{query}", 0.88

    # 6. Explicit website domain ("open example.com").
    if normalized.startswith("open "):
        target = normalized[5:].strip()
        known_sites = {
            "youtube": "open_youtube",
            "google": "open_browser",
            "chrome": "open_chrome",
            "gmail": "open_gmail",
            "github": "open_github",
            "wikipedia": "open_wikipedia",
            "chatgpt": "open_chatgpt",
            "maps": "open_maps",
        }
        if target in known_sites:
            return known_sites[target], 0.92
        if target and "." in target and " " not in target:
            return f"open website:{target}", 0.88

    return None


def parse_intent(text: str | None) -> tuple[str | None, float]:
    """Parse an utterance into (canonical_command, confidence).

    Returns (None, 0.0) for empty, noise-only, or unrecognized input.
    """
    if not text:
        return None, 0.0

    raw_clean = " ".join(unicodedata.normalize("NFKC", str(text)).lower().strip().split())
    if not raw_clean:
        return None, 0.0

    if len(raw_clean) < 2 or raw_clean in _NOISE_WORDS:
        return None, 0.0

    normalized = _normalize_voice_text(raw_clean)
    if not normalized or len(normalized) < 2 or normalized in _NOISE_WORDS:
        return None, 0.0

    # 1. Dictation, search, tabs, font changes, websites.
    dynamic = _parse_dynamic_command(raw_clean, normalized)
    if dynamic is not None:
        return dynamic

    # 2. Safety-critical & control phrases (before any alias/fuzzy checks).
    for command, phrases in _SAFE_COMMANDS_REQUIRING_EXACT_OR_WORD:
        if any(_has_phrase(normalized, phrase) for phrase in phrases):
            return command, 0.94

    # 3. Exact office/keyboard commands.
    if normalized in _OFFICE_EXACT_COMMANDS:
        return _OFFICE_EXACT_COMMANDS[normalized], 0.92
    if raw_clean in _OFFICE_EXACT_COMMANDS:
        return _OFFICE_EXACT_COMMANDS[raw_clean], 0.92

    # 4. Exact match in PHRASES.
    for command, phrases in PHRASES.items():
        for phrase in phrases:
            phrase_norm = _normalize_voice_text(phrase)
            if phrase_norm and (normalized == phrase_norm or raw_clean == phrase.lower().strip()):
                return normalize_command(command), 0.94

    # 5. Whole-word phrase containment (longest phrase first for specificity).
    best_phrase_match: tuple[int, str, float] | None = None
    for command, phrases in PHRASES.items():
        for phrase in phrases:
            phrase_norm = _normalize_voice_text(phrase)
            if not phrase_norm or len(phrase_norm) < 3:
                continue
            if _has_phrase(normalized, phrase_norm):
                score = 0.84 if len(phrase_norm.split()) >= 2 else 0.80
                candidate = (len(phrase_norm), normalize_command(command), score)
                if best_phrase_match is None or candidate[0] > best_phrase_match[0]:
                    best_phrase_match = candidate
    if best_phrase_match is not None:
        return best_phrase_match[1], best_phrase_match[2]

    # 6. Single-word alias matching using whole tokens only.
    tokens = set(re.findall(r"[a-z0-9]+", normalized))
    for command, names in _SINGLE_WORD_ALIASES.items():
        if normalized in names:
            return command, 0.84
        if command not in {"scroll_up", "scroll_down"} and (tokens & names):
            return command, 0.80

    # 7. Conservative fuzzy match against PHRASES (requires clear margin).
    if len(normalized) >= 4:
        candidates: list[tuple[float, str]] = []
        for command, phrases in PHRASES.items():
            for phrase in phrases:
                phrase_norm = _normalize_voice_text(phrase)
                if not phrase_norm or len(phrase_norm) < 4:
                    continue
                score = difflib.SequenceMatcher(None, normalized, phrase_norm).ratio()
                candidates.append((score, normalize_command(command)))
        candidates.sort(reverse=True)
        if candidates:
            best_score, best_cmd = candidates[0]
            second_score = next((s for s, c in candidates[1:] if c != best_cmd), 0.0)
            if best_score >= 0.80 and (best_score - second_score >= 0.05 or best_score >= 0.92):
                return best_cmd, round(min(0.88, best_score), 3)

    return None, 0.0
