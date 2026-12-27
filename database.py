"""Thread-safe SQLite storage for assistant history, calibration, and settings.

Preserves the existing `history` and `calibration` tables in data/assistant.db
and adds additive versioned tables (`schema_migrations`, `settings`) safely.
"""
from __future__ import annotations

import logging
import math
from pathlib import Path
import sqlite3
import threading
import time

from config import PROJECT_ROOT, SETTINGS

logger = logging.getLogger(__name__)

DB_PATH = PROJECT_ROOT / "data" / "assistant.db"
SCHEMA_VERSION = 2


class Database:
    """Thread-safe SQLite wrapper preserving existing history and calibration tables."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        self._lock = threading.RLock()
        self._closed = False
        if db_path is None:
            resolved = DB_PATH
        elif str(db_path) == ":memory:":
            resolved = None
        else:
            resolved = Path(db_path)

        if resolved is not None:
            resolved.parent.mkdir(parents=True, exist_ok=True)
            target = str(resolved)
        else:
            target = ":memory:"

        self.db_path: Path | str = resolved if resolved is not None else ":memory:"
        self.conn = sqlite3.connect(target, check_same_thread=False, timeout=5.0)
        with self._lock:
            self._init_schema()

    def _init_schema(self) -> None:
        # Preserve original V1/V2 tables untouched.
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS history("
            "id INTEGER PRIMARY KEY, ts REAL, source TEXT, "
            "command TEXT, confidence REAL, result TEXT)"
        )
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS calibration("
            "username TEXT PRIMARY KEY, pinch REAL NOT NULL, "
            "sensitivity REAL NOT NULL, updated REAL NOT NULL)"
        )
        # Additive V3 tables for version tracking and persisted GUI settings.
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS schema_migrations("
            "version INTEGER PRIMARY KEY, applied_at REAL NOT NULL, note TEXT)"
        )
        existing_versions = {
            row[0]
            for row in self.conn.execute("SELECT version FROM schema_migrations").fetchall()
        }
        if SCHEMA_VERSION not in existing_versions:
            # Back up real on-disk DB once before adding V3 settings table if history exists.
            if isinstance(self.db_path, Path) and self.db_path.exists():
                count = self.conn.execute("SELECT COUNT(*) FROM history").fetchone()[0]
                if count > 0:
                    backup_path = self.db_path.with_name(
                        f"{self.db_path.stem}_pre_v3_backup{self.db_path.suffix}"
                    )
                    if not backup_path.exists():
                        self._backup_locked(backup_path)
            self.conn.execute(
                "CREATE TABLE IF NOT EXISTS settings("
                "key TEXT PRIMARY KEY, value TEXT NOT NULL, updated REAL NOT NULL)"
            )
            self.conn.execute(
                "INSERT OR IGNORE INTO schema_migrations(version, applied_at, note) "
                "VALUES(?,?,?)",
                (SCHEMA_VERSION, time.time(), "Add additive settings table"),
            )
        self.conn.commit()

    def _backup_locked(self, destination: Path) -> Path:
        destination.parent.mkdir(parents=True, exist_ok=True)
        dest_conn = sqlite3.connect(str(destination))
        try:
            self.conn.backup(dest_conn)
        finally:
            dest_conn.close()
        logger.info("Created SQLite backup at %s", destination)
        return destination

    def backup_database(self, destination: Path | str | None = None) -> Path | None:
        """Create a consistent SQLite backup copy."""
        if not isinstance(self.db_path, Path):
            return None
        dest = (
            Path(destination)
            if destination is not None
            else self.db_path.with_name(
                f"{self.db_path.stem}_backup_{time.strftime('%Y%m%d_%H%M%S')}{self.db_path.suffix}"
            )
        )
        with self._lock:
            if self._closed:
                return None
            return self._backup_locked(dest)

    def schema_version(self) -> int:
        with self._lock:
            if self._closed:
                return 0
            row = self.conn.execute(
                "SELECT COALESCE(MAX(version), 0) FROM schema_migrations"
            ).fetchone()
            return int(row[0]) if row else 0

    def log(self, source: str, command: str, confidence: float, result: str) -> None:
        """Record a command, gesture, voice, or error event in the history table."""
        safe_conf = 0.0
        try:
            numeric = float(confidence)
            if math.isfinite(numeric):
                safe_conf = max(0.0, min(1.0, numeric))
        except (TypeError, ValueError):
            safe_conf = 0.0

        with self._lock:
            if self._closed:
                return
            try:
                with self.conn:
                    self.conn.execute(
                        "INSERT INTO history(ts,source,command,confidence,result) "
                        "VALUES(?,?,?,?,?)",
                        (time.time(), str(source), str(command), safe_conf, str(result)),
                    )
            except sqlite3.Error as exc:
                logger.error("Failed to write history entry: %s", exc)

    def log_error(self, context: str, message: str) -> None:
        """Record an error event in history without changing the history table schema."""
        self.log("error", context, 0.0, f"error: {message}")

    def save_calibration(
        self, pinch: float, sensitivity: float, username: str = "default"
    ) -> None:
        """Persist validated user pinch/sensitivity calibration."""
        pinch_val = float(pinch)
        sens_val = float(sensitivity)
        if not math.isfinite(pinch_val) or not 0.0 < pinch_val <= 1.0:
            raise ValueError("pinch must be a finite number in (0, 1].")
        if not math.isfinite(sens_val) or sens_val <= 0.0:
            raise ValueError("sensitivity must be a finite positive number.")
        user = str(username).strip() or "default"

        with self._lock:
            if self._closed:
                raise RuntimeError("Database connection is closed.")
            with self.conn:
                self.conn.execute(
                    "INSERT INTO calibration VALUES(?,?,?,?) "
                    "ON CONFLICT(username) DO UPDATE SET "
                    "pinch=excluded.pinch,sensitivity=excluded.sensitivity,"
                    "updated=excluded.updated",
                    (user, pinch_val, sens_val, time.time()),
                )

    def calibration(self, username: str = "default") -> dict[str, float]:
        """Return saved calibration for username, falling back to configured defaults."""
        default = {"pinch": float(SETTINGS.pinch_threshold), "sensitivity": 1.0}
        with self._lock:
            if self._closed:
                return default
            try:
                row = self.conn.execute(
                    "SELECT pinch,sensitivity FROM calibration WHERE username=?",
                    (str(username).strip() or "default",),
                ).fetchone()
            except sqlite3.Error as exc:
                logger.error("Failed to read calibration: %s", exc)
                return default
        if not row:
            return default
        pinch_val, sens_val = float(row[0]), float(row[1])
        if not (math.isfinite(pinch_val) and 0.0 < pinch_val <= 1.0):
            pinch_val = default["pinch"]
        if not (math.isfinite(sens_val) and sens_val > 0.0):
            sens_val = default["sensitivity"]
        return {"pinch": pinch_val, "sensitivity": sens_val}

    def set_setting(self, key: str, value: object) -> None:
        """Persist an application setting key/value pair safely."""
        clean_key = str(key or "").strip()
        if not clean_key:
            raise ValueError("Setting key must not be empty.")
        with self._lock:
            if self._closed:
                return
            with self.conn:
                self.conn.execute(
                    "INSERT INTO settings(key, value, updated) VALUES(?,?,?) "
                    "ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated=excluded.updated",
                    (clean_key, str(value), time.time()),
                )

    def get_setting(self, key: str, default: str | None = None) -> str | None:
        with self._lock:
            if self._closed:
                return default
            row = self.conn.execute(
                "SELECT value FROM settings WHERE key=?", (str(key),)
            ).fetchone()
            return row[0] if row else default

    def all_settings(self) -> dict[str, str]:
        with self._lock:
            if self._closed:
                return {}
            rows = self.conn.execute("SELECT key, value FROM settings").fetchall()
            return {str(k): str(v) for k, v in rows}

    def recent(self, limit: int = 25) -> list[tuple]:
        """Return most recent history entries."""
        safe_limit = max(1, int(limit))
        with self._lock:
            if self._closed:
                return []
            return self.conn.execute(
                "SELECT ts,source,command,confidence,result "
                "FROM history ORDER BY id DESC LIMIT ?",
                (safe_limit,),
            ).fetchall()

    def search_history(
        self,
        query: str = "",
        source: str = "",
        limit: int = 100,
    ) -> list[tuple]:
        """Filter history records safely with parameterized SQL."""
        safe_limit = max(1, min(1000, int(limit)))
        clauses: list[str] = []
        params: list[object] = []
        if source and source.lower() != "all":
            clauses.append("source=?")
            params.append(source.lower())
        if query:
            like = f"%{query.strip()}%"
            clauses.append("(command LIKE ? OR result LIKE ?)")
            params.extend([like, like])
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = (
            "SELECT ts,source,command,confidence,result "
            f"FROM history {where} ORDER BY id DESC LIMIT ?"
        )
        params.append(safe_limit)
        with self._lock:
            if self._closed:
                return []
            return self.conn.execute(sql, params).fetchall()

    def history_by_source(self, source: str, limit: int = 25) -> list[tuple]:
        return self.search_history(source=source, limit=limit)

    def gesture_history(self, limit: int = 25) -> list[tuple]:
        return self.history_by_source("gesture", limit)

    def voice_history(self, limit: int = 25) -> list[tuple]:
        return self.history_by_source("voice", limit)

    def error_history(self, limit: int = 25) -> list[tuple]:
        return self.history_by_source("error", limit)

    def stats(self) -> dict[str, int]:
        with self._lock:
            if self._closed:
                return {"total": 0, "voice": 0, "gesture": 0, "error": 0}
            rows = self.conn.execute(
                "SELECT source, COUNT(*) FROM history GROUP BY source"
            ).fetchall()
            counts = {str(src): int(cnt) for src, cnt in rows}
            return {
                "total": sum(counts.values()),
                "voice": counts.get("voice", 0),
                "gesture": counts.get("gesture", 0) + counts.get("dynamic_gesture", 0),
                "error": counts.get("error", 0),
            }

    def close(self) -> None:
        """Close the SQLite connection safely (idempotent)."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            try:
                self.conn.close()
            except sqlite3.Error as exc:
                logger.error("Error closing database: %s", exc)
