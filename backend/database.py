"""SQLite repository for ASL samples, versioned model registry, settings, and practice progress."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import logging
import sqlite3
import threading
from collections import Counter, defaultdict
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from backend.config import ALPHABET_STANDARD, ASL_ALPHABET_INFO, ASL_MOTION_LETTERS
from backend.preprocessing import FEATURE_COUNT, FEATURE_NAMES, NORMALIZATION_VERSION, validate_feature_vector

logger = logging.getLogger("signspeak.database")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


class DuplicateRequestError(ValueError):
    """Raised when a duplicate sample request_id is submitted."""


class DatasetRepository:
    """Thread-safe SQLite store for samples, model_versions, practice_attempts, and app_settings."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA foreign_keys=ON;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS samples (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    request_id TEXT NOT NULL UNIQUE,
                    label TEXT NOT NULL,
                    participant_id TEXT NOT NULL,
                    handedness TEXT NOT NULL,
                    lighting TEXT NOT NULL DEFAULT 'normal',
                    camera_label TEXT NOT NULL DEFAULT '',
                    raw_landmarks_json TEXT NOT NULL DEFAULT '[]',
                    features_json TEXT NOT NULL,
                    normalization_version TEXT NOT NULL,
                    alphabet_standard TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            # Safe in-place migration for existing DBs created before raw_landmarks_json
            existing_cols = {r[1] for r in conn.execute("PRAGMA table_info(samples)").fetchall()}
            if "raw_landmarks_json" not in existing_cols:
                conn.execute("ALTER TABLE samples ADD COLUMN raw_landmarks_json TEXT NOT NULL DEFAULT '[]'")
                logger.info("Migrated samples table: added raw_landmarks_json column.")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_samples_label ON samples(label);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_samples_participant ON samples(participant_id);")

            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS dataset_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                )
                """
            )
            conn.execute("INSERT OR IGNORE INTO dataset_meta (key, value) VALUES ('dataset_version', '0')")
            conn.execute("INSERT OR IGNORE INTO dataset_meta (key, value) VALUES ('updated_at', ?)", (utc_now_iso(),))

            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS app_settings (
                    key TEXT PRIMARY KEY,
                    value_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )

            # Versioned model artifact registry (never overwrites active model implicitly)
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS model_versions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    version_tag TEXT NOT NULL UNIQUE,
                    model_type TEXT NOT NULL,
                    storage_path TEXT NOT NULL,
                    alphabet_standard TEXT NOT NULL,
                    normalization_version TEXT NOT NULL,
                    supported_letters_json TEXT NOT NULL,
                    label_map_json TEXT NOT NULL,
                    preprocessing_json TEXT NOT NULL,
                    dataset_version INTEGER NOT NULL,
                    dataset_sha256 TEXT NOT NULL,
                    split_mode TEXT NOT NULL,
                    participant_independent INTEGER NOT NULL,
                    train_sample_count INTEGER NOT NULL,
                    val_sample_count INTEGER NOT NULL,
                    test_sample_count INTEGER NOT NULL,
                    confidence_threshold REAL NOT NULL,
                    train_accuracy REAL,
                    val_accuracy REAL,
                    test_accuracy REAL,
                    macro_f1 REAL,
                    evaluation_report_json TEXT NOT NULL,
                    evaluation_passed INTEGER NOT NULL DEFAULT 0,
                    is_active INTEGER NOT NULL DEFAULT 0,
                    trained_at TEXT NOT NULL
                )
                """
            )

            # Persisted learner practice attempts (supports profile switching / "signing in again")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS practice_attempts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    profile_id TEXT NOT NULL DEFAULT 'default',
                    letter TEXT NOT NULL,
                    predicted_label TEXT,
                    success INTEGER NOT NULL,
                    confidence REAL,
                    confused_with TEXT,
                    model_version TEXT,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_practice_profile ON practice_attempts(profile_id);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_practice_letter ON practice_attempts(letter);")

            # Complete timestamped hand-movement recordings (separate from static frame samples)
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS gesture_recordings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    label TEXT NOT NULL,
                    gesture_type TEXT NOT NULL DEFAULT 'dynamic',
                    participant_id TEXT NOT NULL DEFAULT 'person-01',
                    handedness TEXT NOT NULL DEFAULT 'Unknown',
                    frame_count INTEGER NOT NULL,
                    duration_ms REAL NOT NULL,
                    fps_est REAL NOT NULL DEFAULT 0.0,
                    frames_json TEXT NOT NULL,
                    notes TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_recordings_label ON gesture_recordings(label);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_recordings_type ON gesture_recordings(gesture_type);")

            # Dynamic temporal model version registry
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS dynamic_model_versions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    version_tag TEXT NOT NULL UNIQUE,
                    storage_path TEXT NOT NULL,
                    supported_labels_json TEXT NOT NULL,
                    sequence_length INTEGER NOT NULL,
                    feature_count INTEGER NOT NULL,
                    dataset_count INTEGER NOT NULL,
                    split_mode TEXT NOT NULL,
                    train_accuracy REAL,
                    val_accuracy REAL,
                    test_accuracy REAL,
                    macro_f1 REAL,
                    evaluation_report_json TEXT NOT NULL,
                    is_active INTEGER NOT NULL DEFAULT 0,
                    trained_at TEXT NOT NULL
                )
                """
            )

    # ------------------------------------------------------------------
    # Settings persistence
    # ------------------------------------------------------------------
    def get_settings(self, defaults: dict[str, Any]) -> dict[str, Any]:
        merged = dict(defaults)
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT key, value_json FROM app_settings").fetchall()
        for r in rows:
            try:
                merged[r["key"]] = json.loads(r["value_json"])
            except (TypeError, json.JSONDecodeError):
                pass
        return merged

    def save_settings(self, updates: dict[str, Any], defaults: dict[str, Any]) -> dict[str, Any]:
        now = utc_now_iso()
        with self._lock, self._connect() as conn:
            for key, value in updates.items():
                if key in defaults:
                    conn.execute(
                        "INSERT OR REPLACE INTO app_settings (key, value_json, updated_at) VALUES (?, ?, ?)",
                        (key, json.dumps(value), now),
                    )
        return self.get_settings(defaults)

    def reset_settings(self, defaults: dict[str, Any]) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM app_settings")
        return dict(defaults)

    # ------------------------------------------------------------------
    # Versioned Model Registry
    # ------------------------------------------------------------------
    def register_model_version(self, record: dict[str, Any], *, activate: bool = False) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            if activate:
                conn.execute("UPDATE model_versions SET is_active = 0")
            conn.execute(
                """
                INSERT INTO model_versions (
                    version_tag, model_type, storage_path, alphabet_standard,
                    normalization_version, supported_letters_json, label_map_json,
                    preprocessing_json, dataset_version, dataset_sha256, split_mode,
                    participant_independent, train_sample_count, val_sample_count,
                    test_sample_count, confidence_threshold, train_accuracy,
                    val_accuracy, test_accuracy, macro_f1, evaluation_report_json,
                    evaluation_passed, is_active, trained_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record["version_tag"],
                    record["model_type"],
                    record["storage_path"],
                    record["alphabet_standard"],
                    record["normalization_version"],
                    json.dumps(record["supported_letters"]),
                    json.dumps(record["label_map"]),
                    json.dumps(record["preprocessing"]),
                    int(record["dataset_version"]),
                    record["dataset_sha256"],
                    record["split_mode"],
                    1 if record["participant_independent"] else 0,
                    int(record["train_sample_count"]),
                    int(record["val_sample_count"]),
                    int(record["test_sample_count"]),
                    float(record["confidence_threshold"]),
                    record.get("train_accuracy"),
                    record.get("val_accuracy"),
                    record.get("test_accuracy"),
                    record.get("macro_f1"),
                    json.dumps(record["evaluation_report"]),
                    1 if record.get("evaluation_passed") else 0,
                    1 if activate else 0,
                    record["trained_at"],
                ),
            )
            return self._row_to_model_version(
                conn.execute("SELECT * FROM model_versions WHERE version_tag = ?", (record["version_tag"],)).fetchone()
            )

    @staticmethod
    def _row_to_model_version(row: sqlite3.Row | None) -> dict[str, Any] | None:
        if row is None:
            return None
        return {
            "id": int(row["id"]),
            "version_tag": row["version_tag"],
            "model_type": row["model_type"],
            "storage_path": row["storage_path"],
            "alphabet_standard": row["alphabet_standard"],
            "normalization_version": row["normalization_version"],
            "supported_letters": json.loads(row["supported_letters_json"]),
            "label_map": json.loads(row["label_map_json"]),
            "preprocessing": json.loads(row["preprocessing_json"]),
            "dataset_version": int(row["dataset_version"]),
            "dataset_sha256": row["dataset_sha256"],
            "split_mode": row["split_mode"],
            "participant_independent": bool(row["participant_independent"]),
            "train_sample_count": int(row["train_sample_count"]),
            "val_sample_count": int(row["val_sample_count"]),
            "test_sample_count": int(row["test_sample_count"]),
            "confidence_threshold": float(row["confidence_threshold"]),
            "train_accuracy": row["train_accuracy"],
            "val_accuracy": row["val_accuracy"],
            "test_accuracy": row["test_accuracy"],
            "macro_f1": row["macro_f1"],
            "evaluation_report": json.loads(row["evaluation_report_json"]),
            "evaluation_passed": bool(row["evaluation_passed"]),
            "is_active": bool(row["is_active"]),
            "trained_at": row["trained_at"],
        }

    def list_model_versions(self) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT * FROM model_versions ORDER BY id DESC").fetchall()
            return [self._row_to_model_version(r) for r in rows if r is not None]

    def get_active_model_version(self) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM model_versions WHERE is_active = 1 ORDER BY id DESC LIMIT 1").fetchone()
            return self._row_to_model_version(row)

    def get_model_version(self, version_tag: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM model_versions WHERE version_tag = ?", (version_tag,)).fetchone()
            return self._row_to_model_version(row)

    def activate_model_version(self, version_tag: str) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM model_versions WHERE version_tag = ?", (version_tag,)).fetchone()
            if row is None:
                raise KeyError(f"Model version '{version_tag}' not found.")
            conn.execute("UPDATE model_versions SET is_active = 0")
            conn.execute("UPDATE model_versions SET is_active = 1 WHERE version_tag = ?", (version_tag,))
            updated = conn.execute("SELECT * FROM model_versions WHERE version_tag = ?", (version_tag,)).fetchone()
            return self._row_to_model_version(updated)  # type: ignore[return-value]

    # ------------------------------------------------------------------
    # Practice Attempts & Confusion-Aware Progress
    # ------------------------------------------------------------------
    def record_practice_attempt(
        self,
        *,
        profile_id: str,
        letter: str,
        success: bool,
        predicted_label: str | None = None,
        confidence: float | None = None,
        model_version: str | None = None,
    ) -> dict[str, Any]:
        clean_profile = (profile_id or "default").strip()[:32] or "default"
        clean_letter = letter.strip().upper()
        confused_with = (
            predicted_label.strip().upper()
            if (not success and predicted_label and predicted_label.strip().upper() != clean_letter)
            else None
        )
        created_at = utc_now_iso()
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO practice_attempts (
                    profile_id, letter, predicted_label, success, confidence,
                    confused_with, model_version, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    clean_profile,
                    clean_letter,
                    predicted_label.strip().upper() if predicted_label else None,
                    1 if success else 0,
                    float(confidence) if confidence is not None else None,
                    confused_with,
                    model_version,
                    created_at,
                ),
            )
            return {
                "id": int(cur.lastrowid),
                "profile_id": clean_profile,
                "letter": clean_letter,
                "predicted_label": predicted_label,
                "success": bool(success),
                "confidence": confidence,
                "confused_with": confused_with,
                "model_version": model_version,
                "created_at": created_at,
            }

    def get_practice_progress(self, profile_id: str = "default") -> dict[str, Any]:
        clean_profile = (profile_id or "default").strip()[:32] or "default"
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM practice_attempts WHERE profile_id = ? ORDER BY id DESC",
                (clean_profile,),
            ).fetchall()
            profile_rows = conn.execute(
                "SELECT DISTINCT profile_id FROM practice_attempts ORDER BY profile_id ASC"
            ).fetchall()

        per_letter: dict[str, dict[str, Any]] = {}
        confusion_counts: dict[str, Counter[str]] = defaultdict(Counter)
        for r in rows:
            ltr = str(r["letter"]).upper()
            entry = per_letter.setdefault(
                ltr,
                {
                    "letter": ltr,
                    "attempts": 0,
                    "successes": 0,
                    "failures": 0,
                    "mastered": False,
                    "best_confidence": None,
                    "last_practiced_at": None,
                    "frequently_confused_with": [],
                },
            )
            entry["attempts"] += 1
            if r["success"]:
                entry["successes"] += 1
            else:
                entry["failures"] += 1
                if r["confused_with"]:
                    confusion_counts[ltr][str(r["confused_with"])] += 1
            if r["confidence"] is not None:
                c = float(r["confidence"])
                entry["best_confidence"] = c if entry["best_confidence"] is None else max(entry["best_confidence"], c)
            if entry["last_practiced_at"] is None:
                entry["last_practiced_at"] = r["created_at"]

        for ltr, entry in per_letter.items():
            entry["mastered"] = entry["successes"] >= 2
            entry["frequently_confused_with"] = [
                {"label": k, "count": int(v)} for k, v in confusion_counts[ltr].most_common(3)
            ]

        recent = [
            {
                "id": int(r["id"]),
                "letter": r["letter"],
                "predicted_label": r["predicted_label"],
                "success": bool(r["success"]),
                "confidence": r["confidence"],
                "confused_with": r["confused_with"],
                "model_version": r["model_version"],
                "created_at": r["created_at"],
            }
            for r in rows[:15]
        ]

        return {
            "profile_id": clean_profile,
            "known_profiles": sorted({clean_profile} | {str(pr["profile_id"]) for pr in profile_rows}),
            "practiced_count": len(per_letter),
            "mastered_count": sum(1 for e in per_letter.values() if e["mastered"]),
            "total_attempts": len(rows),
            "letters": per_letter,
            "recent": recent,
        }

    def reset_practice_progress(self, profile_id: str = "default") -> dict[str, Any]:
        clean_profile = (profile_id or "default").strip()[:32] or "default"
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM practice_attempts WHERE profile_id = ?", (clean_profile,))
            return {"profile_id": clean_profile, "removed_attempts": int(cur.rowcount)}

    # ------------------------------------------------------------------
    # Hand Movement Recordings (Static & Dynamic Sequences)
    # ------------------------------------------------------------------
    def save_recording(
        self,
        *,
        label: str,
        gesture_type: str,
        participant_id: str,
        handedness: str,
        frames: list[dict[str, Any]],
        duration_ms: float,
        notes: str = "",
    ) -> dict[str, Any]:
        clean_label = label.strip().upper().replace(" ", "_")[:40]
        clean_type = "static" if str(gesture_type).lower() == "static" else "dynamic"
        frame_count = len(frames)
        if frame_count == 0:
            raise ValueError("Recording contains no detected hand frames.")
        safe_dur = max(0.0, float(duration_ms))
        fps_est = round((frame_count / (safe_dur / 1000.0)), 1) if safe_dur > 0 else 0.0
        now = utc_now_iso()

        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO gesture_recordings (
                    label, gesture_type, participant_id, handedness,
                    frame_count, duration_ms, fps_est, frames_json,
                    notes, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    clean_label,
                    clean_type,
                    (participant_id or "person-01").strip()[:32],
                    handedness if handedness in ("Left", "Right", "Unknown") else "Unknown",
                    frame_count,
                    round(safe_dur, 1),
                    fps_est,
                    json.dumps(frames),
                    (notes or "").strip()[:240],
                    now,
                    now,
                ),
            )
            rec_id = int(cur.lastrowid)
        return self.get_recording(rec_id, include_frames=False)  # type: ignore[return-value]

    def list_recordings(
        self,
        *,
        gesture_type: str | None = None,
        label: str | None = None,
        include_frames: bool = False,
    ) -> list[dict[str, Any]]:
        cols = (
            "id, label, gesture_type, participant_id, handedness, frame_count, "
            "duration_ms, fps_est, notes, created_at, updated_at"
            + (", frames_json" if include_frames else "")
        )
        query = f"SELECT {cols} FROM gesture_recordings WHERE 1=1"
        params: list[Any] = []
        if gesture_type in ("static", "dynamic"):
            query += " AND gesture_type = ?"
            params.append(gesture_type)
        if label:
            query += " AND label = ?"
            params.append(label.strip().upper())
        query += " ORDER BY id DESC"

        with self._lock, self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        out = []
        for r in rows:
            item = dict(r)
            if include_frames:
                item["frames"] = json.loads(item.pop("frames_json"))
            out.append(item)
        return out

    def get_recordings_summary(self) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT label, gesture_type, frame_count FROM gesture_recordings"
            ).fetchall()
        counts_by_label: dict[str, dict[str, int]] = {}
        static_total = 0
        dynamic_total = 0
        for r in rows:
            lbl = str(r["label"])
            gt = str(r["gesture_type"])
            entry = counts_by_label.setdefault(lbl, {"static": 0, "dynamic": 0, "total": 0})
            if gt == "static":
                entry["static"] += 1
                static_total += 1
            else:
                entry["dynamic"] += 1
                dynamic_total += 1
            entry["total"] += 1
        return {
            "total_recordings": len(rows),
            "static_recordings": static_total,
            "dynamic_recordings": dynamic_total,
            "counts_by_label": dict(sorted(counts_by_label.items())),
        }

    def get_recording(self, recording_id: int, *, include_frames: bool = True) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM gesture_recordings WHERE id = ?",
                (int(recording_id),),
            ).fetchone()
        if row is None:
            return None
        item = dict(row)
        if include_frames:
            item["frames"] = json.loads(item.pop("frames_json"))
        else:
            item.pop("frames_json", None)
        return item

    def rename_recording(self, recording_id: int, *, new_label: str, notes: str | None = None) -> dict[str, Any]:
        clean_label = new_label.strip().upper().replace(" ", "_")[:40]
        if not clean_label:
            raise ValueError("New label cannot be empty.")
        now = utc_now_iso()
        with self._lock, self._connect() as conn:
            if notes is not None:
                cur = conn.execute(
                    "UPDATE gesture_recordings SET label = ?, notes = ?, updated_at = ? WHERE id = ?",
                    (clean_label, notes.strip()[:240], now, int(recording_id)),
                )
            else:
                cur = conn.execute(
                    "UPDATE gesture_recordings SET label = ?, updated_at = ? WHERE id = ?",
                    (clean_label, now, int(recording_id)),
                )
            if cur.rowcount == 0:
                raise KeyError(f"Recording #{recording_id} not found.")
        return self.get_recording(recording_id, include_frames=False)  # type: ignore[return-value]

    def delete_recording(self, recording_id: int) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM gesture_recordings WHERE id = ?", (int(recording_id),))
            if cur.rowcount == 0:
                raise KeyError(f"Recording #{recording_id} not found.")
            return {"deleted_id": int(recording_id)}

    # ------------------------------------------------------------------
    # Dynamic Temporal Model Registry
    # ------------------------------------------------------------------
    def register_dynamic_model(self, record: dict[str, Any], *, activate: bool = True) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            if activate:
                conn.execute("UPDATE dynamic_model_versions SET is_active = 0")
            conn.execute(
                """
                INSERT INTO dynamic_model_versions (
                    version_tag, storage_path, supported_labels_json, sequence_length,
                    feature_count, dataset_count, split_mode, train_accuracy,
                    val_accuracy, test_accuracy, macro_f1, evaluation_report_json,
                    is_active, trained_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record["version_tag"],
                    record["storage_path"],
                    json.dumps(record["supported_labels"]),
                    int(record["sequence_length"]),
                    int(record["feature_count"]),
                    int(record["dataset_count"]),
                    record["split_mode"],
                    record.get("train_accuracy"),
                    record.get("val_accuracy"),
                    record.get("test_accuracy"),
                    record.get("macro_f1"),
                    json.dumps(record["evaluation_report"]),
                    1 if activate else 0,
                    record["trained_at"],
                ),
            )
            row = conn.execute(
                "SELECT * FROM dynamic_model_versions WHERE version_tag = ?",
                (record["version_tag"],),
            ).fetchone()
        return self._row_to_dynamic_version(row)  # type: ignore[return-value]

    @staticmethod
    def _row_to_dynamic_version(row: sqlite3.Row | None) -> dict[str, Any] | None:
        if row is None:
            return None
        return {
            "id": int(row["id"]),
            "version_tag": row["version_tag"],
            "storage_path": row["storage_path"],
            "supported_labels": json.loads(row["supported_labels_json"]),
            "sequence_length": int(row["sequence_length"]),
            "feature_count": int(row["feature_count"]),
            "dataset_count": int(row["dataset_count"]),
            "split_mode": row["split_mode"],
            "train_accuracy": row["train_accuracy"],
            "val_accuracy": row["val_accuracy"],
            "test_accuracy": row["test_accuracy"],
            "macro_f1": row["macro_f1"],
            "evaluation_report": json.loads(row["evaluation_report_json"]),
            "is_active": bool(row["is_active"]),
            "trained_at": row["trained_at"],
        }

    def get_active_dynamic_model(self) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM dynamic_model_versions WHERE is_active = 1 ORDER BY id DESC LIMIT 1"
            ).fetchone()
        return self._row_to_dynamic_version(row)

    def list_dynamic_models(self) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT * FROM dynamic_model_versions ORDER BY id DESC").fetchall()
        return [self._row_to_dynamic_version(r) for r in rows if r is not None]

    # ------------------------------------------------------------------
    # Sample CRUD, Versioning & CSV Export/Import
    # ------------------------------------------------------------------
    def _bump_version(self, conn: sqlite3.Connection) -> int:
        row = conn.execute("SELECT value FROM dataset_meta WHERE key = 'dataset_version'").fetchone()
        new_version = (int(row["value"]) if row else 0) + 1
        conn.execute(
            "INSERT OR REPLACE INTO dataset_meta (key, value) VALUES ('dataset_version', ?)",
            (str(new_version),),
        )
        conn.execute(
            "INSERT OR REPLACE INTO dataset_meta (key, value) VALUES ('updated_at', ?)",
            (utc_now_iso(),),
        )
        return new_version

    def get_version_info(self) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT key, value FROM dataset_meta").fetchall()
            data = {r["key"]: r["value"] for r in rows}
            count = int(
                conn.execute(
                    "SELECT COUNT(*) FROM samples WHERE alphabet_standard = ?",
                    (ALPHABET_STANDARD,),
                ).fetchone()[0]
            )
            return {
                "dataset_version": int(data.get("dataset_version", "0")),
                "updated_at": data.get("updated_at"),
                "total_samples": count,
            }

    def get_database_status(self) -> dict[str, Any]:
        """Verify SQLite connectivity, integrity, file size, and row counts."""
        try:
            with self._lock, self._connect() as conn:
                integrity = conn.execute("PRAGMA integrity_check").fetchone()[0]
                tables = [
                    r[0] for r in conn.execute(
                        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
                    ).fetchall()
                ]
                counts = {
                    t: int(conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0])
                    for t in tables
                }
            size_bytes = self.db_path.stat().st_size if self.db_path.exists() else 0
            return {
                "connected": True,
                "integrity": str(integrity),
                "ok": str(integrity).lower() == "ok",
                "db_path": str(self.db_path),
                "size_bytes": size_bytes,
                "table_counts": counts,
            }
        except Exception as exc:
            logger.exception("Database verification failed: %s", exc)
            return {
                "connected": False,
                "integrity": "error",
                "ok": False,
                "db_path": str(self.db_path),
                "error": str(exc),
                "table_counts": {},
            }

    def insert_sample(
        self,
        *,
        request_id: str,
        label: str,
        participant_id: str,
        handedness: str,
        features: list[float],
        raw_landmarks: list[list[float]] | None = None,
        lighting: str = "normal",
        camera_label: str = "",
    ) -> dict[str, Any]:
        clean_label = label.upper()
        if clean_label in ASL_MOTION_LETTERS:
            raise ValueError(
                f"Letter '{clean_label}' is motion-based in ASL and cannot be stored as a static single-frame training sample."
            )
        vec = validate_feature_vector(features)
        created_at = utc_now_iso()
        feat_json = json.dumps([round(float(x), 8) for x in vec.tolist()])
        raw_json = json.dumps(
            [[round(float(c), 6) for c in pt] for pt in raw_landmarks]
            if raw_landmarks and len(raw_landmarks) == 21
            else []
        )

        with self._lock, self._connect() as conn:
            try:
                cur = conn.execute(
                    """
                    INSERT INTO samples (
                        request_id, label, participant_id, handedness, lighting,
                        camera_label, raw_landmarks_json, features_json,
                        normalization_version, alphabet_standard, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        request_id,
                        clean_label,
                        participant_id,
                        handedness,
                        lighting or "normal",
                        camera_label or "",
                        raw_json,
                        feat_json,
                        NORMALIZATION_VERSION,
                        ALPHABET_STANDARD,
                        created_at,
                    ),
                )
            except sqlite3.IntegrityError as exc:
                raise DuplicateRequestError(
                    f"Duplicate sample request_id '{request_id}' ignored to prevent duplicate records."
                ) from exc

            new_version = self._bump_version(conn)
            raw_coord_count = 63 if raw_landmarks and len(raw_landmarks) == 21 else 0
            return {
                "id": int(cur.lastrowid),
                "request_id": request_id,
                "label": clean_label,
                "participant_id": participant_id,
                "handedness": handedness,
                "lighting": lighting or "normal",
                "raw_coordinate_count": raw_coord_count,
                "feature_count": FEATURE_COUNT,
                "normalization_version": NORMALIZATION_VERSION,
                "alphabet_standard": ALPHABET_STANDARD,
                "created_at": created_at,
                "dataset_version": new_version,
            }

    def get_sample(self, sample_id: int) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM samples WHERE id = ?", (int(sample_id),)).fetchone()
        if row is None:
            return None
        item = dict(row)
        raw_lms = json.loads(item.pop("raw_landmarks_json", "[]") or "[]")
        item["raw_landmarks"] = raw_lms
        item["raw_coordinate_count"] = len(raw_lms) * 3 if isinstance(raw_lms, list) else 0
        item["features"] = json.loads(item.pop("features_json"))
        return item

    def update_sample(
        self,
        sample_id: int,
        *,
        label: str | None = None,
        participant_id: str | None = None,
        lighting: str | None = None,
    ) -> dict[str, Any]:
        updates: list[str] = []
        params: list[Any] = []
        if label is not None:
            clean_label = label.strip().upper()
            if clean_label in ASL_MOTION_LETTERS:
                raise ValueError(f"Letter '{clean_label}' is motion-based and cannot be assigned to a static sample.")
            updates.append("label = ?")
            params.append(clean_label)
        if participant_id is not None:
            updates.append("participant_id = ?")
            params.append(participant_id.strip())
        if lighting is not None:
            updates.append("lighting = ?")
            params.append(lighting.strip()[:32])
        if not updates:
            raise ValueError("No fields provided to update.")

        params.append(int(sample_id))
        with self._lock, self._connect() as conn:
            cur = conn.execute(f"UPDATE samples SET {', '.join(updates)} WHERE id = ?", params)
            if cur.rowcount == 0:
                raise KeyError(f"Sample id {sample_id} not found.")
            new_version = self._bump_version(conn)
        rec = self.get_sample(sample_id)
        if rec is None:
            raise KeyError(f"Sample id {sample_id} not found.")
        rec["dataset_version"] = new_version
        return rec

    def delete_sample(self, sample_id: int) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM samples WHERE id = ?", (int(sample_id),))
            if cur.rowcount == 0:
                raise KeyError(f"Sample id {sample_id} not found.")
            new_version = self._bump_version(conn)
            return {"deleted_id": int(sample_id), "dataset_version": new_version}

    def delete_participant(self, participant_id: str) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM samples WHERE participant_id = ?", (participant_id,))
            if cur.rowcount == 0:
                raise KeyError(f"No samples found for participant '{participant_id}'.")
            new_version = self._bump_version(conn)
            return {
                "deleted_participant_id": participant_id,
                "removed_samples": int(cur.rowcount),
                "dataset_version": new_version,
            }

    def delete_letter(self, label: str) -> dict[str, Any]:
        clean = label.strip().upper()
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM samples WHERE label = ?", (clean,))
            if cur.rowcount == 0:
                raise KeyError(f"No samples found for letter '{clean}'.")
            new_version = self._bump_version(conn)
            return {
                "deleted_label": clean,
                "removed_samples": int(cur.rowcount),
                "dataset_version": new_version,
            }

    def clear_all(self) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM samples")
            new_version = self._bump_version(conn)
            return {"cleared": True, "removed_samples": int(cur.rowcount), "dataset_version": new_version}

    def list_samples(
        self, *, label: str | None = None, participant_id: str | None = None, limit: int = 100
    ) -> list[dict[str, Any]]:
        query = (
            "SELECT id, request_id, label, participant_id, handedness, lighting, "
            "camera_label, normalization_version, alphabet_standard, created_at "
            "FROM samples WHERE alphabet_standard = ?"
        )
        params: list[Any] = [ALPHABET_STANDARD]
        if label:
            query += " AND label = ?"
            params.append(label.upper())
        if participant_id:
            query += " AND participant_id = ?"
            params.append(participant_id)
        query += " ORDER BY id DESC LIMIT ?"
        params.append(max(1, min(1000, int(limit))))

        with self._lock, self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
            return [dict(r) for r in rows]

    def load_all_for_training(self) -> tuple[list[dict[str, Any]], int]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, label, participant_id, handedness, features_json,
                       normalization_version, alphabet_standard
                FROM samples
                WHERE alphabet_standard = ? AND normalization_version = ?
                ORDER BY id ASC
                """,
                (ALPHABET_STANDARD, NORMALIZATION_VERSION),
            ).fetchall()
            meta = conn.execute("SELECT value FROM dataset_meta WHERE key = 'dataset_version'").fetchone()
            version = int(meta["value"]) if meta else 0

        records: list[dict[str, Any]] = []
        for r in rows:
            lbl = str(r["label"]).upper()
            if lbl in ASL_MOTION_LETTERS:
                continue
            try:
                feats = validate_feature_vector(json.loads(r["features_json"]))
            except Exception:
                continue
            records.append(
                {
                    "id": int(r["id"]),
                    "label": lbl,
                    "participant_id": str(r["participant_id"]),
                    "handedness": str(r["handedness"]),
                    "features": feats,
                }
            )
        return records, version

    def compute_dataset_sha256(self) -> str:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT id, label, participant_id, handedness, features_json FROM samples WHERE alphabet_standard = ? ORDER BY id ASC",
                (ALPHABET_STANDARD,),
            ).fetchall()
        digest = hashlib.sha256()
        for r in rows:
            digest.update(f"{r['id']}|{r['label']}|{r['participant_id']}|{r['handedness']}|{r['features_json']}\n".encode("utf-8"))
        return digest.hexdigest()

    def get_summary(
        self,
        *,
        recommended_min: int = 40,
        recommended_max: int = 60,
        recommended_participants: int = 3,
        trained_labels: list[str] | None = None,
    ) -> dict[str, Any]:
        trained_set = {l.upper() for l in (trained_labels or [])}
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT label, participant_id, handedness, lighting FROM samples WHERE alphabet_standard = ?",
                (ALPHABET_STANDARD,),
            ).fetchall()
            meta_rows = conn.execute("SELECT key, value FROM dataset_meta").fetchall()
            meta = {r["key"]: r["value"] for r in meta_rows}

        letter_counts: Counter[str] = Counter()
        letter_participants: dict[str, set[str]] = defaultdict(set)
        participant_counts: Counter[str] = Counter()
        participant_letters: dict[str, Counter[str]] = defaultdict(Counter)
        handedness_counts: Counter[str] = Counter()
        lighting_counts: Counter[str] = Counter()

        for r in rows:
            lbl = str(r["label"]).upper()
            pid = str(r["participant_id"])
            hand = str(r["handedness"])
            lit = str(r["lighting"] or "normal")
            letter_counts[lbl] += 1
            letter_participants[lbl].add(pid)
            participant_counts[pid] += 1
            participant_letters[pid][lbl] += 1
            handedness_counts[hand] += 1
            lighting_counts[lit] += 1

        letters_summary = []
        active_labels = []
        for item in ASL_ALPHABET_INFO:
            ltr = str(item["letter"])
            is_motion = bool(item["is_motion"])
            cnt = int(letter_counts.get(ltr, 0))
            p_cnt = len(letter_participants.get(ltr, set()))
            if cnt > 0 and not is_motion:
                active_labels.append(ltr)
            if is_motion:
                health = "motion_only"
            elif cnt == 0:
                health = "empty"
            elif cnt < recommended_min or p_cnt < recommended_participants:
                health = "needs_more_data"
            else:
                health = "ready"
            letters_summary.append(
                {
                    **item,
                    "sample_count": cnt,
                    "participant_count": p_cnt,
                    "health": health,
                    "trained": ltr in trained_set,
                }
            )

        participants_summary = [
            {
                "participant_id": pid,
                "sample_count": int(cnt),
                "letter_count": len(participant_letters[pid]),
                "letters": dict(sorted(participant_letters[pid].items())),
            }
            for pid, cnt in sorted(participant_counts.items())
        ]

        warnings: list[str] = []
        if len(active_labels) == 0:
            warnings.append("No ASL samples collected yet. Collect real samples for static letters (A–I, K–Y) or import a properly licensed ASL CSV.")
        elif len(active_labels) < 2:
            warnings.append("At least 2 distinct static ASL letters are required to train classifiers.")

        if len(participant_counts) > 0 and len(participant_counts) < recommended_participants:
            warnings.append(
                f"Only {len(participant_counts)} participant(s) recorded. Collect from ≥{recommended_participants} distinct participants for participant-independent evaluation."
            )

        low_sample_letters = [l for l in active_labels if letter_counts[l] < recommended_min]
        if low_sample_letters:
            warnings.append(
                f"Letters below the {recommended_min}–{recommended_max} target sample range: "
                + ", ".join(f"{l} ({letter_counts[l]})" for l in low_sample_letters[:10])
                + ("…" if len(low_sample_letters) > 10 else "")
            )

        return {
            "alphabet_standard": ALPHABET_STANDARD,
            "normalization_version": NORMALIZATION_VERSION,
            "dataset_version": int(meta.get("dataset_version", "0")),
            "updated_at": meta.get("updated_at"),
            "total_samples": len(rows),
            "active_letter_count": len(active_labels),
            "active_letters": active_labels,
            "total_participants": len(participant_counts),
            "recommended_samples_min": recommended_min,
            "recommended_samples_max": recommended_max,
            "recommended_participants_min": recommended_participants,
            "handedness_counts": dict(sorted(handedness_counts.items())),
            "lighting_counts": dict(sorted(lighting_counts.items())),
            "letters": letters_summary,
            "participants": participants_summary,
            "warnings": warnings,
        }

    def export_csv(self) -> str:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, request_id, label, participant_id, handedness, lighting,
                       camera_label, normalization_version, alphabet_standard,
                       created_at, features_json
                FROM samples
                WHERE alphabet_standard = ?
                ORDER BY id ASC
                """,
                (ALPHABET_STANDARD,),
            ).fetchall()

        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(
            [
                "id", "request_id", "label", "participant_id", "handedness",
                "lighting", "camera_label", "normalization_version",
                "alphabet_standard", "created_at",
            ]
            + FEATURE_NAMES
        )
        for r in rows:
            writer.writerow(
                [
                    r["id"], r["request_id"], r["label"], r["participant_id"],
                    r["handedness"], r["lighting"], r["camera_label"],
                    r["normalization_version"], r["alphabet_standard"], r["created_at"],
                ]
                + json.loads(r["features_json"])
            )
        return buf.getvalue()

    def import_csv(self, csv_text: str, *, allowed_labels: set[str], filename: str = "uploaded.csv") -> dict[str, Any]:
        if not csv_text or not csv_text.strip():
            raise ValueError("CSV content is empty.")
        reader = csv.DictReader(io.StringIO(csv_text))
        if not reader.fieldnames:
            raise ValueError("CSV is missing a header row.")
        fields = set(reader.fieldnames)
        raw_xyz_names = [f"{axis}{i}" for i in range(21) for axis in ("x", "y", "z")]
        has_norm = all(c in fields for c in FEATURE_NAMES)
        has_raw_xyz = all(c in fields for c in raw_xyz_names)
        if not has_norm and not has_raw_xyz:
            raise ValueError(
                "CSV must contain either normalized columns (lm0_x..lm20_z, handedness_code) "
                "or raw 63 landmark columns (x0,y0,z0..x20,y20,z20)."
            )
        if "label" not in fields:
            raise ValueError("CSV is missing required 'label' column.")

        from backend.preprocessing import preprocess_landmarks as _preproc
        import numpy as _np

        imported = 0
        skipped_duplicates = 0
        total_rows = 0
        imported_counts: Counter[str] = Counter()
        format_detected = "raw_x0_z20" if has_raw_xyz else "normalized_lm0_lm20"
        clean_filename = (filename or "uploaded.csv").replace("\\", "/").split("/")[-1][:160]
        errors: list[dict[str, Any]] = []

        with self._lock, self._connect() as conn:
            # Build duplicate signature set from existing normalized feature vectors
            existing_sigs: set[str] = set()
            for r_sig in conn.execute("SELECT label, features_json FROM samples").fetchall():
                try:
                    arr_sig = [round(float(v), 5) for v in json.loads(r_sig["features_json"])]
                    sig_h = hashlib.sha256(f"{r_sig['label']}|{arr_sig}".encode("utf-8")).hexdigest()[:24]
                    existing_sigs.add(sig_h)
                except Exception:
                    continue

            for row_num, row in enumerate(reader, start=2):
                total_rows += 1
                label = (row.get("label") or "").strip().upper()
                participant_id = (row.get("participant_id") or "csv-import-01").strip()
                norm_ver = (row.get("normalization_version") or NORMALIZATION_VERSION).strip()
                alpha_std = (row.get("alphabet_standard") or ALPHABET_STANDARD).strip()
                handedness = (row.get("handedness") or "Unknown").strip()
                lighting = (row.get("lighting") or "normal").strip()
                camera_label = (row.get("camera_label") or "").strip()
                req_id = (row.get("request_id") or "").strip()

                if label not in allowed_labels or label in ASL_MOTION_LETTERS:
                    errors.append({"row": row_num, "error": f"Unsupported/motion label '{label}'."})
                    continue
                if alpha_std != ALPHABET_STANDARD:
                    errors.append({"row": row_num, "error": f"Incompatible alphabet_standard '{alpha_std}' (never mix ASL and ISL)."})
                    continue

                raw_lms: list[list[float]] = []
                try:
                    if has_raw_xyz:
                        raw_lms = [[float(row[f"x{i}"]), float(row[f"y{i}"]), float(row[f"z{i}"])] for i in range(21)]
                        vec, canon_hand, _scale = _preproc(raw_lms, handedness)
                        handedness = canon_hand
                    else:
                        if norm_ver != NORMALIZATION_VERSION:
                            errors.append({"row": row_num, "error": f"Incompatible normalization_version '{norm_ver}'."})
                            continue
                        vec = validate_feature_vector([float(row[c]) for c in FEATURE_NAMES])
                        # Enforce true wrist-relative & palm-scale normalization on imported vectors
                        wrist_norm = float(_np.linalg.norm(vec[0:3]))
                        mid_mcp_norm = float(_np.linalg.norm(vec[27:30]))
                        if wrist_norm > 1e-3 or abs(mid_mcp_norm - 1.0) > 1e-2:
                            errors.append({
                                "row": row_num,
                                "error": (
                                    f"Unnormalized landmark vector rejected (wrist norm={wrist_norm:.4f}, "
                                    f"middle-MCP scale={mid_mcp_norm:.4f}; expected 0.0 and 1.0). "
                                    "Import raw x0..z20 columns so SignSpeak normalizes them automatically."
                                ),
                            })
                            continue
                        canon_hand = "Right" if vec[63] > 0.5 else ("Left" if vec[63] < -0.5 else "Unknown")
                        if handedness in ("Left", "Right") and canon_hand != handedness:
                            errors.append({
                                "row": row_num,
                                "error": f"Handedness mismatch ('{handedness}' vs handedness_code={vec[63]}).",
                            })
                            continue
                        handedness = canon_hand
                except Exception as exc:
                    errors.append({"row": row_num, "error": f"Invalid feature values: {exc}"})
                    continue

                arr_sig = [round(float(v), 5) for v in vec.tolist()]
                feat_sig = hashlib.sha256(f"{label}|{arr_sig}".encode("utf-8")).hexdigest()[:24]
                if feat_sig in existing_sigs:
                    skipped_duplicates += 1
                    continue
                if not req_id:
                    req_id = f"imp_{feat_sig}"

                try:
                    conn.execute(
                        """
                        INSERT INTO samples (
                            request_id, label, participant_id, handedness, lighting,
                            camera_label, raw_landmarks_json, features_json,
                            normalization_version, alphabet_standard, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            req_id, label, participant_id,
                            handedness if handedness in ("Left", "Right", "Unknown") else "Unknown",
                            lighting[:32], camera_label[:80],
                            json.dumps([[round(c, 6) for c in pt] for pt in raw_lms]) if raw_lms else "[]",
                            json.dumps([round(float(x), 8) for x in vec.tolist()]),
                            NORMALIZATION_VERSION, ALPHABET_STANDARD,
                            (row.get("created_at") or "").strip() or utc_now_iso(),
                        ),
                    )
                    existing_sigs.add(feat_sig)
                    imported_counts[label] += 1
                    imported += 1
                except sqlite3.IntegrityError:
                    skipped_duplicates += 1

            new_version = self._bump_version(conn) if imported > 0 else int(
                (conn.execute("SELECT value FROM dataset_meta WHERE key = 'dataset_version'").fetchone() or [0])[0]
            )
            missing_after = [l for l in "ABCDEFGHIKLMNOPQRSTUVWXY" if imported_counts.get(l, 0) == 0]
            import_report = {
                "filename": clean_filename,
                "format_detected": format_detected,
                "total_rows": total_rows,
                "valid_rows": imported + skipped_duplicates,
                "imported": imported,
                "skipped_duplicates": skipped_duplicates,
                "rejected_rows": len(errors),
                "imported_counts_by_label": dict(sorted(imported_counts.items())),
                "missing_static_labels": missing_after,
                "imported_at": utc_now_iso(),
            }
            conn.execute(
                "INSERT INTO dataset_meta (key, value) VALUES ('last_csv_import', ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (json.dumps(import_report),),
            )

        return {
            **import_report,
            "error_count": len(errors),
            "errors": errors[:15],
            "dataset_version": new_version,
        }

    def audit_dataset(self) -> dict[str, Any]:
        """Forensic health & integrity check of all stored ASL static samples + J/Z recordings."""
        import numpy as _np
        from backend.config import ASL_STATIC_LETTERS

        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, label, participant_id, handedness, lighting,
                       raw_landmarks_json, features_json, normalization_version
                FROM samples
                WHERE alphabet_standard = ?
                ORDER BY id ASC
                """,
                (ALPHABET_STANDARD,),
            ).fetchall()
            rec_rows = conn.execute(
                "SELECT label, gesture_type FROM gesture_recordings"
            ).fetchall()
            last_csv_row = conn.execute(
                "SELECT value FROM dataset_meta WHERE key = 'last_csv_import'"
            ).fetchone()
        last_csv_import = None
        if last_csv_row and last_csv_row[0]:
            try:
                last_csv_import = json.loads(last_csv_row[0])
            except Exception:
                last_csv_import = None

        counts_by_label: dict[str, int] = {ltr: 0 for ltr in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"}
        clean_by_label: dict[str, list[_np.ndarray]] = defaultdict(list)
        unnormalized_ids: list[int] = []
        handedness_mismatch_ids: list[int] = []
        invalid_ids: list[int] = []
        missing_raw_count = 0
        seen_sigs: set[str] = set()
        duplicate_count = 0
        participants: Counter[str] = Counter()

        hand_map = {"Right": 1.0, "Left": -1.0, "Unknown": 0.0}
        for r in rows:
            sid = int(r["id"])
            lbl = str(r["label"]).upper()
            pid = str(r["participant_id"])
            hand = str(r["handedness"])
            participants[pid] += 1
            if lbl in counts_by_label:
                counts_by_label[lbl] += 1

            raw_txt = r["raw_landmarks_json"] or "[]"
            if raw_txt in ("", "[]"):
                missing_raw_count += 1
            try:
                vec = _np.asarray(json.loads(r["features_json"]), dtype=_np.float64)
                if vec.shape != (FEATURE_COUNT,) or not _np.all(_np.isfinite(vec)):
                    invalid_ids.append(sid)
                    continue
            except Exception:
                invalid_ids.append(sid)
                continue

            sig = hashlib.sha256(f"{lbl}|{[round(float(v), 5) for v in vec.tolist()]}".encode("utf-8")).hexdigest()[:24]
            if sig in seen_sigs:
                duplicate_count += 1
            else:
                seen_sigs.add(sig)

            wrist_norm = float(_np.linalg.norm(vec[0:3]))
            mid_mcp_norm = float(_np.linalg.norm(vec[27:30]))
            is_norm_ok = wrist_norm <= 1e-3 and abs(mid_mcp_norm - 1.0) <= 1e-2
            if not is_norm_ok:
                unnormalized_ids.append(sid)
            else:
                clean_by_label[lbl].append(vec[:63])

            expected_code = hand_map.get(hand, 0.0)
            if abs(float(vec[63]) - expected_code) > 0.2:
                handedness_mismatch_ids.append(sid)

        # Count J & Z dynamic movement recordings separately
        dynamic_counts: Counter[str] = Counter()
        for rr in rec_rows:
            if str(rr["gesture_type"]) == "dynamic":
                lbl = str(rr["label"]).upper()
                dynamic_counts[lbl] += 1
                if lbl in ASL_MOTION_LETTERS:
                    counts_by_label[lbl] = counts_by_label.get(lbl, 0) + 1

        missing_static = [l for l in ASL_STATIC_LETTERS if counts_by_label.get(l, 0) == 0]
        low_static = [l for l in ASL_STATIC_LETTERS if 0 < counts_by_label.get(l, 0) < 10]
        missing_motion = [l for l in ASL_MOTION_LETTERS if dynamic_counts.get(l, 0) < 3]

        # Measure true class separability using fast KNN leave-one-out / 3-fold CV vs random chance
        separability_ratio: float | None = None
        inter_median: float | None = None
        intra_mean: float | None = None
        cv_accuracy: float | None = None
        cv_chance: float | None = None
        if len(clean_by_label) >= 2:
            centroids = {l: _np.mean(_np.vstack(vs), axis=0) for l, vs in clean_by_label.items() if len(vs) >= 1}
            keys = sorted(centroids.keys())
            dists = [
                float(_np.linalg.norm(centroids[a] - centroids[b]))
                for i, a in enumerate(keys)
                for b in keys[i + 1 :]
            ]
            stds = [
                float(_np.std(_np.vstack(vs), axis=0).mean())
                for vs in clean_by_label.values()
                if len(vs) >= 2
            ]
            if dists and stds:
                inter_median = round(float(_np.median(dists)), 4)
                intra_mean = round(float(_np.mean(stds)), 4)
                if intra_mean > 1e-6:
                    separability_ratio = round(inter_median / intra_mean, 3)

            # Fast 3-fold KNN check (catches high-dimensional random noise templates accurately)
            min_cls = min(len(vs) for vs in clean_by_label.values())
            if min_cls >= 3 and sum(len(vs) for vs in clean_by_label.values()) <= 2000:
                try:
                    from sklearn.model_selection import cross_val_score as _cvs
                    from sklearn.neighbors import KNeighborsClassifier as _KNN
                    from sklearn.pipeline import Pipeline as _Pipe
                    from sklearn.preprocessing import StandardScaler as _SC

                    X_chk = _np.vstack([v for l in keys for v in clean_by_label[l]])
                    y_chk = _np.array([l for l in keys for _ in clean_by_label[l]])
                    folds = min(5, min_cls)
                    k_n = max(1, min(3, len(X_chk) // folds - 1))
                    pipe = _Pipe([("s", _SC()), ("k", _KNN(n_neighbors=k_n, weights="distance"))])
                    cv_accuracy = round(float(_cvs(pipe, X_chk, y_chk, cv=folds).mean()), 4)
                    cv_chance = round(1.0 / len(keys), 4)
                except Exception:
                    cv_accuracy = None

        issues: list[str] = []
        if unnormalized_ids:
            issues.append(
                f"{len(unnormalized_ids)} sample(s) are NOT wrist/palm-scale normalized (mixed coordinate scales hurt training). "
                "Use 'Remove Unnormalized Samples' or clear & collect fresh webcam samples."
            )
        if handedness_mismatch_ids:
            issues.append(
                f"{len(handedness_mismatch_ids)} sample(s) have a handedness_code mismatch against their handedness label."
            )
        if invalid_ids:
            issues.append(f"{len(invalid_ids)} sample(s) have invalid/non-finite feature vectors.")
        if duplicate_count > 0:
            issues.append(f"{duplicate_count} duplicate feature vector(s) detected.")
        low_cv_flag = cv_accuracy is not None and cv_chance is not None and cv_accuracy < max(0.25, cv_chance * 3.0)
        if low_cv_flag:
            issues.append(
                f"CRITICAL: Normalized samples are barely distinguishable from random chance "
                f"(quick KNN CV accuracy {(cv_accuracy * 100):.1f}% vs chance {(cv_chance * 100):.1f}% for "
                f"{len(clean_by_label)} classes). This typically means the CSV contains synthetic/noisy templates "
                "instead of genuine hand shapes — clear them and collect real webcam samples."
            )
        if missing_static:
            issues.append(f"Missing static ASL letter(s): {', '.join(missing_static)}.")
        if missing_motion:
            issues.append(
                f"Motion letter(s) needing dynamic movement recordings (≥3 sequences each): {', '.join(missing_motion)}."
            )
        if len(participants) == 1 and len(rows) > 0:
            issues.append(
                f"Only 1 participant ({next(iter(participants.keys()))}) found. Collect from ≥3 participants for reliable generalization."
            )

        return {
            "total_static_samples": len(rows),
            "clean_normalized_samples": len(rows) - len(unnormalized_ids) - len(invalid_ids),
            "unnormalized_count": len(unnormalized_ids),
            "handedness_mismatch_count": len(handedness_mismatch_ids),
            "invalid_count": len(invalid_ids),
            "missing_raw_landmarks_count": missing_raw_count,
            "duplicate_count": duplicate_count,
            "participant_count": len(participants),
            "participants": dict(sorted(participants.items())),
            "sample_counts_by_label": counts_by_label,
            "dynamic_recording_counts": dict(sorted(dynamic_counts.items())),
            "missing_static_letters": missing_static,
            "low_sample_static_letters": low_static,
            "missing_motion_letters": missing_motion,
            "inter_class_median_dist": inter_median,
            "intra_class_mean_std": intra_mean,
            "separability_ratio": separability_ratio,
            "quick_cv_accuracy": cv_accuracy,
            "quick_cv_chance": cv_chance,
            "last_csv_import": last_csv_import,
            "healthy": len(unnormalized_ids) == 0 and len(invalid_ids) == 0 and not low_cv_flag,
            "issues": issues,
        }

    def remove_unnormalized_samples(self) -> dict[str, Any]:
        """Delete only corrupted/unnormalized static sample rows, keeping valid normalized rows."""
        import numpy as _np

        bad_ids: list[int] = []
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT id, features_json FROM samples WHERE alphabet_standard = ?",
                (ALPHABET_STANDARD,),
            ).fetchall()
            for r in rows:
                sid = int(r["id"])
                try:
                    vec = _np.asarray(json.loads(r["features_json"]), dtype=_np.float64)
                    if vec.shape != (FEATURE_COUNT,) or not _np.all(_np.isfinite(vec)):
                        bad_ids.append(sid)
                        continue
                    wrist_norm = float(_np.linalg.norm(vec[0:3]))
                    mid_mcp_norm = float(_np.linalg.norm(vec[27:30]))
                    if wrist_norm > 1e-3 or abs(mid_mcp_norm - 1.0) > 1e-2:
                        bad_ids.append(sid)
                except Exception:
                    bad_ids.append(sid)

            if bad_ids:
                placeholders = ",".join("?" for _ in bad_ids)
                conn.execute(f"DELETE FROM samples WHERE id IN ({placeholders})", bad_ids)
                new_ver = self._bump_version(conn)
            else:
                new_ver = int(
                    (conn.execute("SELECT value FROM dataset_meta WHERE key = 'dataset_version'").fetchone() or [0])[0]
                )
        return {"removed_samples": len(bad_ids), "dataset_version": new_ver}
