"""Temporal dynamic hand-gesture ML pipeline (sequence normalization + scikit-learn MLP).

Standardizes variable-length timestamped 21-landmark movement sequences into a
fixed temporal representation:
  1. For each frame, compute the 64-feature wrist-relative palm-scale vector
     (plus capture raw wrist position for global motion trajectory!).
  2. Linearly resample both normalized poses AND wrist trajectory to `T = 20`
     evenly spaced time steps.
  3. Extract global motion delta features: start->end wrist displacement,
     mean wrist velocity, peak speed, total path length, and bounding-box spread.
  4. Concatenate resampled pose sequence + velocity sequence deltas + global
     trajectory stats into a deterministic 1D feature vector for a lightweight
     `StandardScaler + MLPClassifier` (falls back gracefully to train/val/test
     metrics and never fabricates accuracy scores).
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from backend.config import Settings
from backend.database import DatasetRepository, utc_now_iso
from backend.preprocessing import PreprocessingError, preprocess_landmarks

SEQUENCE_LENGTH = 16
DYNAMIC_PREPROC_VERSION = "temporal_seq16_pose_traj_v1"


class DynamicTrainingError(ValueError):
    """Raised when dynamic gesture training cannot proceed safely."""


def _resample_matrix(mat: np.ndarray, target_len: int) -> np.ndarray:
    """Linearly resample a (N, D) sequence to (target_len, D)."""
    n, d = mat.shape
    if n == 1:
        return np.repeat(mat, target_len, axis=0)
    src_t = np.linspace(0.0, 1.0, n)
    dst_t = np.linspace(0.0, 1.0, target_len)
    out = np.empty((target_len, d), dtype=np.float64)
    for col in range(d):
        out[:, col] = np.interp(dst_t, src_t, mat[:, col])
    return out


def extract_sequence_features(frames: list[dict[str, Any]], *, seq_len: int = SEQUENCE_LENGTH, min_scale: float = 1e-4) -> np.ndarray:
    """Convert a variable-length list of recorded landmark frames into a fixed vector."""
    poses: list[np.ndarray] = []
    wrists: list[np.ndarray] = []

    for f in frames:
        lms = f.get("landmarks")
        if not lms or len(lms) != 21:
            continue
        try:
            vec64, _hand, _scale = preprocess_landmarks(lms, f.get("handedness", "Unknown"), min_scale=min_scale)
            wrist = np.asarray(lms[0], dtype=np.float64)
            if not np.all(np.isfinite(wrist)):
                continue
        except PreprocessingError:
            continue
        poses.append(vec64)
        wrists.append(wrist)

    if len(poses) < 2:
        raise DynamicTrainingError("Need at least 2 valid hand-detected frames in a movement sequence.")

    pose_mat = np.asarray(poses, dtype=np.float64)      # (N, 64)
    wrist_mat = np.asarray(wrists, dtype=np.float64)    # (N, 3)

    # Center wrist trajectory at its starting point so motion shape is translation-invariant
    wrist_rel = wrist_mat - wrist_mat[0]
    pose_rs = _resample_matrix(pose_mat, seq_len)       # (T, 64)
    wrist_rs = _resample_matrix(wrist_rel, seq_len)     # (T, 3)

    # Temporal summary / trajectory descriptors
    diffs = np.diff(wrist_rs, axis=0)                   # (T-1, 3)
    step_norms = np.linalg.norm(diffs, axis=1)
    total_path = float(step_norms.sum())
    peak_speed = float(step_norms.max()) if len(step_norms) else 0.0
    net_delta = wrist_rs[-1] - wrist_rs[0]              # (3,)
    bbox_spread = wrist_rs.max(axis=0) - wrist_rs.min(axis=0)  # (3,)

    # Index fingertip (landmark 8) relative motion in normalized coords
    tip_rs = pose_rs[:, 8 * 3 : 8 * 3 + 3]              # (T, 3)
    tip_delta = tip_rs[-1] - tip_rs[0]                  # (3,)

    global_feats = np.concatenate([
        net_delta,
        bbox_spread,
        tip_delta,
        np.array([total_path, peak_speed], dtype=np.float64),
    ])  # 11 floats

    feat_vec = np.concatenate([pose_rs.reshape(-1), wrist_rs.reshape(-1), global_feats])
    if not np.all(np.isfinite(feat_vec)):
        raise DynamicTrainingError("Sequence feature extraction produced non-finite values.")
    return feat_vec


class DynamicModelManager:
    """Manages versioned temporal dynamic-gesture classifiers backed by SQLite."""

    def __init__(self, settings: Settings, repo: DatasetRepository) -> None:
        self.settings = settings
        self.repo = repo
        self._lock = threading.RLock()
        self._model: Any = None
        self._meta: dict[str, Any] | None = None
        self._load_error: str | None = None
        self.dynamic_versions_dir = self.settings.models_dir / "dynamic_versions"
        self.dynamic_versions_dir.mkdir(parents=True, exist_ok=True)
        self.reload()

    def _resolve_dynamic_dir(self, storage_path: str, version_tag: str) -> Path:
        candidates = [
            Path(storage_path),
            self.dynamic_versions_dir / version_tag,
            self.settings.bundled_models_dir / "dynamic_versions" / version_tag,
        ]
        for cand in candidates:
            if (cand / "model.joblib").exists():
                return cand
        return candidates[0]

    def reload(self) -> None:
        with self._lock:
            self._model = None
            self._meta = None
            self._load_error = None
            rec = self.repo.get_active_dynamic_model()
            if rec is None:
                return
            path = self._resolve_dynamic_dir(rec["storage_path"], rec["version_tag"]) / "model.joblib"
            if not path.exists():
                self._meta = rec
                self._load_error = f"Active dynamic model artifact missing at {path}."
                return
            try:
                self._model = joblib.load(path)
                self._meta = rec
            except Exception as exc:
                self._meta = rec
                self._load_error = f"Failed to load dynamic model '{rec['version_tag']}': {exc}"

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            summary = self.repo.get_recordings_summary()
            versions = self.repo.list_dynamic_models()
            if self._load_error:
                return {
                    "ready": False,
                    "status": "dynamic_model_load_failed",
                    "message": self._load_error,
                    "active_version": self._meta["version_tag"] if self._meta else None,
                    "supported_labels": [],
                    "sequence_length": SEQUENCE_LENGTH,
                    "dynamic_recordings": summary["dynamic_recordings"],
                    "counts_by_label": summary["counts_by_label"],
                    "versions": versions,
                }
            if self._model is None or self._meta is None:
                return {
                    "ready": False,
                    "status": "dynamic_model_not_trained",
                    "message": "No dynamic motion model trained yet. Record at least 3 movement sequences per gesture across ≥2 labels.",
                    "active_version": None,
                    "supported_labels": [],
                    "sequence_length": SEQUENCE_LENGTH,
                    "dynamic_recordings": summary["dynamic_recordings"],
                    "counts_by_label": summary["counts_by_label"],
                    "versions": versions,
                }
            return {
                "ready": True,
                "status": "ready",
                "message": f"Dynamic model '{self._meta['version_tag']}' ready for {len(self._meta['supported_labels'])} gesture(s).",
                "active_version": self._meta["version_tag"],
                "supported_labels": self._meta["supported_labels"],
                "sequence_length": self._meta["sequence_length"],
                "train_accuracy": self._meta["train_accuracy"],
                "val_accuracy": self._meta["val_accuracy"],
                "test_accuracy": self._meta["test_accuracy"],
                "macro_f1": self._meta["macro_f1"],
                "split_mode": self._meta["split_mode"],
                "evaluation_report": self._meta["evaluation_report"],
                "dynamic_recordings": summary["dynamic_recordings"],
                "counts_by_label": summary["counts_by_label"],
                "versions": versions,
            }

    def train(self, *, confidence_threshold: float = 0.80) -> dict[str, Any]:
        recs = self.repo.list_recordings(gesture_type="dynamic", include_frames=True)
        if not recs:
            raise DynamicTrainingError("No dynamic recordings found. Record hand movement sequences first.")

        X_list: list[np.ndarray] = []
        y_list: list[str] = []
        skipped = 0
        for r in recs:
            try:
                vec = extract_sequence_features(r["frames"], seq_len=SEQUENCE_LENGTH, min_scale=self.settings.min_hand_scale)
                X_list.append(vec)
                y_list.append(str(r["label"]).upper())
            except DynamicTrainingError:
                skipped += 1

        labels = sorted(set(y_list))
        if len(labels) < 2:
            raise DynamicTrainingError(f"Need at least 2 distinct dynamic gesture labels (found {len(labels)}).")
        counts = Counter(y_list)
        low = [f"{l} ({counts[l]}/3)" for l in labels if counts[l] < 3]
        if low:
            raise DynamicTrainingError("Each dynamic gesture needs at least 3 recorded sequences for train/val/test split: " + ", ".join(low))

        X = np.asarray(X_list, dtype=np.float64)
        y = np.asarray(y_list)

        # Split into train / val / test (stratified where counts allow)
        can_strat = min(counts.values()) >= 3
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=max(len(labels), int(round(0.25 * len(X)))), stratify=(y if can_strat else None), random_state=42
        )
        temp_counts = Counter(y_temp.tolist())
        if len(X_temp) >= len(labels) * 2 and min(temp_counts.values()) >= 2:
            X_train, X_val, y_train, y_val = train_test_split(
                X_temp, y_temp, test_size=max(len(labels), int(round(0.25 * len(X_temp)))), stratify=y_temp, random_state=42
            )
            split_mode = "stratified_train_val_test"
        else:
            X_train, y_train = X_temp, y_temp
            X_val, y_val = None, None
            split_mode = "stratified_train_test_no_val"

        model = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("mlp", MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42)),
            ]
        )
        model.fit(X_train, y_train)

        train_acc = round(float(accuracy_score(y_train, model.predict(X_train))), 4)
        val_acc = round(float(accuracy_score(y_val, model.predict(X_val))), 4) if X_val is not None else None
        y_pred = model.predict(X_test)
        test_acc = round(float(accuracy_score(y_test, y_pred)), 4)
        mp, mr, mf1, _ = precision_recall_fscore_support(y_test, y_pred, labels=labels, average="macro", zero_division=0)
        cm = confusion_matrix(y_test, y_pred, labels=labels).tolist()

        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        ver_tag = f"dyn_mlp_{stamp}_{uuid.uuid4().hex[:4]}"
        ver_dir = self.dynamic_versions_dir / ver_tag
        ver_dir.mkdir(parents=True, exist_ok=True)

        eval_report = {
            "version_tag": ver_tag,
            "trained_at": utc_now_iso(),
            "model_type": "temporal_mlp_sklearn",
            "preprocessing_version": DYNAMIC_PREPROC_VERSION,
            "sequence_length": SEQUENCE_LENGTH,
            "feature_count": int(X.shape[1]),
            "split_mode": split_mode,
            "counts_per_label": dict(sorted(counts.items())),
            "skipped_recordings": skipped,
            "confidence_threshold": confidence_threshold,
            "metrics": {
                "train_accuracy": train_acc,
                "validation_accuracy": val_acc,
                "test_accuracy": test_acc,
                "macro_precision": round(float(mp), 4),
                "macro_recall": round(float(mr), 4),
                "macro_f1": round(float(mf1), 4),
                "confusion_matrix": {"labels": labels, "matrix": cm},
            },
        }
        joblib.dump(model, ver_dir / "model.joblib")
        (ver_dir / "label_map.json").write_text(json.dumps({str(i): l for i, l in enumerate(labels)}, indent=2), encoding="utf-8")
        (ver_dir / "preprocessing.json").write_text(
            json.dumps({"version": DYNAMIC_PREPROC_VERSION, "sequence_length": SEQUENCE_LENGTH, "feature_count": int(X.shape[1])}, indent=2),
            encoding="utf-8",
        )
        (ver_dir / "evaluation_report.json").write_text(json.dumps(eval_report, indent=2), encoding="utf-8")

        self.repo.register_dynamic_model(
            {
                "version_tag": ver_tag,
                "storage_path": str(ver_dir),
                "supported_labels": labels,
                "sequence_length": SEQUENCE_LENGTH,
                "feature_count": int(X.shape[1]),
                "dataset_count": len(X_list),
                "split_mode": split_mode,
                "train_accuracy": train_acc,
                "val_accuracy": val_acc,
                "test_accuracy": test_acc,
                "macro_f1": round(float(mf1), 4),
                "evaluation_report": eval_report,
                "trained_at": eval_report["trained_at"],
            },
            activate=True,
        )
        self.reload()
        return self.get_status()

    def predict_sequence(self, frames: list[dict[str, Any]], *, confidence_threshold: float = 0.80) -> dict[str, Any]:
        with self._lock:
            st = self.get_status()
            if not st["ready"] or self._model is None or self._meta is None:
                return {
                    "state": st["status"],
                    "accepted": False,
                    "label": None,
                    "confidence": None,
                    "message": st["message"],
                }
            model = self._model
            meta = self._meta

        try:
            vec = extract_sequence_features(frames, seq_len=int(meta["sequence_length"]), min_scale=self.settings.min_hand_scale).reshape(1, -1)
        except DynamicTrainingError as exc:
            return {"state": "insufficient_frames", "accepted": False, "label": None, "confidence": None, "message": str(exc)}

        t0 = time.perf_counter()
        probs = model.predict_proba(vec)[0]
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        classes = [str(c) for c in model.classes_]
        ranked = sorted(zip(classes, [float(p) for p in probs]), key=lambda kv: kv[1], reverse=True)
        top_lbl, top_prob = ranked[0]

        if top_prob < confidence_threshold:
            return {
                "state": "uncertain_sign",
                "accepted": False,
                "label": None,
                "raw_label": top_lbl,
                "confidence": round(top_prob, 4),
                "inference_ms": ms,
                "model_version": meta["version_tag"],
                "message": f"Uncertain sign ({top_prob * 100:.1f}% below {confidence_threshold * 100:.0f}% threshold).",
            }
        return {
            "state": "accepted",
            "accepted": True,
            "label": top_lbl,
            "raw_label": top_lbl,
            "confidence": round(top_prob, 4),
            "inference_ms": ms,
            "model_version": meta["version_tag"],
            "message": f"Recognized dynamic gesture '{top_lbl}' ({top_prob * 100:.1f}%).",
        }
