"""Versioned ASL classifier pipeline (Random Forest & KNN) backed by SQLite registry.

- Every training run writes a NEW immutable artifact directory under
  `models/versions/<version_tag>/` containing:
      model.joblib
      label_map.json
      preprocessing.json
      evaluation_report.json
- Training does NOT overwrite the active model version. A new version is only
  activated when evaluation passes (or when explicitly activated by the user).
- On startup, loads the active version from SQLite. If the artifact is missing or
  corrupt, exposes an explicit `model_load_failed` state instead of fake predictions.
- J and Z are excluded from static single-frame classification and flagged
  'Practice only — motion recognition unavailable.'
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from backend.config import ALPHABET_STANDARD, ASL_MOTION_LETTERS, Settings
from backend.database import DatasetRepository, utc_now_iso
from backend.preprocessing import FEATURE_COUNT, NORMALIZATION_VERSION, validate_feature_vector

MODEL_TYPES = ("random_forest", "knn")


class ModelTrainingError(ValueError):
    """Raised when training or activation cannot safely proceed."""


def _make_version_tag(model_type: str) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    return f"asl_{model_type}_{stamp}_{uuid.uuid4().hex[:4]}"


def _compute_metrics(y_true: list[str], y_pred: list[str], labels: list[str]) -> dict[str, Any]:
    ordered = sorted(set(labels) | set(y_true) | set(y_pred))
    acc = float(accuracy_score(y_true, y_pred))
    prec, rec, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=ordered, average=None, zero_division=0
    )
    mp, mr, mf1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=ordered, average="macro", zero_division=0
    )
    wp, wr, wf1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=ordered, average="weighted", zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=ordered).tolist()

    return {
        "accuracy": round(acc, 4),
        "macro_avg": {
            "precision": round(float(mp), 4),
            "recall": round(float(mr), 4),
            "f1_score": round(float(mf1), 4),
            "support": len(y_true),
        },
        "weighted_avg": {
            "precision": round(float(wp), 4),
            "recall": round(float(wr), 4),
            "f1_score": round(float(wf1), 4),
            "support": len(y_true),
        },
        "per_class": {
            lbl: {
                "precision": round(float(prec[i]), 4),
                "recall": round(float(rec[i]), 4),
                "f1_score": round(float(f1[i]), 4),
                "support": int(sup[i]),
            }
            for i, lbl in enumerate(ordered)
        },
        "confusion_matrix": {
            "labels": ordered,
            "matrix": cm,
        },
    }


def _build_participant_split(
    records: list[dict[str, Any]],
    *,
    test_participants: list[str] | None,
    test_size: float,
    random_state: int,
    allow_non_participant_split: bool,
) -> tuple[list[int], list[int], str, list[str], list[str], list[str]]:
    warnings: list[str] = []
    all_labels = sorted({r["label"] for r in records})
    all_participants = sorted({r["participant_id"] for r in records})

    label_to_participants: dict[str, set[str]] = defaultdict(set)
    for r in records:
        label_to_participants[r["label"]].add(r["participant_id"])

    if test_participants:
        clean_test = sorted({p.strip() for p in test_participants if p and p.strip()})
        missing = [p for p in clean_test if p not in all_participants]
        if missing:
            raise ModelTrainingError("Requested test participant(s) not found: " + ", ".join(missing))
        train_idx = [i for i, r in enumerate(records) if r["participant_id"] not in clean_test]
        test_idx = [i for i, r in enumerate(records) if r["participant_id"] in clean_test]
        if not train_idx or not test_idx:
            raise ModelTrainingError("Explicit test_participants leaves train or test split empty.")
        train_labels = {records[i]["label"] for i in train_idx}
        missing_tr = sorted(set(all_labels) - train_labels)
        if missing_tr:
            raise ModelTrainingError("Chosen test_participants leave class(es) with 0 training samples: " + ", ".join(missing_tr))
        tr_p = sorted({records[i]["participant_id"] for i in train_idx})
        return train_idx, test_idx, "participant_independent_explicit", tr_p, clean_test, warnings

    single_p_labels = sorted(lbl for lbl, ps in label_to_participants.items() if len(ps) < 2)
    if len(all_participants) >= 2 and not single_p_labels:
        groups = np.asarray([r["participant_id"] for r in records])
        for offset in range(40):
            splitter = GroupShuffleSplit(
                n_splits=1,
                test_size=min(0.5, max(0.15, float(test_size))),
                random_state=random_state + offset,
            )
            tr_idx, te_idx = next(splitter.split(np.arange(len(records)), groups=groups))
            tr_labels = {records[i]["label"] for i in tr_idx}
            te_labels = {records[i]["label"] for i in te_idx}
            if tr_labels == set(all_labels) and te_labels == set(all_labels):
                tr_p = sorted({records[i]["participant_id"] for i in tr_idx})
                te_p = sorted({records[i]["participant_id"] for i in te_idx})
                if len(all_participants) < 3:
                    warnings.append(
                        f"Dataset has only {len(all_participants)} participants. Collect ≥3 participants for stronger generalization estimates."
                    )
                return tr_idx.tolist(), te_idx.tolist(), "participant_independent_group_split", tr_p, te_p, warnings

        for cand_p in reversed(all_participants):
            tr_idx = [i for i, r in enumerate(records) if r["participant_id"] != cand_p]
            te_idx = [i for i, r in enumerate(records) if r["participant_id"] == cand_p]
            if {records[i]["label"] for i in tr_idx} == set(all_labels):
                return tr_idx, te_idx, "participant_independent_leave_one_out", [p for p in all_participants if p != cand_p], [cand_p], warnings

    reason = (
        f"Cannot create a participant-independent test split: found {len(all_participants)} participant(s) "
        + (f"and class(es) with only 1 participant: {', '.join(single_p_labels)}. " if single_p_labels else ". ")
        + "Collect samples from ≥2 (recommended ≥3) distinct participants for every static letter."
    )
    if not allow_non_participant_split:
        raise ModelTrainingError(
            reason + " To run a clearly flagged non-participant-independent prototype split, enable 'Allow non-participant split'."
        )

    warnings.append(
        "WARNING: Evaluation is NOT participant-independent. Samples from the same person appear in both train and test sets."
    )
    y_all = [r["label"] for r in records]
    if min(Counter(y_all).values()) < 2:
        raise ModelTrainingError("Every letter needs at least 2 samples even for a non-participant split.")
    tr_idx, te_idx = train_test_split(
        np.arange(len(records)),
        test_size=min(0.4, max(0.2, float(test_size))),
        stratify=y_all,
        random_state=random_state,
    )
    return tr_idx.tolist(), te_idx.tolist(), "sample_stratified_not_participant_independent", all_participants, all_participants, warnings


class ModelManager:
    """Loads, versions, evaluates, activates, and serves ASL hand-sign classifiers."""

    def __init__(self, settings: Settings, repo: DatasetRepository) -> None:
        self.settings = settings
        self.repo = repo
        self._lock = threading.RLock()
        self._active_model: Any = None
        self._active_meta: dict[str, Any] | None = None
        self._load_error: str | None = None
        self._training_in_progress: bool = False
        self._last_train_error: str | None = None
        self.reload()

    def reload(self) -> None:
        """Load the active version recorded in SQLite model_versions."""
        with self._lock:
            self._active_model = None
            self._active_meta = None
            self._load_error = None

            active_rec = self.repo.get_active_model_version()
            if active_rec is None:
                return

            artifact_path = Path(active_rec["storage_path"]) / "model.joblib"
            if not artifact_path.exists():
                self._active_meta = active_rec
                self._load_error = (
                    f"Active model version '{active_rec['version_tag']}' artifact is missing at {artifact_path}. "
                    "Retrain or activate another valid version."
                )
                return

            if (
                active_rec["alphabet_standard"] != ALPHABET_STANDARD
                or active_rec["normalization_version"] != NORMALIZATION_VERSION
            ):
                self._active_meta = active_rec
                self._load_error = (
                    f"Active model version '{active_rec['version_tag']}' is incompatible with "
                    f"{ALPHABET_STANDARD} / {NORMALIZATION_VERSION}."
                )
                return

            try:
                model = joblib.load(artifact_path)
                if not hasattr(model, "predict_proba") or not hasattr(model, "classes_"):
                    raise ValueError("Loaded artifact lacks predict_proba/classes_.")
                self._active_model = model
                self._active_meta = active_rec
            except Exception as exc:
                self._active_meta = active_rec
                self._load_error = f"Failed to load model version '{active_rec['version_tag']}': {exc}"

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            ds_info = self.repo.get_version_info()
            versions = self.repo.list_model_versions()
            version_summaries = [
                {
                    "version_tag": v["version_tag"],
                    "model_type": v["model_type"],
                    "storage_path": v["storage_path"],
                    "supported_letters": v["supported_letters"],
                    "trained_at": v["trained_at"],
                    "dataset_version": v["dataset_version"],
                    "split_mode": v["split_mode"],
                    "participant_independent": v["participant_independent"],
                    "train_accuracy": v["train_accuracy"],
                    "val_accuracy": v["val_accuracy"],
                    "test_accuracy": v["test_accuracy"],
                    "macro_f1": v["macro_f1"],
                    "confidence_threshold": v["confidence_threshold"],
                    "evaluation_passed": v["evaluation_passed"],
                    "is_active": v["is_active"],
                }
                for v in versions
            ]

            if self._training_in_progress:
                return {
                    "trained": self._active_meta is not None,
                    "ready": False,
                    "status": "training_in_progress",
                    "stale": False,
                    "message": "Training new model version in progress…",
                    "active_version": self._active_meta["version_tag"] if self._active_meta else None,
                    "active_model_type": self._active_meta["model_type"] if self._active_meta else None,
                    "labels": self._active_meta["supported_letters"] if self._active_meta else [],
                    "motion_only_letters": list(ASL_MOTION_LETTERS),
                    "current_dataset_version": ds_info["dataset_version"],
                    "versions": version_summaries,
                    "metrics": {},
                    "warnings": [],
                }

            if self._load_error:
                return {
                    "trained": False,
                    "ready": False,
                    "status": "model_load_failed",
                    "stale": False,
                    "message": self._load_error,
                    "active_version": self._active_meta["version_tag"] if self._active_meta else None,
                    "active_model_type": self._active_meta["model_type"] if self._active_meta else None,
                    "labels": [],
                    "motion_only_letters": list(ASL_MOTION_LETTERS),
                    "current_dataset_version": ds_info["dataset_version"],
                    "versions": version_summaries,
                    "metrics": {},
                    "warnings": [self._load_error],
                }

            if self._last_train_error and self._active_model is None:
                return {
                    "trained": False,
                    "ready": False,
                    "status": "model_not_trained",
                    "stale": False,
                    "last_train_error": self._last_train_error,
                    "message": self._last_train_error,
                    "active_version": None,
                    "active_model_type": None,
                    "labels": [],
                    "motion_only_letters": list(ASL_MOTION_LETTERS),
                    "current_dataset_version": ds_info["dataset_version"],
                    "versions": version_summaries,
                    "metrics": {},
                    "warnings": [self._last_train_error],
                }

            if self._active_model is None or self._active_meta is None:
                return {
                    "trained": False,
                    "ready": False,
                    "status": "model_not_trained",
                    "stale": False,
                    "message": (
                        "No active ASL static model trained yet. Collect genuine ASL samples "
                        "(or import a properly licensed ASL CSV) and run training. No simulated predictions are shown."
                    ),
                    "active_version": None,
                    "active_model_type": None,
                    "labels": [],
                    "motion_only_letters": list(ASL_MOTION_LETTERS),
                    "current_dataset_version": ds_info["dataset_version"],
                    "versions": version_summaries,
                    "metrics": {},
                    "warnings": [],
                }

            meta = self._active_meta
            stale = int(ds_info["dataset_version"]) != int(meta["dataset_version"])
            eval_report = meta.get("evaluation_report", {})
            return {
                "trained": True,
                "ready": True,
                "status": "model_trained",
                "stale": stale,
                "message": (
                    f"Active model '{meta['version_tag']}' loaded. Note: dataset changed "
                    f"(v{ds_info['dataset_version']} vs v{meta['dataset_version']}) — retrain to include new samples."
                    if stale
                    else f"Active version '{meta['version_tag']}' ready ({len(meta['supported_letters'])} static ASL letter(s); J & Z are practice-only)."
                ),
                "active_version": meta["version_tag"],
                "active_model_type": meta["model_type"],
                "storage_path": meta["storage_path"],
                "trained_at": meta["trained_at"],
                "labels": list(meta["supported_letters"]),
                "motion_only_letters": list(ASL_MOTION_LETTERS),
                "alphabet_standard": meta["alphabet_standard"],
                "normalization_version": meta["normalization_version"],
                "confidence_threshold": meta["confidence_threshold"],
                "split_mode": meta["split_mode"],
                "participant_independent": meta["participant_independent"],
                "train_sample_count": meta["train_sample_count"],
                "val_sample_count": meta["val_sample_count"],
                "test_sample_count": meta["test_sample_count"],
                "current_dataset_version": ds_info["dataset_version"],
                "model_dataset_version": meta["dataset_version"],
                "evaluation_passed": meta["evaluation_passed"],
                "metrics": {meta["model_type"]: eval_report.get("metrics", {})} if eval_report.get("metrics") else {},
                "warnings": list(eval_report.get("warnings", [])),
                "versions": version_summaries,
            }

    def train_versioned(
        self,
        *,
        model_choice: str = "both",
        test_participants: list[str] | None = None,
        test_size: float = 0.30,
        rf_n_estimators: int | None = None,
        knn_n_neighbors: int | None = None,
        confidence_threshold: float | None = None,
        min_eval_accuracy: float = 0.60,
        allow_non_participant_split: bool = False,
        activate_if_passed: bool = False,
    ) -> dict[str, Any]:
        """Train new versioned artifact(s) without overwriting the active model.

        When `activate_if_passed=True`, only activates the best new version if its
        held-out evaluation accuracy >= `min_eval_accuracy`.
        """
        with self._lock:
            self._training_in_progress = True
            self._last_train_error = None
        try:
            records, dataset_version = self.repo.load_all_for_training()
            if not records:
                raise ModelTrainingError(
                    "Dataset is empty. Collect genuine ASL static samples (A–I, K–Y) before training."
                )

            labels = sorted({r["label"] for r in records})
            if len(labels) < 2:
                raise ModelTrainingError(
                    f"Need at least 2 distinct static ASL letters to train (found {len(labels)}: {', '.join(labels)})."
                )

            per_label = Counter(r["label"] for r in records)
            under_min = [
                f"{lbl} ({per_label[lbl]}/{self.settings.min_samples_per_class_gate})"
                for lbl in labels
                if per_label[lbl] < self.settings.min_samples_per_class_gate
            ]
            if under_min:
                raise ModelTrainingError(
                    f"Minimum gate not met ({self.settings.min_samples_per_class_gate} samples/letter required; "
                    f"40–60 from ≥3 people recommended for strong accuracy): " + ", ".join(under_min)
                )

            tr_idx, te_idx, split_mode, tr_parts, te_parts, warnings = _build_participant_split(
                records,
                test_participants=test_participants,
                test_size=test_size,
                random_state=self.settings.random_state,
                allow_non_participant_split=allow_non_participant_split,
            )

            val_idx: list[int] = []
            val_parts: list[str] = []
            if split_mode.startswith("participant_independent") and len(tr_parts) >= 2:
                for cand_val in reversed(tr_parts):
                    cand_tr_idx = [i for i in tr_idx if records[i]["participant_id"] != cand_val]
                    cand_val_idx = [i for i in tr_idx if records[i]["participant_id"] == cand_val]
                    if {records[i]["label"] for i in cand_tr_idx} == set(labels) and cand_val_idx:
                        tr_idx = cand_tr_idx
                        val_idx = cand_val_idx
                        tr_parts = [p for p in tr_parts if p != cand_val]
                        val_parts = [cand_val]
                        break
            if not val_idx:
                warnings.append("No separate participant-independent validation participant available; reporting train & test metrics only.")

            below_rec = [f"{lbl} ({per_label[lbl]})" for lbl in labels if per_label[lbl] < self.settings.recommended_samples_min]
            if below_rec:
                warnings.append(
                    f"Letters below recommended {self.settings.recommended_samples_min}–{self.settings.recommended_samples_max} samples: "
                    + ", ".join(below_rec[:10])
                )

            X_train = np.asarray([records[i]["features"] for i in tr_idx], dtype=np.float64)
            y_train = [records[i]["label"] for i in tr_idx]
            X_val = np.asarray([records[i]["features"] for i in val_idx], dtype=np.float64) if val_idx else None
            y_val = [records[i]["label"] for i in val_idx] if val_idx else []
            X_test = np.asarray([records[i]["features"] for i in te_idx], dtype=np.float64)
            y_test = [records[i]["label"] for i in te_idx]

            conf_thr = float(confidence_threshold if confidence_threshold is not None else self.settings.default_confidence_threshold)
            dataset_sha = self.repo.compute_dataset_sha256()
            to_train = ["random_forest", "knn"] if model_choice == "both" else [model_choice]
            created_versions: list[dict[str, Any]] = []

            for mtype in to_train:
                if mtype == "random_forest":
                    n_est = int(rf_n_estimators or self.settings.rf_n_estimators)
                    model = RandomForestClassifier(
                        n_estimators=n_est,
                        random_state=self.settings.random_state,
                        class_weight="balanced",
                        n_jobs=-1,
                    )
                    hyperparams = {"n_estimators": n_est, "class_weight": "balanced", "random_state": self.settings.random_state}
                else:
                    k_req = int(knn_n_neighbors or self.settings.knn_n_neighbors)
                    k_actual = max(1, min(k_req, len(X_train)))
                    model = Pipeline(
                        [
                            ("scaler", StandardScaler()),
                            ("knn", KNeighborsClassifier(n_neighbors=k_actual, weights="distance", metric="euclidean")),
                        ]
                    )
                    hyperparams = {"n_neighbors": k_actual, "weights": "distance", "metric": "euclidean", "scaler": "StandardScaler"}

                model.fit(X_train, y_train)
                train_acc = round(float(accuracy_score(y_train, [str(p) for p in model.predict(X_train)])), 4)
                val_acc = (
                    round(float(accuracy_score(y_val, [str(p) for p in model.predict(X_val)])), 4)
                    if X_val is not None
                    else None
                )
                test_pred = [str(p) for p in model.predict(X_test)]
                metrics = _compute_metrics(y_test, test_pred, labels)
                metrics["train_accuracy"] = train_acc
                metrics["validation_accuracy"] = val_acc
                eval_passed = bool(metrics["accuracy"] >= min_eval_accuracy)

                version_tag = _make_version_tag(mtype)
                ver_dir = self.settings.model_versions_dir / version_tag
                ver_dir.mkdir(parents=True, exist_ok=True)

                label_map = {str(i): lbl for i, lbl in enumerate(sorted(labels))}
                preprocessing_cfg = {
                    "normalization_version": NORMALIZATION_VERSION,
                    "feature_count": FEATURE_COUNT,
                    "min_hand_scale": self.settings.min_hand_scale,
                    "preserves_orientation": True,
                    "preserves_depth_z": True,
                    "includes_handedness": True,
                }
                eval_report = {
                    "version_tag": version_tag,
                    "model_type": mtype,
                    "trained_at": utc_now_iso(),
                    "split_mode": split_mode,
                    "participant_independent": split_mode.startswith("participant_independent"),
                    "train_participants": tr_parts,
                    "val_participants": val_parts,
                    "test_participants": te_parts,
                    "train_sample_count": len(tr_idx),
                    "val_sample_count": len(val_idx),
                    "test_sample_count": len(te_idx),
                    "confidence_threshold": conf_thr,
                    "min_eval_accuracy_gate": min_eval_accuracy,
                    "evaluation_passed": eval_passed,
                    "hyperparameters": hyperparams,
                    "metrics": metrics,
                    "warnings": warnings,
                }

                # Write immutable versioned artifact bundle
                joblib.dump(model, ver_dir / "model.joblib")
                (ver_dir / "label_map.json").write_text(json.dumps(label_map, indent=2), encoding="utf-8")
                (ver_dir / "preprocessing.json").write_text(json.dumps(preprocessing_cfg, indent=2), encoding="utf-8")
                (ver_dir / "evaluation_report.json").write_text(json.dumps(eval_report, indent=2), encoding="utf-8")

                registered = self.repo.register_model_version(
                    {
                        "version_tag": version_tag,
                        "model_type": mtype,
                        "storage_path": str(ver_dir),
                        "alphabet_standard": ALPHABET_STANDARD,
                        "normalization_version": NORMALIZATION_VERSION,
                        "supported_letters": labels,
                        "label_map": label_map,
                        "preprocessing": preprocessing_cfg,
                        "dataset_version": dataset_version,
                        "dataset_sha256": dataset_sha,
                        "split_mode": split_mode,
                        "participant_independent": split_mode.startswith("participant_independent"),
                        "train_sample_count": len(tr_idx),
                        "val_sample_count": len(val_idx),
                        "test_sample_count": len(te_idx),
                        "confidence_threshold": conf_thr,
                        "train_accuracy": train_acc,
                        "val_accuracy": val_acc,
                        "test_accuracy": metrics["accuracy"],
                        "macro_f1": metrics["macro_avg"]["f1_score"],
                        "evaluation_report": eval_report,
                        "evaluation_passed": eval_passed,
                        "trained_at": eval_report["trained_at"],
                    },
                    activate=False,  # Never overwrite active model implicitly!
                )
                created_versions.append(registered)

            activated_tag = None
            if activate_if_passed:
                passing = [v for v in created_versions if v["evaluation_passed"]]
                if passing:
                    best = max(passing, key=lambda v: (v["macro_f1"] or 0.0, v["test_accuracy"] or 0.0))
                    self.repo.activate_model_version(best["version_tag"])
                    activated_tag = best["version_tag"]
                    self.reload()

            return {
                "created_versions": created_versions,
                "activated_version": activated_tag,
                "status": self.get_status(),
            }
        except Exception as exc:
            with self._lock:
                self._last_train_error = str(exc)
            raise
        finally:
            with self._lock:
                self._training_in_progress = False

    def activate_version(self, version_tag: str) -> dict[str, Any]:
        """Activate a registered versioned model artifact and hot-reload it."""
        rec = self.repo.get_model_version(version_tag)
        if rec is None:
            raise KeyError(f"Model version '{version_tag}' not found.")
        artifact = Path(rec["storage_path"]) / "model.joblib"
        if not artifact.exists():
            raise FileNotFoundError(f"Model artifact missing at {artifact}.")
        self.repo.activate_model_version(version_tag)
        self.reload()
        return self.get_status()

    def get_artifact_path(self, version_tag: str | None = None) -> Path:
        rec = self.repo.get_model_version(version_tag) if version_tag else self.repo.get_active_model_version()
        if rec is None:
            raise FileNotFoundError("Requested model version not found.")
        path = Path(rec["storage_path"]) / "model.joblib"
        if not path.exists():
            raise FileNotFoundError(f"Artifact file missing at {path}.")
        return path

    def predict(
        self,
        features: np.ndarray,
        *,
        confidence_threshold: float = 0.80,
        margin_threshold: float = 0.10,
    ) -> dict[str, Any]:
        vec = validate_feature_vector(features).reshape(1, -1)
        with self._lock:
            status_info = self.get_status()
            if not status_info["ready"] or self._active_model is None or self._active_meta is None:
                return {
                    "state": status_info["status"],
                    "accepted": False,
                    "label": None,
                    "raw_label": None,
                    "confidence": None,
                    "margin": None,
                    "top_two": [],
                    "probabilities": {},
                    "model_type": status_info.get("active_model_type"),
                    "model_version": status_info.get("active_version"),
                    "inference_ms": None,
                    "message": status_info["message"],
                }

            model = self._active_model
            meta = self._active_meta
            t0 = time.perf_counter()
            probs = model.predict_proba(vec)[0]
            inference_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            classes = [str(c) for c in model.classes_]

        ranked = sorted(zip(classes, [float(p) for p in probs]), key=lambda kv: kv[1], reverse=True)
        top1_label, top1_prob = ranked[0]
        top2_prob = ranked[1][1] if len(ranked) > 1 else 0.0
        margin = float(top1_prob - top2_prob)
        prob_map = {k: round(v, 4) for k, v in ranked}
        top_two = [{"label": k, "probability": round(v, 4)} for k, v in ranked[:2]]

        if top1_prob < confidence_threshold:
            return {
                "state": "uncertain_low_confidence",
                "accepted": False,
                "label": None,
                "raw_label": top1_label,
                "confidence": round(top1_prob, 4),
                "margin": round(margin, 4),
                "top_two": top_two,
                "probabilities": prob_map,
                "model_type": meta["model_type"],
                "model_version": meta["version_tag"],
                "inference_ms": inference_ms,
                "message": f"Sign not recognized: confidence {top1_prob * 100:.1f}% is below {confidence_threshold * 100:.0f}% threshold.",
            }

        if len(ranked) > 1 and margin < margin_threshold:
            return {
                "state": "uncertain_low_margin",
                "accepted": False,
                "label": None,
                "raw_label": top1_label,
                "confidence": round(top1_prob, 4),
                "margin": round(margin, 4),
                "top_two": top_two,
                "probabilities": prob_map,
                "model_type": meta["model_type"],
                "model_version": meta["version_tag"],
                "inference_ms": inference_ms,
                "message": f"Sign not recognized: ambiguous top-2 margin {margin * 100:.1f}% ({ranked[0][0]} vs {ranked[1][0]}).",
            }

        return {
            "state": "accepted",
            "accepted": True,
            "label": top1_label,
            "raw_label": top1_label,
            "confidence": round(top1_prob, 4),
            "margin": round(margin, 4),
            "top_two": top_two,
            "probabilities": prob_map,
            "model_type": meta["model_type"],
            "model_version": meta["version_tag"],
            "inference_ms": inference_ms,
            "message": f"Recognized '{top1_label}' ({top1_prob * 100:.1f}%, margin {margin * 100:.1f}%).",
        }
