"""CLI command to train a NEW versioned ASL static model without overwriting the active one.

Usage:
    python -m backend.train_asl --model both
    python -m backend.train_asl --model random_forest --min-accuracy 0.75 --activate-if-passed
    python -m backend.train_asl --model knn --test-participants person-03 --activate-if-passed
"""

from __future__ import annotations

import argparse
import json
import sys

from backend.config import Settings
from backend.database import DatasetRepository
from backend.ml import ModelManager, ModelTrainingError


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Train a new versioned ASL static-alphabet classifier (24 letters; J & Z excluded)."
    )
    parser.add_argument("--model", choices=["both", "random_forest", "knn"], default="both")
    parser.add_argument("--test-participants", nargs="*", default=None)
    parser.add_argument("--test-size", type=float, default=0.30)
    parser.add_argument("--rf-trees", type=int, default=None)
    parser.add_argument("--knn-k", type=int, default=None)
    parser.add_argument("--confidence-threshold", type=float, default=0.80)
    parser.add_argument("--min-accuracy", type=float, default=0.60, help="Minimum held-out accuracy required for auto-activation.")
    parser.add_argument("--allow-non-participant-split", action="store_true")
    parser.add_argument("--activate-if-passed", action="store_true", help="Activate best new version ONLY if held-out accuracy passes --min-accuracy.")
    args = parser.parse_args(argv)

    cfg = Settings()
    cfg.ensure_dirs()
    repo = DatasetRepository(cfg.db_path)
    mgr = ModelManager(cfg, repo)

    try:
        result = mgr.train_versioned(
            model_choice=args.model,
            test_participants=args.test_participants,
            test_size=args.test_size,
            rf_n_estimators=args.rf_trees,
            knn_n_neighbors=args.knn_k,
            confidence_threshold=args.confidence_threshold,
            min_eval_accuracy=args.min_accuracy,
            allow_non_participant_split=args.allow_non_participant_split,
            activate_if_passed=args.activate_if_passed,
        )
    except ModelTrainingError as exc:
        print(f"TRAINING BLOCKED: {exc}", file=sys.stderr)
        return 2

    print("Saved new versioned artifact(s) (active model NOT overwritten unless passed & requested):")
    for v in result["created_versions"]:
        print(
            f"  - {v['version_tag']} | type={v['model_type']} | "
            f"test_acc={v['test_accuracy']} | val_acc={v['val_accuracy']} | "
            f"train_acc={v['train_accuracy']} | macro_f1={v['macro_f1']} | "
            f"passed={v['evaluation_passed']} | path={v['storage_path']}"
        )
    print(f"Activated version: {result['activated_version'] or 'none (kept previous active)'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
