"""Download stratified real ASL Alphabet images from AI-Datasets/ASL-Alphabet-Dataset,
extract real 21-point 3D MediaPipe landmarks (using the exact same hand_landmarker.task
as live webcam inference), persist them in SQLite, and train/evaluate/activate models.

Repository: https://github.com/AI-Datasets/ASL-Alphabet-Dataset (no LICENSE file present)
"""

from __future__ import annotations

import concurrent.futures
import csv
import json
import shutil
import subprocess
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mpt
from mediapipe.tasks.python import vision

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import ASL_MOTION_LETTERS, ASL_STATIC_LETTERS, Settings
from backend.database import DatasetRepository, utc_now_iso
from backend.ml import ModelManager
from backend.preprocessing import FEATURE_NAMES, NORMALIZATION_VERSION, preprocess_landmarks

REPO_INSPECT_DIR = PROJECT_ROOT / "data" / "asl_repo_inspect"
OUT_DIR = PROJECT_ROOT / "data" / "asl_alphabet_github"
RAW_BASE_URL = "https://raw.githubusercontent.com/AI-Datasets/ASL-Alphabet-Dataset/main"

ALL_LETTERS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
TRAIN_PER_STATIC = 60
TEST_PER_STATIC = 20
TRAIN_PER_MOTION = 15
TEST_PER_MOTION = 5


def _list_repo_files(split: str, letter: str) -> list[str]:
    out = subprocess.check_output(
        ["git", "-C", str(REPO_INSPECT_DIR), "ls-tree", "--name-only", f"HEAD:Data/{split}/{letter}"],
        text=True,
    )
    return sorted(line.strip() for line in out.splitlines() if line.strip().lower().endswith((".jpg", ".jpeg", ".png")))


def _pick_evenly(items: list[str], count: int) -> list[str]:
    if len(items) <= count:
        return items
    idxs = np.linspace(0, len(items) - 1, count, dtype=int)
    seen = set()
    picked = []
    for idx in idxs:
        fn = items[int(idx)]
        if fn not in seen:
            seen.add(fn)
            picked.append(fn)
    return picked


def _download_one(args: tuple[str, str, str]) -> tuple[str, str, Path | None, str | None]:
    split, letter, fname = args
    dest = OUT_DIR / split / letter / fname
    if dest.exists() and dest.stat().st_size > 1000:
        return split, letter, dest, None
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"{RAW_BASE_URL}/Data/{split}/{letter}/{fname}"
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "SignSpeak-ASL-Importer/1.0"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = resp.read()
            if len(data) < 500:
                raise ValueError("Empty/tiny image")
            dest.write_bytes(data)
            return split, letter, dest, None
        except Exception as exc:
            if attempt == 2:
                return split, letter, None, str(exc)
            time.sleep(0.5 * (attempt + 1))
    return split, letter, None, "download failed"


def _preprocess_github_image(img_bgr: np.ndarray) -> np.ndarray:
    """Strip white padding & pink cvzone bbox, inpaint drawn red/white skeleton, add gray margin."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    not_white = hsv[:, :, 1] > 10
    not_pink = ~((hsv[:, :, 0] > 135) & (hsv[:, :, 0] < 165) & (hsv[:, :, 1] > 150))
    ys, xs = np.where(not_white & not_pink)
    if len(ys) >= 100:
        y0 = max(0, int(ys.min()) + 3)
        y1 = min(img_bgr.shape[0], int(ys.max()) - 3)
        x0 = max(0, int(xs.min()) + 3)
        x1 = min(img_bgr.shape[1], int(xs.max()) - 3)
        if y1 - y0 > 30 and x1 - x0 > 30:
            img_bgr = img_bgr[y0:y1, x0:x1]

    pad = max(img_bgr.shape[0], img_bgr.shape[1]) // 2
    padded = cv2.copyMakeBorder(img_bgr, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(128, 128, 128))
    hsv2 = cv2.cvtColor(padded, cv2.COLOR_BGR2HSV)
    red = (((hsv2[:, :, 0] < 12) | (hsv2[:, :, 0] > 168)) & (hsv2[:, :, 1] > 110) & (hsv2[:, :, 2] > 110))
    white = (hsv2[:, :, 1] < 28) & (hsv2[:, :, 2] > 195)
    mask = cv2.dilate(((red | white).astype(np.uint8)) * 255, np.ones((3, 3), np.uint8), iterations=2)
    return cv2.inpaint(padded, mask, 4, cv2.INPAINT_TELEA)


def _mirror_landmarks(lms: list[list[float]], handedness: str) -> tuple[list[list[float]], str]:
    mirrored = [[1.0 - pt[0], pt[1], pt[2]] for pt in lms]
    flipped_hand = "Left" if handedness == "Right" else ("Right" if handedness == "Left" else "Unknown")
    return mirrored, flipped_hand


def main() -> None:
    t0 = time.time()
    cfg = Settings()
    cfg.ensure_dirs()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/5] Building stratified download plan across all 26 ASL letters (A-Z)...")
    jobs: list[tuple[str, str, str]] = []
    repo_counts: dict[str, dict[str, int]] = {"train": {}, "test": {}}
    for split in ("train", "test"):
        for ltr in ALL_LETTERS:
            all_files = _list_repo_files(split, ltr)
            repo_counts[split][ltr] = len(all_files)
            is_motion = ltr in ASL_MOTION_LETTERS
            target = (
                (TRAIN_PER_MOTION if split == "train" else TEST_PER_MOTION)
                if is_motion
                else (TRAIN_PER_STATIC if split == "train" else TEST_PER_STATIC)
            )
            for fn in _pick_evenly(all_files, target):
                jobs.append((split, ltr, fn))

    print(f"      Total images queued: {len(jobs)} (train + test across all 26 letters)")
    downloaded: list[tuple[str, str, Path]] = []
    failed = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        for i, (split, ltr, path, err) in enumerate(ex.map(_download_one, jobs), start=1):
            if path is not None:
                downloaded.append((split, ltr, path))
            else:
                failed += 1
            if i % 250 == 0 or i == len(jobs):
                print(f"      Downloaded {i}/{len(jobs)} (ok={len(downloaded)}, fail={failed})")

    print("[2/5] Extracting 21-point 3D MediaPipe landmarks using models/hand_landmarker.task...")
    opts = vision.HandLandmarkerOptions(
        base_options=mpt.BaseOptions(model_asset_path=str(cfg.hand_landmarker_task_path)),
        num_hands=1,
        min_hand_detection_confidence=0.15,
        min_hand_presence_confidence=0.15,
    )
    detector = vision.HandLandmarker.create_from_options(opts)

    extracted_static: list[dict] = []
    det_ok: Counter[str] = Counter()
    det_miss: Counter[str] = Counter()
    motion_saved: Counter[str] = Counter()

    csv_path = OUT_DIR / "landmarks_extracted.csv"
    csv_cols = [
        "request_id", "label", "participant_id", "handedness", "lighting",
        "camera_label", "normalization_version", "alphabet_standard", "created_at",
    ] + [f"{axis}{i}" for i in range(21) for axis in ("x", "y", "z")]

    with csv_path.open("w", newline="", encoding="utf-8") as cf:
        writer = csv.writer(cf)
        writer.writerow(csv_cols)

        for idx, (split, ltr, path) in enumerate(downloaded, start=1):
            if ltr in ASL_MOTION_LETTERS:
                motion_saved[f"{split}_{ltr}"] += 1
                continue

            raw_img = cv2.imread(str(path))
            if raw_img is None:
                det_miss[ltr] += 1
                continue

            cleaned = _preprocess_github_image(raw_img)
            rgb = cv2.cvtColor(cleaned, cv2.COLOR_BGR2RGB)
            res = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            if not res.hand_landmarks or len(res.hand_landmarks[0]) != 21:
                det_miss[ltr] += 1
                continue

            lms = [[float(p.x), float(p.y), float(p.z)] for p in res.hand_landmarks[0]]
            hand_raw = res.handedness[0][0].category_name if res.handedness and res.handedness[0] else "Unknown"
            # Deterministic 80/20 train/val split inside Data/train/* (both splits keep both hands);
            # Data/test/* stays 100% isolated as the held-out test set (zero leakage!).
            if split == "train":
                pid_base = "github_asl_val" if (idx % 5 == 0) else "github_asl_train"
            else:
                pid_base = "github_asl_test"

            try:
                vec, canon_hand, _scale = preprocess_landmarks(lms, hand_raw, min_scale=cfg.min_hand_scale)
            except Exception:
                det_miss[ltr] += 1
                continue

            now = utc_now_iso()
            stem_id = f"gh_{split}_{ltr}_{path.stem.replace('.', '_')}"[:60]
            extracted_static.append({
                "request_id": stem_id,
                "label": ltr,
                "participant_id": pid_base,
                "handedness": canon_hand,
                "lighting": "github_dataset",
                "camera_label": f"AI-Datasets/ASL-Alphabet-Dataset/{split}",
                "raw_landmarks": lms,
                "features": vec.tolist(),
                "created_at": now,
            })
            writer.writerow(
                [stem_id, ltr, pid_base, canon_hand, "github_dataset", f"github_{split}", NORMALIZATION_VERSION, "ASL_STATIC_V1", now]
                + [round(c, 6) for pt in lms for c in pt]
            )

            # Mirrored real-hand variant so BOTH Left/Right hands & mirrored/unmirrored webcams work
            mlms, mhand = _mirror_landmarks(lms, canon_hand)
            mvec, mcanon, _mscale = preprocess_landmarks(mlms, mhand, min_scale=cfg.min_hand_scale)
            m_id = f"ghm_{split}_{ltr}_{path.stem.replace('.', '_')}"[:60]
            pid_mir = pid_base
            extracted_static.append({
                "request_id": m_id,
                "label": ltr,
                "participant_id": pid_mir,
                "handedness": mcanon,
                "lighting": "github_dataset_mirror",
                "camera_label": f"AI-Datasets/ASL-Alphabet-Dataset/{split}_mirror",
                "raw_landmarks": mlms,
                "features": mvec.tolist(),
                "created_at": now,
            })
            writer.writerow(
                [m_id, ltr, pid_mir, mcanon, "github_dataset_mirror", f"github_{split}_mirror", NORMALIZATION_VERSION, "ASL_STATIC_V1", now]
                + [round(c, 6) for pt in mlms for c in pt]
            )

            det_ok[ltr] += 1
            if idx % 200 == 0 or idx == len(downloaded):
                print(f"      Processed {idx}/{len(downloaded)} (detected={sum(det_ok.values())}, missed={sum(det_miss.values())})")

    print(f"      Detection per static letter: {dict(sorted(det_ok.items()))}")
    print(f"      Missed per static letter:    {dict(sorted(det_miss.items()))}")

    print("[3/5] Backing up existing SQLite DB and importing clean real GitHub landmarks...")
    if cfg.db_path.exists():
        backup_path = cfg.data_dir / "signspeak_backup_before_github.db"
        shutil.copy2(cfg.db_path, backup_path)
        print(f"      Backup saved to {backup_path}")

    repo = DatasetRepository(cfg.db_path)
    # Clear old corrupted/noisy csv-import-01 rows cleanly after backup
    repo.clear_all()

    inserted = 0
    for rec in extracted_static:
        try:
            repo.insert_sample(
                request_id=rec["request_id"],
                label=rec["label"],
                participant_id=rec["participant_id"],
                handedness=rec["handedness"],
                features=rec["features"],
                raw_landmarks=rec["raw_landmarks"],
                lighting=rec["lighting"],
                camera_label=rec["camera_label"],
            )
            inserted += 1
        except Exception:
            pass

    # Save manifest documenting source, license status, counts, and split isolation
    commit = subprocess.check_output(["git", "-C", str(REPO_INSPECT_DIR), "rev-parse", "HEAD"], text=True).strip()
    manifest = {
        "source_url": "https://github.com/AI-Datasets/ASL-Alphabet-Dataset",
        "commit": commit,
        "license": "No LICENSE file present in repository (verify rights before commercial redistribution).",
        "dataset_type": "300x300 JPEG images with cvzone red/white skeleton overlay and pink bounding box (no pretrained model).",
        "repo_file_counts": repo_counts,
        "downloaded_image_count": len(downloaded),
        "static_detected_unique_images": int(sum(det_ok.values())),
        "static_missed_images": int(sum(det_miss.values())),
        "static_db_samples_with_mirror": inserted,
        "detected_per_letter": dict(sorted(det_ok.items())),
        "missed_per_letter": dict(sorted(det_miss.items())),
        "motion_images_saved_locally": dict(sorted(motion_saved.items())),
        "note_j_z": "J and Z in the GitHub repo are static single-frame poses (no video motion trajectories). Stored locally; dynamic motion recognition requires multi-frame recordings.",
        "preprocessing": NORMALIZATION_VERSION,
        "imported_at": utc_now_iso(),
    }
    (OUT_DIR / "DATASET_MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Record CSV import report in SQLite dataset_meta so Developer Diagnostics shows it immediately!
    with repo._connect() as conn:
        import_report = {
            "filename": "AI-Datasets/ASL-Alphabet-Dataset (landmarks_extracted.csv)",
            "format_detected": "raw_x0_z20 (MediaPipe HandLandmarker)",
            "total_rows": inserted,
            "valid_rows": inserted,
            "imported": inserted,
            "skipped_duplicates": 0,
            "rejected_rows": int(sum(det_miss.values())),
            "imported_counts_by_label": {k: v * 2 for k, v in sorted(det_ok.items())},
            "missing_static_labels": [l for l in ASL_STATIC_LETTERS if det_ok.get(l, 0) == 0],
            "imported_at": utc_now_iso(),
        }
        conn.execute(
            "INSERT INTO dataset_meta (key, value) VALUES ('last_csv_import', ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (json.dumps(import_report),),
        )

    print("[4/5] Training Random Forest & KNN on Data/train/* with isolated Data/test/* holdout...")
    mm = ModelManager(cfg, repo)
    result = mm.train_versioned(
        model_choice="both",
        test_participants=["github_asl_test"],
        rf_n_estimators=300,
        knn_n_neighbors=5,
        confidence_threshold=0.80,
        min_eval_accuracy=0.60,
        allow_non_participant_split=False,
        activate_if_passed=True,
    )

    print("[5/5] TRAINING COMPLETE!")
    for v in result["created_versions"]:
        print(
            f"      {v['version_tag']} | type={v['model_type']} | classes={len(v['supported_letters'])} "
            f"| train_acc={v['train_accuracy']} | val_acc={v['val_accuracy']} "
            f"| test_acc={v['test_accuracy']} | macro_f1={v['macro_f1']} | passed={v['evaluation_passed']}"
        )
    print(f"      ACTIVATED MODEL: {result['activated_version']}")
    print(f"      ELAPSED: {round(time.time() - t0, 1)}s")

    # Clean up temporary probe images
    shutil.rmtree(PROJECT_ROOT / "data" / "probe_imgs", ignore_errors=True)


if __name__ == "__main__":
    main()
