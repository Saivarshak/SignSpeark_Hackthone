# SignSpeak — ASL Alphabet Hand-Sign to Text Translator

A minimalist, local-first web application for **American Sign Language (ASL) alphabet** learning and static fingerspelling recognition.

- **Alphabet Scope (`ASL_STATIC_V1`):** **24 static letters** (`A–I, K–Y`) trained via normalized 21-point MediaPipe hand landmarks (`63` coordinates + `1` handedness = `64` floats).
- **Motion Letters (`J` and `Z`):** Explicitly marked **“Practice only — motion recognition unavailable.”** Excluded from static training so the classifier never fakes motion recognition.
- **Visual References:** All 26 letter illustrations (`frontend/assets/asl_letters/A.jpg`–`Z.jpg`) and full chart (`frontend/assets/asl_alphabet_chart.jpg`) are cropped from the public-domain wpclipart.com ASL alphabet chart.
- **Versioned Model Storage:** Every training run writes an immutable artifact bundle to `models/versions/<version_tag>/` (`model.joblib`, `label_map.json`, `preprocessing.json`, `evaluation_report.json`) and logs version, storage path, supported letters, dataset hash, and actual metrics in SQLite (`data/signspeak.db`). Active models are **never overwritten** unless evaluation passes (or manually activated).
- **Persisted Practice & Confusion Tracking:** Learner practice attempts, mastered counts, and frequently confused letter pairs are stored in SQLite (`practice_attempts`), persisting across page refreshes and profile sign-ins.
- **Privacy:** Raw webcam video stays in the browser (`getUserMedia`) by default and is never recorded or uploaded.

> **Honest Dataset & Model Notice:** A stratified, evenly timestamp-spaced sample of real hand images across **all 26 letters (`A–Z`)** has been imported from [AI-Datasets/ASL-Alphabet-Dataset](https://github.com/AI-Datasets/ASL-Alphabet-Dataset) (commit `000cb1bdfc9bcfa96cbbfd2bf00448c8a4d96d7e`, **no LICENSE file present** in repo — verify rights before commercial redistribution). Using `models/hand_landmarker.task` (with white/pink border stripping and red/white skeleton inpainting), **3,636** normalized landmark samples (`24` static letters `A–I, K–Y`, both normal and horizontally mirrored hands) are stored in `data/signspeak.db`. Active model **`asl_knn_20261222_202707_6635`** achieves **`89.14%`** held-out accuracy (`0.8916` macro F1) across **884** isolated `Data/test/*` samples. `J` and `Z` images are saved locally under `data/asl_alphabet_github/` (single-frame poses only; record multi-frame dynamic sequences in **Dataset Collection** for live `J`/`Z` motion recognition).

---

## Quick Start (Windows)

```powershell
# One-click:
.\start_windows.bat

# Or manually in PowerShell:
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000** (API docs at **http://127.0.0.1:8000/docs**).

---

## Training & Retraining Commands (Versioned — Safe)

Collect genuine ASL static samples in **Dataset Collection** (target **40–60 varied samples per letter from ≥3 participants**), or import a properly licensed ASL CSV via `POST /api/dataset/import`. Then run:

```powershell
# Save new versioned RF + KNN models WITHOUT overwriting the active model:
.\.venv\Scripts\python.exe -m backend.train_asl --model both

# Train and auto-activate ONLY if held-out evaluation accuracy >= 75%:
.\.venv\Scripts\python.exe -m backend.train_asl --model random_forest --min-accuracy 0.75 --activate-if-passed

# Hold out an explicit unseen participant for testing:
.\.venv\Scripts\python.exe -m backend.train_asl --model knn --test-participants person-03 --activate-if-passed
```

Artifacts are saved under `models/versions/<version_tag>/` and tracked in `data/signspeak.db` (`model_versions` table).

---

## Storage Locations

| Data | Location |
|---|---|
| SQLite database (samples, `model_versions`, `practice_attempts`, `app_settings`) | `data/signspeak.db` |
| Versioned model artifacts (`model.joblib`, `label_map.json`, `preprocessing.json`, `evaluation_report.json`) | `models/versions/<version_tag>/` |
| Local MediaPipe HandLandmarker model | `models/hand_landmarker.task` |
| Vendored MediaPipe Tasks Vision JS/WASM | `frontend/vendor/mediapipe/` |
| Cropped ASL alphabet illustrations (A–Z) & full chart | `frontend/assets/asl_letters/`, `frontend/assets/asl_alphabet_chart.jpg` |

---

## Verification & Automated Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
node --check frontend/js/app.js frontend/js/practice.js frontend/js/hand_detector.js frontend/js/recognizer.js frontend/js/speech.js
```

> Automated tests use synthetic numeric fixtures strictly to verify software behavior (preprocessing, J/Z blocking, versioned non-overwrite training, `model_load_failed` detection, low-confidence/margin rejection, CSV round-trip, and SQLite practice progress). Real-world ASL accuracy requires training and testing on a genuine, properly licensed multi-participant ASL dataset.
"# SignSpeark_Hackthone" 
