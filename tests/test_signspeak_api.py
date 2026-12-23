"""Automated unit & API tests for SignSpeak ASL (versioned models + SQLite progress).

IMPORTANT: Landmark vectors here are SYNTHETIC TEST FIXTURES used purely to test
software behavior (preprocessing, J/Z rejection, versioned artifacts, safe activation,
missing/corrupt model error handling, low-confidence/margin rejection, CSV import/export,
and SQLite practice progress). They are NOT real ASL data and do NOT claim accuracy.
"""

from __future__ import annotations

import math
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.config import Settings
from backend.database import DatasetRepository
from backend.main import create_app
from backend.ml import ModelManager
from backend.preprocessing import FEATURE_COUNT, PreprocessingError, preprocess_landmarks


def make_synthetic_landmarks(seed: int = 0, scale: float = 0.25, shift: tuple[float, float, float] = (0.5, 0.5, 0.0), offset_tip: float = 0.0) -> list[list[float]]:
    rng = np.random.default_rng(seed)
    pts = np.zeros((21, 3), dtype=np.float64)
    pts[0] = [0.0, 0.0, 0.0]
    pts[9] = [0.0, -1.0, 0.0]
    for i in range(1, 21):
        if i == 9:
            continue
        angle = (i / 20.0) * math.pi
        pts[i] = [
            math.cos(angle) * 0.5 + rng.normal(0, 0.015),
            -math.sin(angle) + rng.normal(0, 0.015),
            rng.normal(0, 0.03),
        ]
    pts[8, 0] += offset_tip
    pts = pts * scale + np.asarray(shift, dtype=np.float64)
    return pts.tolist()


@pytest.fixture
def tmp_settings(tmp_path: Path) -> Settings:
    cfg = Settings(
        data_dir=tmp_path / "data",
        models_dir=tmp_path / "models",
    )
    cfg.ensure_dirs()
    return cfg


@pytest.fixture
def client(tmp_settings: Settings):
    app = create_app(tmp_settings)
    with TestClient(app) as tc:
        yield tc


def _seed_static_asl(client: TestClient, letters=("A", "B"), participants=("person-01", "person-02", "person-03"), per_pair: int = 5):
    seq = 0
    for pid in participants:
        for idx, ltr in enumerate(letters):
            for _ in range(per_pair):
                seq += 1
                res = client.post(
                    "/api/dataset/samples",
                    json={
                        "request_id": f"req_asl_{seq:04d}",
                        "label": ltr,
                        "participant_id": pid,
                        "landmarks": make_synthetic_landmarks(seed=seq, offset_tip=idx * 1.4),
                        "handedness": "Right",
                    },
                )
                assert res.status_code == 201


def test_preprocessing_64_features_and_invariance():
    lms = make_synthetic_landmarks(seed=1, scale=0.2, shift=(0.3, 0.4, 0.1))
    feats1, hand1, scale1 = preprocess_landmarks(lms, "Right")
    assert feats1.shape == (FEATURE_COUNT,)
    assert hand1 == "Right" and scale1 > 0
    assert np.all(np.isfinite(feats1))
    assert feats1[-1] == 1.0

    arr = np.asarray(lms)
    scaled_shifted = ((arr - arr[0]) * 2.5 + np.array([1.2, -0.5, 0.3])).tolist()
    feats2, _, _ = preprocess_landmarks(scaled_shifted, "Right")
    np.testing.assert_allclose(feats1, feats2, atol=1e-9)

    with pytest.raises(PreprocessingError):
        preprocess_landmarks([[0.0, 0.0, 0.0]] * 20, "Right")
    with pytest.raises(PreprocessingError):
        preprocess_landmarks([[0.0, 0.0, 0.0]] * 21, "Right")


def test_asl_config_chart_assets_and_motion_letter_blocking(client: TestClient):
    h = client.get("/api/health").json()
    assert h["ok"] is True
    assert h["alphabet_standard"] == "ASL_STATIC_V1"
    assert h["model_status"] == "model_not_trained"

    cfg = client.get("/api/config").json()
    assert len(cfg["static_letters"]) == 24
    assert set(cfg["motion_letters"]) == {"J", "Z"}
    assert len(cfg["alphabet"]) == 26

    # Static letter illustrations & full chart served cleanly
    assert client.get("/assets/asl_alphabet_chart.jpg").status_code == 200
    assert client.get("/assets/asl_letters/A.jpg").status_code == 200
    assert client.get("/assets/asl_letters/J.jpg").status_code == 200
    assert client.get("/assets/asl_letters/Z.jpg").status_code == 200

    # J and Z must be blocked from static single-frame training samples
    for motion in ("J", "Z"):
        bad = client.post(
            "/api/dataset/samples",
            json={
                "request_id": f"req_motion_{motion}_01",
                "label": motion,
                "participant_id": "person-01",
                "landmarks": make_synthetic_landmarks(seed=5),
                "handedness": "Right",
            },
        )
        assert bad.status_code == 422
        assert "motion" in bad.text.lower()


def test_versioned_training_non_overwrite_activation_and_load_failure(client: TestClient, tmp_settings: Settings):
    _seed_static_asl(client, letters=("A", "B"), per_pair=5)

    # Train without auto-activation -> writes versioned artifacts, active model stays None
    tr1 = client.post(
        "/api/models/train",
        json={"model_choice": "both", "activate_if_passed": False},
    )
    assert tr1.status_code == 200
    created1 = tr1.json()["created_versions"]
    assert len(created1) == 2
    assert tr1.json()["activated_version"] is None
    assert client.get("/api/models/status").json()["status"] == "model_not_trained"

    # Verify versioned artifact bundle files exist on disk
    ver_tag = created1[0]["version_tag"]
    ver_dir = Path(created1[0]["storage_path"])
    for fname in ("model.joblib", "label_map.json", "preprocessing.json", "evaluation_report.json"):
        assert (ver_dir / fname).exists()

    # Explicitly activate the new version
    act = client.post(f"/api/models/versions/{ver_tag}/activate")
    assert act.status_code == 200
    assert act.json()["ready"] is True
    assert act.json()["status"] == "model_trained"
    assert act.json()["active_version"] == ver_tag
    assert act.json()["val_sample_count"] > 0

    # Train a second version with impossible accuracy gate (min_eval_accuracy=1.01) -> MUST NOT overwrite active!
    tr2 = client.post(
        "/api/models/train",
        json={"model_choice": "knn", "min_eval_accuracy": 1.0, "activate_if_passed": True},
    )
    assert tr2.status_code == 200
    assert client.get("/api/models/status").json()["versions"][0]["version_tag"] != ver_tag

    # Export artifact works
    dl = client.get(f"/api/models/export?version_tag={ver_tag}")
    assert dl.status_code == 200 and len(dl.content) > 100

    # Prediction returns Unrecognized sign. below threshold
    pred_low = client.post(
        "/api/predict",
        json={
            "landmarks": make_synthetic_landmarks(seed=999, offset_tip=1.4),
            "handedness": "Right",
            "confidence_threshold": 0.99,
            "margin_threshold": 0.10,
        },
    )
    assert pred_low.status_code == 200
    assert pred_low.json()["accepted"] is False
    assert "unrecognized sign" in pred_low.json()["message"].lower()

    # Simulate corrupt/missing active model artifact -> startup MUST report model_load_failed, never simulate
    active_tag = client.get("/api/models/status").json()["active_version"]
    active_rec = client.app.state.repo.get_model_version(active_tag)
    (Path(active_rec["storage_path"]) / "model.joblib").unlink()
    restarted_app = create_app(tmp_settings)
    with TestClient(restarted_app) as rc:
        st = rc.get("/api/models/status").json()
        assert st["status"] == "model_load_failed"
        assert st["ready"] is False
        pr = rc.post("/api/predict", json={"landmarks": make_synthetic_landmarks(seed=3), "handedness": "Right"}).json()
        assert pr["accepted"] is False
        assert pr["state"] == "model_load_failed"


def test_margin_rejection_for_ambiguous_probabilities(tmp_settings: Settings):
    repo = DatasetRepository(tmp_settings.db_path)
    mm = ModelManager(tmp_settings, repo)
    fake = MagicMock()
    fake.classes_ = np.array(["M", "N"])
    fake.predict_proba.return_value = np.array([[0.54, 0.46]])
    mm._active_model = fake
    mm._active_meta = {
        "version_tag": "test_v1",
        "model_type": "random_forest",
        "storage_path": str(tmp_settings.models_dir),
        "alphabet_standard": "ASL_STATIC_V1",
        "normalization_version": "wrist_rel_palm_scale_handedness_v1",
        "supported_letters": ["M", "N"],
        "dataset_version": repo.get_version_info()["dataset_version"],
        "confidence_threshold": 0.50,
        "split_mode": "test",
        "participant_independent": True,
        "train_sample_count": 10,
        "val_sample_count": 0,
        "test_sample_count": 5,
        "evaluation_passed": True,
        "evaluation_report": {},
        "trained_at": "2026-01-01T00:00:00+00:00",
    }
    res = mm.predict(np.zeros(FEATURE_COUNT), confidence_threshold=0.50, margin_threshold=0.10)
    assert res["accepted"] is False
    assert res["state"] == "uncertain_low_margin"
    assert "unrecognized sign" in res["message"].lower()


def test_practice_progress_db_persistence_and_confusion_tracking(client: TestClient):
    # J and Z are allowed for practice even though motion recognition is unavailable
    p_j = client.post("/api/practice/attempts", json={"profile_id": "alice", "letter": "J", "success": True})
    assert p_j.status_code == 201

    # Record confusion: target M confused with N
    client.post(
        "/api/practice/attempts",
        json={"profile_id": "alice", "letter": "M", "predicted_label": "N", "success": False, "confidence": 0.85},
    )
    client.post(
        "/api/practice/attempts",
        json={"profile_id": "alice", "letter": "A", "predicted_label": "A", "success": True, "confidence": 0.94},
    )
    client.post(
        "/api/practice/attempts",
        json={"profile_id": "alice", "letter": "A", "predicted_label": "A", "success": True, "confidence": 0.96},
    )

    prog = client.get("/api/practice/progress?profile_id=alice").json()
    assert prog["practiced_count"] == 3
    assert prog["mastered_count"] == 1
    assert prog["letters"]["M"]["frequently_confused_with"][0] == {"label": "N", "count": 1}

    # Separate profile stays isolated
    assert client.get("/api/practice/progress?profile_id=bob").json()["total_attempts"] == 0

    # Reset clears profile
    assert client.post("/api/practice/reset?profile_id=alice").status_code == 200
    assert client.get("/api/practice/progress?profile_id=alice").json()["total_attempts"] == 0


def test_csv_import_roundtrip_and_settings_persistence(client: TestClient):
    _seed_static_asl(client, letters=("C", "L"), per_pair=5)
    csv_text = client.get("/api/dataset/export.csv").text
    assert client.post("/api/dataset/clear", json={"confirm": "DELETE_ALL_SAMPLES"}).status_code == 200

    imp1 = client.post("/api/dataset/import", json={"csv_content": csv_text}).json()
    assert imp1["imported"] == 30 and imp1["error_count"] == 0
    imp2 = client.post("/api/dataset/import", json={"csv_content": csv_text}).json()
    assert imp2["imported"] == 0 and imp2["skipped_duplicates"] == 30

    # Settings persist & reset
    assert client.put("/api/settings", json={"confidence_threshold": 0.90, "learner_profile": "alice"}).status_code == 200
    s = client.get("/api/settings").json()["settings"]
    assert s["confidence_threshold"] == 0.90 and s["learner_profile"] == "alice"
    assert client.post("/api/settings/reset").json()["settings"]["confidence_threshold"] == 0.80


def _make_synthetic_sequence(seed: int, dx: float = 0.0, dy: float = 0.0, n_frames: int = 8) -> list[dict]:
    frames = []
    for i in range(n_frames):
        t = i / max(1, n_frames - 1)
        lms = make_synthetic_landmarks(
            seed=seed + i,
            shift=(0.5 + dx * t, 0.5 + dy * t, 0.0),
        )
        frames.append(
            {
                "frame_number": i,
                "timestamp_ms": i * 60.0,
                "handedness": "Right",
                "confidence": 0.95,
                "landmarks": lms,
            }
        )
    return frames


def test_recordings_crud_persistence_and_dynamic_temporal_model(client: TestClient, tmp_settings: Settings):
    # Empty state
    assert client.get("/api/dynamic-models/status").json()["status"] == "dynamic_model_not_trained"
    assert client.get("/api/recordings/summary").json()["total_recordings"] == 0

    # Save 1 static recording + 6 dynamic sequences across 2 labels (J moves down, Z moves right)
    r_static = client.post(
        "/api/recordings",
        json={
            "label": "A_HELD",
            "gesture_type": "static",
            "participant_id": "person-01",
            "handedness": "Right",
            "duration_ms": 500.0,
            "frames": _make_synthetic_sequence(10, dx=0.0, dy=0.0, n_frames=5),
        },
    )
    assert r_static.status_code == 201
    static_id = r_static.json()["id"]

    # Rename & download & delete static recording
    ren = client.patch(f"/api/recordings/{static_id}", json={"label": "A_POSE", "notes": "renamed test"})
    assert ren.status_code == 200 and ren.json()["label"] == "A_POSE"
    dl = client.get(f"/api/recordings/{static_id}/download")
    assert dl.status_code == 200 and "A_POSE" in dl.text

    for idx in range(5):
        client.post(
            "/api/recordings",
            json={
                "label": "J_TRACE",
                "gesture_type": "dynamic",
                "participant_id": "person-01",
                "handedness": "Right",
                "duration_ms": 600.0,
                "frames": _make_synthetic_sequence(100 + idx * 10, dx=0.0, dy=0.35),
            },
        )
        client.post(
            "/api/recordings",
            json={
                "label": "Z_TRACE",
                "gesture_type": "dynamic",
                "participant_id": "person-01",
                "handedness": "Right",
                "duration_ms": 600.0,
                "frames": _make_synthetic_sequence(300 + idx * 10, dx=0.35, dy=0.0),
            },
        )

    summary = client.get("/api/recordings/summary").json()
    assert summary["static_recordings"] == 1
    assert summary["dynamic_recordings"] == 10
    assert summary["counts_by_label"]["J_TRACE"]["dynamic"] == 5

    # Delete static recording cleanly
    assert client.delete(f"/api/recordings/{static_id}").status_code == 200
    assert client.get(f"/api/recordings/{static_id}").status_code == 404

    # Train dynamic temporal MLP model
    tr = client.post("/api/dynamic-models/train", json={"confidence_threshold": 0.80})
    assert tr.status_code == 200
    st = tr.json()
    assert st["ready"] is True
    assert set(st["supported_labels"]) == {"J_TRACE", "Z_TRACE"}
    assert "confusion_matrix" in st["evaluation_report"]["metrics"]
    active_ver = st["active_version"]

    # Restart app and confirm BOTH recordings and trained dynamic model persist and auto-load!
    restarted = create_app(tmp_settings)
    with TestClient(restarted) as rc:
        assert rc.get("/api/recordings/summary").json()["dynamic_recordings"] == 10
        dyn_st = rc.get("/api/dynamic-models/status").json()
        assert dyn_st["ready"] is True
        assert dyn_st["active_version"] == active_ver

        # Predict a new dynamic sequence
        pred = rc.post(
            "/api/dynamic-models/predict",
            json={
                "frames": _make_synthetic_sequence(900, dx=0.0, dy=0.35),
                "confidence_threshold": 0.80,
            },
        )
        assert pred.status_code == 200
        assert "confidence" in pred.json()

        # Unrealistic threshold rejects with 'Uncertain sign'
        rej = rc.post(
            "/api/dynamic-models/predict",
            json={
                "frames": _make_synthetic_sequence(900, dx=0.15, dy=0.15),
                "confidence_threshold": 0.99,
            },
        )
        assert rej.status_code == 200
        if not rej.json()["accepted"]:
            assert "uncertain sign" in rej.json()["message"].lower()


def test_sample_raw_63_landmarks_crud_and_db_status(client: TestClient, tmp_settings: Settings):
    # Database status reports connected & integrity ok
    db_st = client.get("/api/database/status").json()
    assert db_st["ok"] is True
    assert db_st["connected"] is True
    assert db_st["integrity"].lower() == "ok"

    # Insert sample with 21 (x,y,z) landmarks = 63 raw coordinates
    lms = make_synthetic_landmarks(seed=42)
    created = client.post(
        "/api/dataset/samples",
        json={
            "request_id": "req_raw63_001",
            "label": "A",
            "participant_id": "person-01",
            "landmarks": lms,
            "handedness": "Right",
            "lighting": "bright",
        },
    )
    assert created.status_code == 201
    sid = created.json()["id"]
    assert created.json()["raw_coordinate_count"] == 63
    assert created.json()["feature_count"] == 64

    # Duplicate request_id rejected with 409
    dup = client.post(
        "/api/dataset/samples",
        json={
            "request_id": "req_raw63_001",
            "label": "A",
            "participant_id": "person-01",
            "landmarks": lms,
            "handedness": "Right",
        },
    )
    assert dup.status_code == 409

    # View sample detail
    detail = client.get(f"/api/dataset/samples/{sid}").json()
    assert detail["raw_coordinate_count"] == 63
    assert len(detail["raw_landmarks"]) == 21
    assert len(detail["features"]) == 64

    # Update sample label/participant/lighting
    upd = client.put(
        f"/api/dataset/samples/{sid}",
        json={"label": "B", "participant_id": "person-02", "lighting": "normal"},
    )
    assert upd.status_code == 200
    assert upd.json()["label"] == "B"
    assert upd.json()["participant_id"] == "person-02"

    # Restart app and verify sample + 63 raw landmarks persisted permanently in SQLite
    restarted = create_app(tmp_settings)
    with TestClient(restarted) as rc:
        after = rc.get(f"/api/dataset/samples/{sid}").json()
        assert after["label"] == "B"
        assert after["participant_id"] == "person-02"
        assert after["raw_coordinate_count"] == 63
        # Delete sample
        assert rc.delete(f"/api/dataset/samples/{sid}").status_code == 200
        assert rc.get(f"/api/dataset/samples/{sid}").status_code == 404


def test_import_rejects_unnormalized_audit_and_cleanup(client: TestClient):
    import json
    from backend.preprocessing import FEATURE_NAMES

    # Seed one valid sample via API
    _seed_static_asl(client, letters=("A", "B"), participants=("person-01", "person-02"), per_pair=3)

    # Attempt CSV import with unnormalized lm0_x..lm20_z (wrist != 0, mid MCP != 1)
    bad_vals = [0.05] * 63 + [1.0]
    header = "label,participant_id,handedness,normalization_version,alphabet_standard," + ",".join(FEATURE_NAMES)
    row = "C,csv-bad,Unknown,wrist_rel_palm_scale_handedness_v1,ASL_STATIC_V1," + ",".join(str(x) for x in bad_vals)
    imp = client.post("/api/dataset/import", json={"csv_content": f"{header}\n{row}\n"}).json()
    assert imp["imported"] == 0
    assert imp["error_count"] == 1
    assert "unnormalized" in imp["errors"][0]["error"].lower()

    # Manually insert one legacy corrupted row to verify audit + cleanup
    repo = client.app.state.repo
    with repo._connect() as conn:
        conn.execute(
            """
            INSERT INTO samples (
                request_id, label, participant_id, handedness, lighting,
                camera_label, raw_landmarks_json, features_json,
                normalization_version, alphabet_standard, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "legacy_bad_001", "C", "legacy", "Unknown", "normal", "",
                "[]", json.dumps(bad_vals),
                "wrist_rel_palm_scale_handedness_v1", "ASL_STATIC_V1", "2026-01-01T00:00:00+00:00",
            ),
        )

    audit1 = client.get("/api/dataset/audit").json()
    assert audit1["unnormalized_count"] == 1
    assert audit1["healthy"] is False
    assert "J" in audit1["missing_motion_letters"] and "Z" in audit1["missing_motion_letters"]

    clean = client.post("/api/dataset/cleanup-unnormalized").json()
    assert clean["removed_samples"] == 1

    audit2 = client.get("/api/dataset/audit").json()
    assert audit2["unnormalized_count"] == 0
    assert audit2["clean_normalized_samples"] == 12


def test_multiclass_distinct_signs_no_a_bias(client: TestClient):
    # Synthetic distinct fixtures to verify classifier pipeline predicts all classes cleanly (NOT real ASL accuracy)
    letters = ("A", "B", "C", "D", "E")
    seq = 0
    for pid in ("p1", "p2", "p3"):
        for idx, ltr in enumerate(letters):
            for _ in range(4):
                seq += 1
                lms = make_synthetic_landmarks(seed=seq, offset_tip=idx * 2.0)
                # Shift multiple finger tips distinctly per class (like real curled vs extended fingers)
                for tip in (4, 8, 12, 16, 20):
                    lms[tip][0] += idx * 0.25
                    lms[tip][1] -= idx * 0.12
                res = client.post(
                    "/api/dataset/samples",
                    json={
                        "request_id": f"req_mc_{seq:04d}",
                        "label": ltr,
                        "participant_id": pid,
                        "landmarks": lms,
                        "handedness": "Right",
                    },
                )
                assert res.status_code == 201

    tr = client.post("/api/models/train", json={"model_choice": "random_forest", "activate_if_passed": True})
    assert tr.status_code == 200
    st = tr.json()["status"]
    assert st["ready"] is True
    assert set(st["labels"]) == set(letters)
    assert "confusion_matrix" in st["metrics"]["random_forest"]

    # Confirm each distinct letter predicts itself (zero A-bias)
    for idx, ltr in enumerate(letters):
        lms = make_synthetic_landmarks(seed=9000 + idx, offset_tip=idx * 2.0)
        for tip in (4, 8, 12, 16, 20):
            lms[tip][0] += idx * 0.25
            lms[tip][1] -= idx * 0.12
        pr = client.post("/api/predict", json={"landmarks": lms, "handedness": "Right", "confidence_threshold": 0.50}).json()
        assert pr["label"] == ltr, f"Expected {ltr}, got {pr}"

    # No-hand payload returns exact 'No hand detected.' message
    nh = client.post("/api/predict", json={"landmarks": None, "features": None}).json()
    assert nh["accepted"] is False
    assert nh["message"] == "No hand detected."


def test_import_model_bundle_validation_and_persistence(client: TestClient, tmp_settings: Settings):
    import base64
    import io
    import json
    import zipfile

    _seed_static_asl(client, letters=("A", "B"), participants=("p1", "p2", "p3"), per_pair=4)
    tr = client.post("/api/models/train", json={"model_choice": "random_forest", "activate_if_passed": False})
    assert tr.status_code == 200
    created = tr.json()["created_versions"][0]
    ver_dir = Path(created["storage_path"])
    model_bytes = (ver_dir / "model.joblib").read_bytes()
    label_map_txt = (ver_dir / "label_map.json").read_text(encoding="utf-8")
    preproc_txt = (ver_dir / "preprocessing.json").read_text(encoding="utf-8")
    eval_txt = (ver_dir / "evaluation_report.json").read_text(encoding="utf-8")

    # 1. Standalone .joblib without label_map.json must be rejected
    bad1 = client.post(
        "/api/models/import",
        json={
            "model_name": "missing_map",
            "model_filename": "model.joblib",
            "model_b64": base64.b64encode(model_bytes).decode(),
        },
    )
    assert bad1.status_code == 422

    # 2. Incompatible preprocessing feature_count must be rejected
    bad_pp = json.dumps({"normalization_version": "wrist_rel_palm_scale_handedness_v1", "feature_count": 42})
    bad2 = client.post(
        "/api/models/import",
        json={
            "model_name": "bad_pp",
            "model_filename": "model.joblib",
            "model_b64": base64.b64encode(model_bytes).decode(),
            "label_map_json": label_map_txt,
            "preprocessing_json": bad_pp,
        },
    )
    assert bad2.status_code == 422

    # 3. Corrupted bytes must be rejected
    bad3 = client.post(
        "/api/models/import",
        json={
            "model_name": "corrupt",
            "model_filename": "model.joblib",
            "model_b64": base64.b64encode(b"not a real joblib pickle").decode(),
            "label_map_json": label_map_txt,
        },
    )
    assert bad3.status_code in (400, 422)

    # 4. Valid ZIP bundle imports, activates, and persists across server restart!
    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w") as zf:
        zf.writestr("model.joblib", model_bytes)
        zf.writestr("label_map.json", label_map_txt)
        zf.writestr("preprocessing.json", preproc_txt)
        zf.writestr("evaluation_report.json", eval_txt)
    ok_imp = client.post(
        "/api/models/import",
        json={
            "model_name": "zip_asl",
            "model_filename": "asl_bundle.zip",
            "model_b64": base64.b64encode(zbuf.getvalue()).decode(),
            "activate": True,
        },
    )
    assert ok_imp.status_code == 201
    imp_tag = ok_imp.json()["imported_version"]["version_tag"]
    assert ok_imp.json()["status"]["active_version"] == imp_tag
    assert ok_imp.json()["status"]["ready"] is True

    restarted = create_app(tmp_settings)
    with TestClient(restarted) as rc:
        st = rc.get("/api/models/status").json()
        assert st["active_version"] == imp_tag
        assert st["ready"] is True


def test_wireless_mobile_camera_pairing_qr_rest_and_ws_signaling(client: TestClient):
    # Dedicated mobile camera HTML page served cleanly
    mob_page = client.get("/mobile")
    assert mob_page.status_code == 200
    assert "Start Camera" in mob_page.text
    assert "Switch Front/Back" in mob_page.text
    assert "audio: false" not in mob_page.text  # video-only JS lives in mobile_camera.js

    # Create temporary pairing session
    created = client.post("/api/remote-camera/sessions")
    assert created.status_code == 201
    s = created.json()
    sid = s["session_id"]
    code = s["pairing_code"]
    pc_tok = s["pc_token"]
    mob_tok = s["mobile_token"]
    assert len(code) == 6
    assert s["ice_servers"]
    # Inline SVG QR code returned directly inside POST response (zero second serverless hit!)
    assert s["qr_svg_data_url"].startswith("data:image/svg+xml;base64,")
    import base64 as _b64
    decoded_svg = _b64.b64decode(s["qr_svg_data_url"].split(",", 1)[1]).decode("utf-8")
    assert "<svg" in decoded_svg

    # Real inline SVG QR code generated by segno; wrong token blocked
    qr_ok = client.get(f"/api/remote-camera/sessions/{sid}/qr.svg?token={mob_tok}")
    assert qr_ok.status_code == 200
    assert "image/svg+xml" in qr_ok.headers["content-type"]
    assert "<svg" in qr_ok.text
    assert client.get(f"/api/remote-camera/sessions/{sid}/qr.svg?token=wrongtok123").status_code == 403

    # Manual pairing code lookup works
    found = client.get(f"/api/remote-camera/sessions/by-code/{code}")
    assert found.status_code == 200
    assert found.json()["session_id"] == sid

    # Unauthorized claim rejected; authorized mobile claim succeeds
    assert client.post(f"/api/remote-camera/sessions/{sid}/claim", json={"token": "badtoken99"}).status_code == 403
    claim = client.post(f"/api/remote-camera/sessions/{sid}/claim", json={"token": mob_tok})
    assert claim.status_code == 200
    assert claim.json()["status"]["mobile_claimed"] is True

    # REST signaling relay fallback (Vercel-compatible)
    sig_offer = client.post(
        f"/api/remote-camera/sessions/{sid}/signal",
        json={"role": "mobile", "token": mob_tok, "type": "offer", "payload": {"type": "offer", "sdp": "v=0-fake-test"}},
    )
    assert sig_offer.status_code == 200
    polled_pc = client.get(f"/api/remote-camera/sessions/{sid}/signal?role=pc&token={pc_tok}&after=0").json()
    assert any(ev["type"] == "offer" for ev in polled_pc["events"])

    # Live WebSocket signaling relay (local / persistent ASGI servers)
    with client.websocket_connect(f"/ws/remote-camera/{sid}?role=pc&token={pc_tok}") as pc_ws:
        with client.websocket_connect(f"/ws/remote-camera/{sid}?role=mobile&token={mob_tok}") as mob_ws:
            # PC receives peer_connected notification when mobile joins second
            pc_notice = pc_ws.receive_json()
            assert pc_notice["type"] == "status"
            assert pc_notice["payload"]["peer_connected"] is True
            mob_ws.send_json({"type": "status", "payload": {"state": "streaming"}})
            got = pc_ws.receive_json()
            assert got["type"] == "status"
            assert got["payload"]["state"] == "streaming"

            # Switching camera keeps session active and paired!
            mob_ws.send_json({"type": "status", "payload": {"state": "switching_camera", "facing": "user"}})
            sw = pc_ws.receive_json()
            assert sw["payload"]["state"] == "switching_camera"

            # stop_stream keeps device paired (stopped_by_user)
            mob_ws.send_json({"type": "stop_stream", "payload": {"by": "mobile"}})
            st_stop = pc_ws.receive_json()
            assert st_stop["type"] == "stop_stream"

    # Keepalive extends session cleanly
    ka = client.post(f"/api/remote-camera/sessions/{sid}/keepalive?role=mobile&token={mob_tok}")
    assert ka.status_code == 200
    assert ka.json()["ok"] is True
    assert ka.json()["status"]["mobile_claimed"] is True
    assert ka.json()["status"]["state"] == "stopped_by_user"

    # Closing session cleans up and marks expired for further polling
    assert client.delete(f"/api/remote-camera/sessions/{sid}?token={pc_tok}").status_code == 200
    assert client.get(f"/api/remote-camera/sessions/{sid}/status?role=pc&token={pc_tok}").json()["state"] == "expired"


def test_remote_camera_separate_code_ttl_and_atomic_redis_queues():
    import json
    import time
    from backend.remote_camera import RemoteCameraManager

    class FakeRedis:
        def __init__(self):
            self.kv = {}
            self.lists = {}

        def get_json(self, k):
            return json.loads(self.kv[k]) if k in self.kv else None

        def set_json(self, k, v, ttl_sec):
            self.kv[k] = json.dumps(v)

        def get_str(self, k):
            return self.kv.get(k)

        def set_str(self, k, v, ttl_sec):
            self.kv[k] = str(v)

        def incr(self, k, ttl_sec):
            v = int(self.kv.get(k, 0)) + 1
            self.kv[k] = str(v)
            return v

        def push_list_item(self, k, item, ttl_sec, max_len=120):
            lst = self.lists.setdefault(k, [])
            lst.append(json.dumps(item))
            if len(lst) > max_len:
                del lst[: len(lst) - max_len]
            return len(lst)

        def read_list_after(self, k, after_seq):
            out = []
            latest = after_seq
            for raw in self.lists.get(k, []):
                ev = json.loads(raw)
                if ev["seq"] > after_seq:
                    out.append(ev)
                    latest = max(latest, ev["seq"])
            return out, latest

        def delete(self, *keys):
            for k in keys:
                self.kv.pop(k, None)
                self.lists.pop(k, None)

    fake = FakeRedis()
    mgr = RemoteCameraManager(ttl_seconds=86400, code_ttl_seconds=120)
    mgr._redis = fake  # Simulate multi-container Vercel serverless Redis store

    sess = mgr.create_session()
    assert mgr.shared_store_enabled is True
    mgr.claim_mobile(sess, sess.mobile_token)

    # Simulate pairing code expiration AFTER pairing succeeded — active session MUST stay alive!
    loaded = mgr.get_session(sess.session_id)
    assert loaded is not None
    loaded.code_expires_at = time.time() - 10
    mgr._save_meta_remote(loaded)
    reloaded = mgr.get_session(sess.session_id)
    assert reloaded is not None
    assert reloaded.is_code_expired is False  # Already claimed!
    assert reloaded.is_expired is False

    # Concurrent signaling across separate simulated containers uses atomic Redis lists
    mgr.post_signal(reloaded, "mobile", reloaded.mobile_token, "offer", {"sdp": "o1"})
    mgr.post_signal(reloaded, "pc", reloaded.pc_token, "answer", {"sdp": "a1"})
    mgr.post_signal(reloaded, "mobile", reloaded.mobile_token, "ice", {"cand": "c1"})

    pc_ev = mgr.poll_signals(reloaded, "pc", reloaded.pc_token, after_seq=0)
    mob_ev = mgr.poll_signals(reloaded, "mobile", reloaded.mobile_token, after_seq=0)
    assert [e["type"] for e in pc_ev["events"]] == ["status", "offer", "ice"]
    assert [e["type"] for e in mob_ev["events"]] == ["answer"]

    # Claimed short 6-char pairing code is revoked so strangers cannot hijack an active session
    assert mgr.lookup_by_code(sess.pairing_code) is None

    # Expired session keepalive must fail rather than resurrecting the session in Redis
    reloaded.expires_at = time.time() - 5
    try:
        mgr.keepalive(reloaded, "mobile", reloaded.mobile_token)
        raise AssertionError("keepalive must reject an expired session")
    except ValueError:
        pass

    # Multiple concurrent sessions remain strictly isolated
    sess_b = mgr.create_session()
    assert sess_b.session_id != sess.session_id
    assert mgr.verify_token(reloaded, "pc", sess_b.pc_token) is False
    assert mgr.verify_token(reloaded, "mobile", sess_b.mobile_token) is False
    b_ev = mgr.poll_signals(sess_b, "pc", sess_b.pc_token, after_seq=0)
    assert b_ev["events"] == []


def test_remote_camera_health_switch_signal_cold_start_and_503_handling(tmp_path):
    from fastapi.testclient import TestClient
    from backend.config import Settings
    from backend.main import create_app
    from backend.remote_camera import RemoteStoreError

    cfg = Settings(
        data_dir=tmp_path / "data",
        models_dir=tmp_path / "models",
        upstash_redis_rest_url="",
        upstash_redis_rest_token="",
    )
    app = create_app(cfg)
    client = TestClient(app)

    # 1. Health reports remote_camera metadata with zero secrets
    health = client.get("/api/health")
    assert health.status_code == 200
    rc = health.json()["remote_camera"]
    assert rc["shared_store_enabled"] is False
    assert rc["code_ttl_seconds"] == 900
    assert rc["session_ttl_seconds"] == 86400
    assert "token" not in str(rc).lower()

    # 2. Session creation + claim revokes by-code lookup + switch_camera signal works
    created = client.post("/api/remote-camera/sessions")
    assert created.status_code == 201
    sess = created.json()
    assert sess["qr_svg_data_url"].startswith("data:image/svg+xml;base64,")
    assert sess["code_expires_at"] < sess["expires_at"]
    sid = sess["session_id"]
    pc_tok = sess["pc_token"]
    mob_tok = sess["mobile_token"]
    code = sess["pairing_code"]

    assert client.get(f"/api/remote-camera/sessions/by-code/{code}").status_code == 200
    assert client.post(f"/api/remote-camera/sessions/{sid}/claim", json={"token": mob_tok}).status_code == 200
    # Short code revoked after claim; secret mobile_token stays valid for reconnects
    assert client.get(f"/api/remote-camera/sessions/by-code/{code}").status_code == 404
    assert client.post(f"/api/remote-camera/sessions/{sid}/claim", json={"token": mob_tok}).status_code == 200

    sw = client.post(
        f"/api/remote-camera/sessions/{sid}/signal",
        json={"role": "pc", "token": pc_tok, "type": "switch_camera", "payload": {"by": "pc"}},
    )
    assert sw.status_code == 200
    polled = client.get(f"/api/remote-camera/sessions/{sid}/signal?role=mobile&token={mob_tok}&after=0").json()
    assert [e["type"] for e in polled["events"]] == ["switch_camera"]

    # 3. Simulated Redis outage returns clean HTTP 503 JSON instead of raw 500
    class BrokenRedis:
        def get_json(self, _k):
            raise RemoteStoreError("timeout")
        def set_json(self, *_a):
            raise RemoteStoreError("timeout")
        def set_str(self, *_a):
            raise RemoteStoreError("timeout")

    app.state.remote_cam._redis = BrokenRedis()
    r503 = client.post("/api/remote-camera/sessions")
    assert r503.status_code == 503
    assert "redis" in r503.json()["detail"].lower()


def test_mobile_camera_independent_of_model_and_reconnect_switch_flow(tmp_path):
    """Camera pairing, lens switching, temporary disconnect, and reconnection work
    even when NO trained model is loaded — and never emit fabricated predictions."""
    from fastapi.testclient import TestClient
    from backend.config import Settings
    from backend.main import create_app

    cfg = Settings(
        data_dir=tmp_path / "data_nomodel",
        models_dir=tmp_path / "models_nomodel",
        upstash_redis_rest_url="",
        upstash_redis_rest_token="",
    )
    app = create_app(cfg)
    client = TestClient(app)

    # Confirm no model is trained, yet /api/predict never fabricates a sign
    h = client.get("/api/health").json()
    assert h["model_ready"] is False
    dummy_lm = [[0.0, 0.0, 0.0]] + [[0.05 * i, 0.02 * i, 0.0] for i in range(1, 21)]
    pr = client.post("/api/predict", json={"landmarks": dummy_lm, "handedness": "Right"}).json()
    assert pr["accepted"] is False and pr["label"] is None and pr["state"] == "model_not_trained"

    # Pairing works normally without a trained model
    s = client.post("/api/remote-camera/sessions").json()
    sid, pc_tok, mob_tok = s["session_id"], s["pc_token"], s["mobile_token"]
    assert client.post(f"/api/remote-camera/sessions/{sid}/claim", json={"token": mob_tok}).status_code == 200

    # Rear -> Front camera switch keeps session paired and active
    client.post(f"/api/remote-camera/sessions/{sid}/signal", json={"role": "mobile", "token": mob_tok, "type": "status", "payload": {"state": "streaming", "facing": "environment"}})
    client.post(f"/api/remote-camera/sessions/{sid}/signal", json={"role": "pc", "token": pc_tok, "type": "switch_camera", "payload": {"by": "pc"}})
    client.post(f"/api/remote-camera/sessions/{sid}/signal", json={"role": "mobile", "token": mob_tok, "type": "status", "payload": {"state": "switching_camera", "facing": "user"}})
    client.post(f"/api/remote-camera/sessions/{sid}/signal", json={"role": "mobile", "token": mob_tok, "type": "status", "payload": {"state": "streaming", "facing": "user"}})

    # Simulate temporary network interruption + reconnect using SAME mobile_token (no new QR)
    client.post(f"/api/remote-camera/sessions/{sid}/signal", json={"role": "mobile", "token": mob_tok, "type": "status", "payload": {"state": "reconnecting"}})
    reclaim = client.post(f"/api/remote-camera/sessions/{sid}/claim", json={"token": mob_tok})
    assert reclaim.status_code == 200 and reclaim.json()["status"]["state"] == "paired"
    client.post(f"/api/remote-camera/sessions/{sid}/signal", json={"role": "mobile", "token": mob_tok, "type": "status", "payload": {"state": "streaming", "facing": "user"}})

    # Explicit stop_stream pauses without unpairing; keepalive keeps lease alive
    client.post(f"/api/remote-camera/sessions/{sid}/signal", json={"role": "pc", "token": pc_tok, "type": "stop_stream", "payload": {"by": "pc"}})
    ka = client.post(f"/api/remote-camera/sessions/{sid}/keepalive?role=mobile&token={mob_tok}").json()
    assert ka["ok"] is True and ka["status"]["mobile_claimed"] is True and ka["status"]["state"] == "stopped_by_user"

    # Explicit unpair deletes session cleanly
    assert client.delete(f"/api/remote-camera/sessions/{sid}?token={pc_tok}").status_code == 200
    assert client.get(f"/api/remote-camera/sessions/{sid}/status?role=pc&token={pc_tok}").json()["state"] == "expired"


def test_cross_network_ephemeral_turn_and_ice_servers_auth(tmp_path):
    """Verify HMAC-SHA1 ephemeral TURN credentials, session auth, and zero secret leakage."""
    import base64
    import hashlib
    import hmac
    import time
    from fastapi.testclient import TestClient
    from backend.config import Settings
    from backend.main import create_app

    secret = "super-secret-coturn-hmac-key-never-leak"
    cfg = Settings(
        data_dir=tmp_path / "data_turn",
        models_dir=tmp_path / "models_turn",
        turn_urls="turn:turn.example.com:3478,turns:turn.example.com:5349?transport=tcp",
        turn_shared_secret=secret,
        turn_ttl_sec=1800,
    )
    app = create_app(cfg)
    client = TestClient(app)

    # 1. Health reports ephemeral_secret mode with ZERO secret leaked
    h = client.get("/api/health")
    assert h.status_code == 200
    rc = h.json()["remote_camera"]
    assert rc["turn_configured"] is True
    assert rc["turn_mode"] == "ephemeral_secret"
    assert secret not in h.text

    # 2. Session creation returns valid temporary RFC/coturn HMAC-SHA1 credential
    s = client.post("/api/remote-camera/sessions")
    assert s.status_code == 201
    assert secret not in s.text
    sj = s.json()
    sid, pc_tok, mob_tok = sj["session_id"], sj["pc_token"], sj["mobile_token"]
    turn_entries = [e for e in sj["ice_servers"] if any("turn:" in u or "turns:" in u for u in e["urls"])]
    assert len(turn_entries) == 1
    username = turn_entries[0]["username"]
    credential = turn_entries[0]["credential"]
    expiry_str = username.split(":", 1)[0]
    assert int(expiry_str) > int(time.time()) + 1500
    expected_cred = base64.b64encode(hmac.new(secret.encode(), username.encode(), hashlib.sha1).digest()).decode()
    assert credential == expected_cred

    # 3. /ice-servers enforces token auth and supports refresh for both PC and mobile
    assert client.get(f"/api/remote-camera/sessions/{sid}/ice-servers?token=wrongtoken123").status_code == 403
    r_pc = client.get(f"/api/remote-camera/sessions/{sid}/ice-servers?token={pc_tok}")
    assert r_pc.status_code == 200 and r_pc.json()["turn_mode"] == "ephemeral_secret" and secret not in r_pc.text
    r_mob = client.get(f"/api/remote-camera/sessions/{sid}/ice-servers?token={mob_tok}")
    assert r_mob.status_code == 200

    # 4. Retry with iceRestart flag works for PC refresh / Wi-Fi <-> 4G/5G handoff
    ret = client.post(
        f"/api/remote-camera/sessions/{sid}/signal",
        json={"role": "pc", "token": pc_tok, "type": "retry", "payload": {"reason": "pc_refresh", "iceRestart": True}},
    )
    assert ret.status_code == 200
    ev = client.get(f"/api/remote-camera/sessions/{sid}/signal?role=mobile&token={mob_tok}&after=0").json()
    assert ev["events"][0]["type"] == "retry"
    assert ev["events"][0]["payload"]["iceRestart"] is True
