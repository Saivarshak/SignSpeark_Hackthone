"""FastAPI application for SignSpeak — ASL Alphabet Hand-Sign to Text Translator."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException, Query, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from backend.config import (
    ALPHABET_DISPLAY_NAME,
    ALPHABET_STANDARD,
    ASL_ALPHABET_INFO,
    ASL_CHART_URL,
    ASL_MOTION_LETTERS,
    ASL_STATIC_LETTERS,
    SUPPORTED_LETTERS,
    Settings,
)
from backend.database import DatasetRepository, DuplicateRequestError
from backend.dynamic_ml import DynamicModelManager, DynamicTrainingError
from backend.ml import ModelManager, ModelTrainingError
from backend.preprocessing import FEATURE_COUNT, NORMALIZATION_VERSION, PreprocessingError, preprocess_landmarks, validate_feature_vector
from backend.remote_camera import RemoteCameraManager, RemoteStoreError
from backend.schemas import (
    AppSettingsUpdateRequest,
    ClearDatasetRequest,
    DynamicPredictRequest,
    DynamicTrainRequest,
    ImportCsvRequest,
    ImportModelRequest,
    PracticeAttemptRequest,
    PredictRequest,
    RecordingCreateRequest,
    RecordingRenameRequest,
    RemoteClaimRequest,
    RemoteSignalRequest,
    SampleCreateRequest,
    SampleUpdateRequest,
    TrainModelsRequest,
)


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or Settings()
    cfg.ensure_dirs()

    repo = DatasetRepository(cfg.db_path)
    models = ModelManager(cfg, repo)
    dynamic_models = DynamicModelManager(cfg, repo)
    remote_cam = RemoteCameraManager(
        ttl_seconds=cfg.remote_session_ttl_sec,
        code_ttl_seconds=cfg.remote_code_ttl_sec,
        redis_rest_url=cfg.upstash_redis_rest_url,
        redis_rest_token=cfg.upstash_redis_rest_token,
    )

    app = FastAPI(
        title="SignSpeak — ASL Hand-Sign to Text API",
        version="2.0.0",
        description=(
            "Validated local REST API for American Sign Language (ASL) alphabet "
            "(24 static + 2 motion-only J/Z), versioned model artifacts stored in SQLite, "
            "participant-independent evaluation, and persisted learner practice progress."
        ),
        docs_url="/docs",
        redoc_url="/redoc",
    )

    if cfg.cors_origins.strip():
        origins = [o.strip() for o in cfg.cors_origins.split(",") if o.strip()]
        app.add_middleware(
            CORSMiddleware,
            allow_origins=origins,
            allow_credentials=False,
            allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
            allow_headers=["*"],
        )

    app.state.settings = cfg
    app.state.repo = repo
    app.state.models = models
    app.state.dynamic_models = dynamic_models
    app.state.remote_cam = remote_cam

    default_user_settings = {
        "preferred_camera_id": "",
        "facing_mode": "user",
        "mirror_preview": True,
        "show_overlay": True,
        "confidence_threshold": cfg.default_confidence_threshold,
        "margin_threshold": cfg.default_margin_threshold,
        "consecutive_frames": cfg.default_consecutive_frames,
        "auto_insert": True,
        "speech_lang": "en-US",
        "speech_voice_uri": "",
        "speech_rate": 1.0,
        "speech_pitch": 1.0,
        "learner_profile": "default",
    }

    # ------------------------------------------------------------------
    # System & Config
    # ------------------------------------------------------------------
    @app.get("/api/health", tags=["System"])
    def health():
        model_st = models.get_status()
        dyn_st = dynamic_models.get_status()
        rec_sum = repo.get_recordings_summary()
        ds_ver = repo.get_version_info()
        db_st = repo.get_database_status()
        return {
            "ok": bool(db_st["ok"]),
            "service": "SignSpeak",
            "alphabet_standard": ALPHABET_STANDARD,
            "normalization_version": NORMALIZATION_VERSION,
            "feature_count": FEATURE_COUNT,
            "database_ok": db_st["ok"],
            "dataset_version": ds_ver["dataset_version"],
            "total_samples": ds_ver["total_samples"],
            "total_recordings": rec_sum["total_recordings"],
            "model_status": model_st["status"],
            "model_ready": model_st["ready"],
            "model_stale": model_st["stale"],
            "active_version": model_st.get("active_version"),
            "dynamic_model_status": dyn_st["status"],
            "dynamic_model_ready": dyn_st["ready"],
            "hand_landmarker_asset_present": cfg.hand_landmarker_task_path.exists(),
            "remote_camera": {
                "shared_store_enabled": remote_cam.shared_store_enabled,
                "turn_configured": cfg.turn_configured,
                "turn_mode": cfg.turn_mode,
                "cross_network_ready": bool(remote_cam.shared_store_enabled and cfg.turn_configured),
                "vercel_serverless": cfg.is_vercel,
                "code_ttl_seconds": remote_cam.code_ttl_seconds,
                "session_ttl_seconds": remote_cam.ttl_seconds,
            },
        }

    @app.get("/api/database/status", tags=["System"])
    def database_status():
        return repo.get_database_status()

    @app.get("/api/config", tags=["System"])
    def get_config():
        return {
            "alphabet_standard": ALPHABET_STANDARD,
            "alphabet_display_name": ALPHABET_DISPLAY_NAME,
            "chart_url": ASL_CHART_URL,
            "static_letters": list(ASL_STATIC_LETTERS),
            "motion_letters": list(ASL_MOTION_LETTERS),
            "alphabet": [
                {**item, "image_url": f"/assets/asl_letters/{item['letter']}.jpg"}
                for item in ASL_ALPHABET_INFO
            ],
            "normalization_version": NORMALIZATION_VERSION,
            "feature_count": FEATURE_COUNT,
            "defaults": {
                "confidence_threshold": cfg.default_confidence_threshold,
                "margin_threshold": cfg.default_margin_threshold,
                "consecutive_frames": cfg.default_consecutive_frames,
                "recommended_samples_min": cfg.recommended_samples_min,
                "recommended_samples_max": cfg.recommended_samples_max,
                "recommended_participants_min": cfg.recommended_participants_min,
                "rf_n_estimators": cfg.rf_n_estimators,
                "knn_n_neighbors": cfg.knn_n_neighbors,
            },
            "local_assets": {
                "hand_landmarker_task_url": "/assets/hand_landmarker.task"
                if cfg.hand_landmarker_task_path.exists()
                else None,
                "mediapipe_vendor_present": (cfg.frontend_dir / "vendor" / "mediapipe" / "vision_bundle.mjs").exists(),
            },
        }

    # ------------------------------------------------------------------
    # Settings Persistence
    # ------------------------------------------------------------------
    @app.get("/api/settings", tags=["Settings"])
    def get_app_settings():
        return {"settings": repo.get_settings(default_user_settings)}

    @app.put("/api/settings", tags=["Settings"])
    def update_app_settings(payload: AppSettingsUpdateRequest):
        updates = {k: v for k, v in payload.model_dump(exclude_unset=True).items() if v is not None}
        return {"settings": repo.save_settings(updates, default_user_settings)}

    @app.post("/api/settings/reset", tags=["Settings"])
    def reset_app_settings():
        return {"settings": repo.reset_settings(default_user_settings)}

    # ------------------------------------------------------------------
    # Practice Attempts & Learning Progress (Database Persisted)
    # ------------------------------------------------------------------
    @app.get("/api/practice/progress", tags=["Practice"])
    def get_practice_progress(profile_id: str = Query(default="default", max_length=32)):
        return repo.get_practice_progress(profile_id)

    @app.post("/api/practice/attempts", status_code=201, tags=["Practice"])
    def save_practice_attempt(payload: PracticeAttemptRequest):
        saved = repo.record_practice_attempt(
            profile_id=payload.profile_id,
            letter=payload.letter,
            success=payload.success,
            predicted_label=payload.predicted_label,
            confidence=payload.confidence,
            model_version=payload.model_version,
        )
        return {"attempt": saved, "progress": repo.get_practice_progress(payload.profile_id)}

    @app.post("/api/practice/reset", tags=["Practice"])
    def reset_practice(profile_id: str = Query(default="default", max_length=32)):
        return repo.reset_practice_progress(profile_id)

    # ------------------------------------------------------------------
    # Dataset CRUD, Export & Import
    # ------------------------------------------------------------------
    @app.get("/api/dataset/summary", tags=["Dataset"])
    def dataset_summary():
        trained_labels = models.get_status().get("labels", [])
        return repo.get_summary(
            recommended_min=cfg.recommended_samples_min,
            recommended_max=cfg.recommended_samples_max,
            recommended_participants=cfg.recommended_participants_min,
            trained_labels=trained_labels,
        )

    @app.get("/api/dataset/audit", tags=["Dataset"])
    def dataset_audit():
        return repo.audit_dataset()

    @app.post("/api/dataset/cleanup-unnormalized", tags=["Dataset"])
    def cleanup_unnormalized_samples():
        res = repo.remove_unnormalized_samples()
        return {**res, "model_invalidated": models.get_status()["stale"]}

    @app.get("/api/dataset/samples", tags=["Dataset"])
    def list_samples(
        label: str | None = Query(default=None),
        participant_id: str | None = Query(default=None),
        limit: int = Query(default=100, ge=1, le=500),
    ):
        return {"samples": repo.list_samples(label=label, participant_id=participant_id, limit=limit)}

    @app.post("/api/dataset/samples", status_code=201, tags=["Dataset"])
    def create_sample(payload: SampleCreateRequest):
        try:
            feats, canon_hand, palm_scale = preprocess_landmarks(
                payload.landmarks, payload.handedness, min_scale=cfg.min_hand_scale
            )
        except PreprocessingError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        try:
            saved = repo.insert_sample(
                request_id=payload.request_id,
                label=payload.label,
                participant_id=payload.participant_id,
                handedness=canon_hand,
                features=feats.tolist(),
                raw_landmarks=payload.landmarks,
                lighting=payload.lighting,
                camera_label=payload.camera_label,
            )
        except DuplicateRequestError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return {**saved, "palm_scale": round(palm_scale, 5), "model_invalidated": models.get_status()["stale"]}

    @app.get("/api/dataset/samples/{sample_id}", tags=["Dataset"])
    def get_sample_detail(sample_id: int):
        sample = repo.get_sample(sample_id)
        if sample is None:
            raise HTTPException(status_code=404, detail=f"Sample id {sample_id} not found.")
        return sample

    @app.put("/api/dataset/samples/{sample_id}", tags=["Dataset"])
    def update_sample(sample_id: int, payload: SampleUpdateRequest):
        try:
            updated = repo.update_sample(
                sample_id,
                label=payload.label,
                participant_id=payload.participant_id,
                lighting=payload.lighting,
            )
            return {**updated, "model_invalidated": models.get_status()["stale"]}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/api/dataset/samples/{sample_id}", tags=["Dataset"])
    def delete_sample(sample_id: int):
        try:
            return {**repo.delete_sample(sample_id), "model_invalidated": models.get_status()["stale"]}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.delete("/api/dataset/participants/{participant_id}", tags=["Dataset"])
    def delete_participant(participant_id: str):
        try:
            return {**repo.delete_participant(participant_id), "model_invalidated": models.get_status()["stale"]}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.delete("/api/dataset/letters/{letter}", tags=["Dataset"])
    def delete_letter(letter: str):
        try:
            return {**repo.delete_letter(letter), "model_invalidated": models.get_status()["stale"]}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/dataset/clear", tags=["Dataset"])
    def clear_dataset(payload: ClearDatasetRequest):
        _ = payload.confirm
        return {**repo.clear_all(), "model_invalidated": models.get_status()["stale"]}

    @app.get("/api/dataset/export.csv", tags=["Dataset"])
    def export_dataset_csv():
        return Response(
            content=repo.export_csv(),
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="signspeak_asl_dataset.csv"'},
        )

    @app.post("/api/dataset/import", tags=["Dataset"])
    def import_dataset_csv(payload: ImportCsvRequest):
        try:
            return {
                **repo.import_csv(
                    payload.csv_content,
                    allowed_labels=set(SUPPORTED_LETTERS),
                    filename=payload.filename,
                ),
                "model_invalidated": models.get_status()["stale"],
            }
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # ------------------------------------------------------------------
    # Versioned Model Registry, Training, Activation & Live Prediction
    # ------------------------------------------------------------------
    @app.get("/api/models/status", tags=["Models"])
    def models_status():
        return models.get_status()

    @app.get("/api/models/versions", tags=["Models"])
    def list_versions():
        return {"versions": models.get_status()["versions"]}

    @app.post("/api/models/train", tags=["Models"])
    def train_models(payload: TrainModelsRequest):
        try:
            return models.train_versioned(
                model_choice=payload.model_choice,
                test_participants=payload.test_participants,
                test_size=payload.test_size,
                rf_n_estimators=payload.rf_n_estimators,
                knn_n_neighbors=payload.knn_n_neighbors,
                confidence_threshold=payload.confidence_threshold,
                min_eval_accuracy=payload.min_eval_accuracy,
                allow_non_participant_split=payload.allow_non_participant_split,
                activate_if_passed=payload.activate_if_passed,
            )
        except ModelTrainingError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/models/versions/{version_tag}/activate", tags=["Models"])
    def activate_version(version_tag: str):
        try:
            return models.activate_version(version_tag)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/models/export", tags=["Models"])
    def export_model(version_tag: str | None = Query(default=None)):
        try:
            path = models.get_artifact_path(version_tag)
            return FileResponse(path, media_type="application/octet-stream", filename=f"{path.parent.name}.joblib")
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/models/import", status_code=201, tags=["Models"])
    def import_model(payload: ImportModelRequest):
        import base64
        try:
            raw_bytes = base64.b64decode(payload.model_b64, validate=True)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid base64 model payload: {exc}") from exc
        try:
            return models.import_model_bundle(
                model_name=payload.model_name,
                model_filename=payload.model_filename,
                model_bytes=raw_bytes,
                label_map_json=payload.label_map_json,
                preprocessing_json=payload.preprocessing_json,
                evaluation_report_json=payload.evaluation_report_json,
                activate=payload.activate,
            )
        except ModelTrainingError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Model import failed: {exc}") from exc

    @app.post("/api/predict", tags=["Prediction"])
    def predict(payload: PredictRequest):
        if payload.landmarks is None and payload.features is None:
            st = models.get_status()
            return {
                "state": "no_hand",
                "accepted": False,
                "label": None,
                "raw_label": None,
                "confidence": None,
                "margin": None,
                "top_two": [],
                "probabilities": {},
                "model_type": st.get("active_model_type"),
                "model_version": st.get("active_version"),
                "inference_ms": None,
                "message": "No hand detected.",
            }
        try:
            if payload.landmarks is not None:
                feats, canon_hand, palm_scale = preprocess_landmarks(
                    payload.landmarks, payload.handedness, min_scale=cfg.min_hand_scale
                )
            else:
                feats = validate_feature_vector(payload.features or [])
                canon_hand = payload.handedness
                palm_scale = None
        except PreprocessingError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        res = models.predict(
            feats,
            confidence_threshold=payload.confidence_threshold,
            margin_threshold=payload.margin_threshold,
        )
        res["handedness"] = canon_hand
        res["palm_scale"] = round(palm_scale, 5) if palm_scale is not None else None
        return res

    # ------------------------------------------------------------------
    # Hand Movement Recordings (Static & Dynamic Sequences)
    # ------------------------------------------------------------------
    @app.get("/api/recordings/summary", tags=["Recordings"])
    def recordings_summary():
        return repo.get_recordings_summary()

    @app.get("/api/recordings", tags=["Recordings"])
    def list_recordings(
        gesture_type: str | None = Query(default=None),
        label: str | None = Query(default=None),
    ):
        return {"recordings": repo.list_recordings(gesture_type=gesture_type, label=label, include_frames=False)}

    @app.post("/api/recordings", status_code=201, tags=["Recordings"])
    def create_recording(payload: RecordingCreateRequest):
        valid_frames = [
            {
                "frame_number": f.frame_number,
                "timestamp_ms": round(float(f.timestamp_ms), 2),
                "handedness": f.handedness,
                "confidence": round(float(f.confidence), 4) if f.confidence is not None else None,
                "landmarks": f.landmarks,
            }
            for f in payload.frames
            if f.landmarks is not None and len(f.landmarks) == 21
        ]
        if not valid_frames:
            raise HTTPException(status_code=422, detail="Recording must contain at least one frame with 21 hand landmarks.")
        try:
            saved = repo.save_recording(
                label=payload.label,
                gesture_type=payload.gesture_type,
                participant_id=payload.participant_id,
                handedness=payload.handedness,
                frames=valid_frames,
                duration_ms=payload.duration_ms,
                notes=payload.notes,
            )
            return saved
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/recordings/{recording_id}", tags=["Recordings"])
    def get_recording(recording_id: int):
        rec = repo.get_recording(recording_id, include_frames=True)
        if rec is None:
            raise HTTPException(status_code=404, detail=f"Recording #{recording_id} not found.")
        return rec

    @app.patch("/api/recordings/{recording_id}", tags=["Recordings"])
    def rename_recording(recording_id: int, payload: RecordingRenameRequest):
        try:
            return repo.rename_recording(recording_id, new_label=payload.label, notes=payload.notes)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/recordings/{recording_id}/download", tags=["Recordings"])
    def download_recording(recording_id: int):
        import json as _json
        rec = repo.get_recording(recording_id, include_frames=True)
        if rec is None:
            raise HTTPException(status_code=404, detail=f"Recording #{recording_id} not found.")
        safe_lbl = str(rec["label"]).lower().replace(" ", "_")
        return Response(
            content=_json.dumps(rec, indent=2),
            media_type="application/json; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="recording_{rec["id"]}_{safe_lbl}.json"'},
        )

    @app.delete("/api/recordings/{recording_id}", tags=["Recordings"])
    def delete_recording(recording_id: int):
        try:
            return repo.delete_recording(recording_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    # ------------------------------------------------------------------
    # Dynamic Temporal Model Routes
    # ------------------------------------------------------------------
    @app.get("/api/dynamic-models/status", tags=["Dynamic Models"])
    def dynamic_model_status():
        return dynamic_models.get_status()

    @app.post("/api/dynamic-models/train", tags=["Dynamic Models"])
    def train_dynamic_model(payload: DynamicTrainRequest):
        try:
            return dynamic_models.train(confidence_threshold=payload.confidence_threshold)
        except DynamicTrainingError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/dynamic-models/predict", tags=["Dynamic Models"])
    def predict_dynamic_model(payload: DynamicPredictRequest):
        frames = [
            {
                "frame_number": f.frame_number,
                "timestamp_ms": f.timestamp_ms,
                "handedness": f.handedness,
                "confidence": f.confidence,
                "landmarks": f.landmarks,
            }
            for f in payload.frames
            if f.landmarks is not None and len(f.landmarks) == 21
        ]
        return dynamic_models.predict_sequence(frames, confidence_threshold=payload.confidence_threshold)

    # ------------------------------------------------------------------
    # Wireless Mobile Camera (WebRTC Pairing, QR SVG & Signaling)
    # ------------------------------------------------------------------
    def _build_mobile_pairing_url(request: Request, session_id: str, mobile_token: str) -> tuple[str, bool]:
        if cfg.public_app_url:
            base = cfg.public_app_url
            scheme = "https" if base.startswith("https://") else "http"
            host = base.split("://", 1)[-1].split("/", 1)[0]
        else:
            fwd_proto = (request.headers.get("x-forwarded-proto") or "").split(",")[0].strip().lower()
            fwd_host = (request.headers.get("x-forwarded-host") or "").split(",")[0].strip()
            scheme = fwd_proto if fwd_proto in ("http", "https") else request.url.scheme
            host = fwd_host or request.headers.get("host") or f"{cfg.host}:{cfg.port}"
            base = f"{scheme}://{host}"
        is_localhost = host.startswith("127.0.0.1") or host.startswith("localhost")
        insecure_warning = scheme != "https" and not is_localhost
        url = f"{base}/mobile?session={session_id}&token={mobile_token}"
        return url, insecure_warning

    def _render_qr_svg_bytes(url: str) -> bytes:
        import io
        import segno

        buf = io.BytesIO()
        segno.make(url, error="m").save(buf, kind="svg", scale=6, border=2, dark="#0f172a", light="#ffffff")
        return buf.getvalue()

    @app.get("/mobile", include_in_schema=False)
    def serve_mobile_camera_page():
        mobile_html = cfg.frontend_dir / "mobile.html"
        if not mobile_html.exists():
            return PlainTextResponse("mobile.html not found.", status_code=404)
        return FileResponse(mobile_html, media_type="text/html; charset=utf-8")

    @app.post("/api/remote-camera/sessions", status_code=201, tags=["Remote Camera"])
    def create_remote_camera_session(request: Request):
        import base64

        try:
            sess = remote_cam.create_session()
        except RemoteStoreError as exc:
            raise HTTPException(
                status_code=503,
                detail="Shared session store (Upstash Redis) temporarily unreachable. Retry shortly.",
            ) from exc
        mobile_url, insecure_http = _build_mobile_pairing_url(request, sess.session_id, sess.mobile_token)
        host = mobile_url.split("://", 1)[-1].split("/", 1)[0].lower()
        is_loopback = host.startswith("127.0.0.1") or host.startswith("localhost")

        qr_data_url = None
        qr_error = None
        try:
            svg_bytes = _render_qr_svg_bytes(mobile_url)
            qr_data_url = "data:image/svg+xml;base64," + base64.b64encode(svg_bytes).decode("ascii")
        except Exception as exc:
            qr_error = f"QR rendering failed: {exc}"

        return {
            "session_id": sess.session_id,
            "pairing_code": sess.pairing_code,
            "pc_token": sess.pc_token,
            "mobile_token": sess.mobile_token,
            "mobile_url": mobile_url,
            "qr_svg_data_url": qr_data_url,
            "qr_error": qr_error,
            "qr_svg_url": f"/api/remote-camera/sessions/{sess.session_id}/qr.svg?token={sess.mobile_token}",
            "code_expires_at": sess.code_expires_at,
            "expires_at": sess.expires_at,
            "ttl_seconds": remote_cam.ttl_seconds,
            "ice_servers": cfg.build_ice_servers(sess.session_id),
            "turn_configured": cfg.turn_configured,
            "turn_mode": cfg.turn_mode,
            "shared_store_enabled": remote_cam.shared_store_enabled,
            "is_loopback_url": is_loopback,
            "insecure_http": insecure_http,
            "vercel_serverless": cfg.is_vercel,
            "status": sess.to_public_status("pc"),
        }

    @app.get("/api/remote-camera/sessions/{session_id}/qr.svg", tags=["Remote Camera"])
    def get_remote_camera_qr_svg(request: Request, session_id: str, token: str = Query(...)):
        try:
            sess = remote_cam.get_session(session_id)
        except RemoteStoreError as exc:
            raise HTTPException(status_code=503, detail="Shared session store unavailable.") from exc
        if sess is None:
            raise HTTPException(status_code=404, detail="Pairing session expired or not found.")
        if not remote_cam.verify_token(sess, "mobile", token):
            raise HTTPException(status_code=403, detail="Invalid pairing token.")
        mobile_url, _ = _build_mobile_pairing_url(request, sess.session_id, sess.mobile_token)
        try:
            svg_bytes = _render_qr_svg_bytes(mobile_url)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"QR generation failed: {exc}") from exc
        return Response(content=svg_bytes, media_type="image/svg+xml; charset=utf-8")

    @app.get("/api/remote-camera/sessions/by-code/{code}", tags=["Remote Camera"])
    def lookup_remote_camera_by_code(code: str):
        try:
            sess = remote_cam.lookup_by_code(code)
        except RemoteStoreError as exc:
            raise HTTPException(status_code=503, detail="Shared session store unavailable.") from exc
        if sess is None or sess.is_expired:
            raise HTTPException(status_code=404, detail="Pairing code not found or expired.")
        return {
            "session_id": sess.session_id,
            "pairing_code": sess.pairing_code,
            "mobile_token": sess.mobile_token,
            "ice_servers": cfg.build_ice_servers(sess.session_id),
            "turn_configured": cfg.turn_configured,
            "turn_mode": cfg.turn_mode,
            "status": sess.to_public_status("mobile"),
        }

    @app.get("/api/remote-camera/sessions/{session_id}/ice-servers", tags=["Remote Camera"])
    def get_remote_camera_ice_servers(session_id: str, token: str = Query(...)):
        """Issue fresh STUN + temporary authenticated TURN ICE servers for an active session."""
        try:
            sess = remote_cam.get_session(session_id)
        except RemoteStoreError as exc:
            raise HTTPException(status_code=503, detail="Shared session store unavailable.") from exc
        if sess is None or sess.is_expired:
            raise HTTPException(status_code=404, detail="Pairing session expired or not found.")
        if remote_cam.verify_any_token(sess, token) is None:
            raise HTTPException(status_code=403, detail="Invalid session token.")
        return {
            "ice_servers": cfg.build_ice_servers(sess.session_id),
            "turn_configured": cfg.turn_configured,
            "turn_mode": cfg.turn_mode,
            "ttl_seconds": cfg.turn_ttl_sec if cfg.turn_mode == "ephemeral_secret" else None,
        }

    @app.post("/api/remote-camera/sessions/{session_id}/claim", tags=["Remote Camera"])
    def claim_remote_camera_session(session_id: str, payload: RemoteClaimRequest):
        try:
            sess = remote_cam.get_session(session_id)
            if sess is None:
                raise HTTPException(status_code=404, detail="Pairing session expired or not found.")
            st = remote_cam.claim_mobile(sess, payload.token, allow_reconnect=True)
            return {
                "ok": True,
                "status": st,
                "ice_servers": cfg.build_ice_servers(sess.session_id),
                "turn_configured": cfg.turn_configured,
                "turn_mode": cfg.turn_mode,
                "shared_store_enabled": remote_cam.shared_store_enabled,
                "vercel_serverless": cfg.is_vercel,
            }
        except RemoteStoreError as exc:
            raise HTTPException(status_code=503, detail="Shared session store temporarily unavailable. Retry shortly.") from exc
        except ValueError as exc:
            msg = (
                "Pairing code expired — click Pair Mobile Webcam on your PC for a fresh QR code."
                if str(exc) == "code_expired"
                else "Pairing session has expired."
            )
            raise HTTPException(status_code=410, detail=msg) from exc
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail="Unauthorized pairing token.") from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail="Session already paired with another phone.") from exc

    @app.get("/api/remote-camera/sessions/{session_id}/status", tags=["Remote Camera"])
    def get_remote_camera_status(session_id: str, role: str = Query(...), token: str = Query(...)):
        try:
            sess = remote_cam.get_session(session_id)
        except RemoteStoreError as exc:
            raise HTTPException(status_code=503, detail="Shared session store unavailable.") from exc
        if sess is None:
            return {"state": "expired", "session_id": session_id}
        if not remote_cam.verify_token(sess, role, token):
            raise HTTPException(status_code=403, detail="Invalid session token.")
        return sess.to_public_status(role)

    @app.post("/api/remote-camera/sessions/{session_id}/keepalive", tags=["Remote Camera"])
    def keepalive_remote_camera_session(session_id: str, role: str = Query(...), token: str = Query(...)):
        try:
            sess = remote_cam.get_session(session_id)
            if sess is None:
                raise HTTPException(status_code=404, detail="Pairing session expired or not found.")
            return {"ok": True, "status": remote_cam.keepalive(sess, role, token)}
        except RemoteStoreError as exc:
            raise HTTPException(status_code=503, detail="Shared session store unavailable.") from exc
        except ValueError as exc:
            raise HTTPException(status_code=410, detail="Pairing session expired.") from exc
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail="Invalid session token.") from exc

    @app.post("/api/remote-camera/sessions/{session_id}/signal", tags=["Remote Camera"])
    def post_remote_camera_signal(session_id: str, payload: RemoteSignalRequest):
        try:
            sess = remote_cam.get_session(session_id)
            if sess is None:
                raise HTTPException(status_code=404, detail="Pairing session expired or not found.")
            ev = remote_cam.post_signal(sess, payload.role, payload.token, payload.type, payload.payload)
            return {"ok": True, "seq": ev["seq"]}
        except RemoteStoreError as exc:
            raise HTTPException(status_code=503, detail="Shared session store unavailable.") from exc
        except ValueError as exc:
            raise HTTPException(status_code=410, detail="Pairing session expired.") from exc
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail="Invalid session token.") from exc

    @app.get("/api/remote-camera/sessions/{session_id}/signal", tags=["Remote Camera"])
    def poll_remote_camera_signals(
        session_id: str,
        role: str = Query(...),
        token: str = Query(...),
        after: int = Query(default=0, ge=0),
    ):
        try:
            sess = remote_cam.get_session(session_id)
            if sess is None:
                return {
                    "status": {"state": "expired", "session_id": session_id},
                    "events": [],
                    "latest_seq": after,
                    "shared_store_enabled": remote_cam.shared_store_enabled,
                }
            return remote_cam.poll_signals(sess, role, token, after_seq=after)
        except RemoteStoreError as exc:
            raise HTTPException(status_code=503, detail="Shared session store unavailable.") from exc
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail="Invalid session token.") from exc

    @app.delete("/api/remote-camera/sessions/{session_id}", tags=["Remote Camera"])
    def close_remote_camera_session(session_id: str, token: str = Query(...)):
        try:
            return remote_cam.close_session(session_id, token)
        except RemoteStoreError as exc:
            raise HTTPException(status_code=503, detail="Shared session store unavailable.") from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Pairing session not found.") from exc
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail="Invalid session token.") from exc

    @app.websocket("/ws/remote-camera/{session_id}")
    async def ws_remote_camera(ws: WebSocket, session_id: str, role: str = Query(...), token: str = Query(...)):
        sess = remote_cam.get_session(session_id)
        if sess is None or sess.is_expired:
            await ws.close(code=4404, reason="Session expired or not found")
            return
        if not remote_cam.verify_token(sess, role, token):
            await ws.close(code=4403, reason="Invalid pairing token")
            return
        await ws.accept()
        await remote_cam.attach_ws(sess, role, ws)
        try:
            while True:
                msg = await ws.receive_json()
                if isinstance(msg, dict):
                    await remote_cam.forward_ws_message(sess, role, msg)
        except WebSocketDisconnect:
            pass
        except Exception:
            pass
        finally:
            await remote_cam.detach_ws(sess, role, ws)

    # ------------------------------------------------------------------
    # Static Frontend & Local MediaPipe Asset
    # ------------------------------------------------------------------
    @app.get("/assets/hand_landmarker.task", include_in_schema=False)
    def serve_hand_landmarker_asset():
        if not cfg.hand_landmarker_task_path.exists():
            return PlainTextResponse("hand_landmarker.task not found locally.", status_code=404)
        return FileResponse(cfg.hand_landmarker_task_path, media_type="application/octet-stream", filename="hand_landmarker.task")

    if cfg.frontend_dir.exists():
        app.mount("/", StaticFiles(directory=str(cfg.frontend_dir), html=True), name="frontend")

    return app


app = create_app()
