"""Pydantic request and response schemas for the SignSpeak ASL FastAPI backend."""

from __future__ import annotations

import math
import re
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from backend.config import ASL_MOTION_LETTERS, SUPPORTED_LETTERS
from backend.preprocessing import COORDS_PER_LANDMARK, FEATURE_COUNT, NUM_LANDMARKS

PARTICIPANT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_\-]{0,31}$")
REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9_\-]{6,64}$")

HandednessLiteral = Literal["Left", "Right", "Unknown"]


class SampleCreateRequest(BaseModel):
    request_id: str = Field(..., description="Client-generated idempotency token.")
    label: str = Field(..., description="Static ASL letter (A–I, K–Y). J and Z are motion-only.")
    participant_id: str = Field(..., description="Anonymous participant ID (e.g., person-01).")
    landmarks: list[list[float]] = Field(..., description="Exactly 21 [x, y, z] hand landmarks.")
    handedness: HandednessLiteral = Field(default="Unknown")
    lighting: str = Field(default="normal", max_length=32)
    camera_label: str = Field(default="", max_length=80)

    @field_validator("request_id")
    @classmethod
    def check_request_id(cls, v: str) -> str:
        s = v.strip()
        if not REQUEST_ID_RE.match(s):
            raise ValueError("request_id must be 6–64 chars containing letters, numbers, '_' or '-'.")
        return s

    @field_validator("label")
    @classmethod
    def check_label(cls, v: str) -> str:
        s = v.strip().upper()
        if s not in SUPPORTED_LETTERS:
            raise ValueError(f"Unsupported ASL letter '{s}'.")
        if s in ASL_MOTION_LETTERS:
            raise ValueError(
                f"Letter '{s}' is motion-based ('Practice only — motion recognition unavailable') "
                "and cannot be added to the static classifier dataset."
            )
        return s

    @field_validator("participant_id")
    @classmethod
    def check_participant_id(cls, v: str) -> str:
        s = v.strip()
        if not PARTICIPANT_ID_RE.match(s):
            raise ValueError("participant_id must start with a letter/number (max 32 chars, no spaces).")
        return s

    @field_validator("landmarks")
    @classmethod
    def check_landmarks(cls, v: list[list[float]]) -> list[list[float]]:
        if len(v) != NUM_LANDMARKS:
            raise ValueError(f"Expected exactly {NUM_LANDMARKS} landmarks, got {len(v)}.")
        for idx, pt in enumerate(v):
            if len(pt) != COORDS_PER_LANDMARK:
                raise ValueError(f"Landmark {idx} must have 3 coordinates (x, y, z).")
            for coord in pt:
                if not math.isfinite(float(coord)):
                    raise ValueError(f"Landmark {idx} contains non-finite coordinate.")
        return v


class ClearDatasetRequest(BaseModel):
    confirm: Literal["DELETE_ALL_SAMPLES"]


class SampleUpdateRequest(BaseModel):
    """Update metadata (label, participant ID, or lighting) for an existing sample."""

    label: str | None = None
    participant_id: str | None = None
    lighting: str | None = Field(default=None, max_length=32)

    @field_validator("label")
    @classmethod
    def check_upd_label(cls, v: str | None) -> str | None:
        if v is None:
            return None
        s = v.strip().upper()
        if s not in SUPPORTED_LETTERS:
            raise ValueError(f"Unsupported ASL letter '{s}'.")
        if s in ASL_MOTION_LETTERS:
            raise ValueError(f"Letter '{s}' is motion-based and cannot be assigned to a static sample.")
        return s

    @field_validator("participant_id")
    @classmethod
    def check_upd_pid(cls, v: str | None) -> str | None:
        if v is None:
            return None
        s = v.strip()
        if not PARTICIPANT_ID_RE.match(s):
            raise ValueError("participant_id must start with a letter/number (max 32 chars, no spaces).")
        return s


class ImportCsvRequest(BaseModel):
    csv_content: str = Field(..., min_length=10)
    filename: str = Field(default="uploaded.csv", max_length=160)


class TrainModelsRequest(BaseModel):
    test_participants: list[str] | None = None
    test_size: float = Field(default=0.30, ge=0.15, le=0.50)
    rf_n_estimators: int | None = Field(default=None, ge=20, le=1000)
    knn_n_neighbors: int | None = Field(default=None, ge=1, le=25)
    confidence_threshold: float = Field(default=0.80, ge=0.50, le=0.95)
    min_eval_accuracy: float = Field(default=0.60, ge=0.0, le=1.0)
    allow_non_participant_split: bool = Field(default=False)
    model_choice: Literal["both", "random_forest", "knn"] = Field(default="both")
    activate_if_passed: bool = Field(
        default=False,
        description="If true, activate the best new version ONLY when held-out accuracy >= min_eval_accuracy.",
    )


class PredictRequest(BaseModel):
    landmarks: list[list[float]] | None = None
    features: list[float] | None = None
    handedness: HandednessLiteral = Field(default="Unknown")
    confidence_threshold: float = Field(default=0.80, ge=0.30, le=0.99)
    margin_threshold: float = Field(default=0.10, ge=0.0, le=0.80)

    @field_validator("landmarks")
    @classmethod
    def check_pred_landmarks(cls, v: list[list[float]] | None) -> list[list[float]] | None:
        if v is None:
            return None
        if len(v) != NUM_LANDMARKS:
            raise ValueError(f"Expected {NUM_LANDMARKS} landmarks, got {len(v)}.")
        for pt in v:
            if len(pt) != COORDS_PER_LANDMARK or any(not math.isfinite(float(c)) for c in pt):
                raise ValueError("Landmarks must contain finite [x, y, z] values.")
        return v

    @field_validator("features")
    @classmethod
    def check_pred_features(cls, v: list[float] | None) -> list[float] | None:
        if v is None:
            return None
        if len(v) != FEATURE_COUNT or any(not math.isfinite(float(c)) for c in v):
            raise ValueError(f"Expected {FEATURE_COUNT} finite features.")
        return v


class AppSettingsUpdateRequest(BaseModel):
    preferred_camera_id: str | None = Field(default=None, max_length=256)
    facing_mode: Literal["user", "environment"] | None = None
    mirror_preview: bool | None = None
    show_overlay: bool | None = None
    confidence_threshold: float | None = Field(default=None, ge=0.50, le=0.95)
    margin_threshold: float | None = Field(default=None, ge=0.0, le=0.50)
    consecutive_frames: int | None = Field(default=None, ge=3, le=20)
    auto_insert: bool | None = None
    speech_lang: str | None = Field(default=None, max_length=24)
    speech_voice_uri: str | None = Field(default=None, max_length=256)
    speech_rate: float | None = Field(default=None, ge=0.5, le=2.0)
    speech_pitch: float | None = Field(default=None, ge=0.5, le=2.0)
    learner_profile: str | None = Field(default=None, max_length=32)


class PracticeAttemptRequest(BaseModel):
    profile_id: str = Field(default="default", max_length=32)
    letter: str = Field(..., description="ASL letter A–Z (J & Z allowed for practice).")
    predicted_label: str | None = Field(default=None, max_length=8)
    success: bool
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    model_version: str | None = Field(default=None, max_length=80)

    @field_validator("letter")
    @classmethod
    def check_practice_letter(cls, v: str) -> str:
        s = v.strip().upper()
        if s not in SUPPORTED_LETTERS:
            raise ValueError(f"Invalid ASL letter '{s}'.")
        return s


class RecordedFrame(BaseModel):
    frame_number: int = Field(..., ge=0)
    timestamp_ms: float = Field(..., ge=0.0)
    handedness: HandednessLiteral = Field(default="Unknown")
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    landmarks: list[list[float]] | None = Field(default=None)


class RecordingCreateRequest(BaseModel):
    label: str = Field(..., min_length=1, max_length=40)
    gesture_type: Literal["static", "dynamic"] = Field(default="dynamic")
    participant_id: str = Field(default="person-01", max_length=32)
    handedness: HandednessLiteral = Field(default="Unknown")
    duration_ms: float = Field(default=0.0, ge=0.0)
    notes: str = Field(default="", max_length=240)
    frames: list[RecordedFrame] = Field(..., min_length=1)

    @field_validator("label")
    @classmethod
    def check_rec_label(cls, v: str) -> str:
        s = v.strip().upper()
        if not s:
            raise ValueError("Recording label cannot be empty.")
        return s


class RecordingRenameRequest(BaseModel):
    label: str = Field(..., min_length=1, max_length=40)
    notes: str | None = Field(default=None, max_length=240)


class DynamicTrainRequest(BaseModel):
    confidence_threshold: float = Field(default=0.80, ge=0.50, le=0.95)


class DynamicPredictRequest(BaseModel):
    frames: list[RecordedFrame] = Field(..., min_length=2)
    confidence_threshold: float = Field(default=0.80, ge=0.30, le=0.99)


class ImportModelRequest(BaseModel):
    """Import a trained model (.joblib) + label_map.json, OR a complete .zip model bundle."""

    model_name: str = Field(default="imported_model", min_length=1, max_length=64)
    model_filename: str = Field(..., min_length=1, max_length=160)
    model_b64: str = Field(..., min_length=8, description="Base64-encoded .joblib or .zip bundle bytes.")
    label_map_json: str | None = Field(default=None, description="Required when importing a standalone .joblib file.")
    preprocessing_json: str | None = Field(default=None)
    evaluation_report_json: str | None = Field(default=None)
    activate: bool = Field(default=False)


class RemoteSignalRequest(BaseModel):
    role: Literal["pc", "mobile"]
    token: str = Field(..., min_length=6, max_length=128)
    type: Literal["offer", "answer", "ice", "status", "stop_stream", "disconnect", "retry", "switch_camera"]
    payload: dict | list | str | None = None


class RemoteClaimRequest(BaseModel):
    token: str = Field(..., min_length=6, max_length=128)
