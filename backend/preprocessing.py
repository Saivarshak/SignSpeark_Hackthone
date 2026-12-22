"""Deterministic hand-landmark preprocessing shared across collection, training, and inference.

Feature vector layout (64 finite floats):
    [lm0_x, lm0_y, lm0_z, ..., lm20_x, lm20_y, lm20_z, handedness_code]

Normalization procedure (`wrist_rel_palm_scale_handedness_v1`):
    1. Validate exactly 21 landmarks, each with 3 finite numeric coordinates (x, y, z).
    2. Translate all landmarks so the wrist (index 0) is at the origin (0, 0, 0).
    3. Compute hand scale as the 3D Euclidean distance from wrist (0) to middle finger
       MCP joint (9). Reject degenerate poses where scale is non-finite or < `min_scale`.
    4. Divide all translated (x, y, z) coordinates by scale.
       - This normalizes translation and hand size.
       - It PRESERVES orientation (no rotation alignment, no silent mirroring) and
         relative depth (z coordinate).
    5. Append an explicit numeric handedness feature:
       - "Right"   ->  1.0
       - "Left"    -> -1.0
       - "Unknown" ->  0.0
       Giving 63 normalized coordinate features + 1 handedness feature = 64 features.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np

NUM_LANDMARKS = 21
COORDS_PER_LANDMARK = 3
COORD_FEATURE_COUNT = NUM_LANDMARKS * COORDS_PER_LANDMARK  # 63
FEATURE_COUNT = COORD_FEATURE_COUNT + 1  # 64 (includes handedness)

WRIST_INDEX = 0
MIDDLE_MCP_INDEX = 9
NORMALIZATION_VERSION = "wrist_rel_palm_scale_handedness_v1"

FEATURE_NAMES: list[str] = [
    f"lm{i}_{axis}" for i in range(NUM_LANDMARKS) for axis in ("x", "y", "z")
] + ["handedness_code"]

HANDEDNESS_TO_CODE: dict[str, float] = {
    "Right": 1.0,
    "Left": -1.0,
    "Unknown": 0.0,
}


class PreprocessingError(ValueError):
    """Raised when hand landmarks or feature vectors are malformed or degenerate."""


def canonicalize_handedness(handedness: str | None) -> str:
    """Normalize handedness string to 'Left', 'Right', or 'Unknown'."""
    if not handedness:
        return "Unknown"
    cleaned = str(handedness).strip().lower()
    if cleaned == "right":
        return "Right"
    if cleaned == "left":
        return "Left"
    return "Unknown"


def preprocess_landmarks(
    landmarks: Sequence[Sequence[float]] | np.ndarray,
    handedness: str | None = "Unknown",
    *,
    min_scale: float = 1e-4,
) -> tuple[np.ndarray, str, float]:
    """Normalize 21 3D hand landmarks + handedness into a 64-float feature vector.

    Preserves orientation and relative depth (z). Never classifies raw images.

    Returns:
        (feature_vector_64, canonical_handedness, palm_scale)
    """
    if landmarks is None:
        raise PreprocessingError("No hand landmarks provided.")

    try:
        arr = np.asarray(landmarks, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise PreprocessingError(f"Landmarks must contain numeric coordinates: {exc}") from exc

    if arr.shape != (NUM_LANDMARKS, COORDS_PER_LANDMARK):
        raise PreprocessingError(
            f"Expected {NUM_LANDMARKS} landmarks with {COORDS_PER_LANDMARK} coordinates (x, y, z), "
            f"got shape {arr.shape}."
        )

    if not np.all(np.isfinite(arr)):
        raise PreprocessingError("Landmarks contain NaN or infinite values.")

    wrist = arr[WRIST_INDEX].copy()
    translated = arr - wrist

    scale = float(np.linalg.norm(translated[MIDDLE_MCP_INDEX] - translated[WRIST_INDEX]))
    if not np.isfinite(scale) or scale < min_scale:
        raise PreprocessingError(
            f"Hand scale ({scale:.6g}) is too small or invalid (minimum {min_scale:.6g})."
        )

    normalized_coords = (translated / scale).reshape(COORD_FEATURE_COUNT)
    canon_hand = canonicalize_handedness(handedness)
    hand_code = HANDEDNESS_TO_CODE[canon_hand]

    features = np.concatenate([normalized_coords, np.array([hand_code], dtype=np.float64)])
    if features.shape != (FEATURE_COUNT,) or not np.all(np.isfinite(features)):
        raise PreprocessingError("Preprocessing produced an invalid feature vector.")

    return features, canon_hand, scale


def validate_feature_vector(features: Iterable[float]) -> np.ndarray:
    """Validate an already-preprocessed 64-element feature vector."""
    try:
        arr = np.asarray(list(features), dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise PreprocessingError(f"Feature vector must be numeric: {exc}") from exc

    if arr.shape != (FEATURE_COUNT,):
        raise PreprocessingError(
            f"Expected exactly {FEATURE_COUNT} features (63 coords + 1 handedness), "
            f"got {arr.shape[0] if arr.ndim == 1 else arr.shape}."
        )
    if not np.all(np.isfinite(arr)):
        raise PreprocessingError("Feature vector contains NaN or infinite values.")
    return arr
