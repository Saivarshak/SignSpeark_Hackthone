"""Configuration and American Sign Language (ASL) alphabet specification."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=False)

ALPHABET_STANDARD = "ASL_STATIC_V1"
ALPHABET_DISPLAY_NAME = "American Sign Language (ASL) — Alphabet (24 Static + 2 Motion)"

# 24 static letters supported by single-frame MediaPipe landmark classification
ASL_STATIC_LETTERS: tuple[str, ...] = tuple(ch for ch in "ABCDEFGHIKLMNOPQRSTUVWXY")
# 2 motion-based letters kept for practice only until a motion model is trained & tested
ASL_MOTION_LETTERS: tuple[str, ...] = ("J", "Z")
SUPPORTED_LETTERS: tuple[str, ...] = tuple("ABCDEFGHIJKLMNOPQRSTUVWXYZ")

# Chart source attribution: public-domain wpclipart.com ASL chart uploaded by user
ASL_CHART_URL = "/assets/asl_alphabet_chart.jpg"

ASL_ALPHABET_INFO: list[dict[str, str | bool]] = [
    {"letter": "A", "is_motion": False, "difficulty": "Beginner",     "description": "Closed fist with thumb resting upright against the side.", "instructions": "Curl all four fingers tightly into your palm and press your thumb straight along the side of your index finger."},
    {"letter": "B", "is_motion": False, "difficulty": "Beginner",     "description": "Four fingers straight up together; thumb folded across palm.", "instructions": "Hold index, middle, ring, and pinky straight upward and pressed together. Tuck your thumb across your palm."},
    {"letter": "C", "is_motion": False, "difficulty": "Beginner",     "description": "Curved hand shaped like the letter 'C'.", "instructions": "Curve all four fingers above and your thumb below, leaving a clear open 'C' gap toward the camera."},
    {"letter": "D", "is_motion": False, "difficulty": "Beginner",     "description": "Index finger straight up; thumb touches curled fingertips.", "instructions": "Point your index finger upward while touching your thumb tip to the middle, ring, and pinky tips."},
    {"letter": "E", "is_motion": False, "difficulty": "Intermediate", "description": "All four fingers curled tightly down onto the tucked thumb.", "instructions": "Bend the top joints of all four fingers inward and tuck your thumb horizontally underneath them."},
    {"letter": "F", "is_motion": False, "difficulty": "Beginner",     "description": "Thumb and index touch in a circle; three fingers raised.", "instructions": "Pinch your thumb and index tips together to make a ring; keep middle, ring, and pinky straight up."},
    {"letter": "G", "is_motion": False, "difficulty": "Intermediate", "description": "Index finger and thumb pointing sideways horizontally.", "instructions": "Turn your hand sideways and extend your index finger and thumb parallel, pointing left/right."},
    {"letter": "H", "is_motion": False, "difficulty": "Intermediate", "description": "Index and middle fingers extended together sideways.", "instructions": "Keep index and middle fingers straight and together pointing sideways; curl ring and pinky fingers."},
    {"letter": "I", "is_motion": False, "difficulty": "Beginner",     "description": "Pinky finger straight up; other fingers curled into fist.", "instructions": "Curl index, middle, and ring fingers inward, cross the thumb over them, and raise your pinky."},
    {"letter": "J", "is_motion": True,  "difficulty": "Motion",       "description": "Start with 'I' and trace a 'J' curve in the air.", "instructions": "Practice only — motion recognition unavailable. Raise your pinky like 'I', then scoop downward and curve upward like a 'J'."},
    {"letter": "K", "is_motion": False, "difficulty": "Intermediate", "description": "Index and middle raised in 'V' with thumb placed between them.", "instructions": "Raise index and middle fingers up and slightly apart; wedge the thumb tip against the base of the middle finger."},
    {"letter": "L", "is_motion": False, "difficulty": "Beginner",     "description": "Thumb and index form a crisp 90-degree 'L'.", "instructions": "Extend your index finger straight up and thumb straight out to the side; curl the remaining three fingers."},
    {"letter": "M", "is_motion": False, "difficulty": "Advanced",     "description": "Three fingers draped down over the tucked thumb.", "instructions": "Tuck your thumb across the palm beneath index, middle, and ring fingers curled downward."},
    {"letter": "N", "is_motion": False, "difficulty": "Advanced",     "description": "Two fingers draped down over the tucked thumb.", "instructions": "Tuck your thumb beneath your index and middle fingers folded down; keep ring and pinky tucked."},
    {"letter": "O", "is_motion": False, "difficulty": "Beginner",     "description": "All fingertips curve to meet the thumb tip in an 'O'.", "instructions": "Round all four fingers forward until their tips meet your thumb tip, forming a clear 'O' loop."},
    {"letter": "P", "is_motion": False, "difficulty": "Intermediate", "description": "Downward-tilted 'K' shape with index pointing forward/down.", "instructions": "Form the 'K' shape (thumb between index and middle) and tilt your wrist downward toward the floor."},
    {"letter": "Q", "is_motion": False, "difficulty": "Intermediate", "description": "Downward-pointing 'G' shape with index and thumb.", "instructions": "Extend thumb and index parallel and angle them straight downward toward the floor."},
    {"letter": "R", "is_motion": False, "difficulty": "Intermediate", "description": "Index and middle fingers crossed tightly together.", "instructions": "Cross your middle finger behind or over your index finger pointing straight up; curl the rest."},
    {"letter": "S", "is_motion": False, "difficulty": "Intermediate", "description": "Closed fist with thumb wrapped across the front of fingers.", "instructions": "Make a tight fist and cross your thumb horizontally over the front of your curled fingers."},
    {"letter": "T", "is_motion": False, "difficulty": "Advanced",     "description": "Closed fist with thumb tucked between index and middle.", "instructions": "Curl all fingers into a fist with the thumb tip poking up slightly between index and middle fingers."},
    {"letter": "U", "is_motion": False, "difficulty": "Beginner",     "description": "Index and middle fingers held straight up together.", "instructions": "Press index and middle fingers tightly together pointing up; hold ring and pinky down with thumb."},
    {"letter": "V", "is_motion": False, "difficulty": "Beginner",     "description": "Index and middle fingers raised apart in a 'V'.", "instructions": "Raise index and middle fingers apart in a clear 'V' shape facing forward; curl other fingers."},
    {"letter": "W", "is_motion": False, "difficulty": "Beginner",     "description": "Three middle fingers raised and spread like a 'W'.", "instructions": "Extend index, middle, and ring fingers spread apart; hold your pinky down with your thumb."},
    {"letter": "X", "is_motion": False, "difficulty": "Intermediate", "description": "Index finger bent into a hook shape above a fist.", "instructions": "Make a fist and raise your index finger bent tightly at the middle and tip joints like a hook."},
    {"letter": "Y", "is_motion": False, "difficulty": "Beginner",     "description": "Thumb and pinky extended wide; middle three curled.", "instructions": "Extend your thumb and pinky outward while curling index, middle, and ring fingers into your palm."},
    {"letter": "Z", "is_motion": True,  "difficulty": "Motion",       "description": "Index finger traces a zigzag 'Z' in the air.", "instructions": "Practice only — motion recognition unavailable. Point your index finger forward and draw a 'Z' across, down-left, and across."},
]


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw.strip())
    except ValueError:
        return default


def _is_vercel_runtime() -> bool:
    return bool(os.getenv("VERCEL") or os.getenv("VERCEL_ENV"))


def _default_data_dir() -> Path:
    explicit = os.getenv("SIGNSPEAK_DATA_DIR")
    if explicit:
        return Path(explicit)
    if _is_vercel_runtime():
        return Path("/tmp/signspeak/data")
    return PROJECT_ROOT / "data"


def _default_models_dir() -> Path:
    explicit = os.getenv("SIGNSPEAK_MODELS_DIR")
    if explicit:
        return Path(explicit)
    if _is_vercel_runtime():
        return Path("/tmp/signspeak/models")
    return PROJECT_ROOT / "models"


@dataclass
class Settings:
    """Application settings loaded from environment or .env."""

    project_root: Path = PROJECT_ROOT
    host: str = field(default_factory=lambda: os.getenv("SIGNSPEAK_HOST", "127.0.0.1"))
    port: int = field(default_factory=lambda: _env_int("SIGNSPEAK_PORT", 8000))

    data_dir: Path = field(default_factory=_default_data_dir)
    models_dir: Path = field(default_factory=_default_models_dir)
    frontend_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "frontend")

    # Read-only bundled seed paths (used on serverless platforms like Vercel)
    bundled_data_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data")
    bundled_models_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "models")

    # Recognition defaults
    default_confidence_threshold: float = field(default_factory=lambda: min(0.99, max(0.30, _env_float("DEFAULT_CONFIDENCE_THRESHOLD", 0.80))))
    default_margin_threshold: float = field(default_factory=lambda: min(0.80, max(0.0, _env_float("DEFAULT_MARGIN_THRESHOLD", 0.10))))
    default_consecutive_frames: int = field(default_factory=lambda: max(3, min(30, _env_int("DEFAULT_CONSECUTIVE_FRAMES", 7))))

    # Dataset health targets
    min_samples_per_class_gate: int = 3   # Technical prototype gate only; 40-60 from >=3 people recommended!
    recommended_samples_min: int = 40
    recommended_samples_max: int = 60
    recommended_participants_min: int = 3

    # Feature & ML defaults
    min_hand_scale: float = 1e-4
    rf_n_estimators: int = field(default_factory=lambda: max(20, _env_int("RF_N_ESTIMATORS", 200)))
    knn_n_neighbors: int = field(default_factory=lambda: max(1, _env_int("KNN_N_NEIGHBORS", 5)))
    random_state: int = field(default_factory=lambda: _env_int("RANDOM_STATE", 42))

    # Optional CORS origins (comma-separated)
    cors_origins: str = field(default_factory=lambda: os.getenv("CORS_ORIGINS", ""))

    # Wireless Mobile Camera (WebRTC signaling + STUN/TURN relay + Upstash Redis)
    # Supports ANY network (different Wi-Fi, Ethernet, 4G/5G, different ISPs).
    public_app_url: str = field(default_factory=lambda: os.getenv("PUBLIC_APP_URL", "").strip().rstrip("/"))
    remote_code_ttl_sec: int = field(default_factory=lambda: max(120, _env_int("REMOTE_CODE_TTL_SEC", 900)))
    remote_session_ttl_sec: int = field(default_factory=lambda: max(300, _env_int("REMOTE_SESSION_TTL_SEC", 86400)))
    turn_urls: str = field(default_factory=lambda: os.getenv("TURN_URLS", ""))
    turn_username: str = field(default_factory=lambda: os.getenv("TURN_USERNAME", ""))
    turn_credential: str = field(default_factory=lambda: os.getenv("TURN_CREDENTIAL", ""))
    # Ephemeral HMAC-SHA1 TURN credentials (coturn `use-auth-secret` standard — recommended!)
    turn_shared_secret: str = field(default_factory=lambda: os.getenv("TURN_SHARED_SECRET", "").strip())
    turn_ttl_sec: int = field(default_factory=lambda: max(300, _env_int("TURN_TTL_SEC", 3600)))
    # Optional dynamic TURN credential REST endpoint (e.g. Metered.ca server-side API URL)
    turn_credential_api_url: str = field(default_factory=lambda: os.getenv("TURN_CREDENTIAL_API_URL", "").strip())
    upstash_redis_rest_url: str = field(default_factory=lambda: os.getenv("UPSTASH_REDIS_REST_URL", "").strip().rstrip("/"))
    upstash_redis_rest_token: str = field(default_factory=lambda: os.getenv("UPSTASH_REDIS_REST_TOKEN", "").strip())

    @property
    def is_vercel(self) -> bool:
        return _is_vercel_runtime()

    @property
    def turn_mode(self) -> str:
        if self.turn_credential_api_url:
            return "credential_api"
        if self.turn_urls.strip() and self.turn_shared_secret:
            return "ephemeral_secret"
        if self.turn_urls.strip():
            return "static"
        return "none"

    @property
    def turn_configured(self) -> bool:
        return self.turn_mode != "none"

    def build_ice_servers(self, session_id: str = "anon") -> list[dict[str, Any]]:
        """Build STUN + optional authenticated/temporary TURN ICE server list.
        Never exposes TURN_SHARED_SECRET or TURN_CREDENTIAL_API_URL to browsers."""
        import base64
        import hashlib
        import hmac
        import json
        import time
        import urllib.request

        servers: list[dict[str, Any]] = [
            {
                "urls": [
                    "stun:stun.l.google.com:19302",
                    "stun:stun1.l.google.com:19302",
                    "stun:stun.cloudflare.com:3478",
                ]
            },
        ]

        # 1. Server-side dynamic TURN credential API (e.g. Metered.ca / Cloudflare)
        if self.turn_credential_api_url:
            try:
                req = urllib.request.Request(self.turn_credential_api_url, method="GET")
                with urllib.request.urlopen(req, timeout=5) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                fetched = payload if isinstance(payload, list) else payload.get("iceServers") or []
                for item in fetched:
                    if isinstance(item, dict) and item.get("urls"):
                        servers.append(item)
                if len(servers) > 1:
                    return servers
            except Exception:
                # Fall through cleanly to TURN_URLS / STUN if remote API glitches
                pass

        urls = [u.strip() for u in self.turn_urls.split(",") if u.strip()]
        if not urls:
            return servers

        # 2. Ephemeral HMAC-SHA1 TURN credentials (coturn `use-auth-secret` RFC format)
        if self.turn_shared_secret:
            safe_sid = "".join(ch for ch in session_id if ch.isalnum() or ch in "-_")[:24] or "peer"
            expiry = int(time.time()) + self.turn_ttl_sec
            username = f"{expiry}:{safe_sid}"
            digest = hmac.new(
                self.turn_shared_secret.encode("utf-8"),
                username.encode("utf-8"),
                hashlib.sha1,
            ).digest()
            credential = base64.b64encode(digest).decode("ascii")
            servers.append({"urls": urls, "username": username, "credential": credential})
            return servers

        # 3. Static TURN credentials (fallback)
        entry: dict[str, Any] = {"urls": urls}
        if self.turn_username.strip():
            entry["username"] = self.turn_username.strip()
        if self.turn_credential.strip():
            entry["credential"] = self.turn_credential.strip()
        servers.append(entry)
        return servers

    @property
    def ice_servers(self) -> list[dict[str, Any]]:
        return self.build_ice_servers("default")

    def __post_init__(self) -> None:
        self.data_dir = Path(self.data_dir).resolve()
        self.models_dir = Path(self.models_dir).resolve()
        self.frontend_dir = Path(self.frontend_dir).resolve()
        self.bundled_data_dir = Path(self.bundled_data_dir).resolve()
        self.bundled_models_dir = Path(self.bundled_models_dir).resolve()

    @property
    def db_path(self) -> Path:
        return self.data_dir / "signspeak.db"

    @property
    def model_versions_dir(self) -> Path:
        return self.models_dir / "versions"

    @property
    def bundled_model_versions_dir(self) -> Path:
        return self.bundled_models_dir / "versions"

    @property
    def hand_landmarker_task_path(self) -> Path:
        runtime_path = self.models_dir / "hand_landmarker.task"
        if runtime_path.exists():
            return runtime_path
        return self.bundled_models_dir / "hand_landmarker.task"

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.model_versions_dir.mkdir(parents=True, exist_ok=True)
        # On serverless runtimes (e.g. Vercel /tmp), seed writable SQLite DB from bundled repo copy
        bundled_db = self.bundled_data_dir / "signspeak.db"
        if _is_vercel_runtime() and not self.db_path.exists() and bundled_db.exists() and self.db_path != bundled_db:
            import shutil
            shutil.copy2(bundled_db, self.db_path)
