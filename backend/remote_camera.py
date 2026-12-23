"""Temporary WebRTC pairing session & signaling manager for Wireless Mobile Camera.

Security & Serverless Design:
  - Separate lifetimes:
      * Pairing code TTL (`PAIRING_CODE_TTL_SEC`, default 15 min) — unclaimed codes
        expire quickly so old codes cannot be reused or guessed.
      * Active session lease (`ttl_seconds`, default 24 h rolling) — once paired,
        heartbeats renew the lease so live cameras do NOT disconnect while in use.
  - Shared Redis storage (Upstash Redis REST) when `UPSTASH_REDIS_REST_URL` and
    `UPSTASH_REDIS_REST_TOKEN` are set. Uses atomic Redis lists (`RPUSH`/`LRANGE`)
    for signaling so concurrent PC/mobile writes never overwrite each other.
  - Zero extra Python dependencies (uses stdlib `urllib.request`).
  - No camera video frames are ever transmitted to, logged by, or stored here.
"""

from __future__ import annotations

import asyncio
import json
import secrets
import threading
import time
import urllib.request
from dataclasses import dataclass, field
from typing import Any

from fastapi import WebSocket

PAIRING_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"  # Excludes ambiguous 0/O/1/I
DEFAULT_CODE_TTL_SECONDS = 15 * 60          # Unclaimed pairing code expires in 15 min
DEFAULT_TTL_SECONDS = 24 * 60 * 60          # Active session lease: 24 h, renewed on activity
MAX_SIGNAL_HISTORY = 120
VALID_SESSION_STATES = (
    "waiting",
    "paired",
    "permission_required",
    "streaming",
    "switching_camera",
    "reconnecting",
    "interrupted",
    "stopped_by_user",
    "disconnected",
)


def _gen_pairing_code(length: int = 6) -> str:
    return "".join(secrets.choice(PAIRING_ALPHABET) for _ in range(length))


@dataclass
class RemoteSession:
    session_id: str
    pairing_code: str
    pc_token: str
    mobile_token: str
    created_at: float
    code_expires_at: float
    expires_at: float
    mobile_claimed: bool = False
    state: str = "waiting"
    last_activity: float = field(default_factory=time.time)
    next_seq: int = 1
    pc_inbox: list[dict[str, Any]] = field(default_factory=list)
    mobile_inbox: list[dict[str, Any]] = field(default_factory=list)
    pc_ws: WebSocket | None = None
    mobile_ws: WebSocket | None = None

    @property
    def is_expired(self) -> bool:
        return time.time() >= self.expires_at

    @property
    def is_code_expired(self) -> bool:
        return (not self.mobile_claimed) and (time.time() >= self.code_expires_at)

    def touch(self, ttl_seconds: int | None = None) -> None:
        now = time.time()
        self.last_activity = now
        if ttl_seconds and not self.is_expired:
            self.expires_at = max(self.expires_at, now + ttl_seconds)

    def push_signal(self, target_role: str, sender_role: str, msg_type: str, payload: Any) -> dict[str, Any]:
        ev = {
            "seq": self.next_seq,
            "from": sender_role,
            "type": msg_type,
            "payload": payload,
            "ts": round(time.time(), 3),
        }
        self.next_seq += 1
        inbox = self.pc_inbox if target_role == "pc" else self.mobile_inbox
        inbox.append(ev)
        if len(inbox) > MAX_SIGNAL_HISTORY:
            del inbox[: len(inbox) - MAX_SIGNAL_HISTORY]
        self.touch()
        return ev

    def to_public_status(self, role: str) -> dict[str, Any]:
        effective_state = "expired" if self.is_expired else self.state
        return {
            "session_id": self.session_id,
            "pairing_code": self.pairing_code,
            "role": role,
            "state": effective_state,
            "mobile_claimed": self.mobile_claimed,
            "code_expired": self.is_code_expired,
            "pc_connected": self.pc_ws is not None,
            "mobile_connected": self.mobile_ws is not None,
            "created_at": self.created_at,
            "code_expires_at": self.code_expires_at,
            "expires_at": self.expires_at,
            "remaining_seconds": max(0, int(self.expires_at - time.time())),
        }


class RemoteStoreError(RuntimeError):
    """Raised when the shared Redis session store is temporarily unreachable."""


class _UpstashRedisClient:
    """Zero-dependency HTTP REST client for Upstash Redis (atomic signaling lists)."""

    def __init__(self, base_url: str, token: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.token = token

    def _cmd(self, *args: Any) -> Any:
        req = urllib.request.Request(
            self.base_url,
            data=json.dumps([str(a) for a in args]).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.token}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            raise RemoteStoreError(f"Shared Redis store request failed: {exc}") from exc
        if "error" in data and data["error"]:
            raise RemoteStoreError(f"Shared Redis error: {data['error']}")
        return data.get("result")

    def get_json(self, key: str) -> dict[str, Any] | None:
        raw = self._cmd("GET", key)
        return json.loads(raw) if raw else None

    def set_json(self, key: str, value: dict[str, Any], ttl_sec: int) -> None:
        self._cmd("SET", key, json.dumps(value), "EX", max(60, int(ttl_sec)))

    def get_str(self, key: str) -> str | None:
        raw = self._cmd("GET", key)
        return str(raw) if raw else None

    def set_str(self, key: str, value: str, ttl_sec: int) -> None:
        self._cmd("SET", key, value, "EX", max(60, int(ttl_sec)))

    def push_list_item(self, key: str, item: dict[str, Any], ttl_sec: int, max_len: int = MAX_SIGNAL_HISTORY) -> int:
        seq = int(self._cmd("RPUSH", key, json.dumps(item)))
        if seq > max_len:
            self._cmd("LTRIM", key, -max_len, -1)
        self._cmd("EXPIRE", key, max(60, int(ttl_sec)))
        return seq

    def read_list_after(self, key: str, after_seq: int) -> tuple[list[dict[str, Any]], int]:
        total = int(self._cmd("LLEN", key) or 0)
        if total == 0:
            return [], after_seq
        raw_items = self._cmd("LRANGE", key, 0, -1) or []
        events: list[dict[str, Any]] = []
        latest = after_seq
        for raw in raw_items:
            try:
                ev = json.loads(raw)
                seq = int(ev.get("seq", 0))
                if seq > after_seq:
                    events.append(ev)
                    if seq > latest:
                        latest = seq
            except Exception:
                continue
        return events, latest

    def incr(self, key: str, ttl_sec: int) -> int:
        val = int(self._cmd("INCR", key))
        self._cmd("EXPIRE", key, max(60, int(ttl_sec)))
        return val

    def delete(self, *keys: str) -> None:
        if keys:
            self._cmd("DEL", *keys)


class RemoteCameraManager:
    """Thread-safe pairing session store & WebSocket/REST signaling relay."""

    def __init__(
        self,
        *,
        ttl_seconds: int = DEFAULT_TTL_SECONDS,
        code_ttl_seconds: int = DEFAULT_CODE_TTL_SECONDS,
        redis_rest_url: str = "",
        redis_rest_token: str = "",
    ) -> None:
        self.ttl_seconds = max(300, int(ttl_seconds))
        self.code_ttl_seconds = max(120, int(code_ttl_seconds))
        self._lock = threading.RLock()
        self._sessions: dict[str, RemoteSession] = {}
        self._code_index: dict[str, str] = {}
        self._redis: _UpstashRedisClient | None = (
            _UpstashRedisClient(redis_rest_url, redis_rest_token)
            if redis_rest_url.strip() and redis_rest_token.strip()
            else None
        )

    @property
    def shared_store_enabled(self) -> bool:
        return self._redis is not None

    def _meta_dict(self, s: RemoteSession) -> dict[str, Any]:
        return {
            "session_id": s.session_id,
            "pairing_code": s.pairing_code,
            "pc_token": s.pc_token,
            "mobile_token": s.mobile_token,
            "created_at": s.created_at,
            "code_expires_at": s.code_expires_at,
            "expires_at": s.expires_at,
            "mobile_claimed": s.mobile_claimed,
            "state": s.state,
            "last_activity": s.last_activity,
        }

    def _from_meta_dict(self, d: dict[str, Any]) -> RemoteSession:
        created = float(d["created_at"])
        return RemoteSession(
            session_id=d["session_id"],
            pairing_code=d["pairing_code"],
            pc_token=d["pc_token"],
            mobile_token=d["mobile_token"],
            created_at=created,
            code_expires_at=float(d.get("code_expires_at", created + self.code_ttl_seconds)),
            expires_at=float(d["expires_at"]),
            mobile_claimed=bool(d.get("mobile_claimed", False)),
            state=str(d.get("state", "waiting")),
            last_activity=float(d.get("last_activity", created)),
        )

    def _save_meta_remote(self, sess: RemoteSession, *, save_code_index: bool = False) -> None:
        if not self._redis:
            return
        ttl = max(60, int(sess.expires_at - time.time()))
        self._redis.set_json(f"ss:rc:s:{sess.session_id}", self._meta_dict(sess), ttl)
        if save_code_index and not sess.mobile_claimed:
            code_ttl = max(60, int(sess.code_expires_at - time.time()))
            self._redis.set_str(f"ss:rc:c:{sess.pairing_code}", sess.session_id, code_ttl)

    def _prune_expired(self) -> None:
        now = time.time()
        expired_ids = [sid for sid, s in self._sessions.items() if now >= s.expires_at]
        for sid in expired_ids:
            sess = self._sessions.pop(sid, None)
            if sess and self._code_index.get(sess.pairing_code) == sid:
                self._code_index.pop(sess.pairing_code, None)

    def create_session(self) -> RemoteSession:
        with self._lock:
            self._prune_expired()
            sid = secrets.token_urlsafe(12)
            code = _gen_pairing_code(6)
            while code in self._code_index:
                code = _gen_pairing_code(6)
            now = time.time()
            sess = RemoteSession(
                session_id=sid,
                pairing_code=code,
                pc_token=secrets.token_urlsafe(18),
                mobile_token=secrets.token_urlsafe(18),
                created_at=now,
                code_expires_at=now + self.code_ttl_seconds,
                expires_at=now + self.ttl_seconds,
            )
            self._sessions[sid] = sess
            self._code_index[code] = sid
            self._save_meta_remote(sess, save_code_index=True)
            return sess

    def get_session(self, session_id: str) -> RemoteSession | None:
        if self._redis:
            raw = self._redis.get_json(f"ss:rc:s:{session_id}")
            if not raw:
                return None
            sess = self._from_meta_dict(raw)
            return None if sess.is_expired else sess
        with self._lock:
            self._prune_expired()
            return self._sessions.get(session_id)

    def lookup_by_code(self, code: str) -> RemoteSession | None:
        clean = (code or "").strip().upper().replace("-", "").replace(" ", "")
        if self._redis:
            sid = self._redis.get_str(f"ss:rc:c:{clean}")
            if not sid:
                return None
            sess = self.get_session(sid)
            return None if (sess is None or sess.is_code_expired) else sess
        with self._lock:
            self._prune_expired()
            sid = self._code_index.get(clean)
            sess = self._sessions.get(sid) if sid else None
            return None if (sess is None or sess.is_code_expired) else sess

    def verify_token(self, sess: RemoteSession, role: str, token: str) -> bool:
        if not token:
            return False
        if role == "pc":
            return secrets.compare_digest(sess.pc_token, token)
        if role == "mobile":
            return secrets.compare_digest(sess.mobile_token, token)
        return False

    def verify_any_token(self, sess: RemoteSession, token: str) -> str | None:
        if not token:
            return None
        if secrets.compare_digest(sess.pc_token, token):
            return "pc"
        if secrets.compare_digest(sess.mobile_token, token):
            return "mobile"
        return None

    def _emit_event(self, sess: RemoteSession, target_role: str, sender_role: str, msg_type: str, payload: Any) -> dict[str, Any]:
        if self._redis:
            ttl = max(60, int(sess.expires_at - time.time()))
            seq = self._redis.incr(f"ss:rc:seq:{sess.session_id}", ttl)
            ev = {
                "seq": seq,
                "from": sender_role,
                "type": msg_type,
                "payload": payload,
                "ts": round(time.time(), 3),
            }
            self._redis.push_list_item(f"ss:rc:q:{sess.session_id}:{target_role}", ev, ttl)
            return ev
        return sess.push_signal(target_role, sender_role, msg_type, payload)

    def claim_mobile(self, sess: RemoteSession, token: str, *, allow_reconnect: bool = True) -> dict[str, Any]:
        with self._lock:
            if sess.is_expired:
                sess.state = "expired"
                raise ValueError("expired")
            if not self.verify_token(sess, "mobile", token):
                raise PermissionError("invalid_token")
            if sess.is_code_expired:
                raise ValueError("code_expired")
            if sess.mobile_claimed and not allow_reconnect and sess.mobile_ws is not None:
                raise RuntimeError("already_paired")
            sess.mobile_claimed = True
            sess.touch(self.ttl_seconds)
            if sess.state in ("waiting", "disconnected", "interrupted", "reconnecting"):
                sess.state = "paired"
            # Revoke the short 6-char pairing code once claimed so strangers cannot hijack
            # an active session; the paired phone keeps its secret mobile_token for reconnects.
            if self._code_index.get(sess.pairing_code) == sess.session_id:
                self._code_index.pop(sess.pairing_code, None)
            if self._redis:
                self._redis.delete(f"ss:rc:c:{sess.pairing_code}")
            self._save_meta_remote(sess, save_code_index=False)
            self._emit_event(sess, "pc", "mobile", "status", {"state": sess.state, "mobile_claimed": True})
            return sess.to_public_status("mobile")

    def post_signal(
        self,
        sess: RemoteSession,
        sender_role: str,
        token: str,
        msg_type: str,
        payload: Any,
    ) -> dict[str, Any]:
        with self._lock:
            if sess.is_expired:
                sess.state = "expired"
                raise ValueError("expired")
            if not self.verify_token(sess, sender_role, token):
                raise PermissionError("invalid_token")
            state_changed = False
            if msg_type == "status" and isinstance(payload, dict):
                new_state = str(payload.get("state") or "").strip()
                if new_state in VALID_SESSION_STATES:
                    sess.state = new_state
                    state_changed = True
            elif msg_type == "stop_stream":
                sess.state = "stopped_by_user"
                state_changed = True
            elif msg_type == "disconnect":
                sess.state = "disconnected"
                if sender_role == "mobile":
                    sess.mobile_claimed = False
                state_changed = True
            prev_activity = sess.last_activity
            sess.touch(self.ttl_seconds)
            if state_changed or (sess.last_activity - prev_activity) >= 60:
                self._save_meta_remote(sess, save_code_index=False)
            target_role = "mobile" if sender_role == "pc" else "pc"
            return self._emit_event(sess, target_role, sender_role, msg_type, payload)

    def poll_signals(
        self,
        sess: RemoteSession,
        role: str,
        token: str,
        after_seq: int = 0,
    ) -> dict[str, Any]:
        with self._lock:
            if sess.is_expired:
                sess.state = "expired"
                return {"status": sess.to_public_status(role), "events": [], "latest_seq": after_seq}
            if not self.verify_token(sess, role, token):
                raise PermissionError("invalid_token")
            if self._redis:
                events, latest = self._redis.read_list_after(f"ss:rc:q:{sess.session_id}:{role}", after_seq)
                return {
                    "status": sess.to_public_status(role),
                    "events": events,
                    "latest_seq": latest,
                    "shared_store_enabled": True,
                }
            inbox = sess.pc_inbox if role == "pc" else sess.mobile_inbox
            events = [e for e in inbox if e["seq"] > after_seq]
            latest = max((e["seq"] for e in events), default=after_seq)
            return {
                "status": sess.to_public_status(role),
                "events": events,
                "latest_seq": latest,
                "shared_store_enabled": False,
            }

    def keepalive(self, sess: RemoteSession, role: str, token: str) -> dict[str, Any]:
        with self._lock:
            if sess.is_expired:
                sess.state = "expired"
                raise ValueError("expired")
            if not self.verify_token(sess, role, token):
                raise PermissionError("invalid_token")
            sess.touch(self.ttl_seconds)
            self._save_meta_remote(sess, save_code_index=False)
            return sess.to_public_status(role)

    async def attach_ws(self, sess: RemoteSession, role: str, ws: WebSocket) -> None:
        with self._lock:
            if role == "pc":
                sess.pc_ws = ws
            else:
                sess.mobile_ws = ws
                sess.mobile_claimed = True
                if sess.state in ("waiting", "disconnected", "interrupted", "reconnecting"):
                    sess.state = "paired"
            sess.touch(self.ttl_seconds)

        peer_ws = sess.mobile_ws if role == "pc" else sess.pc_ws
        if peer_ws is not None:
            try:
                await peer_ws.send_json(
                    {
                        "from": role,
                        "type": "status",
                        "payload": {"state": sess.state, "peer_connected": True},
                    }
                )
            except Exception:
                pass

    async def detach_ws(self, sess: RemoteSession, role: str, ws: WebSocket) -> None:
        peer_ws = None
        with self._lock:
            if role == "pc" and sess.pc_ws is ws:
                sess.pc_ws = None
            elif role == "mobile" and sess.mobile_ws is ws:
                sess.mobile_ws = None
                if sess.state in ("paired", "streaming", "switching_camera", "permission_required"):
                    sess.state = "reconnecting"
                peer_ws = sess.pc_ws
        if peer_ws is not None:
            try:
                await peer_ws.send_json(
                    {
                        "from": "mobile",
                        "type": "status",
                        "payload": {"state": sess.state, "peer_connected": False},
                    }
                )
            except Exception:
                pass

    async def forward_ws_message(self, sess: RemoteSession, sender_role: str, msg: dict[str, Any]) -> None:
        msg_type = str(msg.get("type") or "")
        payload = msg.get("payload")
        if msg_type == "ping":
            own_ws = sess.pc_ws if sender_role == "pc" else sess.mobile_ws
            if own_ws is not None:
                await own_ws.send_json({"from": "server", "type": "pong", "payload": {}})
            return

        with self._lock:
            if msg_type == "status" and isinstance(payload, dict):
                new_state = str(payload.get("state") or "").strip()
                if new_state in VALID_SESSION_STATES:
                    sess.state = new_state
            elif msg_type == "stop_stream":
                sess.state = "stopped_by_user"
            elif msg_type == "disconnect":
                sess.state = "disconnected"
                if sender_role == "mobile":
                    sess.mobile_claimed = False
            sess.touch(self.ttl_seconds)
            target_role = "mobile" if sender_role == "pc" else "pc"
            ev = sess.push_signal(target_role, sender_role, msg_type, payload)
            peer_ws = sess.mobile_ws if sender_role == "pc" else sess.pc_ws

        if peer_ws is not None:
            try:
                await peer_ws.send_json(ev)
            except Exception:
                pass

    def close_session(self, session_id: str, token: str) -> dict[str, Any]:
        sess = self.get_session(session_id)
        if sess is None:
            raise KeyError("Session not found.")
        with self._lock:
            role = self.verify_any_token(sess, token)
            if role is None:
                raise PermissionError("invalid_token")
            sess.state = "disconnected"
            self._emit_event(sess, "mobile" if role == "pc" else "pc", role, "disconnect", {"by": role})
            peer_ws = sess.mobile_ws if role == "pc" else sess.pc_ws
            self._sessions.pop(session_id, None)
            if self._code_index.get(sess.pairing_code) == session_id:
                self._code_index.pop(sess.pairing_code, None)
            if self._redis:
                self._redis.delete(
                    f"ss:rc:s:{session_id}",
                    f"ss:rc:c:{sess.pairing_code}",
                    f"ss:rc:q:{session_id}:pc",
                    f"ss:rc:q:{session_id}:mobile",
                    f"ss:rc:seq:{session_id}",
                )

        if peer_ws is not None:
            try:
                asyncio.create_task(peer_ws.send_json({"from": role, "type": "disconnect", "payload": {"by": role}}))
            except RuntimeError:
                pass
        return {"closed": True, "session_id": session_id, "closed_by": role}
