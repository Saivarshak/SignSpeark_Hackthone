"""Temporary WebRTC pairing session & signaling manager for Wireless Mobile Camera.

Privacy & Security:
  - No camera video frames are ever transmitted to, logged by, or stored on this server.
  - Only temporary WebRTC signaling messages (SDP offers/answers, ICE candidates, status)
    and unpredictable short-lived pairing tokens are held in memory (with optional
    SQLite metadata cleanup handled automatically by TTL expiration).
  - Each pairing session permits ONE PC viewer and ONE paired mobile sender.
  - Supports instant WebSocket signaling on persistent ASGI servers (local uvicorn, etc.)
    AND REST HTTP polling fallback for serverless environments (e.g., Vercel).
"""

from __future__ import annotations

import asyncio
import secrets
import threading
import time
from dataclasses import dataclass, field
from typing import Any

from fastapi import WebSocket

PAIRING_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"  # Excludes ambiguous 0/O/1/I
DEFAULT_TTL_SECONDS = 15 * 60  # 15 minutes
MAX_SIGNAL_HISTORY = 120


def _gen_pairing_code(length: int = 6) -> str:
    return "".join(secrets.choice(PAIRING_ALPHABET) for _ in range(length))


@dataclass
class RemoteSession:
    session_id: str
    pairing_code: str
    pc_token: str
    mobile_token: str
    created_at: float
    expires_at: float
    mobile_claimed: bool = False
    state: str = "waiting"  # waiting | paired | permission_required | streaming | interrupted | disconnected | expired
    last_activity: float = field(default_factory=time.time)
    next_seq: int = 1
    # Pending signals per recipient role: list of {"seq", "from", "type", "payload", "ts"}
    pc_inbox: list[dict[str, Any]] = field(default_factory=list)
    mobile_inbox: list[dict[str, Any]] = field(default_factory=list)
    pc_ws: WebSocket | None = None
    mobile_ws: WebSocket | None = None

    @property
    def is_expired(self) -> bool:
        return time.time() >= self.expires_at

    def touch(self) -> None:
        self.last_activity = time.time()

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
            "pc_connected": self.pc_ws is not None,
            "mobile_connected": self.mobile_ws is not None,
            "created_at": self.created_at,
            "expires_at": self.expires_at,
            "remaining_seconds": max(0, int(self.expires_at - time.time())),
        }


class RemoteCameraManager:
    """Thread-safe pairing session store & WebSocket/REST signaling relay."""

    def __init__(self, *, ttl_seconds: int = DEFAULT_TTL_SECONDS) -> None:
        self.ttl_seconds = max(60, int(ttl_seconds))
        self._lock = threading.RLock()
        self._sessions: dict[str, RemoteSession] = {}
        self._code_index: dict[str, str] = {}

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
                expires_at=now + self.ttl_seconds,
            )
            self._sessions[sid] = sess
            self._code_index[code] = sid
            return sess

    def get_session(self, session_id: str) -> RemoteSession | None:
        with self._lock:
            self._prune_expired()
            return self._sessions.get(session_id)

    def lookup_by_code(self, code: str) -> RemoteSession | None:
        clean = (code or "").strip().upper().replace("-", "").replace(" ", "")
        with self._lock:
            self._prune_expired()
            sid = self._code_index.get(clean)
            return self._sessions.get(sid) if sid else None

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

    def claim_mobile(self, sess: RemoteSession, token: str, *, allow_reconnect: bool = True) -> dict[str, Any]:
        with self._lock:
            if sess.is_expired:
                sess.state = "expired"
                raise ValueError("expired")
            if not self.verify_token(sess, "mobile", token):
                raise PermissionError("invalid_token")
            if sess.mobile_claimed and not allow_reconnect and sess.mobile_ws is not None:
                raise RuntimeError("already_paired")
            sess.mobile_claimed = True
            if sess.state in ("waiting", "disconnected", "interrupted"):
                sess.state = "paired"
            sess.push_signal("pc", "mobile", "status", {"state": sess.state, "mobile_claimed": True})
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
            if msg_type == "status" and isinstance(payload, dict):
                new_state = str(payload.get("state") or "").strip()
                if new_state in (
                    "waiting",
                    "paired",
                    "permission_required",
                    "streaming",
                    "interrupted",
                    "disconnected",
                ):
                    sess.state = new_state
            elif msg_type == "disconnect":
                sess.state = "disconnected"
                if sender_role == "mobile":
                    sess.mobile_claimed = False
            target_role = "mobile" if sender_role == "pc" else "pc"
            return sess.push_signal(target_role, sender_role, msg_type, payload)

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
            inbox = sess.pc_inbox if role == "pc" else sess.mobile_inbox
            events = [e for e in inbox if e["seq"] > after_seq]
            latest = max((e["seq"] for e in events), default=after_seq)
            return {
                "status": sess.to_public_status(role),
                "events": events,
                "latest_seq": latest,
            }

    async def attach_ws(self, sess: RemoteSession, role: str, ws: WebSocket) -> None:
        with self._lock:
            if role == "pc":
                sess.pc_ws = ws
            else:
                sess.mobile_ws = ws
                sess.mobile_claimed = True
                if sess.state in ("waiting", "disconnected", "interrupted"):
                    sess.state = "paired"
            sess.touch()

        # Notify peer immediately over WebSocket if connected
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
                if sess.state in ("paired", "streaming", "permission_required"):
                    sess.state = "disconnected"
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
                if new_state in (
                    "waiting",
                    "paired",
                    "permission_required",
                    "streaming",
                    "interrupted",
                    "disconnected",
                ):
                    sess.state = new_state
            elif msg_type == "disconnect":
                sess.state = "disconnected"
                if sender_role == "mobile":
                    sess.mobile_claimed = False
            target_role = "mobile" if sender_role == "pc" else "pc"
            ev = sess.push_signal(target_role, sender_role, msg_type, payload)
            peer_ws = sess.mobile_ws if sender_role == "pc" else sess.pc_ws

        if peer_ws is not None:
            try:
                await peer_ws.send_json(ev)
            except Exception:
                pass

    def close_session(self, session_id: str, token: str) -> dict[str, Any]:
        with self._lock:
            sess = self._sessions.get(session_id)
            if sess is None:
                raise KeyError("Session not found.")
            role = self.verify_any_token(sess, token)
            if role is None:
                raise PermissionError("invalid_token")
            sess.state = "disconnected"
            sess.push_signal("mobile" if role == "pc" else "pc", role, "disconnect", {"by": role})
            peer_ws = sess.mobile_ws if role == "pc" else sess.pc_ws
            self._sessions.pop(session_id, None)
            if self._code_index.get(sess.pairing_code) == session_id:
                self._code_index.pop(sess.pairing_code, None)

        if peer_ws is not None:
            try:
                asyncio.create_task(peer_ws.send_json({"from": role, "type": "disconnect", "payload": {"by": role}}))
            except RuntimeError:
                pass
        return {"closed": True, "session_id": session_id, "closed_by": role}
