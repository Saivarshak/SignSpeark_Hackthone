/**
 * PC-side WebRTC Wireless Mobile Camera receiver.
 * Handles pairing session creation, QR display metadata, dual WebSocket / HTTP polling
 * signaling, adaptive ICE reconnection, freeze detection, and clean track teardown.
 */

export class RemoteMobileCameraClient {
  constructor({ onState, onStream, onStreamEnded }) {
    this.onState = onState || (() => {});
    this.onStream = onStream || (() => {});
    this.onStreamEnded = onStreamEnded || (() => {});

    this.session = null;
    this.ws = null;
    this.pc = null;
    this.usePolling = false;
    this.pollTimer = null;
    this.lastSeq = 0;
    this.closed = false;
    this.remoteStream = null;
    this.freezeTimer = null;
    this.lastVideoTime = -1;
    this.stallTicks = 0;
  }

  async createSession() {
    this.disconnect({ notify: true });
    this.closed = false;

    const res = await fetch("/api/remote-camera/sessions", { method: "POST" });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(data.detail || "Failed to create mobile pairing session.");
    }
    this.session = data;
    this.lastSeq = 0;
    this.emitState("waiting", "Waiting for mobile connection");
    this._connectSignaling();
    return data;
  }

  emitState(code, label, extra = {}) {
    this.onState({ code, label, session: this.session, ...extra });
  }

  async _sendSignal(type, payload = {}) {
    if (!this.session) return;
    if (this.ws && this.ws.readyState === WebSocket.OPEN && !this.usePolling) {
      this.ws.send(JSON.stringify({ type, payload }));
      return;
    }
    await fetch(`/api/remote-camera/sessions/${encodeURIComponent(this.session.session_id)}/signal`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        role: "pc",
        token: this.session.pc_token,
        type,
        payload,
      }),
    }).catch(() => {});
  }

  _stopPolling() {
    if (this.pollTimer) {
      clearInterval(this.pollTimer);
      this.pollTimer = null;
    }
  }

  _startPolling() {
    this._stopPolling();
    this.usePolling = true;
    this.pollTimer = setInterval(async () => {
      if (!this.session || this.closed) return;
      try {
        const res = await fetch(
          `/api/remote-camera/sessions/${encodeURIComponent(this.session.session_id)}/signal` +
          `?role=pc&token=${encodeURIComponent(this.session.pc_token)}&after=${this.lastSeq}`
        );
        if (!res.ok) return;
        const data = await res.json();
        if (data.status && data.status.state === "expired") {
          this.emitState("expired", "Pairing session expired");
          this._stopPolling();
          return;
        }
        const events = data.events || [];
        this.lastSeq = data.latest_seq || this.lastSeq;
        for (const ev of events) {
          await this._handleSignal(ev.type, ev.payload);
        }
      } catch (_e) {}
    }, 650);
  }

  _connectSignaling() {
    if (!this.session || this.closed) return;
    const proto = location.protocol === "https:" ? "wss:" : "ws:";
    const wsUrl =
      `${proto}//${location.host}/ws/remote-camera/${encodeURIComponent(this.session.session_id)}` +
      `?role=pc&token=${encodeURIComponent(this.session.pc_token)}`;

    try {
      this.ws = new WebSocket(wsUrl);
    } catch (_e) {
      this._startPolling();
      return;
    }

    let opened = false;
    const fallbackTimer = setTimeout(() => {
      if (!opened && !this.closed) {
        try { this.ws.close(); } catch (_e) {}
        this._startPolling();
      }
    }, 2200);

    this.ws.onopen = () => {
      opened = true;
      clearTimeout(fallbackTimer);
      this.usePolling = false;
      this._stopPolling();
    };

    this.ws.onmessage = async (event) => {
      try {
        const msg = JSON.parse(event.data);
        await this._handleSignal(msg.type, msg.payload);
      } catch (_e) {}
    };

    this.ws.onclose = (ev) => {
      clearTimeout(fallbackTimer);
      if (this.closed) return;
      if (ev.code === 4404) {
        this.emitState("expired", "Pairing session expired");
        return;
      }
      if (!this.usePolling) this._startPolling();
    };

    this.ws.onerror = () => {
      if (!opened && !this.closed) {
        clearTimeout(fallbackTimer);
        this._startPolling();
      }
    };
  }

  _createPeerConnection() {
    if (this.pc) {
      try { this.pc.close(); } catch (_e) {}
      this.pc = null;
    }
    const iceServers = (this.session && this.session.ice_servers) || [
      { urls: ["stun:stun.l.google.com:19302", "stun:stun1.l.google.com:19302"] },
    ];
    this.pc = new RTCPeerConnection({ iceServers });

    this.pc.onicecandidate = (ev) => {
      if (ev.candidate) this._sendSignal("ice", ev.candidate.toJSON());
    };

    this.pc.ontrack = (ev) => {
      const stream = (ev.streams && ev.streams[0]) || new MediaStream([ev.track]);
      this.remoteStream = stream;
      this.emitState("streaming", "Receiving live video");
      this.onStream(stream);
    };

    this.pc.onconnectionstatechange = () => {
      const st = this.pc ? this.pc.connectionState : "closed";
      if (st === "connected") {
        this.emitState("streaming", "Receiving live video");
      } else if (st === "disconnected") {
        this.emitState("interrupted", "Connection interrupted");
      } else if (st === "failed") {
        this.emitState("interrupted", "Connection interrupted", {
          error:
            "WebRTC peer connection failed. Ensure both devices are on the same Wi-Fi network " +
            "(guest Wi-Fi/firewalls can block peer-to-peer video). For cross-network use, configure a TURN relay.",
        });
      }
    };
    return this.pc;
  }

  async _handleSignal(type, payload) {
    if (type === "offer" && payload) {
      const conn = this._createPeerConnection();
      await conn.setRemoteDescription(new RTCSessionDescription(payload));
      const answer = await conn.createAnswer();
      await conn.setLocalDescription(answer);
      await this._sendSignal("answer", conn.localDescription.toJSON());
      this.emitState("paired", "Mobile connected");
    } else if (type === "ice" && this.pc && payload) {
      try {
        await this.pc.addIceCandidate(new RTCIceCandidate(payload));
      } catch (_e) {}
    } else if (type === "status" && payload && payload.state) {
      const map = {
        waiting: "Waiting for mobile connection",
        paired: "Mobile connected",
        permission_required: "Camera permission required",
        streaming: "Receiving live video",
        interrupted: "Connection interrupted",
        disconnected: "Mobile disconnected",
        expired: "Pairing session expired",
      };
      const code = payload.state;
      this.emitState(code, map[code] || code);
      if (code === "disconnected") {
        this._teardownMedia();
        this.onStreamEnded("disconnected");
      }
    } else if (type === "disconnect") {
      this._teardownMedia();
      this.emitState("disconnected", "Mobile disconnected");
      this.onStreamEnded("disconnected");
    }
  }

  startFreezeWatchdog(videoEl) {
    this.stopFreezeWatchdog();
    this.lastVideoTime = -1;
    this.stallTicks = 0;
    this.freezeTimer = setInterval(() => {
      if (!this.remoteStream || !videoEl) return;
      if (videoEl.readyState >= 2) {
        if (videoEl.currentTime === this.lastVideoTime) {
          this.stallTicks += 1;
          if (this.stallTicks >= 3) {
            this.emitState("interrupted", "Connection interrupted");
          }
        } else {
          if (this.stallTicks >= 3) {
            this.emitState("streaming", "Receiving live video");
          }
          this.stallTicks = 0;
          this.lastVideoTime = videoEl.currentTime;
        }
      }
    }, 1200);
  }

  stopFreezeWatchdog() {
    if (this.freezeTimer) {
      clearInterval(this.freezeTimer);
      this.freezeTimer = null;
    }
  }

  async retryConnection() {
    if (!this.session) return this.createSession();
    this.emitState("paired", "Mobile connected");
    await this._sendSignal("retry", {});
  }

  _teardownMedia() {
    this.stopFreezeWatchdog();
    if (this.pc) {
      try { this.pc.close(); } catch (_e) {}
      this.pc = null;
    }
    if (this.remoteStream) {
      this.remoteStream.getTracks().forEach((t) => t.stop());
      this.remoteStream = null;
    }
  }

  disconnect({ notify = true } = {}) {
    this.closed = true;
    this._stopPolling();
    this._teardownMedia();

    const old = this.session;
    const oldWs = this.ws;
    this.ws = null;
    this.session = null;

    if (notify && old) {
      if (oldWs && oldWs.readyState === WebSocket.OPEN) {
        try { oldWs.send(JSON.stringify({ type: "disconnect", payload: { by: "pc" } })); } catch (_e) {}
      }
      fetch(`/api/remote-camera/sessions/${encodeURIComponent(old.session_id)}?token=${encodeURIComponent(old.pc_token)}`, {
        method: "DELETE",
      }).catch(() => {});
    }
    if (oldWs) {
      try { oldWs.close(); } catch (_e) {}
    }
  }
}
