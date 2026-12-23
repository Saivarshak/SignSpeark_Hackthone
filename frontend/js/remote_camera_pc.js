/**
 * PC-side WebRTC Wireless Mobile Camera receiver.
 *
 * Key guarantees:
 *  - Pairing session stays active until the user explicitly clicks Unpair Device.
 *  - `stopStreaming()` pauses video WITHOUT destroying the pairing session.
 *  - Front/back camera switches happen seamlessly via `replaceTrack()` without
 *    tearing down the `<video>` element, MediaPipe detector, or translated text.
 *  - Keep-alive heartbeat + automatic reconnection on transient network blips
 *    or `online` events, guarded by `stoppedByUser`.
 *  - Supports instant WebSocket signaling + automatic HTTP polling fallback (Vercel).
 */

const STATE_LABELS = {
  waiting: "Waiting for mobile connection",
  paired: "Connecting",
  permission_required: "Camera permission required",
  streaming: "Connected",
  switching_camera: "Switching camera",
  reconnecting: "Reconnecting",
  interrupted: "Reconnecting",
  stopped_by_user: "Stopped by User",
  disconnected: "Connection failed",
  unpaired: "Unpaired",
  expired: "Unpaired",
};

export class RemoteMobileCameraClient {
  constructor({ onState, onStream, onStreamEnded }) {
    this.onState = onState || (() => {});
    this.onStream = onStream || (() => {});
    this.onStreamEnded = onStreamEnded || (() => {});

    this.session = null;
    this.ws = null;
    this.pc = null;
    this.pendingIceCandidates = [];
    this.usePolling = false;
    this.pollTimer = null;
    this.pollInFlight = false;
    this.pollIntervalMs = 700;
    this.heartbeatTimer = null;
    this.autoRetryTimer = null;
    this.offerInFlight = false;
    this.lastSeq = 0;
    this.closed = false;
    this.stoppedByUser = false;
    this.remoteStream = null;
    this.freezeTimer = null;
    this.lastVideoTime = -1;
    this.stallTicks = 0;
    this._onlineHandler = () => {
      if (!this.closed && !this.stoppedByUser && this.session) {
        this.emitState("reconnecting", "Reconnecting");
        this.retryConnection();
      }
    };
    window.addEventListener("online", this._onlineHandler);
  }

  async createSession() {
    this.disconnect({ notify: true });
    this.closed = false;
    this.stoppedByUser = false;

    const res = await fetch("/api/remote-camera/sessions", { method: "POST" });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(data.detail || "Failed to create mobile pairing session.");
    }
    this.session = data;
    this.lastSeq = 0;
    this.emitState("waiting", STATE_LABELS.waiting);
    this._startHeartbeat();
    this._connectSignaling();
    return data;
  }

  emitState(code, label, extra = {}) {
    this.onState({ code, label: label || STATE_LABELS[code] || code, session: this.session, ...extra });
  }

  async _sendSignal(type, payload = {}) {
    if (!this.session) return;
    if (this.ws && this.ws.readyState === WebSocket.OPEN && !this.usePolling) {
      try {
        this.ws.send(JSON.stringify({ type, payload }));
        return;
      } catch (_e) {
        // Fall through to HTTP POST signaling if socket closed mid-send
      }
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

  _stopHeartbeat() {
    if (this.heartbeatTimer) { clearInterval(this.heartbeatTimer); this.heartbeatTimer = null; }
  }

  _startHeartbeat() {
    this._stopHeartbeat();
    this.heartbeatTimer = setInterval(async () => {
      if (!this.session || this.closed) return;
      await fetch(
        `/api/remote-camera/sessions/${encodeURIComponent(this.session.session_id)}/keepalive` +
        `?role=pc&token=${encodeURIComponent(this.session.pc_token)}`,
        { method: "POST" }
      ).catch(() => {});
    }, 15000);
  }

  _stopPolling() {
    if (this.pollTimer) { clearInterval(this.pollTimer); this.pollTimer = null; }
  }

  _isPeerLive() {
    if (!this.pc) return false;
    const cs = this.pc.connectionState;
    const ice = this.pc.iceConnectionState;
    return cs === "connected" || ice === "connected" || ice === "completed";
  }

  _isPeerConnectingOrLive() {
    if (!this.pc) return false;
    return this._isPeerLive() || this.pc.connectionState === "connecting" || this.pc.iceConnectionState === "checking";
  }

  _startPolling(intervalMs = 700) {
    this._stopPolling();
    this.usePolling = true;
    this.pollIntervalMs = intervalMs;
    this.pollTimer = setInterval(async () => {
      if (!this.session || this.closed || this.pollInFlight) return;
      this.pollInFlight = true;
      try {
        const res = await fetch(
          `/api/remote-camera/sessions/${encodeURIComponent(this.session.session_id)}/signal` +
          `?role=pc&token=${encodeURIComponent(this.session.pc_token)}&after=${this.lastSeq}`
        );
        if (!res.ok) return;
        const data = await res.json();
        const serverShared = Boolean(data.shared_store_enabled || (this.session && this.session.shared_store_enabled));
        if (data.status && data.status.state === "expired") {
          // NEVER kill an active live WebRTC P2P stream because a cold Vercel container
          // without Redis returned `expired`!
          if (this._isPeerConnectingOrLive() || !serverShared) {
            return;
          }
          this.emitState("unpaired", STATE_LABELS.unpaired);
          this._stopPolling();
          return;
        }
        const events = data.events || [];
        this.lastSeq = Math.max(this.lastSeq, Number(data.latest_seq) || 0);
        for (const ev of events) {
          await this._handleSignal(ev.type, ev.payload);
        }
      } catch (_e) {
      } finally {
        this.pollInFlight = false;
      }
    }, this.pollIntervalMs);
  }

  _connectSignaling() {
    if (!this.session || this.closed) return;
    // Vercel serverless functions do not support persistent WebSockets — go straight to polling
    if (this.session.vercel_serverless) {
      this._startPolling(this.pc && this.pc.connectionState === "connected" ? 2500 : 700);
      return;
    }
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
        this.emitState("disconnected", "Disconnected");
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

  _scheduleAutoRetry() {
    if (this.closed || this.stoppedByUser || !this.session || this.autoRetryTimer) return;
    this.autoRetryTimer = setTimeout(() => {
      this.autoRetryTimer = null;
      if (this.closed || this.stoppedByUser || !this.session) return;
      if (this.pc && this.pc.connectionState === "connected") return;
      this.retryConnection();
    }, 2800);
  }

  _createPeerConnection() {
    if (this.pc) {
      try { this.pc.onconnectionstatechange = null; this.pc.oniceconnectionstatechange = null; this.pc.onicecandidate = null; this.pc.close(); } catch (_e) {}
      this.pc = null;
    }
    this.pendingIceCandidates = [];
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
      this.stoppedByUser = false;
      this.emitState("streaming", "Connected");
      this.onStream(stream);
    };

    const syncCombinedState = () => {
      if (!this.pc) return;
      const cs = this.pc.connectionState;
      const ice = this.pc.iceConnectionState;
      if (cs === "connected" || ice === "connected" || ice === "completed") {
        if (this.autoRetryTimer) { clearTimeout(this.autoRetryTimer); this.autoRetryTimer = null; }
        if (this.usePolling && this.pollIntervalMs !== 2500) this._startPolling(2500);
        this.emitState("streaming", "Connected");
        return;
      }
      if (cs === "failed" || ice === "failed") {
        if (!this.stoppedByUser) {
          if (this.usePolling && this.pollIntervalMs !== 700) this._startPolling(700);
          this.emitState("reconnecting", "Connection failed", {
            error: "WebRTC stream failed — retrying automatically. Ensure both devices share Wi-Fi (or TURN relay).",
          });
          this._scheduleAutoRetry();
        }
        return;
      }
      if (cs === "disconnected" || ice === "disconnected") {
        if (!this.stoppedByUser) {
          if (this.usePolling && this.pollIntervalMs !== 700) this._startPolling(700);
          this.emitState("reconnecting", "Reconnecting");
          this._scheduleAutoRetry();
        }
        return;
      }
      if ((cs === "connecting" || ice === "checking") && !this.stoppedByUser) {
        this.emitState("paired", "Connecting");
      }
    };

    this.pc.onconnectionstatechange = syncCombinedState;
    this.pc.oniceconnectionstatechange = syncCombinedState;
    return this.pc;
  }

  async _flushPendingIceCandidates() {
    if (!this.pc || !this.pc.remoteDescription || this.pendingIceCandidates.length === 0) return;
    const queued = this.pendingIceCandidates.splice(0, this.pendingIceCandidates.length);
    for (const cand of queued) {
      try { await this.pc.addIceCandidate(new RTCIceCandidate(cand)); } catch (_e) {}
    }
  }

  async _handleSignal(type, payload) {
    if (type === "offer" && payload) {
      if (this.offerInFlight) return;
      this.offerInFlight = true;
      try {
        this.stoppedByUser = false;
        const conn = this._createPeerConnection();
        await conn.setRemoteDescription(new RTCSessionDescription(payload));
        await this._flushPendingIceCandidates();
        const answer = await conn.createAnswer();
        await conn.setLocalDescription(answer);
        await this._sendSignal("answer", conn.localDescription.toJSON());
        this.emitState("paired", "Connecting");
      } finally {
        this.offerInFlight = false;
      }
    } else if (type === "ice" && payload) {
      if (!this.pc || !this.pc.remoteDescription) {
        this.pendingIceCandidates.push(payload);
        if (this.pendingIceCandidates.length > 60) this.pendingIceCandidates.shift();
        return;
      }
      try {
        await this.pc.addIceCandidate(new RTCIceCandidate(payload));
      } catch (_e) {}
    } else if (type === "status" && payload && payload.state) {
      const code = payload.state;
      if (code === "switching_camera") {
        // NEVER tear down video or recognizer during camera switch!
        this.stallTicks = 0;
        this.emitState("switching_camera", "Switching Camera", { facing: payload.facing });
        return;
      }
      if (code === "stopped_by_user") {
        this.stoppedByUser = true;
        this._teardownMedia();
        this.emitState("stopped_by_user", "Stopped by User");
        this.onStreamEnded("stopped_by_user");
        return;
      }
      if (code === "reconnecting" || code === "interrupted") {
        if (!this.stoppedByUser) this.emitState("reconnecting", "Reconnecting");
        return;
      }
      if (code === "disconnected") {
        this._teardownMedia();
        this.emitState("unpaired", STATE_LABELS.unpaired);
        this.onStreamEnded("disconnected");
        return;
      }
      this.emitState(code, STATE_LABELS[code] || code, { facing: payload.facing });
    } else if (type === "stop_stream") {
      this.stoppedByUser = true;
      this._teardownMedia();
      this.emitState("stopped_by_user", "Stopped by User");
      this.onStreamEnded("stopped_by_user");
    } else if (type === "disconnect") {
      this._teardownMedia();
      this.emitState("unpaired", STATE_LABELS.unpaired);
      this.onStreamEnded("disconnected");
    }
  }

  startFreezeWatchdog(videoEl) {
    this.stopFreezeWatchdog();
    this.lastVideoTime = -1;
    this.stallTicks = 0;
    this.freezeTimer = setInterval(() => {
      if (!this.remoteStream || !videoEl || this.stoppedByUser) return;
      if (videoEl.readyState >= 2) {
        if (videoEl.currentTime === this.lastVideoTime) {
          this.stallTicks += 1;
          if (this.stallTicks >= 4) {
            this.emitState("reconnecting", "Reconnecting");
            this._scheduleAutoRetry();
          }
        } else {
          if (this.stallTicks >= 4) {
            this.emitState("streaming", "Connected");
          }
          this.stallTicks = 0;
          this.lastVideoTime = videoEl.currentTime;
        }
      }
    }, 1500);
  }

  stopFreezeWatchdog() {
    if (this.freezeTimer) { clearInterval(this.freezeTimer); this.freezeTimer = null; }
  }

  async switchMobileCamera() {
    if (!this.session || this.closed) return;
    this.stallTicks = 0;
    this.emitState("switching_camera", STATE_LABELS.switching_camera);
    await this._sendSignal("switch_camera", { by: "pc" });
  }

  async stopStreamOnly() {
    // Pause/stop streaming cleanly while KEEPING the mobile device paired!
    this.stoppedByUser = true;
    if (this.autoRetryTimer) { clearTimeout(this.autoRetryTimer); this.autoRetryTimer = null; }
    this._teardownMedia();
    await this._sendSignal("stop_stream", { by: "pc" });
    this.emitState("stopped_by_user", "Stopped by User");
  }

  async retryConnection() {
    if (!this.session) return this.createSession();
    this.stoppedByUser = false;
    this.emitState("reconnecting", "Reconnecting");
    await this._sendSignal("retry", {});
  }

  _teardownMedia() {
    this.stopFreezeWatchdog();
    this.pendingIceCandidates = [];
    if (this.pc) {
      try { this.pc.onconnectionstatechange = null; this.pc.oniceconnectionstatechange = null; this.pc.onicecandidate = null; this.pc.close(); } catch (_e) {}
      this.pc = null;
    }
    if (this.remoteStream) {
      this.remoteStream.getTracks().forEach((t) => t.stop());
      this.remoteStream = null;
    }
  }

  disconnect({ notify = true } = {}) {
    this.closed = true;
    this.stoppedByUser = true;
    if (this.autoRetryTimer) { clearTimeout(this.autoRetryTimer); this.autoRetryTimer = null; }
    this._stopHeartbeat();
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
