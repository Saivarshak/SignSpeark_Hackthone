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

const PC_SESSION_STORAGE_KEY = "signspeak_remote_pc_session_v1";

const STATE_LABELS = {
  waiting: "Waiting for Mobile",
  paired: "Paired",
  connecting: "Connecting",
  permission_required: "Connecting",
  streaming: "Live",
  switching_camera: "Switching Camera",
  reconnecting: "Reconnecting",
  interrupted: "Reconnecting",
  stopped_by_user: "Disconnected",
  disconnected: "Disconnected",
  unpaired: "Disconnected",
  expired: "Disconnected",
};

export class RemoteMobileCameraClient {
  constructor({ onState, onStream, onVideoReady, onStreamEnded }) {
    this.onState = onState || (() => {});
    this.onStream = onStream || (() => {});
    this.onVideoReady = onVideoReady || (() => {});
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
    this.videoReadyTimer = null;
    this.offerInFlight = false;
    this.retryAttempts = 0;
    this.transportType = ""; // "relay" (TURN) | "srflx" (STUN) | "host" (LAN)
    this.lastSeq = 0;
    this.closed = false;
    this.stoppedByUser = false;
    this.remoteStream = null;
    this.boundVideoEl = null;
    this.videoEventCleanup = null;
    this.currentFacing = null;
    this.hasDecodedFrame = false;
    this.freezeTimer = null;
    this.lastVideoTime = -1;
    this.stallTicks = 0;
    this.noFrameTicks = 0;
    this._onlineHandler = () => {
      if (!this.closed && !this.stoppedByUser && this.session) {
        this.emitState("reconnecting", STATE_LABELS.reconnecting);
        this.retryConnection();
      }
    };
    window.addEventListener("online", this._onlineHandler);
    if (navigator.connection && typeof navigator.connection.addEventListener === "function") {
      navigator.connection.addEventListener("change", this._onlineHandler);
    }
  }

  _persistSession(sess) {
    try {
      if (sess) sessionStorage.setItem(PC_SESSION_STORAGE_KEY, JSON.stringify(sess));
      else sessionStorage.removeItem(PC_SESSION_STORAGE_KEY);
    } catch (_e) {}
  }

  _loadPersistedSession() {
    try {
      const raw = sessionStorage.getItem(PC_SESSION_STORAGE_KEY);
      return raw ? JSON.parse(raw) : null;
    } catch (_e) {
      return null;
    }
  }

  async refreshIceServers() {
    if (!this.session) return;
    try {
      const res = await fetch(
        `/api/remote-camera/sessions/${encodeURIComponent(this.session.session_id)}/ice-servers` +
        `?token=${encodeURIComponent(this.session.pc_token)}`
      );
      if (!res.ok) return;
      const data = await res.json();
      if (Array.isArray(data.ice_servers) && data.ice_servers.length > 0) {
        this.session.ice_servers = data.ice_servers;
        this.session.turn_configured = Boolean(data.turn_configured);
        this.session.turn_mode = data.turn_mode || "none";
      }
    } catch (_e) {}
  }

  async resumeSession() {
    const saved = this._loadPersistedSession();
    if (!saved || !saved.session_id || !saved.pc_token) return null;
    try {
      const res = await fetch(
        `/api/remote-camera/sessions/${encodeURIComponent(saved.session_id)}/status` +
        `?role=pc&token=${encodeURIComponent(saved.pc_token)}`
      );
      if (!res.ok) {
        this._persistSession(null);
        return null;
      }
      const st = await res.json();
      if (!st || st.state === "expired" || st.state === "disconnected") {
        this._persistSession(null);
        return null;
      }
      this.closed = false;
      this.stoppedByUser = false;
      this.session = { ...saved, status: st };
      this.lastSeq = 0;
      await this.refreshIceServers();
      this._startHeartbeat();
      this._connectSignaling();
      if (st.mobile_claimed) {
        this.emitState("reconnecting", STATE_LABELS.reconnecting);
        await this._sendSignal("retry", { reason: "pc_refresh", iceRestart: true });
      } else {
        this.emitState("waiting", STATE_LABELS.waiting);
      }
      return this.session;
    } catch (_e) {
      return null;
    }
  }

  async detectTransportPath() {
    if (!this.pc || typeof this.pc.getStats !== "function") return "";
    try {
      const stats = await this.pc.getStats();
      let selected = null;
      stats.forEach((r) => {
        if (r.type === "transport" && r.selectedCandidatePairId) {
          selected = stats.get(r.selectedCandidatePairId) || null;
        }
      });
      if (!selected) {
        stats.forEach((r) => {
          if (r.type === "candidate-pair" && r.state === "succeeded" && r.nominated) {
            selected = r;
          }
        });
      }
      if (selected && selected.localCandidateId) {
        const local = stats.get(selected.localCandidateId);
        const remote = selected.remoteCandidateId ? stats.get(selected.remoteCandidateId) : null;
        const types = [local && local.candidateType, remote && remote.candidateType];
        if (types.includes("relay")) this.transportType = "relay";
        else if (types.includes("srflx") || types.includes("prflx")) this.transportType = "srflx";
        else if (types.includes("host")) this.transportType = "host";
      }
    } catch (_e) {}
    return this.transportType;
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
    this._persistSession(data);
    this.retryAttempts = 0;
    this.transportType = "";
    this.lastSeq = 0;
    this.emitState("waiting", STATE_LABELS.waiting);
    this._startHeartbeat();
    this._connectSignaling();
    return data;
  }

  emitState(code, label, extra = {}) {
    this.onState({
      code,
      label: label || STATE_LABELS[code] || code,
      session: this.session,
      transportType: this.transportType,
      ...extra,
    });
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
    this.retryAttempts += 1;
    const base = Math.min(15000, 1000 * Math.pow(2, Math.min(this.retryAttempts - 1, 4)));
    const jitter = Math.floor(Math.random() * 400);
    this.autoRetryTimer = setTimeout(() => {
      this.autoRetryTimer = null;
      if (this.closed || this.stoppedByUser || !this.session) return;
      if (this._isPeerLive() && this._isVideoReady()) return;
      this.retryConnection();
    }, base + jitter);
  }

  _isVideoReady(videoEl = this.boundVideoEl) {
    return Boolean(videoEl && videoEl.readyState >= 2 && videoEl.videoWidth > 0 && videoEl.videoHeight > 0);
  }

  _clearVideoReadyTimer() {
    if (this.videoReadyTimer) {
      clearTimeout(this.videoReadyTimer);
      this.videoReadyTimer = null;
    }
  }

  _startVideoReadyTimer() {
    this._clearVideoReadyTimer();
    this.videoReadyTimer = setTimeout(async () => {
      if (this.closed || this.stoppedByUser || !this.remoteStream) return;
      if (this._isVideoReady()) return;

      let detail = "Paired with your phone, but live video frames have not arrived yet.";
      if (this.pc && typeof this.pc.getStats === "function") {
        try {
          const stats = await this.pc.getStats();
          let bytesReceived = 0;
          stats.forEach((r) => {
            if (r.type === "inbound-rtp" && r.kind === "video") {
              bytesReceived = Math.max(bytesReceived, Number(r.bytesReceived) || 0);
            }
          });
          if (bytesReceived === 0) {
            detail =
              "No video packets received from the phone (ICE: " +
              (this.pc.iceConnectionState || "unknown") +
              "). Direct peer-to-peer may be blocked across these networks — configure TURN relay credentials (TURN_URLS / TURN_SHARED_SECRET) on the server for guaranteed cross-network streaming.";
          } else {
            detail = "Video packets are arriving, but the browser has not decoded the first frame yet. Retrying playback…";
          }
        } catch (_e) {}
      }
      if (this.boundVideoEl && this.boundVideoEl.srcObject === this.remoteStream) {
        this.boundVideoEl.play().catch(() => {});
      }
      this.emitState("reconnecting", STATE_LABELS.reconnecting, { error: detail, facing: this.currentFacing });
      this._scheduleAutoRetry();
    }, 9000);
  }

  attachVideoElement(videoEl) {
    if (this.videoEventCleanup) {
      this.videoEventCleanup();
      this.videoEventCleanup = null;
    }
    this.boundVideoEl = videoEl;
    if (!videoEl) return;

    const markLiveIfReady = async () => {
      if (this.closed || this.stoppedByUser) return;
      if (this._isVideoReady(videoEl)) {
        this.hasDecodedFrame = true;
        this.retryAttempts = 0;
        this.noFrameTicks = 0;
        this.stallTicks = 0;
        this._clearVideoReadyTimer();
        if (this.autoRetryTimer) { clearTimeout(this.autoRetryTimer); this.autoRetryTimer = null; }
        await this.detectTransportPath();
        this.emitState("streaming", STATE_LABELS.streaming, { facing: this.currentFacing });
        this.onVideoReady(videoEl, this.remoteStream, this.currentFacing);
      }
    };
    const ensurePlay = () => {
      if (this.closed || this.stoppedByUser) return;
      videoEl.play().then(markLiveIfReady).catch(() => {});
      markLiveIfReady();
    };

    const listeners = [
      ["loadedmetadata", ensurePlay],
      ["loadeddata", markLiveIfReady],
      ["canplay", ensurePlay],
      ["playing", markLiveIfReady],
      ["resize", markLiveIfReady],
    ];
    for (const [evName, fn] of listeners) {
      videoEl.addEventListener(evName, fn);
    }

    const track = this.remoteStream && this.remoteStream.getVideoTracks()[0];
    if (track) {
      track.onunmute = ensurePlay;
      track.onended = () => {
        if (!this.closed && !this.stoppedByUser) {
          this.emitState("reconnecting", STATE_LABELS.reconnecting, { facing: this.currentFacing });
          this._scheduleAutoRetry();
        }
      };
    }

    this.videoEventCleanup = () => {
      for (const [evName, fn] of listeners) {
        videoEl.removeEventListener(evName, fn);
      }
      if (track) {
        track.onunmute = null;
        track.onended = null;
      }
    };

    ensurePlay();
    this._startVideoReadyTimer();
  }

  _createPeerConnection() {
    if (this.pc) {
      try { this.pc.onconnectionstatechange = null; this.pc.oniceconnectionstatechange = null; this.pc.onicecandidate = null; this.pc.close(); } catch (_e) {}
      this.pc = null;
    }
    this.pendingIceCandidates = [];
    this.hasDecodedFrame = false;
    this.noFrameTicks = 0;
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
      // Do NOT falsely claim "Live" here — `ontrack` fires BEFORE ICE connects or frames decode!
      this.emitState("connecting", STATE_LABELS.connecting, { facing: this.currentFacing });
      this.onStream(stream);
      this._startVideoReadyTimer();
    };

    const syncCombinedState = () => {
      if (!this.pc) return;
      const cs = this.pc.connectionState;
      const ice = this.pc.iceConnectionState;
      if (cs === "connected" || ice === "connected" || ice === "completed") {
        if (this.usePolling && this.pollIntervalMs !== 2500) this._startPolling(2500);
        if (this._isVideoReady()) {
          if (this.autoRetryTimer) { clearTimeout(this.autoRetryTimer); this.autoRetryTimer = null; }
          this._clearVideoReadyTimer();
          this.emitState("streaming", STATE_LABELS.streaming, { facing: this.currentFacing });
        } else {
          // ICE succeeded — wait for the first decoded video frame before showing "Live"
          this.emitState("connecting", STATE_LABELS.connecting, { facing: this.currentFacing });
          this._startVideoReadyTimer();
        }
        return;
      }
      if (cs === "failed" || ice === "failed") {
        if (!this.stoppedByUser) {
          if (this.usePolling && this.pollIntervalMs !== 700) this._startPolling(700);
          this.emitState("reconnecting", STATE_LABELS.reconnecting, {
            error: "WebRTC connection failed across these networks — retrying automatically. For strict NAT/4G/5G firewalls, configure a TURN relay on the server.",
            facing: this.currentFacing,
          });
          this._scheduleAutoRetry();
        }
        return;
      }
      if (cs === "disconnected" || ice === "disconnected") {
        if (!this.stoppedByUser) {
          if (this.usePolling && this.pollIntervalMs !== 700) this._startPolling(700);
          this.emitState("reconnecting", STATE_LABELS.reconnecting, { facing: this.currentFacing });
          this._scheduleAutoRetry();
        }
        return;
      }
      if ((cs === "connecting" || ice === "checking") && !this.stoppedByUser) {
        this.emitState("connecting", STATE_LABELS.connecting, { facing: this.currentFacing });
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
        await this.refreshIceServers();
        const conn = this._createPeerConnection();
        await conn.setRemoteDescription(new RTCSessionDescription(payload));
        await this._flushPendingIceCandidates();
        const answer = await conn.createAnswer();
        await conn.setLocalDescription(answer);
        await this._sendSignal("answer", conn.localDescription.toJSON());
        this.emitState("connecting", STATE_LABELS.connecting, { facing: this.currentFacing });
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
      if (payload.facing === "user" || payload.facing === "environment") {
        this.currentFacing = payload.facing;
      }
      if (code === "switching_camera") {
        // NEVER tear down video or recognizer during camera switch!
        this.stallTicks = 0;
        this.noFrameTicks = 0;
        this.emitState("switching_camera", STATE_LABELS.switching_camera, { facing: this.currentFacing });
        return;
      }
      if (code === "streaming") {
        if (this._isVideoReady()) {
          this.emitState("streaming", STATE_LABELS.streaming, { facing: this.currentFacing });
        } else {
          this.emitState("connecting", STATE_LABELS.connecting, { facing: this.currentFacing });
        }
        return;
      }
      if (code === "stopped_by_user") {
        this.stoppedByUser = true;
        this._teardownMedia();
        this.emitState("stopped_by_user", STATE_LABELS.stopped_by_user);
        this.onStreamEnded("stopped_by_user");
        return;
      }
      if (code === "reconnecting" || code === "interrupted") {
        if (!this.stoppedByUser) this.emitState("reconnecting", STATE_LABELS.reconnecting, { facing: this.currentFacing });
        return;
      }
      if (code === "disconnected") {
        this._teardownMedia();
        this.emitState("unpaired", STATE_LABELS.unpaired);
        this.onStreamEnded("disconnected");
        return;
      }
      this.emitState(code, STATE_LABELS[code] || code, { facing: this.currentFacing });
    } else if (type === "stop_stream") {
      this.stoppedByUser = true;
      this._teardownMedia();
      this.emitState("stopped_by_user", STATE_LABELS.stopped_by_user);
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
    this.noFrameTicks = 0;
    this.freezeTimer = setInterval(() => {
      if (!this.remoteStream || !videoEl || this.stoppedByUser) return;
      if (videoEl.readyState >= 2 && videoEl.videoWidth > 0) {
        this.noFrameTicks = 0;
        if (videoEl.currentTime === this.lastVideoTime) {
          this.stallTicks += 1;
          if (this.stallTicks >= 4) {
            this.emitState("reconnecting", STATE_LABELS.reconnecting, { facing: this.currentFacing });
            this._scheduleAutoRetry();
          }
        } else {
          if (this.stallTicks >= 4 || !this.hasDecodedFrame) {
            this.hasDecodedFrame = true;
            this.emitState("streaming", STATE_LABELS.streaming, { facing: this.currentFacing });
          }
          this.stallTicks = 0;
          this.lastVideoTime = videoEl.currentTime;
        }
      } else {
        // Track attached but NO decoded frame yet — do not silently sit in a black box!
        this.noFrameTicks += 1;
        if (this.noFrameTicks >= 6) {
          this.noFrameTicks = 0;
          this.emitState("reconnecting", STATE_LABELS.reconnecting, {
            error: "Waiting for live video frames from mobile phone. Check phone camera permission and TURN relay configuration if on different networks.",
            facing: this.currentFacing,
          });
          this._scheduleAutoRetry();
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
    await this.refreshIceServers();
    this.emitState("reconnecting", STATE_LABELS.reconnecting);
    await this._sendSignal("retry", { iceRestart: true });
  }

  _teardownMedia() {
    this.stopFreezeWatchdog();
    this._clearVideoReadyTimer();
    if (this.videoEventCleanup) {
      this.videoEventCleanup();
      this.videoEventCleanup = null;
    }
    this.hasDecodedFrame = false;
    this.noFrameTicks = 0;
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
    this._persistSession(null);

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
