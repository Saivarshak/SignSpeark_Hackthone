/**
 * SignSpeak Mobile Wireless Camera (WebRTC video-only sender).
 *
 * Key guarantees:
 *  - Seamless front/back camera switching via RTCRtpSender.replaceTrack()
 *    WITHOUT closing the WebRTC connection or unpairing the device.
 *  - Releases previous camera track cleanly (clearing `onended` first so
 *    Android/iOS hardware release never triggers a fake disconnect).
 *  - Screen Wake Lock API keeps mobile screen awake while streaming.
 *  - Rolling keep-alive heartbeat + automatic reconnection on network drops
 *    or Wi-Fi <-> 4G/5G handoffs (`online` / `connection.change`), with
 *    exponential backoff and fresh temporary TURN credential renewal.
 *  - Instant WebSocket signaling with automatic HTTP polling fallback (Vercel).
 */

const $ = (id) => document.getElementById(id);

let sessionId = "";
let mobileToken = "";
let pairingCode = "";
let iceServers = [{ urls: ["stun:stun.l.google.com:19302", "stun:stun1.l.google.com:19302"] }];

let ws = null;
let usePolling = false;
let pollTimer = null;
let pollInFlight = false;
let pollIntervalMs = 700;
let heartbeatTimer = null;
let reconnectTimer = null;
let statsTimer = null;
let lastSeq = 0;
let isVercelServerless = false;
let sharedStoreEnabled = false;
let offerInFlight = false;

let pc = null;
let activeVideoSender = null;
let pendingIceCandidates = [];
let localStream = null;
let facingMode = "environment"; // Prefer rear camera initially
let cameraActive = false;
let switchingCamera = false;
let stoppedByUser = false;
let unpairedByUser = false;
let wakeLock = null;
let reconnectAttempts = 0;

function showErr(msg) {
  const box = $("mob-error-box");
  if (!msg) { box.classList.add("hidden"); return; }
  box.textContent = msg;
  box.classList.remove("hidden");
}

function showInfo(msg) {
  const box = $("mob-info-box");
  if (!msg) { box.classList.add("hidden"); return; }
  box.textContent = msg;
  box.classList.remove("hidden");
}

function setBadges(connText, connCls, pairText, rtcText) {
  if (connText) {
    $("mob-conn-badge").textContent = connText;
    $("mob-conn-badge").className = `badge ${connCls || "badge-neutral"}`;
  }
  if (pairText) $("mob-pair-status").textContent = pairText;
  if (rtcText) $("mob-rtc-status").textContent = rtcText;
}

async function apiJson(url, opts = {}) {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json", ...(opts.headers || {}) },
    ...opts,
  });
  const data = await res.json().catch(() => ({}));
  return { ok: res.ok, status: res.status, data };
}

function checkSecureContext() {
  const isLocal = location.hostname === "localhost" || location.hostname === "127.0.0.1";
  if (!window.isSecureContext && !isLocal) {
    $("mob-https-warn").classList.remove("hidden");
  }
}

async function acquireWakeLock() {
  if (!("wakeLock" in navigator) || document.hidden || wakeLock) return;
  try {
    wakeLock = await navigator.wakeLock.request("screen");
    wakeLock.addEventListener("release", () => {
      wakeLock = null;
    });
  } catch (_e) {
    wakeLock = null;
  }
}

async function releaseWakeLock() {
  if (!wakeLock) return;
  try { await wakeLock.release(); } catch (_e) {}
  wakeLock = null;
}

async function sendSignal(type, payload = {}) {
  if (!sessionId || !mobileToken || unpairedByUser) return;
  if (ws && ws.readyState === WebSocket.OPEN && !usePolling) {
    try {
      ws.send(JSON.stringify({ type, payload }));
      return;
    } catch (_e) {
      // Fall through to HTTP POST signaling if socket closed mid-send
    }
  }
  await apiJson(`/api/remote-camera/sessions/${encodeURIComponent(sessionId)}/signal`, {
    method: "POST",
    body: JSON.stringify({ role: "mobile", token: mobileToken, type, payload }),
  }).catch(() => {});
}

function stopHeartbeat() {
  if (heartbeatTimer) { clearInterval(heartbeatTimer); heartbeatTimer = null; }
}

function startHeartbeat() {
  stopHeartbeat();
  heartbeatTimer = setInterval(async () => {
    if (!sessionId || !mobileToken || unpairedByUser) return;
    await apiJson(
      `/api/remote-camera/sessions/${encodeURIComponent(sessionId)}/keepalive?role=mobile&token=${encodeURIComponent(mobileToken)}`,
      { method: "POST" }
    ).catch(() => {});
  }, 15000);
}

function stopPolling() {
  if (pollTimer) { clearInterval(pollTimer); pollTimer = null; }
}

function isPeerLive() {
  if (!pc) return false;
  const cs = pc.connectionState;
  const ice = pc.iceConnectionState;
  return cs === "connected" || ice === "connected" || ice === "completed";
}

function isPeerConnectingOrLive() {
  if (!pc) return false;
  const cs = pc.connectionState;
  const ice = pc.iceConnectionState;
  return isPeerLive() || cs === "connecting" || ice === "checking";
}

function startPolling(intervalMs = 700) {
  stopPolling();
  usePolling = true;
  pollIntervalMs = intervalMs;
  pollTimer = setInterval(async () => {
    if (!sessionId || !mobileToken || unpairedByUser || pollInFlight) return;
    pollInFlight = true;
    try {
      const res = await apiJson(
        `/api/remote-camera/sessions/${encodeURIComponent(sessionId)}/signal?role=mobile&token=${encodeURIComponent(mobileToken)}&after=${lastSeq}`
      ).catch(() => ({ ok: false, data: {} }));
      if (!res.ok) return;
      const serverShared = Boolean(res.data.shared_store_enabled || sharedStoreEnabled);
      if (res.data.status && res.data.status.state === "expired") {
        // CRITICAL: On Vercel without shared Redis, a cold serverless container does NOT
        // mean the session expired — NEVER kill an active live WebRTC P2P stream!
        if (isPeerConnectingOrLive() || !serverShared) {
          return;
        }
        handleExpired();
        return;
      }
      const events = res.data.events || [];
      lastSeq = Math.max(lastSeq, Number(res.data.latest_seq) || 0);
      for (const ev of events) {
        await handleSignal(ev.type, ev.payload);
      }
    } finally {
      pollInFlight = false;
    }
  }, pollIntervalMs);
}

function connectSignaling() {
  if (unpairedByUser) return;
  // Vercel serverless functions do not support persistent WebSockets — go straight to polling
  if (isVercelServerless) {
    startPolling(cameraActive && pc && pc.connectionState === "connected" ? 2500 : 700);
    return;
  }
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  const wsUrl = `${proto}//${location.host}/ws/remote-camera/${encodeURIComponent(sessionId)}?role=mobile&token=${encodeURIComponent(mobileToken)}`;

  try {
    ws = new WebSocket(wsUrl);
  } catch (_e) {
    startPolling();
    return;
  }

  let opened = false;
  const fallbackTimer = setTimeout(() => {
    if (!opened) {
      try { ws.close(); } catch (_e) {}
      startPolling();
    }
  }, 2200);

  ws.onopen = () => {
    opened = true;
    clearTimeout(fallbackTimer);
    usePolling = false;
    stopPolling();
    if (!cameraActive && !stoppedByUser) {
      setBadges("Connected", "badge-indigo", "Paired to PC", "Tap Start Camera");
    }
  };

  ws.onmessage = async (event) => {
    try {
      const msg = JSON.parse(event.data);
      await handleSignal(msg.type, msg.payload);
    } catch (_err) {}
  };

  ws.onclose = (ev) => {
    clearTimeout(fallbackTimer);
    if (ev.code === 4404) {
      handleExpired();
      return;
    }
    if (ev.code === 4403) {
      showErr("Unauthorized pairing link. Scan a fresh QR code from your PC.");
      setBadges("Disconnected", "badge-danger", "Invalid token", "Blocked");
      return;
    }
    if (!unpairedByUser && !usePolling) {
      startPolling();
    }
  };

  ws.onerror = () => {
    if (!opened) {
      clearTimeout(fallbackTimer);
      startPolling();
    }
  };
}

function handleExpired() {
  stopStreaming({ userInitiated: false });
  stopPolling();
  stopHeartbeat();
  showErr("Pairing session expired or was unpaired. Scan a new QR code on your PC.");
  setBadges("Disconnected", "badge-danger", "Session ended", "Stopped");
}

function cancelAutoReconnect() {
  if (reconnectTimer) {
    clearTimeout(reconnectTimer);
    reconnectTimer = null;
  }
}

async function refreshIceServers() {
  if (!sessionId || !mobileToken || unpairedByUser) return;
  try {
    const res = await apiJson(
      `/api/remote-camera/sessions/${encodeURIComponent(sessionId)}/ice-servers?token=${encodeURIComponent(mobileToken)}`
    );
    if (res.ok && Array.isArray(res.data.ice_servers) && res.data.ice_servers.length > 0) {
      iceServers = res.data.ice_servers;
    }
  } catch (_e) {}
}

function scheduleAutoReconnect(reason = "connection dropped") {
  if (stoppedByUser || unpairedByUser || !cameraActive || !localStream || switchingCamera) return;
  if (reconnectTimer) return;
  reconnectAttempts += 1;
  // Exponential backoff: 1s -> 2s -> 4s -> 8s -> 15s cap (+ small jitter)
  const base = Math.min(15000, 1000 * Math.pow(2, Math.min(reconnectAttempts - 1, 4)));
  const delayMs = base + Math.floor(Math.random() * 400);
  setBadges("Reconnecting", "badge-warn", "Paired", `Reconnecting (${reason})…`);
  sendSignal("status", { state: "reconnecting" });

  reconnectTimer = setTimeout(async () => {
    reconnectTimer = null;
    if (stoppedByUser || unpairedByUser || !cameraActive || !localStream || switchingCamera) return;
    if (isPeerLive()) return;
    try {
      await refreshIceServers();
      await startOffer({ iceRestart: true });
    } catch (_err) {
      scheduleAutoReconnect("retry");
    }
  }, delayMs);
}

function createPeerConnection() {
  if (pc) {
    try { pc.onconnectionstatechange = null; pc.oniceconnectionstatechange = null; pc.onicecandidate = null; pc.close(); } catch (_e) {}
    pc = null;
    activeVideoSender = null;
  }
  pendingIceCandidates = [];
  pc = new RTCPeerConnection({ iceServers });

  pc.onicecandidate = (ev) => {
    if (ev.candidate) sendSignal("ice", ev.candidate.toJSON());
  };

  const syncCombinedState = () => {
    if (!pc) return;
    const cs = pc.connectionState;
    const ice = pc.iceConnectionState;
    if (cs === "connected" || ice === "connected" || ice === "completed") {
      cancelAutoReconnect();
      reconnectAttempts = 0;
      setBadges("Live", "badge-success", "Paired", "Live");
      sendSignal("status", { state: "streaming", facing: facingMode });
      showInfo("");
      showErr("");
      if (usePolling && pollIntervalMs !== 2500) startPolling(2500);
      startAdaptiveQualityMonitor();
      return;
    }
    if (cs === "failed" || ice === "failed") {
      if (!stoppedByUser && !unpairedByUser && !switchingCamera) {
        if (usePolling && pollIntervalMs !== 700) startPolling(700);
        setBadges("Reconnecting", "badge-danger", "Paired", "Retrying…");
        showErr("Connection failed across networks — retrying automatically. If direct P2P is blocked, configure a TURN relay on the server.");
        scheduleAutoReconnect("ICE failed");
      }
      return;
    }
    if (cs === "disconnected" || ice === "disconnected") {
      if (!stoppedByUser && !unpairedByUser && !switchingCamera) {
        if (usePolling && pollIntervalMs !== 700) startPolling(700);
        setBadges("Reconnecting", "badge-warn", "Paired", "Reconnecting…");
        scheduleAutoReconnect("network blip");
      }
      return;
    }
    if ((cs === "connecting" || ice === "checking") && !switchingCamera) {
      setBadges("Connecting", "badge-info", "Paired", "Connecting…");
    }
  };

  pc.onconnectionstatechange = syncCombinedState;
  pc.oniceconnectionstatechange = syncCombinedState;
  return pc;
}

async function flushPendingIceCandidates() {
  if (!pc || !pc.remoteDescription || pendingIceCandidates.length === 0) return;
  const queued = pendingIceCandidates.splice(0, pendingIceCandidates.length);
  for (const cand of queued) {
    try { await pc.addIceCandidate(new RTCIceCandidate(cand)); } catch (_e) {}
  }
}

async function applyAdaptiveVideoParams(sender) {
  if (!sender || !sender.getParameters || !sender.setParameters) return;
  try {
    const params = sender.getParameters();
    if (!params.encodings || params.encodings.length === 0) params.encodings = [{}];
    params.encodings[0].maxBitrate = 750_000;
    params.encodings[0].maxFramerate = 24;
    params.degradationPreference = "maintain-framerate";
    await sender.setParameters(params);
  } catch (_e) {}
}

function startAdaptiveQualityMonitor() {
  if (statsTimer) clearInterval(statsTimer);
  statsTimer = setInterval(async () => {
    if (!pc || !localStream || !isPeerLive()) return;
    try {
      const stats = await pc.getStats();
      stats.forEach((report) => {
        if (report.type === "outbound-rtp" && report.kind === "video") {
          const w = report.frameWidth || "";
          const h = report.frameHeight || "";
          const fps = report.framesPerSecond ? `${Math.round(report.framesPerSecond)} FPS` : "";
          if (w && h) $("mob-hud-res").textContent = `${w}×${h} ${fps}`.trim();
        }
      });
    } catch (_e) {}
  }, 1500);
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function openCameraStream(targetFacing, retryOnBusy = true) {
  const baseVideo = {
    width: { ideal: 640, max: 960 },
    height: { ideal: 480, max: 720 },
    frameRate: { ideal: 24, max: 30 },
  };
  // 1. Try exact facingMode first so Rear <-> Front reliably picks the requested lens
  try {
    return await navigator.mediaDevices.getUserMedia({
      video: { ...baseVideo, facingMode: { exact: targetFacing } },
      audio: false,
    });
  } catch (err) {
    // 1b. Android Chrome sometimes throws NotReadableError while releasing previous lens
    if (retryOnBusy && err.name === "NotReadableError") {
      await sleep(220);
      return openCameraStream(targetFacing, false);
    }
    // 2. Fallback: enumerate videoinput devices and match front/rear label
    if (navigator.mediaDevices.enumerateDevices) {
      try {
        const devs = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === "videoinput");
        const wantFront = targetFacing === "user";
        const match = devs.find((d) =>
          wantFront ? /front|user|selfie/i.test(d.label) : /back|rear|environment/i.test(d.label)
        );
        if (match && match.deviceId) {
          return await navigator.mediaDevices.getUserMedia({
            video: { ...baseVideo, deviceId: { exact: match.deviceId } },
            audio: false,
          });
        }
      } catch (_e2) {}
    }
    if (err.name === "OverconstrainedError" || err.name === "ConstraintNotSatisfiedError") {
      return await navigator.mediaDevices.getUserMedia({
        video: { ...baseVideo, facingMode: { ideal: targetFacing } },
        audio: false,
      });
    }
    throw err;
  }
}

function releaseLocalTracks() {
  if (!localStream) return;
  for (const t of localStream.getTracks()) {
    t.onended = null; // CRITICAL: never fire fake disconnect on intentional switch/stop!
    try { t.stop(); } catch (_e) {}
  }
  localStream = null;
}

function attachTrackEndedGuard(track) {
  if (!track) return;
  track.onended = () => {
    if (switchingCamera || stoppedByUser || unpairedByUser) return;
    // Unexpected OS camera revoke -> notify PC and wait for user/retry
    setBadges("Reconnecting", "badge-warn", "Paired", "Camera interrupted");
    sendSignal("status", { state: "reconnecting" });
  };
}

function updateLocalPreview(stream, isFront) {
  const video = $("mob-video");
  video.srcObject = stream;
  video.classList.remove("hidden");
  video.classList.toggle("mirrored", Boolean(isFront));
  video.play().catch(() => {});
  $("mob-placeholder").classList.add("hidden");
  $("mob-hud-status").textContent = isFront ? "Front Live" : "Rear Live";
  $("mob-facing-badge").textContent = isFront ? "Front" : "Rear";
}

async function ensureLiveLocalTrack() {
  const existing = localStream && localStream.getVideoTracks()[0];
  if (existing && existing.readyState === "live") return existing;
  releaseLocalTracks();
  const stream = await openCameraStream(facingMode);
  localStream = stream;
  const track = stream.getVideoTracks()[0];
  if (track) {
    updateLocalPreview(stream, facingMode === "user");
    attachTrackEndedGuard(track);
  }
  return track || null;
}

async function startOffer({ iceRestart = false } = {}) {
  if (stoppedByUser || unpairedByUser || offerInFlight) return;
  offerInFlight = true;
  try {
    const track = await ensureLiveLocalTrack();
    if (!track) return;
    await refreshIceServers();
    const conn = createPeerConnection();
    activeVideoSender = conn.addTrack(track, localStream);
    await applyAdaptiveVideoParams(activeVideoSender);
    const offer = await conn.createOffer({
      offerToReceiveVideo: false,
      offerToReceiveAudio: false,
      iceRestart: Boolean(iceRestart),
    });
    await conn.setLocalDescription(offer);
    await sendSignal("offer", conn.localDescription.toJSON());
    setBadges("Connecting", "badge-info", "Paired", "Connecting…");
  } finally {
    offerInFlight = false;
  }
}

async function startMobileCamera({ autoInitiated = false } = {}) {
  showErr("");
  showInfo("");
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    showErr("Camera API unavailable. Open this page over HTTPS.");
    return;
  }
  stoppedByUser = false;
  cancelAutoReconnect();

  sendSignal("status", { state: "connecting" });
  setBadges("Connecting", "badge-info", "Paired", "Opening camera…");

  let newStream = null;
  try {
    releaseLocalTracks();
    newStream = await openCameraStream(facingMode);
    localStream = newStream;
  } catch (err) {
    if (autoInitiated && (err.name === "NotAllowedError" || err.name === "PermissionDeniedError")) {
      setBadges("Paired", "badge-indigo", "Paired", "Tap Start Camera");
      showInfo("Paired to PC! Tap Start Camera below to grant camera permission and stream live video.");
      sendSignal("status", { state: "paired" });
      return;
    }
    let msg = `Could not start camera: ${err.message || err}`;
    if (err.name === "NotAllowedError" || err.name === "PermissionDeniedError") {
      msg = "Camera permission denied. Allow camera access in browser settings and tap Start Camera.";
    } else if (err.name === "NotFoundError") {
      msg = "No camera found on this device.";
    } else if (err.name === "NotReadableError") {
      msg = "Camera is in use by another app. Close other camera apps and retry.";
    }
    showErr(msg);
    setBadges("Paired", "badge-warn", "Paired", "Camera blocked");
    sendSignal("status", { state: "permission_required" });
    return;
  }

  cameraActive = true;
  $("btn-mob-start").disabled = true;
  $("btn-mob-stop").disabled = false;
  updateLocalPreview(localStream, facingMode === "user");
  attachTrackEndedGuard(localStream.getVideoTracks()[0]);
  await acquireWakeLock();
  await startOffer();
}

function stopStreaming({ userInitiated = true, notify = true } = {}) {
  cameraActive = false;
  switchingCamera = false;
  if (userInitiated) stoppedByUser = true;
  cancelAutoReconnect();
  if (statsTimer) { clearInterval(statsTimer); statsTimer = null; }
  if (pc) {
    try { pc.onconnectionstatechange = null; pc.oniceconnectionstatechange = null; pc.onicecandidate = null; pc.close(); } catch (_e) {}
    pc = null;
  }
  activeVideoSender = null;
  pendingIceCandidates = [];
  releaseLocalTracks();
  releaseWakeLock();

  const video = $("mob-video");
  video.srcObject = null;
  video.classList.add("hidden");
  $("mob-placeholder").classList.remove("hidden");
  $("mob-hud-status").textContent = "Camera off";
  $("mob-hud-res").textContent = "—";
  $("btn-mob-start").disabled = false;
  $("btn-mob-stop").disabled = true;

  if (userInitiated) {
    setBadges("Stopped by User", "badge-neutral", "Still paired", "Stopped by User");
    if (notify) sendSignal("stop_stream", { by: "mobile" });
  }
}

async function switchFacing() {
  if (switchingCamera) return;
  const prevFacing = facingMode;
  const nextFacing = facingMode === "environment" ? "user" : "environment";
  facingMode = nextFacing;
  $("mob-facing-badge").textContent = nextFacing === "environment" ? "Rear" : "Front";

  if (!cameraActive) return;

  switchingCamera = true;
  showErr("");
  setBadges("Switching Camera", "badge-info", "Paired", `Switching to ${nextFacing === "user" ? "front" : "rear"}…`);
  sendSignal("status", { state: "switching_camera", facing: nextFacing });

  try {
    // 1. Release previous camera track cleanly FIRST (Android/iOS often block opening both lenses at once)
    releaseLocalTracks();
    // Brief settle delay lets mobile camera HAL release the rear/front sensor reliably
    await sleep(140);

    // 2. Open the requested lens (video only)
    const newStream = await openCameraStream(nextFacing);
    localStream = newStream;
    const newTrack = newStream.getVideoTracks()[0];
    if (!newTrack) throw new Error("No video track returned by camera.");

    // 3. Update local mobile preview & track guard
    updateLocalPreview(newStream, nextFacing === "user");
    attachTrackEndedGuard(newTrack);

    // 4. Replace the outgoing WebRTC track IN-PLACE without closing peer or unpairing!
    if (newTrack.readyState !== "live") {
      throw new Error("New camera track is not live.");
    }
    if (pc && activeVideoSender && pc.connectionState !== "closed" && pc.connectionState !== "failed") {
      await activeVideoSender.replaceTrack(newTrack);
      await applyAdaptiveVideoParams(activeVideoSender);
      setBadges("Connected", "badge-success", "Paired", "Connected");
      sendSignal("status", { state: "streaming", facing: nextFacing });
    } else {
      await startOffer();
    }
  } catch (err) {
    facingMode = prevFacing;
    $("mob-facing-badge").textContent = prevFacing === "environment" ? "Rear" : "Front";
    showErr(`Could not switch camera: ${err.message || err}. Attempting to restore previous camera.`);
    try {
      const restore = await openCameraStream(prevFacing);
      localStream = restore;
      const rTrack = restore.getVideoTracks()[0];
      updateLocalPreview(restore, prevFacing === "user");
      attachTrackEndedGuard(rTrack);
      if (pc && activeVideoSender && pc.connectionState !== "closed") {
        await activeVideoSender.replaceTrack(rTrack);
      } else {
        await startOffer();
      }
      setBadges("Connected", "badge-success", "Paired", "Connected");
      sendSignal("status", { state: "streaming", facing: prevFacing });
    } catch (_e2) {
      setBadges("Disconnected", "badge-danger", "Paired", "Camera error");
      sendSignal("status", { state: "interrupted" });
    }
  } finally {
    switchingCamera = false;
  }
}

async function unpairDevice() {
  unpairedByUser = true;
  stopStreaming({ userInitiated: true });
  stopPolling();
  stopHeartbeat();
  if (sessionId && mobileToken) {
    await sendSignal("disconnect", { by: "mobile" });
    await fetch(`/api/remote-camera/sessions/${encodeURIComponent(sessionId)}?token=${encodeURIComponent(mobileToken)}`, {
      method: "DELETE",
    }).catch(() => {});
  }
  if (ws) { try { ws.close(); } catch (_e) {} ws = null; }
  try { window.history.replaceState(null, "", "/mobile"); } catch (_e) {}
  setBadges("Disconnected", "badge-neutral", "Unpaired", "Stopped by User");
  showInfo("Device unpaired and camera released.");
}

async function handleSignal(type, payload) {
  if (type === "answer" && pc && payload) {
    if (pc.signalingState !== "have-local-offer") return;
    try {
      await pc.setRemoteDescription(new RTCSessionDescription(payload));
      await flushPendingIceCandidates();
    } catch (_e) {
      scheduleAutoReconnect("SDP retry");
    }
  } else if (type === "ice" && payload) {
    if (!pc || !pc.remoteDescription) {
      pendingIceCandidates.push(payload);
      if (pendingIceCandidates.length > 60) pendingIceCandidates.shift();
      return;
    }
    try {
      await pc.addIceCandidate(new RTCIceCandidate(payload));
    } catch (_e) {}
  } else if (type === "switch_camera") {
    if (cameraActive && !stoppedByUser && !unpairedByUser) {
      await switchFacing();
    }
  } else if (type === "retry") {
    if (!stoppedByUser && !unpairedByUser && cameraActive) {
      await startOffer({ iceRestart: Boolean(payload && payload.iceRestart) });
    }
  } else if (type === "stop_stream") {
    stopStreaming({ userInitiated: true, notify: false });
    showInfo("Streaming stopped from PC. Tap Start Camera anytime to resume — still paired.");
  } else if (type === "disconnect") {
    unpairedByUser = true;
    stopStreaming({ userInitiated: false, notify: false });
    stopPolling();
    stopHeartbeat();
    setBadges("Unpaired", "badge-neutral", "Unpaired by PC", "Stopped by User");
    showInfo("Unpaired by PC. Scan a new QR code on the PC to pair again.");
  }
}

async function claimAndConnect() {
  showErr("");
  const res = await apiJson(`/api/remote-camera/sessions/${encodeURIComponent(sessionId)}/claim`, {
    method: "POST",
    body: JSON.stringify({ token: mobileToken }),
  });
  if (!res.ok) {
    showErr(res.data.detail || "Could not pair with this PC session. Scan a fresh QR code.");
    setBadges("Disconnected", "badge-danger", "Pairing failed", "Stopped");
    return false;
  }
  unpairedByUser = false;
  if (!pairingCode && res.data.status && res.data.status.pairing_code) {
    pairingCode = res.data.status.pairing_code;
  }
  iceServers = res.data.ice_servers || iceServers;
  isVercelServerless = Boolean(res.data.vercel_serverless);
  sharedStoreEnabled = Boolean(res.data.shared_store_enabled);
  if (sessionId && mobileToken) {
    try {
      const nextUrl = `/mobile?session=${encodeURIComponent(sessionId)}&token=${encodeURIComponent(mobileToken)}`;
      if (location.pathname + location.search !== nextUrl) {
        window.history.replaceState(null, "", nextUrl);
      }
    } catch (_e) {}
  }
  $("mob-pair-card").classList.add("hidden");
  $("mob-cam-card").classList.remove("hidden");
  $("mob-session-desc").textContent = `Paired${pairingCode ? ` (${pairingCode})` : ""} — stays paired until you unpair.`;
  setBadges("Paired", "badge-indigo", "Paired", "Tap Start Camera");
  showInfo("Paired with PC! Tap Start Camera below to allow camera access and start streaming live video.");
  startHeartbeat();
  connectSignaling();
  return true;
}

async function pairByCode() {
  const code = ($("mob-code-input").value || "").trim().toUpperCase();
  if (code.length < 4) {
    showErr("Enter the 6-character pairing code shown on your PC.");
    return;
  }
  const res = await apiJson(`/api/remote-camera/sessions/by-code/${encodeURIComponent(code)}`);
  if (!res.ok) {
    showErr(res.data.detail || "Pairing code not found or expired.");
    return;
  }
  sessionId = res.data.session_id;
  mobileToken = res.data.mobile_token;
  pairingCode = res.data.pairing_code;
  iceServers = res.data.ice_servers || iceServers;
  await claimAndConnect();
}

function init() {
  checkSecureContext();
  const params = new URLSearchParams(location.search);
  sessionId = params.get("session") || "";
  mobileToken = params.get("token") || "";

  $("btn-mob-pair").addEventListener("click", pairByCode);
  $("btn-mob-start").addEventListener("click", () => startMobileCamera({ autoInitiated: false }));
  $("btn-mob-stop").addEventListener("click", () => stopStreaming({ userInitiated: true }));
  $("btn-mob-switch").addEventListener("click", switchFacing);
  $("btn-mob-disconnect").addEventListener("click", unpairDevice);

  // Re-acquire Wake Lock & attempt auto-recovery on tab resume, Wi-Fi <-> 4G/5G handoff, or reconnect
  window.addEventListener("visibilitychange", () => {
    if (document.hidden && cameraActive && !stoppedByUser) {
      sendSignal("status", { state: "reconnecting" });
    } else if (!document.hidden && cameraActive && !stoppedByUser) {
      acquireWakeLock();
      const track = localStream && localStream.getVideoTracks()[0];
      if (!track || track.readyState !== "live" || !isPeerLive()) {
        scheduleAutoReconnect("tab resumed");
      } else {
        sendSignal("status", { state: "streaming", facing: facingMode });
      }
    }
  });
  const onNetworkChange = () => {
    if (cameraActive && !stoppedByUser && !unpairedByUser) {
      if (!ws || ws.readyState !== WebSocket.OPEN) connectSignaling();
      reconnectAttempts = 0;
      scheduleAutoReconnect("network changed");
    }
  };
  window.addEventListener("online", onNetworkChange);
  if (navigator.connection && typeof navigator.connection.addEventListener === "function") {
    navigator.connection.addEventListener("change", onNetworkChange);
  }
  window.addEventListener("offline", () => {
    if (cameraActive && !stoppedByUser) {
      setBadges("Reconnecting", "badge-warn", "Paired", "Network offline — waiting…");
    }
  });
  window.addEventListener("pagehide", () => {
    releaseWakeLock();
    // Do NOT delete the pairing session on accidental tab reload/sleep — only on Unpair!
    if (cameraActive && !stoppedByUser) {
      sendSignal("status", { state: "reconnecting" });
    }
  });

  if (sessionId && mobileToken) {
    claimAndConnect();
  } else {
    $("mob-pair-card").classList.remove("hidden");
    $("mob-cam-card").classList.add("hidden");
  }
}

document.addEventListener("DOMContentLoaded", init);
