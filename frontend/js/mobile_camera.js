/**
 * SignSpeak Mobile Wireless Camera (WebRTC video-only sender).
 * Supports instant WebSocket signaling (local Uvicorn / persistent hosts)
 * with automatic REST HTTP polling fallback (Vercel serverless).
 */

const $ = (id) => document.getElementById(id);

let sessionId = "";
let mobileToken = "";
let pairingCode = "";
let iceServers = [{ urls: ["stun:stun.l.google.com:19302", "stun:stun1.l.google.com:19302"] }];

let ws = null;
let usePolling = false;
let pollTimer = null;
let lastSeq = 0;

let pc = null;
let localStream = null;
let facingMode = "environment"; // Prefer rear camera for signing
let cameraActive = false;
let statsTimer = null;
let disconnectedByUser = false;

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

async function sendSignal(type, payload = {}) {
  if (!sessionId || !mobileToken) return;
  if (ws && ws.readyState === WebSocket.OPEN && !usePolling) {
    ws.send(JSON.stringify({ type, payload }));
    return;
  }
  await apiJson(`/api/remote-camera/sessions/${encodeURIComponent(sessionId)}/signal`, {
    method: "POST",
    body: JSON.stringify({ role: "mobile", token: mobileToken, type, payload }),
  });
}

function stopPolling() {
  if (pollTimer) { clearInterval(pollTimer); pollTimer = null; }
}

function startPolling() {
  stopPolling();
  usePolling = true;
  pollTimer = setInterval(async () => {
    if (!sessionId || !mobileToken || disconnectedByUser) return;
    const res = await apiJson(
      `/api/remote-camera/sessions/${encodeURIComponent(sessionId)}/signal?role=mobile&token=${encodeURIComponent(mobileToken)}&after=${lastSeq}`
    );
    if (!res.ok) return;
    if (res.data.status && res.data.status.state === "expired") {
      handleExpired();
      return;
    }
    const events = res.data.events || [];
    lastSeq = res.data.latest_seq || lastSeq;
    for (const ev of events) {
      await handleSignal(ev.type, ev.payload);
    }
  }, 650);
}

function connectSignaling() {
  if (disconnectedByUser) return;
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
    setBadges("Paired", "badge-indigo", "Connected to PC", cameraActive ? "Negotiating…" : "Ready");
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
      setBadges("Unauthorized", "badge-danger", "Invalid token", "Blocked");
      return;
    }
    if (!disconnectedByUser && !usePolling) {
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
  stopCamera();
  stopPolling();
  showErr("This pairing session has expired. Generate a new QR code on your PC.");
  setBadges("Expired", "badge-danger", "Session expired", "Stopped");
}

function createPeerConnection() {
  if (pc) {
    try { pc.close(); } catch (_e) {}
    pc = null;
  }
  pc = new RTCPeerConnection({ iceServers });

  pc.onicecandidate = (ev) => {
    if (ev.candidate) sendSignal("ice", ev.candidate.toJSON());
  };

  pc.onconnectionstatechange = () => {
    const st = pc ? pc.connectionState : "closed";
    if (st === "connected") {
      setBadges("Live", "badge-success", "Paired", "Streaming live video");
      sendSignal("status", { state: "streaming" });
      showInfo("");
      startAdaptiveQualityMonitor();
    } else if (st === "connecting") {
      setBadges("Connecting…", "badge-info", "Paired", "Connecting video…");
    } else if (st === "disconnected") {
      setBadges("Interrupted", "badge-warn", "Paired", "Connection interrupted");
      sendSignal("status", { state: "interrupted" });
    } else if (st === "failed") {
      setBadges("Failed", "badge-danger", "Paired", "WebRTC failed");
      showErr(
        "Direct peer-to-peer video failed (different Wi-Fi, guest network, or strict NAT/firewall). " +
        "Connect both devices to the same Wi-Fi, or configure a TURN relay server on the backend."
      );
      sendSignal("status", { state: "interrupted" });
    }
  };
  return pc;
}

async function applyAdaptiveVideoParams(sender) {
  if (!sender || !sender.getParameters || !sender.setParameters) return;
  try {
    const params = sender.getParameters();
    if (!params.encodings || params.encodings.length === 0) params.encodings = [{}];
    params.encodings[0].maxBitrate = 750_000; // Adaptive cap for low-latency Wi-Fi
    params.encodings[0].maxFramerate = 24;
    params.degradationPreference = "maintain-framerate";
    await sender.setParameters(params);
  } catch (_e) {}
}

function startAdaptiveQualityMonitor() {
  if (statsTimer) clearInterval(statsTimer);
  statsTimer = setInterval(async () => {
    if (!pc || !localStream || pc.connectionState !== "connected") return;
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

async function startOffer() {
  if (!localStream) return;
  const conn = createPeerConnection();
  for (const track of localStream.getVideoTracks()) {
    const sender = conn.addTrack(track, localStream);
    applyAdaptiveVideoParams(sender);
  }
  const offer = await conn.createOffer({ offerToReceiveVideo: false, offerToReceiveAudio: false });
  await conn.setLocalDescription(offer);
  await sendSignal("offer", conn.localDescription.toJSON());
  setBadges("Connecting…", "badge-info", "Paired", "Sending video offer…");
}

async function handleSignal(type, payload) {
  if (type === "answer" && pc && payload) {
    try {
      await pc.setRemoteDescription(new RTCSessionDescription(payload));
    } catch (_e) {}
  } else if (type === "ice" && pc && payload) {
    try {
      await pc.addIceCandidate(new RTCIceCandidate(payload));
    } catch (_e) {}
  } else if (type === "retry") {
    if (cameraActive && localStream) {
      await startOffer();
    }
  } else if (type === "disconnect") {
    disconnectedByUser = true;
    stopCamera();
    stopPolling();
    setBadges("Disconnected", "badge-neutral", "PC disconnected", "Stopped");
    showInfo("Disconnected by PC. Scan a new QR code on the PC to reconnect.");
  }
}

async function startMobileCamera() {
  showErr("");
  showInfo("");
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    showErr("Camera API unavailable. Make sure you opened this page over HTTPS.");
    return;
  }

  sendSignal("status", { state: "permission_required" });
  setBadges("Permission…", "badge-info", "Paired", "Requesting camera…");

  const constraints = {
    video: {
      facingMode: { ideal: facingMode },
      width: { ideal: 640, max: 960 },
      height: { ideal: 480, max: 720 },
      frameRate: { ideal: 24, max: 30 },
    },
    audio: false, // STRICTLY video only!
  };

  try {
    const newStream = await navigator.mediaDevices.getUserMedia(constraints);
    if (localStream) localStream.getTracks().forEach((t) => t.stop());
    localStream = newStream;
  } catch (err) {
    let msg = `Could not start camera: ${err.message || err}`;
    if (err.name === "NotAllowedError" || err.name === "PermissionDeniedError") {
      msg = "Camera permission denied. Allow camera access in your mobile browser settings and tap Start Mobile Camera again.";
    } else if (err.name === "NotFoundError") {
      msg = "No camera found on this mobile device.";
    } else if (err.name === "NotReadableError") {
      msg = "Mobile camera is busy in another app. Close other camera apps and retry.";
    }
    showErr(msg);
    setBadges("Permission needed", "badge-warn", "Paired", "Camera blocked");
    sendSignal("status", { state: "permission_required" });
    return;
  }

  const video = $("mob-video");
  video.srcObject = localStream;
  video.classList.remove("hidden");
  video.classList.toggle("mirrored", facingMode === "user");
  await video.play().catch(() => {});

  $("mob-placeholder").classList.add("hidden");
  $("btn-mob-start").disabled = true;
  $("btn-mob-stop").disabled = false;
  $("mob-hud-status").textContent = "Live";
  $("mob-facing-badge").textContent = facingMode === "environment" ? "Rear" : "Front";
  cameraActive = true;

  const track = localStream.getVideoTracks()[0];
  if (track) {
    track.onended = () => {
      stopCamera();
      sendSignal("status", { state: "interrupted" });
    };
  }

  await startOffer();
}

function stopCamera() {
  cameraActive = false;
  if (statsTimer) { clearInterval(statsTimer); statsTimer = null; }
  if (pc) {
    try { pc.close(); } catch (_e) {}
    pc = null;
  }
  if (localStream) {
    localStream.getTracks().forEach((t) => t.stop());
    localStream = null;
  }
  const video = $("mob-video");
  video.srcObject = null;
  video.classList.add("hidden");
  $("mob-placeholder").classList.remove("hidden");
  $("mob-hud-status").textContent = "Camera off";
  $("mob-hud-res").textContent = "—";
  $("btn-mob-start").disabled = false;
  $("btn-mob-stop").disabled = true;
}

async function switchFacing() {
  facingMode = facingMode === "environment" ? "user" : "environment";
  $("mob-facing-badge").textContent = facingMode === "environment" ? "Rear" : "Front";
  if (cameraActive) {
    await startMobileCamera();
  }
}

async function disconnectSession() {
  disconnectedByUser = true;
  stopCamera();
  stopPolling();
  if (sessionId && mobileToken) {
    await sendSignal("disconnect", { by: "mobile" });
    await fetch(`/api/remote-camera/sessions/${encodeURIComponent(sessionId)}?token=${encodeURIComponent(mobileToken)}`, {
      method: "DELETE",
    }).catch(() => {});
  }
  if (ws) { try { ws.close(); } catch (_e) {} ws = null; }
  setBadges("Disconnected", "badge-neutral", "Disconnected", "Stopped");
  showInfo("Disconnected and camera released.");
}

async function claimAndConnect() {
  showErr("");
  const res = await apiJson(`/api/remote-camera/sessions/${encodeURIComponent(sessionId)}/claim`, {
    method: "POST",
    body: JSON.stringify({ token: mobileToken }),
  });
  if (!res.ok) {
    showErr(res.data.detail || "Could not pair with this PC session. Scan a fresh QR code.");
    setBadges("Error", "badge-danger", "Pairing failed", "Stopped");
    return false;
  }
  iceServers = res.data.ice_servers || iceServers;
  $("mob-pair-card").classList.add("hidden");
  $("mob-cam-card").classList.remove("hidden");
  $("mob-session-desc").textContent = `Paired${pairingCode ? ` (${pairingCode})` : ""} — video only, never recorded.`;
  setBadges("Paired", "badge-indigo", "Connected to PC", "Tap Start Mobile Camera");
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
  $("btn-mob-start").addEventListener("click", startMobileCamera);
  $("btn-mob-stop").addEventListener("click", () => {
    stopCamera();
    sendSignal("status", { state: "paired" });
    setBadges("Paired", "badge-indigo", "Paired", "Paused");
  });
  $("btn-mob-switch").addEventListener("click", switchFacing);
  $("btn-mob-disconnect").addEventListener("click", disconnectSession);

  // Release camera gracefully when closing or leaving page
  window.addEventListener("visibilitychange", () => {
    if (document.hidden && cameraActive) {
      sendSignal("status", { state: "interrupted" });
    } else if (!document.hidden && cameraActive) {
      sendSignal("status", { state: "streaming" });
    }
  });
  window.addEventListener("pagehide", () => {
    if (cameraActive) {
      stopCamera();
      sendSignal("status", { state: "disconnected" });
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
