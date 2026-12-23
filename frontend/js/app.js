import { HandDetector, drawReplayFrame } from "./hand_detector.js";
import { TemporalRecognizer } from "./recognizer.js";
import { SpeechHelper } from "./speech.js";
import { RemoteMobileCameraClient } from "./remote_camera_pc.js";
import {
  getLetterStatus,
  measureVideoBrightness,
  sortAslRecommendations,
} from "./practice.js";

const $ = (id) => document.getElementById(id);

const detector = new HandDetector();
const recognizer = new TemporalRecognizer(7);
const speech = new SpeechHelper();

const PAGE_META = {
  translator: {
    title: "Live Translator",
    subtitle: "Real-time American Sign Language (ASL) alphabet recognition",
  },
  dataset: {
    title: "Dataset Collection",
    subtitle: "Capture labelled 21-landmark ASL samples (24 static letters; J & Z practice-only)",
  },
  training: {
    title: "Model Training",
    subtitle: "Train versioned Random Forest & KNN models without overwriting the active version",
  },
  builder: {
    title: "Word Builder",
    subtitle: "Compose, edit, copy, and speak fingerspelled text",
  },
  settings: {
    title: "Settings",
    subtitle: "Persistent camera, recognition threshold, and speech preferences",
  },
  help: {
    title: "Help Center",
    subtitle: "ASL reference chart, architecture, limitations, and troubleshooting",
  },
};

let appConfig = null;
let userSettings = {
  preferred_camera_id: "",
  facing_mode: "user",
  mirror_preview: true,
  show_overlay: true,
  confidence_threshold: 0.80,
  margin_threshold: 0.10,
  consecutive_frames: 7,
  auto_insert: true,
  speech_lang: "en-US",
  speech_voice_uri: "",
  speech_rate: 1.0,
  speech_pitch: 1.0,
  learner_profile: "default",
};

let datasetSummary = null;
let datasetAudit = null;
let modelStatus = null;
let dynamicModelStatus = null;
let practiceProgress = { profile_id: "default", practiced_count: 0, mastered_count: 0, total_attempts: 0, letters: {}, recent: [] };
let activePage = "translator";

// Rolling live motion buffer for dynamic J & Z recognition
let motionBuffer = [];
let lastMotionSampleAt = 0;
let motionPredictInFlight = false;
let lastMotionPredictAt = 0;
let lastMotionEmitAt = 0;
let lastMotionLabel = null;

let stream = null;
let cameraRunning = false;
let cameraSource = "pc"; // "pc" | "mobile"
let remoteMobileClient = null;
let translating = false;
let availableDevices = [];
let rafId = null;
let predictInFlight = false;
let lastPredictAt = 0;
let fpsFrames = 0;
let fpsStart = performance.now();

let lastAcceptedLabel = null;
let undoStack = [];
let practiceTargetLetter = null;
let practiceStableCount = 0;
let practiceCompleted = false;
let practiceFailureRecorded = false;
let practiceAttemptsThisSession = 0;
let lastBrightnessCheckAt = 0;
let lastBrightnessValue = null;

let capturing = false;
let captureDone = 0;
let captureTarget = 40;
let captureInFlight = false;
let lastCaptureAt = 0;
let lastDetection = { detected: false, landmarksArray: null, features: null, handedness: "Unknown" };

// Hand movement sequence recorder state
let recState = "idle"; // idle | recording | paused
let recFrames = [];
let recFrameNum = 0;
let recDroppedFrames = 0;
let recElapsedMs = 0;
let recLastTickMs = 0;
let recLastSavedAtMs = 0;

// Replay state
let replayData = null;
let replayIndex = 0;
let replayPlaying = false;
let replayTimer = null;

// ------------------------------------------------------------------
// Utilities
// ------------------------------------------------------------------
function esc(val) {
  return String(val ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

let toastTimer = null;
function toast(msg) {
  const el = $("toast");
  el.textContent = msg;
  el.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove("show"), 3200);
}

function makeRequestId() {
  if (window.crypto && crypto.randomUUID) return crypto.randomUUID().replace(/-/g, "");
  return `req_${Date.now()}_${Math.random().toString(36).slice(2, 10)}`;
}

async function api(url, options = {}) {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  const ct = res.headers.get("content-type") || "";
  const data = ct.includes("application/json") ? await res.json() : { detail: await res.text() };
  return { ok: res.ok, status: res.status, data };
}

function activeProfileId() {
  return (($("profile-id-input") && $("profile-id-input").value.trim()) || userSettings.learner_profile || "default").slice(0, 32);
}

// ------------------------------------------------------------------
// Navigation & Shared Camera Lifecycle
// ------------------------------------------------------------------
function closeMobileSidebar() {
  $("sidebar").classList.remove("open");
  $("sidebar-backdrop").classList.remove("open");
}

function mountCameraCard(page) {
  const card = $("shared-camera-card");
  if (!card) return;
  if (page === "translator") $("translator-camera-slot").appendChild(card);
  else if (page === "dataset") $("dataset-camera-slot").appendChild(card);
}

function navigateTo(page) {
  if (!PAGE_META[page]) return;
  const leavingCameraPage =
    (activePage === "translator" || activePage === "dataset") &&
    page !== "translator" &&
    page !== "dataset";

  if (leavingCameraPage && cameraRunning) {
    if (cameraSource === "mobile" && remoteMobileClient) {
      remoteMobileClient.stopStreamOnly();
      stopCamera({ keepMobilePanel: true, keepRecognizerText: true });
      toast("Mobile stream paused to release resources (still paired).");
    } else {
      stopCamera();
      toast("Camera stopped to release resources.");
    }
  }
  if (page !== "dataset" && capturing) stopBurstCapture();

  activePage = page;
  closeMobileSidebar();

  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.page === page);
  });
  document.querySelectorAll(".page-view").forEach((view) => {
    view.classList.toggle("active", view.id === `page-${page}`);
  });

  $("topbar-title").textContent = PAGE_META[page].title;
  $("topbar-subtitle").textContent = PAGE_META[page].subtitle;

  if (page === "translator" || page === "dataset") mountCameraCard(page);
  if (page === "dataset") {
    loadDatasetSummary();
    loadRecentSamples();
    loadRecordings();
  } else if (page === "training") {
    loadModelStatus();
    loadDynamicModelStatus();
  } else if (page === "builder") {
    syncBuilderText();
  } else if (page === "settings") {
    applySettingsToInputs();
  }
}

// ------------------------------------------------------------------
// Persisted Settings
// ------------------------------------------------------------------
function applySettingsToInputs() {
  $("set-facing").value = userSettings.facing_mode || "user";
  $("set-confidence").value = userSettings.confidence_threshold ?? 0.8;
  $("set-conf-lbl").textContent = `${Math.round((userSettings.confidence_threshold ?? 0.8) * 100)}%`;
  $("set-margin").value = userSettings.margin_threshold ?? 0.1;
  $("set-margin-lbl").textContent = `${Math.round((userSettings.margin_threshold ?? 0.1) * 100)}%`;
  $("set-frames").value = userSettings.consecutive_frames ?? 7;
  $("set-auto-insert").checked = Boolean(userSettings.auto_insert);
  $("set-mirror").checked = Boolean(userSettings.mirror_preview);
  $("set-overlay").checked = Boolean(userSettings.show_overlay);

  $("chk-mirror").checked = Boolean(userSettings.mirror_preview);
  $("chk-overlay").checked = Boolean(userSettings.show_overlay);
  $("webcam-video").classList.toggle("mirrored", Boolean(userSettings.mirror_preview));
  $("scope-threshold-txt").textContent = `${Math.round((userSettings.confidence_threshold ?? 0.8) * 100)}%`;

  $("tts-lang").value = userSettings.speech_lang || "en-US";
  $("tts-rate").value = userSettings.speech_rate ?? 1.0;
  $("tts-rate-lbl").textContent = `${Number(userSettings.speech_rate ?? 1.0).toFixed(1)}x`;
  $("tts-pitch").value = userSettings.speech_pitch ?? 1.0;
  $("tts-pitch-lbl").textContent = Number(userSettings.speech_pitch ?? 1.0).toFixed(1);
  if (userSettings.speech_voice_uri) $("tts-voice").value = userSettings.speech_voice_uri;
  if ($("profile-id-input")) $("profile-id-input").value = userSettings.learner_profile || "default";

  recognizer.setRequiredFrames(userSettings.consecutive_frames ?? 7);
  $("pred-stable-val").textContent = `0 / ${recognizer.requiredFrames}`;
}

async function loadSettings() {
  const res = await api("/api/settings");
  if (res.ok && res.data && res.data.settings) {
    userSettings = { ...userSettings, ...res.data.settings };
  }
  applySettingsToInputs();
}

async function saveSettings(extra = {}) {
  const payload = {
    preferred_camera_id: $("camera-select").value || "",
    facing_mode: $("set-facing").value,
    mirror_preview: $("set-mirror").checked,
    show_overlay: $("set-overlay").checked,
    confidence_threshold: Number($("set-confidence").value),
    margin_threshold: Number($("set-margin").value),
    consecutive_frames: Number($("set-frames").value),
    auto_insert: $("set-auto-insert").checked,
    speech_lang: $("tts-lang").value,
    speech_voice_uri: $("tts-voice").value || "",
    speech_rate: Number($("tts-rate").value),
    speech_pitch: Number($("tts-pitch").value),
    learner_profile: activeProfileId(),
    ...extra,
  };
  const res = await api("/api/settings", {
    method: "PUT",
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    toast(res.data.detail || "Failed to save settings.");
    return;
  }
  userSettings = { ...userSettings, ...res.data.settings };
  applySettingsToInputs();
  toast("Settings saved.");
}

async function resetSettings() {
  const res = await api("/api/settings/reset", { method: "POST" });
  if (!res.ok) {
    toast("Failed to reset settings.");
    return;
  }
  userSettings = { ...res.data.settings };
  applySettingsToInputs();
  toast("Settings reset to defaults.");
}

// ------------------------------------------------------------------
// Camera Integration
// ------------------------------------------------------------------
async function populateCameraDevices() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) return;
  try {
    const devs = await navigator.mediaDevices.enumerateDevices();
    availableDevices = devs.filter((d) => d.kind === "videoinput");
    const sel = $("camera-select");
    const prev = sel.value || userSettings.preferred_camera_id || "";
    if (availableDevices.length === 0) {
      sel.innerHTML = `<option value="">No camera detected</option>`;
      $("btn-cam-switch").disabled = true;
      return;
    }
    sel.innerHTML = availableDevices
      .map((d, i) => `<option value="${esc(d.deviceId)}">${esc(d.label || `Camera ${i + 1}`)}</option>`)
      .join("");
    if ([...sel.options].some((o) => o.value === prev)) sel.value = prev;
    $("btn-cam-switch").disabled = availableDevices.length < 2;
  } catch (_err) {
    // Permission not granted yet
  }
}

function showCamError(msg, { offerMobileFallback = false } = {}) {
  const box = $("cam-error-box");
  const txt = $("cam-error-text");
  const fbBtn = $("btn-fallback-mobile");
  if (!msg) {
    box.classList.add("hidden");
    if (fbBtn) fbBtn.classList.add("hidden");
    return;
  }
  if (txt) txt.textContent = msg;
  else box.textContent = msg;
  if (fbBtn) fbBtn.classList.toggle("hidden", !offerMobileFallback);
  box.classList.remove("hidden");
}

function setMobileConnBadge(code, label) {
  const badge = $("mobile-conn-badge");
  if (!badge) return;
  badge.textContent = label;
  const clsMap = {
    waiting: "badge-info",
    paired: "badge-indigo",
    connecting: "badge-info",
    permission_required: "badge-warn",
    streaming: "badge-success",
    switching_camera: "badge-info",
    reconnecting: "badge-warn",
    interrupted: "badge-warn",
    stopped_by_user: "badge-neutral",
    disconnected: "badge-neutral",
    unpaired: "badge-neutral",
    expired: "badge-danger",
  };
  badge.className = `badge ${clsMap[code] || "badge-neutral"}`;
}

function setCameraSourceUI(src) {
  cameraSource = src === "mobile" ? "mobile" : "pc";
  if ($("camera-source-select")) $("camera-source-select").value = cameraSource;
  if ($("pc-camera-select-wrap")) $("pc-camera-select-wrap").classList.toggle("hidden", cameraSource === "mobile");
  if ($("mobile-pair-panel")) $("mobile-pair-panel").classList.toggle("hidden", cameraSource !== "mobile");
  if ($("btn-cam-start")) $("btn-cam-start").classList.toggle("hidden", cameraSource === "mobile");
}

async function ensureRemoteClient() {
  if (remoteMobileClient) return remoteMobileClient;
  remoteMobileClient = new RemoteMobileCameraClient({
    onState: ({ code, label, error, facing, transportType }) => {
      setMobileConnBadge(code, label);
      const vEl = $("webcam-video");
      if (facing === "user" || facing === "environment") {
        vEl.classList.toggle("mirrored", facing === "user");
        $("chk-mirror").checked = facing === "user";
      }
      if (code === "waiting") {
        $("hdr-camera-badge").textContent = "Camera: waiting";
        $("hdr-camera-badge").className = "badge badge-info";
        $("overlay-state-chip").textContent = "Waiting for Mobile";
        $("cam-status-text").textContent = "Status: waiting for mobile phone";
        if ($("cam-placeholder-text")) $("cam-placeholder-text").innerHTML = "Scan the QR code or enter the 6-character code on your phone.";
      } else if (code === "paired") {
        $("hdr-camera-badge").textContent = "Camera: paired";
        $("hdr-camera-badge").className = "badge badge-indigo";
        $("overlay-state-chip").textContent = "Paired";
        $("cam-status-text").textContent = "Status: mobile paired — tap Start Camera on your phone";
        if ($("cam-placeholder-text")) $("cam-placeholder-text").innerHTML = "<strong>Mobile paired!</strong> Tap <strong>Start Camera</strong> on your phone to stream live video here.";
      } else if (code === "connecting" || code === "permission_required") {
        $("hdr-camera-badge").textContent = "Camera: connecting";
        $("hdr-camera-badge").className = "badge badge-info";
        $("overlay-state-chip").textContent = "Connecting";
        $("cam-status-text").textContent = "Status: connecting live mobile video…";
        if ($("cam-placeholder-text")) $("cam-placeholder-text").innerHTML = "Connecting live mobile video stream…";
      } else if (code === "streaming") {
        const pathLabel =
          transportType === "relay" ? " · TURN relay" :
          transportType === "srflx" ? " · STUN P2P" :
          transportType === "host" ? " · Direct P2P" : "";
        $("hdr-camera-badge").textContent = "Camera: live";
        $("hdr-camera-badge").className = "badge badge-success";
        $("cam-status-text").textContent = `Status: live (${facing === "user" ? "front" : "rear"} mobile camera${pathLabel})`;
        $("overlay-state-chip").textContent = (facing === "user" ? "Live (Front)" : "Live (Rear)") + (transportType === "relay" ? " · Relay" : "");
        if (vEl && vEl.srcObject && vEl.paused) {
          vEl.play().catch(() => {});
        }
        showCamError("");
      } else if (code === "switching_camera") {
        $("hdr-camera-badge").textContent = "Camera: switching";
        $("hdr-camera-badge").className = "badge badge-info";
        $("overlay-state-chip").textContent = "Switching Camera";
      } else if (code === "reconnecting" || code === "interrupted") {
        $("hdr-camera-badge").textContent = "Camera: reconnecting";
        $("hdr-camera-badge").className = "badge badge-warn";
        $("overlay-state-chip").textContent = "Reconnecting";
        $("cam-status-text").textContent = "Status: reconnecting mobile video…";
        if (error) showCamError(error);
      } else if (code === "stopped_by_user") {
        $("hdr-camera-badge").textContent = "Camera: disconnected";
        $("hdr-camera-badge").className = "badge badge-neutral";
        $("overlay-state-chip").textContent = "Disconnected";
        $("cam-status-text").textContent = "Status: stopped (still paired)";
      } else if (code === "disconnected" || code === "unpaired" || code === "expired") {
        $("hdr-camera-badge").textContent = "Camera: disconnected";
        $("hdr-camera-badge").className = "badge badge-neutral";
        $("overlay-state-chip").textContent = "Disconnected";
        $("cam-status-text").textContent = "Status: disconnected";
      }
      if ($("btn-mobile-retry")) {
        $("btn-mobile-retry").disabled = !["paired", "connecting", "reconnecting", "interrupted", "stopped_by_user", "disconnected"].includes(code);
      }
      if ($("btn-mobile-switch-lens")) {
        $("btn-mobile-switch-lens").disabled = !["streaming", "connecting", "reconnecting"].includes(code);
      }
      if ($("btn-mobile-stop")) {
        $("btn-mobile-stop").disabled = !["streaming", "connecting", "switching_camera", "reconnecting"].includes(code);
      }
      if ($("btn-mobile-disconnect")) {
        $("btn-mobile-disconnect").disabled = code === "disconnected" || code === "unpaired" || code === "expired";
      }
    },
    onStream: async (remoteStream) => {
      // Attach incoming mobile WebRTC stream to <video>, wait for actual decoded frame
      // before hiding placeholder or reporting "Live"!
      const video = $("webcam-video");
      stream = remoteStream;
      if (video.srcObject !== remoteStream) {
        video.srcObject = remoteStream;
      }
      $("btn-cam-stop").disabled = false;
      video.classList.remove("hidden");
      $("landmark-canvas").classList.remove("hidden");
      remoteMobileClient.attachVideoElement(video);
      remoteMobileClient.startFreezeWatchdog(video);
      await video.play().catch(() => {});
    },
    onVideoReady: async (video, remoteStream) => {
      $("cam-placeholder").classList.add("hidden");
      video.classList.remove("hidden");
      $("landmark-canvas").classList.remove("hidden");
      $("btn-cam-stop").disabled = false;
      showCamError("");

      // Preserve recognizer & translated text across camera switches / auto-reconnects
      if (cameraRunning && rafId) {
        return;
      }
      stream = remoteStream;
      cameraRunning = true;
      await loadModelStatus();
      await ensureDetectorReady();
      if (modelStatus && modelStatus.ready) {
        setTranslating(true);
      } else {
        setTranslating(false);
        setTranslatorIdleState("no_model");
      }
      fpsFrames = 0;
      fpsStart = performance.now();
      if (rafId) cancelAnimationFrame(rafId);
      rafId = requestAnimationFrame(frameLoop);
    },
    onStreamEnded: (reason) => {
      stopCamera({ keepMobilePanel: true, keepRecognizerText: true });
      setMobileConnBadge(
        reason === "stopped_by_user" ? "stopped_by_user" : "disconnected",
        "Disconnected"
      );
    },
  });
  return remoteMobileClient;
}

async function connectMobileCamera() {
  showCamError("");
  stopCamera({ keepMobilePanel: true });
  setCameraSourceUI("mobile");
  setMobileConnBadge("waiting", "Generating QR…");
  const qrImg = $("mobile-qr-img");
  const qrPh = $("mobile-qr-placeholder");
  qrImg.style.display = "none";
  qrPh.textContent = "Generating QR code…";
  qrPh.style.display = "block";
  $("mobile-pair-code").textContent = "…";
  $("mobile-pair-url").value = "";

  const client = await ensureRemoteClient();
  try {
    const sess = await client.createSession();
    $("mobile-pair-code").textContent = sess.pairing_code || "—";
    $("mobile-pair-url").value = sess.mobile_url || "";

    qrImg.onerror = () => {
      qrImg.style.display = "none";
      qrPh.textContent = "QR unavailable — copy link or enter code at /mobile";
      qrPh.style.display = "block";
    };
    if (sess.qr_svg_data_url) {
      qrImg.src = sess.qr_svg_data_url;
      qrImg.style.display = "block";
      qrPh.style.display = "none";
    } else if (sess.qr_svg_url && !sess.qr_error) {
      qrImg.src = sess.qr_svg_url;
      qrImg.style.display = "block";
      qrPh.style.display = "none";
    } else {
      qrImg.style.display = "none";
      qrPh.textContent = sess.qr_error || "QR unavailable — copy link or enter code at /mobile";
      qrPh.style.display = "block";
    }

    if (remoteMobileClient) {
      $("btn-mobile-disconnect").disabled = false;
      $("btn-mobile-retry").disabled = false;
    }

    const warn = $("mobile-url-warn");
    const warnings = [];
    if (sess.is_loopback_url) {
      warnings.push(
        "<strong>Localhost URL:</strong> Open your deployed <strong>HTTPS</strong> URL (e.g., Vercel) so your phone can reach the pairing link."
      );
    } else if (sess.insecure_http) {
      warnings.push(
        "<strong>HTTPS required:</strong> Mobile browsers block camera access over plain HTTP. Open this app via <code>https://</code>."
      );
    }
    if (sess.vercel_serverless && !sess.shared_store_enabled) {
      warnings.push(
        "<strong>Serverless note:</strong> Running on Vercel without shared Redis storage — set <code>UPSTASH_REDIS_REST_URL</code> and <code>UPSTASH_REDIS_REST_TOKEN</code> in Vercel Environment Variables."
      );
    } else if (!sess.turn_configured) {
      warnings.push(
        "<strong>Cross-network note:</strong> Direct STUN P2P works on many networks, but different ISPs, office Wi-Fi, or 4G/5G NATs may block direct video. Configure <code>TURN_URLS</code> + <code>TURN_SHARED_SECRET</code> (or <code>TURN_CREDENTIAL_API_URL</code>) on the server for reliable relay fallback."
      );
    }
    if (warnings.length > 0) {
      warn.innerHTML = warnings.join(" ");
      warn.classList.remove("hidden");
    } else {
      warn.classList.add("hidden");
    }
    setMobileConnBadge("waiting", "Waiting for Mobile");
  } catch (err) {
    qrImg.style.display = "none";
    qrPh.textContent = "Failed to generate QR — click New QR Code";
    qrPh.style.display = "block";
    showCamError(`Could not start mobile pairing session: ${err.message || err}`);
    setMobileConnBadge("disconnected", "Pairing failed");
  }
}

function disconnectMobileCamera() {
  if (remoteMobileClient) {
    remoteMobileClient.disconnect({ notify: true });
  }
  stopCamera({ keepMobilePanel: true });
  setMobileConnBadge("unpaired", "Disconnected");
  $("btn-mobile-disconnect").disabled = true;
  $("btn-mobile-retry").disabled = true;
  if ($("btn-mobile-stop")) $("btn-mobile-stop").disabled = true;
  if ($("btn-mobile-switch-lens")) $("btn-mobile-switch-lens").disabled = true;
  if ($("mobile-url-warn")) $("mobile-url-warn").classList.add("hidden");
  $("mobile-qr-img").style.display = "none";
  $("mobile-qr-placeholder").style.display = "block";
  $("mobile-pair-code").textContent = "——————";
  $("mobile-pair-url").value = "";
}

async function ensureDetectorReady() {
  if (detector.ready) return true;
  $("cam-tracker-badge").textContent = "Tracker: loading…";
  $("cam-tracker-badge").className = "badge badge-info";
  const assetUrl =
    (appConfig && appConfig.local_assets && appConfig.local_assets.hand_landmarker_task_url) ||
    "/assets/hand_landmarker.task";
  const ok = await detector.init(assetUrl);
  if (ok) {
    $("cam-tracker-badge").textContent = "Tracker: ready";
    $("cam-tracker-badge").className = "badge badge-success";
    $("tracker-error-box").classList.add("hidden");
  } else {
    $("cam-tracker-badge").textContent = "Tracker: error";
    $("cam-tracker-badge").className = "badge badge-danger";
    $("tracker-error-box").textContent = detector.error || "Could not load MediaPipe Hand Landmarker.";
    $("tracker-error-box").classList.remove("hidden");
  }
  return ok;
}

async function startCamera(overrideDeviceId = null) {
  showCamError("");
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    showCamError(
      "PC webcam API unavailable. Use your mobile phone as a wireless camera instead, or open over localhost / HTTPS.",
      { offerMobileFallback: true }
    );
    return;
  }
  setCameraSourceUI("pc");
  stopCamera();

  const chosenId = overrideDeviceId !== null ? overrideDeviceId : $("camera-select").value;
  const constraints = {
    video: chosenId
      ? { deviceId: { exact: chosenId }, width: { ideal: 640 }, height: { ideal: 480 } }
      : { facingMode: { ideal: userSettings.facing_mode || "user" }, width: { ideal: 640 }, height: { ideal: 480 } },
    audio: false,
  };

  $("cam-status-text").textContent = "Status: requesting permission…";
  try {
    stream = await navigator.mediaDevices.getUserMedia(constraints);
  } catch (err) {
    let msg = `Camera error: ${err.message || err}`;
    if (err.name === "NotAllowedError" || err.name === "PermissionDeniedError") {
      msg = "Camera permission denied. Allow camera access in browser settings and retry.";
    } else if (err.name === "NotFoundError") {
      msg = "No camera device found on this device.";
    } else if (err.name === "NotReadableError") {
      msg = "Camera is in use by another app (Zoom, Teams, Camera app, etc.).";
    } else if (err.name === "SecurityError") {
      msg = "Camera blocked in insecure context. Use localhost or HTTPS on mobile.";
    }
    showCamError(msg, { offerMobileFallback: true });
    $("cam-status-text").textContent = "Status: error";
    $("hdr-camera-badge").textContent = "Camera: error";
    $("hdr-camera-badge").className = "badge badge-danger";
    return;
  }

  const video = $("webcam-video");
  video.srcObject = stream;
  await video.play();
  video.classList.remove("hidden");
  video.classList.toggle("mirrored", $("chk-mirror").checked);
  $("landmark-canvas").classList.remove("hidden");
  $("cam-placeholder").classList.add("hidden");

  $("btn-cam-stop").disabled = false;
  $("cam-status-text").textContent = "Status: live";
  $("overlay-state-chip").textContent = "Live";
  $("hdr-camera-badge").textContent = "Camera: live";
  $("hdr-camera-badge").className = "badge badge-success";

  cameraRunning = true;
  await loadModelStatus();
  await populateCameraDevices();
  await ensureDetectorReady();

  if (modelStatus && modelStatus.ready) {
    setTranslating(true);
    setTranslatorIdleState("waiting_hand");
  } else {
    setTranslating(false);
    setTranslatorIdleState("no_model");
  }

  fpsFrames = 0;
  fpsStart = performance.now();
  rafId = requestAnimationFrame(frameLoop);
}

function setTranslatorIdleState(mode) {
  const badge = $("rec-state-badge");
  const display = $("pred-display");
  const msg = $("pred-message");
  if (!badge || !display || !msg) return;

  $("pred-conf-val").textContent = "—";
  $("pred-conf-bar").style.width = "0%";
  $("pred-stable-val").textContent = `0 / ${recognizer.requiredFrames}`;
  $("pred-stable-bar").style.width = "0%";
  $("top-two-box").classList.add("hidden");

  if (mode === "waiting_hand") {
    badge.textContent = "No hand detected.";
    badge.className = "badge badge-info";
    display.textContent = "No hand detected.";
    display.className = "pred-letter waiting";
    msg.textContent = "Show one hand clearly inside the frame.";
  } else if (mode === "no_model") {
    badge.textContent = "Setup needed";
    badge.className = "badge badge-warn";
    display.textContent = "—";
    display.className = "pred-letter waiting";
    msg.textContent = "Train and activate a model in Model Training to enable live recognition.";
  } else {
    badge.textContent = "Waiting for camera";
    badge.className = "badge badge-neutral";
    display.textContent = "No hand detected.";
    display.className = "pred-letter waiting";
    msg.textContent = "Click Start Camera to begin automatic recognition.";
  }
}

function stopCamera({ keepMobilePanel = false, keepRecognizerText = false } = {}) {
  cameraRunning = false;
  setTranslating(false);
  if (rafId) {
    cancelAnimationFrame(rafId);
    rafId = null;
  }
  stopBurstCapture();
  if (!keepRecognizerText) {
    recognizer.reset();
  }

  if (!keepMobilePanel && remoteMobileClient) {
    remoteMobileClient.stopFreezeWatchdog();
  }
  if (stream) {
    stream.getTracks().forEach((t) => t.stop());
    stream = null;
  }
  const video = $("webcam-video");
  video.srcObject = null;
  video.classList.add("hidden");
  const canvas = $("landmark-canvas");
  canvas.getContext("2d").clearRect(0, 0, canvas.width, canvas.height);
  canvas.classList.add("hidden");
  $("cam-placeholder").classList.remove("hidden");
  if (!keepMobilePanel && $("cam-placeholder-text")) {
    $("cam-placeholder-text").innerHTML = "Click <strong>Start Camera</strong> to enable local hand tracking.";
  }

  $("btn-cam-stop").disabled = true;
  $("cam-status-text").textContent = "Status: stopped";
  $("overlay-state-chip").textContent = "Camera stopped";
  $("cam-tracking-badge").textContent = "Landmarks: 0/21";
  $("cam-tracking-badge").className = "badge badge-neutral";
  $("cam-hand-badge").textContent = "Hand: —";
  $("hdr-camera-badge").textContent = "Camera: off";
  $("hdr-camera-badge").className = "badge badge-neutral";
  setTranslatorIdleState(modelStatus && modelStatus.ready ? "stopped" : "no_model");
}

function switchCamera() {
  if (cameraSource === "mobile") {
    if (remoteMobileClient && remoteMobileClient.session) {
      remoteMobileClient.switchMobileCamera();
      return;
    }
    connectMobileCamera();
    return;
  }
  if (availableDevices.length < 2) {
    connectMobileCamera();
    return;
  }
  const sel = $("camera-select");
  const idx = availableDevices.findIndex((d) => d.deviceId === sel.value);
  const next = availableDevices[(idx + 1) % availableDevices.length];
  sel.value = next.deviceId;
  if (cameraRunning) startCamera(next.deviceId);
  else toast(`Selected ${next.label || "next camera"}. Click Start Camera.`);
}

function setTranslating(on) {
  translating = Boolean(on);
  if (!translating) {
    recognizer.reset();
  }
}

// ------------------------------------------------------------------
// Frame Loop
// ------------------------------------------------------------------
function frameLoop() {
  if (!cameraRunning) return;
  const video = $("webcam-video");
  const canvas = $("landmark-canvas");
  const mirror = $("chk-mirror").checked;

  if (detector.ready && video.readyState >= 2) {
    try {
      lastDetection = detector.detectVideoFrame(video);
      if ($("chk-overlay").checked) {
        detector.drawOverlay(canvas, video, lastDetection, mirror);
      } else {
        canvas.getContext("2d").clearRect(0, 0, canvas.width, canvas.height);
      }
    } catch (_err) {
      lastDetection = { detected: false, landmarksArray: null, features: null, handedness: "Unknown" };
    }
  }

  const lmBadge = $("cam-tracking-badge");
  if (lastDetection.detected) {
    lmBadge.textContent = `Landmarks: ${lastDetection.landmarkCount}/21`;
    lmBadge.className = "badge badge-success";
    $("cam-hand-badge").textContent = `Hand: ${lastDetection.handedness}`;
    $("tel-det-conf").textContent = lastDetection.detectionConfidence !== null
      ? `${(lastDetection.detectionConfidence * 100).toFixed(0)}%`
      : "—";
    $("tel-orientation").textContent = `${lastDetection.orientationLabel} (${lastDetection.orientationDeg}°)`;
    $("tel-fingers").textContent = `${lastDetection.fingersExtended} / 5`;
    $("tel-speed").textContent = `${Number(lastDetection.motionSpeed || 0).toFixed(2)} /s`;
  } else {
    lmBadge.textContent = "Landmarks: 0/21";
    lmBadge.className = "badge badge-neutral";
    $("cam-hand-badge").textContent = "Hand: —";
    $("tel-det-conf").textContent = "—";
    $("tel-orientation").textContent = "—";
    $("tel-fingers").textContent = "—";
    $("tel-speed").textContent = "0.00 /s";
  }

  // Hand movement sequence recording tick (handles missing hand gracefully without crashing)
  const now = performance.now();
  if (recState === "recording") {
    recElapsedMs += Math.max(0, now - recLastTickMs);
    recLastTickMs = now;
    $("mov-timer").textContent = `${(recElapsedMs / 1000).toFixed(1)} s`;
    if (now - recLastSavedAtMs >= 45) {
      recLastSavedAtMs = now;
      if (lastDetection.detected && lastDetection.landmarksArray && lastDetection.landmarksArray.length === 21) {
        recFrames.push({
          frame_number: recFrameNum++,
          timestamp_ms: Math.round(recElapsedMs),
          handedness: lastDetection.handedness,
          confidence: lastDetection.detectionConfidence,
          landmarks: lastDetection.landmarksArray,
        });
        $("mov-frame-count").textContent = recFrames.length;
      } else {
        recDroppedFrames += 1;
        $("mov-dropped-count").textContent = recDroppedFrames;
      }
    }
  }

  fpsFrames += 1;
  if (now - fpsStart >= 1000) {
    $("overlay-fps-chip").textContent = `${((fpsFrames * 1000) / (now - fpsStart)).toFixed(1)} FPS`;
    fpsFrames = 0;
    fpsStart = now;
  }

  if (activePage === "translator" && (translating || practiceTargetLetter || (modelStatus && modelStatus.ready))) {
    if (now - lastBrightnessCheckAt >= 1200) {
      lastBrightnessValue = measureVideoBrightness(video);
      lastBrightnessCheckAt = now;
    }

    const targetMeta = practiceTargetLetter && appConfig
      ? appConfig.alphabet.find((x) => x.letter === practiceTargetLetter)
      : null;

    if (targetMeta && targetMeta.is_motion) {
      setPracticeFeedback(
        "Practice only — motion recognition unavailable. Follow the arrow on the chart and practice the motion.",
        "info",
        null,
        0
      );
    } else if (!lastDetection.detected) {
      motionBuffer = [];
      const stab = recognizer.update({ accepted: false, label: null, hasHand: false });
      updatePredictionUI(
        {
          state: modelStatus && modelStatus.ready ? "no_hand" : "setup_needed",
          message: modelStatus && modelStatus.ready
            ? "No hand detected."
            : "Train and activate a model in Model Training to enable live recognition.",
          confidence: null,
          margin: null,
          top_two: [],
        },
        stab
      );
      if ($("dbg-hand")) $("dbg-hand").textContent = "None";
      if ($("dbg-lm-scale")) $("dbg-lm-scale").textContent = "0/21 · —";
      if ($("dbg-motion-state")) $("dbg-motion-state").textContent = `0 frames · idle`;
      if (practiceTargetLetter && !practiceCompleted) {
        practiceStableCount = 0;
        const lowLight = lastBrightnessValue !== null && lastBrightnessValue < 55;
        setPracticeFeedback(lowLight ? "Improve the lighting." : "Move your hand into the camera frame.", "warn", null, 0);
      }
    } else {
      // Update live rolling motion buffer for dynamic J / Z recognition
      if (lastDetection.landmarksArray && now - lastMotionSampleAt >= 50) {
        lastMotionSampleAt = now;
        motionBuffer.push({
          frame_number: motionBuffer.length,
          timestamp_ms: Math.round(now),
          handedness: lastDetection.handedness,
          confidence: lastDetection.detectionConfidence,
          landmarks: lastDetection.landmarksArray,
        });
        if (motionBuffer.length > 24) motionBuffer.shift();
      }
      if ($("dbg-hand")) $("dbg-hand").textContent = lastDetection.handedness || "Unknown";
      if ($("dbg-lm-scale")) {
        const w = lastDetection.landmarksArray && lastDetection.landmarksArray[0];
        const m = lastDetection.landmarksArray && lastDetection.landmarksArray[9];
        const sc = w && m ? Math.hypot(m[0] - w[0], m[1] - w[1], m[2] - w[2]).toFixed(4) : "—";
        $("dbg-lm-scale").textContent = `${lastDetection.landmarkCount}/21 · ${sc}`;
      }

      // Compute rolling trajectory displacement to detect active J / Z motion
      let trajDisp = 0;
      if (motionBuffer.length >= 10) {
        const firstW = motionBuffer[0].landmarks[0];
        const lastW = motionBuffer[motionBuffer.length - 1].landmarks[0];
        trajDisp = Math.hypot(lastW[0] - firstW[0], lastW[1] - firstW[1], lastW[2] - firstW[2]);
      }
      const motionActive = Boolean(
        dynamicModelStatus &&
        dynamicModelStatus.ready &&
        motionBuffer.length >= 10 &&
        (trajDisp >= 0.08 || Number(lastDetection.motionSpeed || 0) >= 0.25)
      );
      if ($("dbg-motion-state")) {
        $("dbg-motion-state").textContent =
          `${motionBuffer.length} frames · disp=${trajDisp.toFixed(2)}` +
          (lastMotionLabel ? ` · last=${lastMotionLabel}` : "");
      }

      if (motionActive && !motionPredictInFlight && now - lastMotionPredictAt >= 400) {
        sendDynamicPrediction([...motionBuffer]);
      } else if (modelStatus && modelStatus.ready && !predictInFlight && now - lastPredictAt >= 110) {
        sendPrediction(lastDetection);
      } else if (practiceTargetLetter && (!modelStatus || !modelStatus.ready)) {
        setPracticeFeedback(
          "No active ASL model is ready yet — open Model Training to train one.",
          "warn",
          null,
          0
        );
      }
    }
  }

  if (activePage === "dataset" && capturing && lastDetection.detected && !captureInFlight && now - lastCaptureAt >= 180) {
    captureSample(lastDetection, true);
  }

  rafId = requestAnimationFrame(frameLoop);
}

async function sendDynamicPrediction(frames) {
  motionPredictInFlight = true;
  lastMotionPredictAt = performance.now();
  try {
    const res = await api("/api/dynamic-models/predict", {
      method: "POST",
      body: JSON.stringify({
        frames,
        confidence_threshold: Number(userSettings.confidence_threshold ?? 0.8),
      }),
    });
    if (!res.ok) return;
    const p = res.data;
    if (p.accepted && p.label) {
      const now = performance.now();
      lastMotionLabel = p.label;
      $("rec-state-badge").textContent = "Motion recognized";
      $("rec-state-badge").className = "badge badge-success";
      $("pred-display").textContent = p.label;
      $("pred-display").className = "pred-letter";
      $("pred-message").textContent = `Recognized motion sign '${p.label}' (${(p.confidence * 100).toFixed(1)}%).`;
      $("pred-conf-val").textContent = `${(p.confidence * 100).toFixed(1)}%`;
      $("pred-conf-bar").style.width = `${Math.round(p.confidence * 100)}%`;
      if ($("dbg-pred")) $("dbg-pred").textContent = `${p.label} (motion) / ${p.raw_label || p.label}`;
      if ($("dbg-conf-margin")) $("dbg-conf-margin").textContent = `${(p.confidence * 100).toFixed(1)}% / motion`;
      if (userSettings.auto_insert && !practiceTargetLetter && now - lastMotionEmitAt >= 1500) {
        appendText(p.label);
        lastMotionEmitAt = now;
        motionBuffer = [];
      }
      if (practiceTargetLetter === p.label && !practiceCompleted) {
        practiceCompleted = true;
        $("practice-status-badge").textContent = "Completed";
        $("practice-status-badge").className = "badge badge-success";
        setPracticeFeedback("Sign recognized successfully!", "ok", p.confidence, recognizer.requiredFrames);
        savePracticeAttempt(p.label, true, p.label, p.confidence);
      }
    }
  } finally {
    motionPredictInFlight = false;
  }
}

async function sendPrediction(det) {
  predictInFlight = true;
  lastPredictAt = performance.now();
  try {
    const res = await api("/api/predict", {
      method: "POST",
      body: JSON.stringify({
        landmarks: det.landmarksArray,
        handedness: det.handedness,
        confidence_threshold: Number(userSettings.confidence_threshold ?? 0.8),
        margin_threshold: Number(userSettings.margin_threshold ?? 0.1),
      }),
    });
    if (!res.ok) return;
    const p = res.data;
    if (p.state === "model_stale" || p.state === "model_not_trained" || p.state === "model_load_failed") {
      loadModelStatus();
    }

    const stab = recognizer.update({
      accepted: Boolean(p.accepted),
      label: p.label,
      hasHand: true,
    });
    updatePredictionUI(p, stab);

    if (stab.emitLetter && userSettings.auto_insert && !practiceTargetLetter) {
      appendText(stab.emitLetter);
    }
    if (practiceTargetLetter && !practiceCompleted) {
      updatePracticeEvaluation(p);
    }
  } finally {
    predictInFlight = false;
  }
}

function updatePredictionUI(p, stab) {
  const badge = $("rec-state-badge");
  const display = $("pred-display");
  const status = stab && stab.status ? stab.status : (p.state === "no_hand" ? "no_hand" : "uncertain");

  if (p.state === "setup_needed" || p.state === "model_not_trained" || p.state === "model_load_failed") {
    badge.textContent = "Setup needed";
    badge.className = p.state === "model_load_failed" ? "badge badge-danger" : "badge badge-warn";
    display.textContent = "—";
    display.className = "pred-letter waiting";
    lastAcceptedLabel = null;
  } else if (status === "no_hand") {
    badge.textContent = "No hand detected.";
    badge.className = "badge badge-info";
    display.textContent = "No hand detected.";
    display.className = "pred-letter waiting";
    lastAcceptedLabel = null;
  } else if (status === "recognized" && stab.displayedLabel) {
    badge.textContent = "Recognized";
    badge.className = "badge badge-success";
    display.textContent = stab.displayedLabel;
    display.className = "pred-letter";
    lastAcceptedLabel = stab.displayedLabel;
  } else if (status === "detecting") {
    badge.textContent = "Detecting…";
    badge.className = "badge badge-indigo";
    display.textContent = "Hold steady…";
    display.className = "pred-letter detecting";
    lastAcceptedLabel = null;
  } else {
    badge.textContent = "Unrecognized sign.";
    badge.className = "badge badge-warn";
    display.textContent = "Unrecognized sign.";
    display.className = "pred-letter uncertain";
    lastAcceptedLabel = null;
  }

  $("pred-message").textContent =
    status === "no_hand"
      ? "Show one hand clearly inside the frame."
      : status === "recognized" && stab.displayedLabel
      ? (stab.heldLocked
          ? `Holding '${stab.displayedLabel}' — change sign or lower hand to add another.`
          : `Recognized '${stab.displayedLabel}'.`)
      : status === "detecting"
      ? `Hold your sign steady (${stab.count}/${stab.required})…`
      : (p.message || "Unrecognized sign. Adjust hand pose or lighting.");

  const conf = p.confidence !== null && p.confidence !== undefined ? Number(p.confidence) : null;
  const margin = p.margin !== null && p.margin !== undefined ? Number(p.margin) : null;
  if ($("dbg-pred")) {
    $("dbg-pred").textContent = `${stab.displayedLabel || "—"} / ${p.raw_label || "—"}`;
  }
  if ($("dbg-conf-margin")) {
    $("dbg-conf-margin").textContent =
      `${conf !== null ? `${(conf * 100).toFixed(1)}%` : "—"} / ${margin !== null ? `${(margin * 100).toFixed(1)}%` : "—"}`;
  }
  if ($("dbg-top-three")) {
    const t3 = p.top_three || [];
    $("dbg-top-three").textContent = t3.length > 0
      ? t3.map((x, idx) => `#${idx + 1} ${x.label} (${(x.probability * 100).toFixed(1)}%)`).join(" · ")
      : "—";
  }
  if ($("dbg-preproc-match") && p.training_normalization_version) {
    $("dbg-preproc-match").textContent = p.preprocessing_match
      ? `YES (${p.live_normalization_version})`
      : `MISMATCH (live=${p.live_normalization_version} vs train=${p.training_normalization_version})`;
  }
  $("pred-conf-val").textContent = conf !== null ? `${(conf * 100).toFixed(1)}%` : "—";
  $("pred-conf-bar").style.width = conf !== null ? `${Math.round(conf * 100)}%` : "0%";

  const req = stab.required || recognizer.requiredFrames;
  const cnt = status === "recognized" && stab.heldLocked ? req : (stab.count || 0);
  $("pred-stable-val").textContent = `${cnt} / ${req}`;
  $("pred-stable-bar").style.width = `${Math.min(100, Math.round((cnt / Math.max(1, req)) * 100))}%`;

  const two = p.top_two || [];
  const box = $("top-two-box");
  if (two.length > 0 && status !== "no_hand") {
    box.classList.remove("hidden");
    box.innerHTML = two
      .map((item, idx) => `<span class="badge badge-neutral">#${idx + 1} ${esc(item.label)}: ${(item.probability * 100).toFixed(1)}%</span>`)
      .join("");
  } else {
    box.classList.add("hidden");
  }
}

// ------------------------------------------------------------------
// Practice Mode & DB-Persisted Progress (A–Z + J/Z practice-only)
// ------------------------------------------------------------------
async function loadPracticeProgress() {
  const pid = activeProfileId();
  const res = await api(`/api/practice/progress?profile_id=${encodeURIComponent(pid)}`);
  if (res.ok) {
    practiceProgress = res.data;
    renderRecommendedSigns();
    renderLearningProgress();
  }
}

async function savePracticeAttempt(letter, success, predictedLabel = null, confidence = null) {
  const res = await api("/api/practice/attempts", {
    method: "POST",
    body: JSON.stringify({
      profile_id: activeProfileId(),
      letter,
      success: Boolean(success),
      predicted_label: predictedLabel,
      confidence,
      model_version: modelStatus ? modelStatus.active_version : null,
    }),
  });
  if (res.ok && res.data && res.data.progress) {
    practiceProgress = res.data.progress;
    renderRecommendedSigns();
    renderLearningProgress();
  }
}

function setPracticeFeedback(msg, tone = "info", confidence = null, stableCount = 0) {
  const fb = $("practice-feedback");
  fb.textContent = msg;
  fb.className = `practice-feedback ${tone}`;
  const req = recognizer.requiredFrames;
  $("practice-conf-val").textContent = confidence !== null ? `${(confidence * 100).toFixed(1)}%` : "—";
  $("practice-conf-bar").style.width = confidence !== null ? `${Math.round(confidence * 100)}%` : "0%";
  $("practice-stable-val").textContent = `${stableCount} / ${req}`;
  $("practice-stable-bar").style.width = `${Math.min(100, Math.round((stableCount / Math.max(1, req)) * 100))}%`;
}

function updatePracticeEvaluation(p) {
  if (!practiceTargetLetter || practiceCompleted) return;
  const req = recognizer.requiredFrames;
  const lowLight = lastBrightnessValue !== null && lastBrightnessValue < 55;
  if (lowLight) {
    setPracticeFeedback("Improve the lighting.", "warn", p.confidence, practiceStableCount);
    return;
  }

  if (p.accepted && p.label === practiceTargetLetter) {
    practiceStableCount += 1;
    if (practiceStableCount >= req) {
      practiceCompleted = true;
      $("practice-status-badge").textContent = "Completed";
      $("practice-status-badge").className = "badge badge-success";
      setPracticeFeedback("Sign recognized successfully!", "ok", p.confidence, req);
      savePracticeAttempt(practiceTargetLetter, true, p.label, p.confidence);
      toast(`Saved practice success for ASL Letter ${practiceTargetLetter}.`);
    } else {
      setPracticeFeedback(
        `Great! Hold Letter ${practiceTargetLetter} steady (${practiceStableCount}/${req})…`,
        "info",
        p.confidence,
        practiceStableCount
      );
    }
    return;
  }

  practiceStableCount = 0;
  practiceAttemptsThisSession += 1;
  if (!practiceFailureRecorded && practiceAttemptsThisSession >= 18) {
    practiceFailureRecorded = true;
    savePracticeAttempt(practiceTargetLetter, false, p.raw_label || p.label || null, p.confidence);
  }
  const msg = p.accepted
    ? `Detected '${p.label}' instead of '${practiceTargetLetter}'. Adjust your hand position.`
    : "Adjust your hand position (sign not recognized above threshold).";
  setPracticeFeedback(msg, "warn", p.confidence, 0);
}

function openPracticeMode(letter) {
  const sign = (appConfig && appConfig.alphabet || []).find((s) => s.letter === letter);
  if (!sign) return;
  practiceTargetLetter = sign.letter;
  practiceStableCount = 0;
  practiceCompleted = false;
  practiceFailureRecorded = false;
  practiceAttemptsThisSession = 0;

  $("practice-target-name").textContent = `ASL Letter ${sign.letter}`;
  $("practice-svg-box").innerHTML = `<img src="${esc(sign.image_url)}" alt="ASL Letter ${esc(sign.letter)} reference illustration">`;
  $("practice-desc").textContent = sign.description;
  $("practice-instructions").textContent = sign.instructions;
  $("practice-status-badge").textContent = sign.is_motion ? "Practice only" : "Practicing";
  $("practice-status-badge").className = sign.is_motion ? "badge badge-warn" : "badge badge-indigo";
  $("practice-panel").classList.remove("hidden");

  const trainedLabels = (modelStatus && modelStatus.ready ? modelStatus.labels : []) || [];
  if (sign.is_motion) {
    setPracticeFeedback(
      "Practice only — motion recognition unavailable. Follow the illustration arrow using your webcam mirror.",
      "info",
      null,
      0
    );
  } else if (!modelStatus || !modelStatus.ready) {
    setPracticeFeedback(
      "Active static ASL model is not trained/loaded yet — collect samples and train to enable live grading.",
      "warn",
      null,
      0
    );
  } else if (!trainedLabels.includes(sign.letter)) {
    setPracticeFeedback(
      `Letter '${sign.letter}' is not in the active trained model yet. Collect samples for '${sign.letter}' and retrain.`,
      "warn",
      null,
      0
    );
  } else if (!cameraRunning) {
    setPracticeFeedback("Click Start Camera above, then move your hand into the camera frame.", "info", null, 0);
  } else {
    setTranslating(true);
    setPracticeFeedback("Move your hand into the camera frame.", "info", null, 0);
  }
  $("practice-panel").scrollIntoView({ behavior: "smooth", block: "nearest" });
}

function closePracticeMode() {
  practiceTargetLetter = null;
  practiceStableCount = 0;
  practiceCompleted = false;
  $("practice-panel").classList.add("hidden");
}

function renderRecommendedSigns() {
  const alphabet = (appConfig && appConfig.alphabet) || [];
  const filter = (($("rec-filter-input") && $("rec-filter-input").value) || "").trim().toUpperCase();
  const trainedLabels = (modelStatus && modelStatus.ready ? modelStatus.labels : []) || [];
  const trainedSet = new Set(trainedLabels.map((l) => String(l).toUpperCase()));
  const sorted = sortAslRecommendations(alphabet, practiceProgress, trainedLabels).filter(
    (item) => !filter || item.letter.includes(filter)
  );

  const staticTrainedCount = alphabet.filter((s) => !s.is_motion && trainedSet.has(s.letter)).length;
  const summaryBadge = $("rec-trained-summary");
  if (staticTrainedCount === 0) {
    summaryBadge.textContent = "Static model untrained (0/24)";
    summaryBadge.className = "badge badge-warn";
  } else {
    summaryBadge.textContent = `${staticTrainedCount}/24 static letters trained`;
    summaryBadge.className = "badge badge-success";
  }

  $("recommended-signs-grid").innerHTML = sorted
    .map((s) => {
      const pStatus = getLetterStatus(practiceProgress, s.letter);
      const entry = (practiceProgress.letters && practiceProgress.letters[s.letter]) || null;
      const confused = entry && entry.frequently_confused_with && entry.frequently_confused_with.length > 0
        ? `Confused w/ ${entry.frequently_confused_with[0].label}`
        : null;

      let availBadge = "";
      if (s.is_motion) {
        availBadge = `<span class="badge badge-warn">Practice only — motion recognition unavailable</span>`;
      } else if (trainedSet.has(s.letter)) {
        availBadge = `<span class="badge badge-indigo">Static · Trained</span>`;
      } else {
        availBadge = `<span class="badge badge-neutral">Static · Untrained</span>`;
      }

      const pBadge =
        pStatus === "mastered"
          ? `<span class="badge badge-success">Mastered</span>`
          : confused
          ? `<span class="badge badge-danger">${esc(confused)}</span>`
          : pStatus === "needs_practice"
          ? `<span class="badge badge-warn">Practiced</span>`
          : `<span class="badge badge-neutral">Not practiced</span>`;

      return `
        <article class="rec-card">
          <div class="rec-card-top">
            <div class="rec-svg-box">
              <img src="${esc(s.image_url)}" alt="ASL Letter ${esc(s.letter)}" loading="lazy">
            </div>
            <div class="rec-meta">
              <h3 class="rec-title">Letter ${esc(s.letter)}</h3>
              <div class="btn-group" style="gap:0.25rem;">
                <span class="badge badge-neutral">${esc(s.difficulty)}</span>
              </div>
            </div>
          </div>
          <div>${availBadge}</div>
          <p class="rec-desc">${esc(s.description)}</p>
          <div class="rec-tip">${esc(s.instructions)}</div>
          <div class="rec-card-footer">
            ${pBadge}
            <button type="button" class="btn btn-primary btn-sm btn-practice-sign" data-letter="${esc(s.letter)}">Practice</button>
          </div>
        </article>
      `;
    })
    .join("");

  $("recommended-signs-grid").querySelectorAll(".btn-practice-sign").forEach((btn) => {
    btn.addEventListener("click", () => openPracticeMode(btn.dataset.letter));
  });
}

function renderLearningProgress() {
  $("prog-supported").textContent = "24";
  $("prog-practiced").textContent = practiceProgress.practiced_count || 0;
  $("prog-mastered").textContent = practiceProgress.mastered_count || 0;

  const list = $("recent-practice-list");
  const recent = practiceProgress.recent || [];
  if (recent.length === 0) {
    list.innerHTML = `<li style="color:var(--text-muted);">No practice attempts yet. Click <strong>Practice</strong> on any ASL card above.</li>`;
    return;
  }
  list.innerHTML = recent
    .slice(0, 6)
    .map((item) => {
      const confTxt = item.confidence !== null && item.confidence !== undefined ? ` · ${(item.confidence * 100).toFixed(0)}%` : "";
      const confNote = item.confused_with ? ` (saw ${item.confused_with})` : "";
      const when = item.created_at ? new Date(item.created_at).toLocaleTimeString() : "";
      const badge = item.success
        ? `<span class="badge badge-success">Recognized${confTxt}</span>`
        : `<span class="badge badge-warn">Needs practice${confNote}${confTxt}</span>`;
      return `<li><span><strong>Letter ${esc(item.letter)}</strong> <span style="color:var(--text-muted);font-size:0.75rem;">${esc(when)}</span></span>${badge}</li>`;
    })
    .join("");
}

// ------------------------------------------------------------------
// Word Builder & Speech
// ------------------------------------------------------------------
function syncBuilderText() {
  const txt = $("output-text").value;
  $("builder-textarea").value = txt;
  const chars = txt.length;
  const words = txt.trim() ? txt.trim().split(/\s+/).length : 0;
  $("char-count").textContent = `${chars} character${chars === 1 ? "" : "s"}`;
  $("builder-counts").textContent = `${words} word${words === 1 ? "" : "s"} · ${chars} char${chars === 1 ? "" : "s"}`;
  const dis = undoStack.length === 0;
  $("btn-undo").disabled = dis;
  $("btn-b-undo").disabled = dis;
}

function pushUndo() {
  const val = $("output-text").value;
  if (undoStack.length === 0 || undoStack[undoStack.length - 1] !== val) {
    undoStack.push(val);
    if (undoStack.length > 60) undoStack.shift();
  }
}

function setText(newVal) {
  $("output-text").value = newVal;
  syncBuilderText();
}

function appendText(str) {
  pushUndo();
  setText($("output-text").value + str);
}

function doBackspace() {
  const cur = $("output-text").value;
  if (!cur) return;
  pushUndo();
  setText(cur.slice(0, -1));
}

function doUndo() {
  if (undoStack.length === 0) return;
  setText(undoStack.pop());
}

function doClearText() {
  if (!$("output-text").value) return;
  if (!window.confirm("Clear all composed text?")) return;
  pushUndo();
  setText("");
}

async function doCopy() {
  const txt = $("output-text").value;
  if (!txt) {
    toast("Nothing to copy yet.");
    return;
  }
  try {
    await navigator.clipboard.writeText(txt);
    toast("Copied text to clipboard.");
  } catch (_err) {
    const ta = activePage === "builder" ? $("builder-textarea") : $("output-text");
    ta.select();
    document.execCommand("copy");
    toast("Copied text.");
  }
}

function doSpeak(targetStatusId = "tts-status") {
  const st = $(targetStatusId);
  const res = speech.speak($("output-text").value, {
    lang: userSettings.speech_lang || "en-US",
    voiceURI: userSettings.speech_voice_uri || "",
    rate: Number(userSettings.speech_rate ?? 1.0),
    pitch: Number(userSettings.speech_pitch ?? 1.0),
  });
  st.className = `alert ${res.ok ? "alert-success" : "alert-warn"}`;
  st.textContent = res.ok ? `Speaking with ${res.voiceName}.` : res.error;
  st.classList.remove("hidden");
}

function loadVoices() {
  if (!speech.supported) {
    $("btn-speak").disabled = true;
    $("btn-b-speak").disabled = true;
    $("btn-test-voice").disabled = true;
    return;
  }
  const voices = speech.getVoices();
  const sel = $("tts-voice");
  sel.innerHTML = `<option value="">Browser default</option>` + voices
    .map((v) => `<option value="${esc(v.voiceURI)}">${esc(v.name)} (${esc(v.lang)})</option>`)
    .join("");
  if (userSettings.speech_voice_uri) sel.value = userSettings.speech_voice_uri;
}

function renderManualKeys(trainedLabels = []) {
  const trainedSet = new Set(trainedLabels.map((l) => l.toUpperCase()));
  const letters = (appConfig && appConfig.alphabet) || [];
  $("manual-letter-keys").innerHTML = letters
    .map(
      (item) => `<button type="button" class="key-btn ${trainedSet.has(item.letter) ? "trained" : ""}" data-letter="${esc(item.letter)}">${esc(item.letter)}</button>`
    )
    .join("");
  $("manual-letter-keys").querySelectorAll("button").forEach((btn) => {
    btn.addEventListener("click", () => {
      appendText(btn.dataset.letter);
      toast(`Added '${btn.dataset.letter}'.`);
    });
  });
}

// ------------------------------------------------------------------
// Dataset Collection (Static 24 ASL letters; J & Z blocked)
// ------------------------------------------------------------------
function updateSelectedLetterNote() {
  const ltr = $("train-letter-select").value;
  $("collect-selected-badge").textContent = `Selected: ${ltr}`;
  const info = ((appConfig && appConfig.alphabet) || []).find((x) => x.letter === ltr);
  $("train-letter-note").textContent = info
    ? info.is_motion
      ? `Practice only — motion recognition unavailable. ${info.instructions}`
      : `${info.description} — ${info.instructions}`
    : "";
  document.querySelectorAll("#train-letter-grid .letter-tile").forEach((el) => {
    el.classList.toggle("selected", el.dataset.letter === ltr);
  });
}

async function captureSample(det, fromBurst = false, labelOverride = null) {
  const participant_id = $("train-participant-id").value.trim() || "person-01";
  const label = (labelOverride || $("train-letter-select").value || "A").toUpperCase();
  const fb = $("sample-save-feedback");
  if (!det || !det.landmarksArray || det.landmarksArray.length !== 21) {
    toast("No 21-point hand detected. Hold your hand clearly in front of the camera.");
    if (fb) {
      fb.className = "alert alert-danger";
      fb.textContent = "Cannot save: no 21 hand landmarks detected in the current frame.";
      fb.classList.remove("hidden");
    }
    if (fromBurst) stopBurstCapture();
    return;
  }
  captureInFlight = true;
  lastCaptureAt = performance.now();
  try {
    const res = await api("/api/dataset/samples", {
      method: "POST",
      body: JSON.stringify({
        request_id: makeRequestId(),
        label,
        participant_id,
        landmarks: det.landmarksArray,
        handedness: det.handedness,
        lighting: $("train-lighting").value,
        camera_label: $("camera-select").selectedOptions[0]?.textContent || "",
      }),
    });
    if (!res.ok) {
      const errMsg = res.data.detail || "Database save failed.";
      toast(errMsg);
      if (fb) {
        fb.className = "alert alert-danger";
        fb.textContent = `Save failed: ${errMsg}`;
        fb.classList.remove("hidden");
      }
      if (fromBurst) stopBurstCapture();
      return;
    }
    const okMsg = `Saved Sample #${res.data.id} — ASL ${label} (${res.data.raw_coordinate_count} raw coords, ${res.data.feature_count} normalized) persisted to SQLite.`;
    if (fb) {
      fb.className = "alert alert-success";
      fb.textContent = okMsg;
      fb.classList.remove("hidden");
    }
    if (fromBurst) {
      captureDone += 1;
      const pct = Math.min(100, Math.round((captureDone / Math.max(1, captureTarget)) * 100));
      $("collect-progress-msg").textContent = `Capturing ASL ${label} (${participant_id})…`;
      $("collect-progress-count").textContent = `${captureDone} / ${captureTarget}`;
      $("collect-progress-bar").style.width = `${pct}%`;
      if (captureDone >= captureTarget) {
        stopBurstCapture();
        toast(`Saved ${captureDone} sample(s) for ASL Letter ${label}.`);
      }
    } else {
      toast(okMsg);
    }
    if (!fromBurst || captureDone % 5 === 0 || captureDone >= captureTarget) {
      await loadDatasetSummary();
      await loadRecentSamples();
      await loadModelStatus();
    }
  } finally {
    captureInFlight = false;
  }
}

function startBurstCapture() {
  if (!cameraRunning) {
    toast("Start the camera first before capturing samples.");
    return;
  }
  if (!detector.ready) {
    toast("Hand tracker is still loading.");
    return;
  }
  captureTarget = Math.max(1, Math.min(150, Number($("train-target-count").value) || 40));
  captureDone = 0;
  capturing = true;
  $("btn-capture-burst").disabled = true;
  $("btn-capture-stop").disabled = false;
  $("collect-progress-wrap").classList.remove("hidden");
  $("collect-progress-count").textContent = `0 / ${captureTarget}`;
  $("collect-progress-bar").style.width = "0%";
}

function stopBurstCapture() {
  capturing = false;
  $("btn-capture-burst").disabled = false;
  $("btn-capture-stop").disabled = true;
}

// ------------------------------------------------------------------
// Hand Movement Recorder & Playback
// ------------------------------------------------------------------
function updateRecorderUI() {
  const badge = $("mov-rec-badge");
  if (recState === "recording") {
    badge.innerHTML = `<span class="rec-dot"></span>Recording`;
    badge.className = "badge badge-danger";
  } else if (recState === "paused") {
    badge.textContent = "Paused";
    badge.className = "badge badge-warn";
  } else {
    badge.textContent = "Idle";
    badge.className = "badge badge-neutral";
  }
  $("btn-mov-start").disabled = recState !== "idle";
  $("btn-mov-pause").disabled = recState !== "recording";
  $("btn-mov-resume").disabled = recState !== "paused";
  $("btn-mov-stop").disabled = recState === "idle";
  $("btn-mov-reset").disabled = recState === "idle" && recFrames.length === 0;
}

function resetRecorder() {
  recState = "idle";
  recFrames = [];
  recFrameNum = 0;
  recDroppedFrames = 0;
  recElapsedMs = 0;
  $("mov-timer").textContent = "0.0 s";
  $("mov-frame-count").textContent = "0";
  $("mov-dropped-count").textContent = "0";
  updateRecorderUI();
}

function startRecording() {
  if (!cameraRunning) {
    toast("Start the camera first to record hand movements.");
    return;
  }
  if (!detector.ready) {
    toast("Hand tracker is still loading.");
    return;
  }
  const label = $("mov-label-input").value.trim();
  if (!label) {
    toast("Enter a sign/gesture label (e.g., J, Z, WAVE) before recording.");
    $("mov-label-input").focus();
    return;
  }
  resetRecorder();
  recState = "recording";
  recLastTickMs = performance.now();
  recLastSavedAtMs = 0;
  updateRecorderUI();
}

function pauseRecording() {
  if (recState !== "recording") return;
  recState = "paused";
  updateRecorderUI();
}

function resumeRecording() {
  if (recState !== "paused") return;
  recState = "recording";
  recLastTickMs = performance.now();
  updateRecorderUI();
}

async function stopAndSaveRecording() {
  if (recState === "idle") return;
  recState = "idle";
  updateRecorderUI();

  if (recFrames.length === 0) {
    toast("No hand frames were detected — nothing saved.");
    resetRecorder();
    return;
  }
  const label = $("mov-label-input").value.trim();
  const payload = {
    label: label || "UNTITLED",
    gesture_type: $("mov-type-select").value,
    participant_id: $("mov-participant-input").value.trim() || "person-01",
    handedness: recFrames[0].handedness || "Unknown",
    duration_ms: Math.round(recElapsedMs),
    frames: recFrames,
  };
  const res = await api("/api/recordings", { method: "POST", body: JSON.stringify(payload) });
  if (!res.ok) {
    toast(res.data.detail || "Failed to save recording.");
    return;
  }
  toast(`Saved '${res.data.label}' (${res.data.frame_count} frames, ${(res.data.duration_ms / 1000).toFixed(1)}s).`);
  resetRecorder();
  await loadRecordings();
  await loadDynamicModelStatus();
}

function stopReplayTimer() {
  replayPlaying = false;
  if (replayTimer) {
    clearInterval(replayTimer);
    replayTimer = null;
  }
  if ($("btn-replay-toggle")) $("btn-replay-toggle").textContent = "Play";
}

function renderReplayAt(idx) {
  if (!replayData || !replayData.frames || replayData.frames.length === 0) return;
  const clamped = Math.max(0, Math.min(replayData.frames.length - 1, idx));
  replayIndex = clamped;
  const trail = [];
  for (let i = 0; i <= clamped; i++) {
    const f = replayData.frames[i];
    if (f && f.landmarks && f.landmarks[8]) trail.push(f.landmarks[8]);
  }
  drawReplayFrame($("replay-canvas"), replayData.frames[clamped], {
    mirror: Boolean(userSettings.mirror_preview),
    trail,
  });
  $("replay-scrubber").value = clamped;
  $("replay-frame-info").textContent = `Frame ${clamped + 1}/${replayData.frames.length}`;
}

async function openReplay(recordingId) {
  stopReplayTimer();
  const res = await api(`/api/recordings/${recordingId}`);
  if (!res.ok) {
    toast("Failed to load recording frames.");
    return;
  }
  replayData = res.data;
  $("replay-title").textContent = `Replay: ${replayData.label} (${replayData.gesture_type}, ${replayData.frame_count} frames, ${(replayData.duration_ms / 1000).toFixed(1)}s)`;
  $("replay-scrubber").max = Math.max(0, replayData.frames.length - 1);
  $("replay-panel").classList.remove("hidden");
  renderReplayAt(0);
}

async function loadRecordings() {
  const [listRes, sumRes] = await Promise.all([
    api("/api/recordings"),
    api("/api/recordings/summary"),
  ]);
  if (sumRes.ok) {
    const total = sumRes.data.total_recordings || 0;
    if ($("mov-saved-total")) $("mov-saved-total").textContent = total;
  }
  if (!listRes.ok) return;
  const rows = listRes.data.recordings || [];
  const tbody = $("recordings-tbody");
  if (rows.length === 0) {
    tbody.innerHTML = `<tr><td colspan="5" style="text-align:center;color:var(--text-muted);padding:1rem;">No movement recordings saved yet.</td></tr>`;
    return;
  }
  tbody.innerHTML = rows
    .map(
      (r) => `<tr>
        <td><strong>${esc(r.label)}</strong></td>
        <td><span class="badge ${r.gesture_type === "dynamic" ? "badge-indigo" : "badge-neutral"}">${esc(r.gesture_type)}</span></td>
        <td class="num">${r.frame_count}</td>
        <td class="num">${(r.duration_ms / 1000).toFixed(1)}s</td>
        <td>
          <div class="btn-group" style="gap:0.25rem;">
            <button type="button" class="btn btn-sm btn-rec-replay" data-id="${r.id}">Replay</button>
            <button type="button" class="btn btn-sm btn-rec-rename" data-id="${r.id}" data-label="${esc(r.label)}">Rename</button>
            <a href="/api/recordings/${r.id}/download" class="btn btn-sm" download>JSON</a>
            <button type="button" class="btn btn-danger btn-sm btn-rec-del" data-id="${r.id}">Del</button>
          </div>
        </td>
      </tr>`
    )
    .join("");

  tbody.querySelectorAll(".btn-rec-replay").forEach((btn) =>
    btn.addEventListener("click", () => openReplay(Number(btn.dataset.id)))
  );
  tbody.querySelectorAll(".btn-rec-rename").forEach((btn) =>
    btn.addEventListener("click", async () => {
      const next = window.prompt("Rename gesture label:", btn.dataset.label);
      if (!next || !next.trim()) return;
      const res = await api(`/api/recordings/${btn.dataset.id}`, {
        method: "PATCH",
        body: JSON.stringify({ label: next.trim() }),
      });
      if (res.ok) {
        toast(`Renamed to ${res.data.label}.`);
        loadRecordings();
        loadDynamicModelStatus();
      } else toast(res.data.detail || "Rename failed.");
    })
  );
  tbody.querySelectorAll(".btn-rec-del").forEach((btn) =>
    btn.addEventListener("click", async () => {
      if (!window.confirm("Delete this recorded movement sequence permanently?")) return;
      const res = await api(`/api/recordings/${btn.dataset.id}`, { method: "DELETE" });
      if (res.ok) {
        toast("Recording deleted.");
        if (replayData && replayData.id === Number(btn.dataset.id)) {
          stopReplayTimer();
          $("replay-panel").classList.add("hidden");
        }
        loadRecordings();
        loadDynamicModelStatus();
      }
    })
  );
}

// ------------------------------------------------------------------
// Dynamic Temporal Model
// ------------------------------------------------------------------
async function loadDynamicModelStatus() {
  const res = await api("/api/dynamic-models/status");
  if (!res.ok) return;
  const st = res.data;
  dynamicModelStatus = st;
  if ($("dbg-dynamic-model")) {
    $("dbg-dynamic-model").textContent = st.ready
      ? `${st.active_version} (${(st.supported_labels || []).join(", ")})`
      : `Not trained (${st.dynamic_recordings || 0} dynamic seq saved)`;
  }
  const badge = $("dyn-model-state");
  badge.textContent = st.status;
  badge.className = `badge ${st.ready ? "badge-success" : (st.status.includes("fail") ? "badge-danger" : "badge-warn")}`;
  $("dyn-model-summary").textContent = st.message;

  const box = $("dyn-metrics-container");
  if (!st.ready || !st.evaluation_report || !st.evaluation_report.metrics) {
    box.innerHTML = `<div style="color:var(--text-muted);">Saved dynamic sequences: <strong>${st.dynamic_recordings || 0}</strong>. No dynamic temporal model trained yet.</div>`;
    return;
  }
  const m = st.evaluation_report.metrics;
  const valTxt = m.validation_accuracy !== null && m.validation_accuracy !== undefined
    ? `${(m.validation_accuracy * 100).toFixed(1)}%`
    : "N/A";
  box.innerHTML = `
    <div style="margin-bottom:0.55rem;">
      <strong>Active version:</strong> <code>${esc(st.active_version)}</code> ·
      <strong>Gestures:</strong> ${esc((st.supported_labels || []).join(", "))}<br>
      <strong>Train:</strong> ${(m.train_accuracy * 100).toFixed(1)}% ·
      <strong>Val:</strong> ${valTxt} ·
      <strong>Test:</strong> ${(m.test_accuracy * 100).toFixed(1)}% ·
      <strong>Macro F1:</strong> ${m.macro_f1.toFixed(3)}
    </div>
    ${renderConfusionMatrix(m.confusion_matrix)}
  `;
}

async function trainDynamicModel() {
  const btn = $("btn-train-dynamic");
  btn.disabled = true;
  $("dyn-model-state").textContent = "training";
  $("dyn-model-state").className = "badge badge-info";
  try {
    const res = await api("/api/dynamic-models/train", {
      method: "POST",
      body: JSON.stringify({ confidence_threshold: Number(userSettings.confidence_threshold ?? 0.8) }),
    });
    if (!res.ok) {
      toast(res.data.detail || "Dynamic training failed.");
      await loadDynamicModelStatus();
      return;
    }
    toast(`Dynamic model trained: ${res.data.active_version}`);
    await loadDynamicModelStatus();
  } finally {
    btn.disabled = false;
  }
}

async function loadDatabaseStatus() {
  const res = await api("/api/database/status");
  const el = $("ds-db-status");
  if (!el) return;
  if (res.ok && res.data && res.data.ok) {
    const kb = ((res.data.size_bytes || 0) / 1024).toFixed(0);
    el.textContent = `Connected (${kb} KB)`;
    el.style.color = "var(--success)";
  } else {
    el.textContent = "DB Error";
    el.style.color = "var(--danger)";
  }
}

async function loadDatasetAudit() {
  const res = await api("/api/dataset/audit");
  if (!res.ok) return;
  datasetAudit = res.data;

  // Populate Developer Diagnostics panel
  if ($("dbg-class-counts")) {
    const entries = Object.entries(datasetAudit.sample_counts_by_label || {})
      .map(([k, v]) => `${k}:${v}`);
    $("dbg-class-counts").textContent = entries.join("  ");
  }
  if ($("dbg-missing-classes")) {
    const ms = (datasetAudit.missing_static_letters || []).join(", ") || "None";
    const mm = (datasetAudit.missing_motion_letters || []).join(", ") || "None";
    $("dbg-missing-classes").textContent = `Static: ${ms} · Motion (J/Z): ${mm}`;
  }
  if ($("dbg-csv-filename") && $("dbg-csv-counts")) {
    const ci = datasetAudit.last_csv_import;
    if (ci) {
      $("dbg-csv-filename").textContent = `${ci.filename} (${ci.format_detected})`;
      $("dbg-csv-counts").textContent =
        `Total: ${ci.total_rows} · Valid: ${ci.valid_rows} · Rejected: ${ci.rejected_rows} · Dup skipped: ${ci.skipped_duplicates} · Imported: ${ci.imported}`;
    } else {
      $("dbg-csv-filename").textContent = "None tracked (re-import CSV to record filename & row counts)";
      $("dbg-csv-counts").textContent = `DB total: ${datasetAudit.total_static_samples} (${datasetAudit.clean_normalized_samples} clean, ${datasetAudit.unnormalized_count} unnormalized)`;
    }
  }
  if ($("dbg-audit-issues")) {
    $("dbg-audit-issues").innerHTML = (datasetAudit.issues || [])
      .map((msg) => `<div class="alert alert-warn" style="margin-bottom:0.35rem;padding:0.42rem 0.6rem;font-size:0.75rem;">${esc(msg)}</div>`)
      .join("");
  }

  // Populate Dataset Collection integrity card
  const box = $("ds-audit-box");
  const title = $("ds-audit-title");
  const detail = $("ds-audit-detail");
  const cleanBtn = $("btn-cleanup-unnormalized");
  if (box && title && detail && cleanBtn) {
    box.className = `alert ${datasetAudit.healthy ? "alert-success" : "alert-warn"}`;
    title.textContent = datasetAudit.healthy
      ? `Dataset Integrity Audit: OK (${datasetAudit.clean_normalized_samples} clean normalized samples)`
      : `Dataset Integrity Audit: Issues found (${datasetAudit.unnormalized_count} unnormalized, ${datasetAudit.duplicate_count} duplicates)`;
    const sepTxt = datasetAudit.separability_ratio !== null
      ? ` · Separability ratio: ${datasetAudit.separability_ratio} (inter=${datasetAudit.inter_class_median_dist}, intra=${datasetAudit.intra_class_mean_std})`
      : "";
    detail.innerHTML =
      `<div>Clean: <strong>${datasetAudit.clean_normalized_samples}</strong> / ${datasetAudit.total_static_samples}${sepTxt}</div>` +
      (datasetAudit.issues || []).map((i) => `<div style="margin-top:0.2rem;">• ${esc(i)}</div>`).join("");
    cleanBtn.classList.toggle("hidden", !(datasetAudit.unnormalized_count > 0 || datasetAudit.invalid_count > 0));
  }
}

async function loadDatasetSummary() {
  loadDatabaseStatus();
  loadDatasetAudit();
  const res = await api("/api/dataset/summary");
  if (!res.ok) return;
  datasetSummary = res.data;

  $("ds-total").textContent = datasetSummary.total_samples;
  $("ds-letters").textContent = datasetSummary.active_letter_count;
  $("ds-participants").textContent = datasetSummary.total_participants;
  $("ds-version").textContent = datasetSummary.dataset_version;

  const valEl = $("ds-valid-status");
  if (valEl) {
    if (datasetSummary.total_samples === 0) {
      valEl.textContent = "Empty";
      valEl.style.color = "var(--warn)";
    } else if (datasetSummary.active_letter_count < 2) {
      valEl.textContent = "Need ≥2 letters";
      valEl.style.color = "var(--warn)";
    } else if (datasetSummary.total_participants < 2) {
      valEl.textContent = "Need ≥2 people";
      valEl.style.color = "var(--warn)";
    } else {
      valEl.textContent = "Ready to train";
      valEl.style.color = "var(--success)";
    }
  }

  $("ds-warnings").innerHTML = (datasetSummary.warnings || [])
    .map((w) => `<div class="alert alert-warn" style="margin-bottom:0.4rem;">${esc(w)}</div>`)
    .join("");

  const curLetter = $("train-letter-select").value || "A";
  $("train-letter-grid").innerHTML = (datasetSummary.letters || [])
    .map((item) => {
      const cls = ["letter-tile"];
      if (item.is_motion) cls.push("motion");
      else if (item.health === "ready") cls.push("ready");
      if (item.letter === curLetter) cls.push("selected");
      const sub = item.is_motion ? "motion" : `${item.sample_count} (${item.participant_count}p)`;
      return `<button type="button" class="${cls.join(" ")}" data-letter="${esc(item.letter)}" ${item.is_motion ? "disabled" : ""} title="${esc(item.is_motion ? "Practice only — motion recognition unavailable" : item.description)}">
        <strong>${esc(item.letter)}</strong>
        <span>${esc(sub)}</span>
      </button>`;
    })
    .join("");
  $("train-letter-grid").querySelectorAll("button:not(:disabled)").forEach((btn) => {
    btn.addEventListener("click", () => {
      $("train-letter-select").value = btn.dataset.letter;
      updateSelectedLetterNote();
    });
  });

  const pBody = $("participants-tbody");
  const parts = datasetSummary.participants || [];
  if (parts.length === 0) {
    pBody.innerHTML = `<tr><td colspan="4" style="text-align:center;color:var(--text-muted);">No ASL samples collected yet.</td></tr>`;
  } else {
    pBody.innerHTML = parts
      .map(
        (p) => `<tr>
          <td><code>${esc(p.participant_id)}</code></td>
          <td class="num">${p.sample_count}</td>
          <td class="num">${p.letter_count}</td>
          <td><button type="button" class="btn btn-danger btn-sm btn-del-part" data-pid="${esc(p.participant_id)}">Delete</button></td>
        </tr>`
      )
      .join("");
    pBody.querySelectorAll(".btn-del-part").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const pid = btn.dataset.pid;
        if (!window.confirm(`Delete all samples for participant '${pid}'? Active model will be marked stale.`)) return;
        const del = await api(`/api/dataset/participants/${encodeURIComponent(pid)}`, { method: "DELETE" });
        if (del.ok) {
          toast(`Deleted ${del.data.removed_samples} samples from ${pid}.`);
          loadDatasetSummary();
          loadRecentSamples();
          loadModelStatus();
        }
      });
    });
  }
}

async function loadRecentSamples() {
  const res = await api("/api/dataset/samples?limit=20");
  if (!res.ok) return;
  const rows = res.data.samples || [];
  const tbody = $("recent-samples-tbody");
  if (rows.length === 0) {
    tbody.innerHTML = `<tr><td colspan="6" style="text-align:center;color:var(--text-muted);padding:1rem;">No samples saved yet.</td></tr>`;
    return;
  }
  tbody.innerHTML = rows
    .map(
      (r) => `<tr>
        <td>#${r.id}</td>
        <td><span class="badge badge-indigo">${esc(r.label)}</span></td>
        <td><code>${esc(r.participant_id)}</code></td>
        <td>${esc(r.handedness)}</td>
        <td>${esc(r.lighting)}</td>
        <td>
          <div class="btn-group" style="gap:0.25rem;">
            <button type="button" class="btn btn-sm btn-view-sample" data-id="${r.id}">View</button>
            <button type="button" class="btn btn-sm btn-edit-sample" data-id="${r.id}" data-label="${esc(r.label)}" data-pid="${esc(r.participant_id)}">Edit</button>
            <button type="button" class="btn btn-danger btn-sm btn-del-sample" data-id="${r.id}">Del</button>
          </div>
        </td>
      </tr>`
    )
    .join("");
  tbody.querySelectorAll(".btn-view-sample").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const id = btn.dataset.id;
      const d = await api(`/api/dataset/samples/${id}`);
      if (!d.ok) { toast("Failed to load sample details."); return; }
      const s = d.data;
      $("sample-detail-title").textContent = `Sample #${s.id} — ASL ${s.label} (${s.raw_coordinate_count || 0} raw coords, ${s.features.length} normalized)`;
      $("sample-detail-pre").textContent = JSON.stringify({
        id: s.id,
        label: s.label,
        participant_id: s.participant_id,
        handedness: s.handedness,
        lighting: s.lighting,
        created_at: s.created_at,
        raw_landmarks_21x3: s.raw_landmarks,
      }, null, 2);
      $("sample-detail-panel").classList.remove("hidden");
    });
  });
  tbody.querySelectorAll(".btn-edit-sample").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const id = btn.dataset.id;
      const newLabel = window.prompt("Update ASL static letter (A–I, K–Y):", btn.dataset.label);
      if (!newLabel || !newLabel.trim()) return;
      const newPid = window.prompt("Update participant ID:", btn.dataset.pid) || btn.dataset.pid;
      const upd = await api(`/api/dataset/samples/${id}`, {
        method: "PUT",
        body: JSON.stringify({ label: newLabel.trim().toUpperCase(), participant_id: newPid.trim() }),
      });
      if (!upd.ok) { toast(upd.data.detail || "Update failed."); return; }
      toast(`Updated sample #${id} -> ${upd.data.label} (${upd.data.participant_id}).`);
      loadDatasetSummary();
      loadRecentSamples();
      loadModelStatus();
    });
  });
  tbody.querySelectorAll(".btn-del-sample").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const id = btn.dataset.id;
      const del = await api(`/api/dataset/samples/${id}`, { method: "DELETE" });
      if (del.ok) {
        toast(`Deleted sample #${id}.`);
        loadDatasetSummary();
        loadRecentSamples();
        loadModelStatus();
      } else {
        toast(del.data.detail || "Delete failed.");
      }
    });
  });
}

// ------------------------------------------------------------------
// Versioned Model Training & Registry
// ------------------------------------------------------------------
function renderConfusionMatrix(cm) {
  if (!cm || !cm.labels || !cm.matrix) return "";
  const head = cm.labels.map((l) => `<th>${esc(l)}</th>`).join("");
  const rows = cm.matrix
    .map((r, i) => {
      const cells = r.map((v, j) => `<td class="${i === j ? "cm-diag" : v > 0 ? "cm-off" : ""}">${v}</td>`).join("");
      return `<tr><th>${esc(cm.labels[i])}</th>${cells}</tr>`;
    })
    .join("");
  return `<div class="table-wrap"><table class="cm-table"><thead><tr><th>True \\ Pred</th>${head}</tr></thead><tbody>${rows}</tbody></table></div>`;
}

function renderVersionsTable(versions = []) {
  const tbody = $("versions-tbody");
  if (!versions || versions.length === 0) {
    tbody.innerHTML = `<tr><td colspan="8" style="text-align:center;color:var(--text-muted);padding:1rem;">No versioned model artifacts saved yet.</td></tr>`;
    return;
  }
  tbody.innerHTML = versions
    .map((v) => {
      const statusBadge = v.is_active
        ? `<span class="badge badge-success">Active</span>`
        : v.evaluation_passed
        ? `<span class="badge badge-indigo">Passed</span>`
        : `<span class="badge badge-warn">Below gate</span>`;
      const tAcc = v.test_accuracy !== null && v.test_accuracy !== undefined ? `${(v.test_accuracy * 100).toFixed(1)}%` : "—";
      const vAcc = v.val_accuracy !== null && v.val_accuracy !== undefined ? `${(v.val_accuracy * 100).toFixed(1)}%` : "—";
      const f1 = v.macro_f1 !== null && v.macro_f1 !== undefined ? v.macro_f1.toFixed(3) : "—";
      return `<tr>
        <td><code>${esc(v.version_tag)}</code></td>
        <td>${esc(v.model_type)}</td>
        <td>${(v.supported_letters || []).length}</td>
        <td class="num">${tAcc}</td>
        <td class="num">${vAcc}</td>
        <td class="num">${f1}</td>
        <td>${statusBadge}</td>
        <td>
          <div class="btn-group" style="gap:0.25rem;">
            ${v.is_active ? "" : `<button type="button" class="btn btn-primary btn-sm btn-activate-ver" data-ver="${esc(v.version_tag)}">Activate</button>`}
            <a href="/api/models/export?version_tag=${encodeURIComponent(v.version_tag)}" class="btn btn-sm" download>Export</a>
          </div>
        </td>
      </tr>`;
    })
    .join("");

  tbody.querySelectorAll(".btn-activate-ver").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const tag = btn.dataset.ver;
      const res = await api(`/api/models/versions/${encodeURIComponent(tag)}/activate`, { method: "POST" });
      if (!res.ok) {
        toast(res.data.detail || "Activation failed.");
        return;
      }
      toast(`Activated model version ${tag}.`);
      loadModelStatus();
      loadDatasetSummary();
    });
  });
}

function renderMetricsBlock(status) {
  const box = $("metrics-container");
  const metrics = status ? status.metrics : null;
  if (!metrics || Object.keys(metrics).length === 0) {
    box.innerHTML = `<div style="font-size:0.86rem;color:var(--text-muted);">No active model metrics yet. Train a new versioned model on genuine ASL static samples (A–I, K–Y) first.</div>`;
    $("btn-download-metrics").classList.add("hidden");
    $("btn-download-model").classList.add("hidden");
    return;
  }

  $("btn-download-metrics").classList.remove("hidden");
  const dlModel = $("btn-download-model");
  dlModel.href = `/api/models/export?version_tag=${encodeURIComponent(status.active_version || "")}`;
  dlModel.classList.remove("hidden");

  const splitBadge = status.participant_independent
    ? `<span class="badge badge-success">Participant-independent (unseen test person)</span>`
    : `<span class="badge badge-warn">Sample-level split (NOT person-independent)</span>`;
  const warningsHtml = (status.warnings || [])
    .map((w) => `<div class="alert alert-warn" style="margin:0.45rem 0;">${esc(w)}</div>`)
    .join("");

  const cards = Object.entries(metrics)
    .map(([name, m]) => {
      const title = name === "random_forest" ? "Random Forest" : "KNN (StandardScaler)";
      const trainAcc = m.train_accuracy !== undefined && m.train_accuracy !== null ? ` · Train: ${(m.train_accuracy * 100).toFixed(1)}%` : "";
      const valAcc = m.validation_accuracy !== undefined && m.validation_accuracy !== null ? ` · Val: ${(m.validation_accuracy * 100).toFixed(1)}%` : "";
      const rows = Object.entries(m.per_class || {})
        .map(
          ([lbl, v]) => `<tr><td><strong>${esc(lbl)}</strong></td><td class="num">${v.precision.toFixed(3)}</td><td class="num">${v.recall.toFixed(3)}</td><td class="num">${v.f1_score.toFixed(3)}</td><td class="num">${v.support}</td></tr>`
        )
        .join("");
      return `
        <div style="border:1px solid var(--border);border-radius:12px;padding:0.9rem;margin-top:0.8rem;background:var(--surface-muted);">
          <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:0.4rem;margin-bottom:0.55rem;">
            <strong>${title} — <code>${esc(status.active_version)}</code></strong>
            <span class="badge badge-indigo">Test: ${(m.accuracy * 100).toFixed(1)}%${valAcc}${trainAcc} · Macro F1: ${m.macro_avg.f1_score.toFixed(3)}</span>
          </div>
          <div class="table-wrap" style="margin-bottom:0.65rem;">
            <table>
              <thead><tr><th>Letter</th><th class="num">Precision</th><th class="num">Recall</th><th class="num">F1</th><th class="num">Support</th></tr></thead>
              <tbody>${rows}</tbody>
            </table>
          </div>
          <div style="font-size:0.75rem;font-weight:600;color:var(--text-muted);margin-bottom:0.25rem;">Confusion Matrix (rows = true, cols = predicted)</div>
          ${renderConfusionMatrix(m.confusion_matrix)}
        </div>
      `;
    })
    .join("");

  box.innerHTML = `
    <div style="display:flex;flex-wrap:wrap;gap:0.5rem;align-items:center;font-size:0.82rem;margin-bottom:0.4rem;">
      ${splitBadge}
      <span>Train: <strong>${status.train_sample_count}</strong> · Val: <strong>${status.val_sample_count || 0}</strong> · Test: <strong>${status.test_sample_count}</strong></span>
      <span>Split: <code>${esc(status.split_mode)}</code></span>
    </div>
    ${warningsHtml}
    ${cards}
  `;
}

async function loadModelStatus() {
  const res = await api("/api/models/status");
  if (!res.ok) return;
  modelStatus = res.data;

  const hBadge = $("hdr-model-badge");
  const tBadge = $("train-model-state");
  const trAlert = $("translator-model-alert");
  const trAlertText = $("translator-model-alert-text");
  const staleBanner = $("train-stale-banner");
  tBadge.textContent = modelStatus.status;

  if ($("dbg-static-model")) {
    $("dbg-static-model").textContent = modelStatus.ready
      ? `${modelStatus.active_version} (${modelStatus.active_model_type})`
      : modelStatus.status;
  }
  if ($("dbg-supported-classes")) {
    const lbls = modelStatus.labels || [];
    $("dbg-supported-classes").textContent = lbls.length > 0
      ? `${lbls.length} classes: ${lbls.join(", ")}`
      : "None";
  }
  if ($("dbg-preproc-match")) {
    $("dbg-preproc-match").textContent = modelStatus.ready
      ? (modelStatus.preprocessing_match
          ? `YES (${modelStatus.live_normalization_version})`
          : `MISMATCH (live=${modelStatus.live_normalization_version} vs train=${modelStatus.normalization_version})`)
      : "—";
  }

  if (modelStatus.ready && modelStatus.status === "model_trained") {
    // Keep Live Translator clean — no stale/dataset-version warnings on the main page!
    hBadge.textContent = "Model: ready";
    hBadge.className = "badge badge-success";
    trAlert.classList.add("hidden");

    // Show retraining suggestion ONLY on the Model Training dashboard
    tBadge.className = `badge ${modelStatus.stale ? "badge-warn" : "badge-success"}`;
    if (staleBanner) {
      if (modelStatus.stale) {
        staleBanner.textContent =
          `Dataset changed (v${modelStatus.current_dataset_version} vs model v${modelStatus.model_dataset_version}). ` +
          `Retrain to include new samples in a fresh model version.`;
        staleBanner.classList.remove("hidden");
      } else {
        staleBanner.classList.add("hidden");
      }
    }
    if (cameraRunning && !translating) setTranslating(true);
    if (!cameraRunning) setTranslatorIdleState("stopped");
  } else if (modelStatus.status === "model_load_failed") {
    hBadge.textContent = "Model: error";
    hBadge.className = "badge badge-danger";
    tBadge.className = "badge badge-danger";
    trAlert.className = "alert alert-danger";
    trAlertText.textContent = "The saved model could not be loaded. Open Model Training to retrain or activate another version.";
    trAlert.classList.remove("hidden");
    if (staleBanner) staleBanner.classList.add("hidden");
    setTranslating(false);
    if (!cameraRunning) setTranslatorIdleState("no_model");
  } else {
    hBadge.textContent = "Model: setup needed";
    hBadge.className = "badge badge-warn";
    tBadge.className = "badge badge-warn";
    trAlert.className = "alert alert-warn";
    trAlertText.textContent = "No trained ASL model is active yet. Open Model Training to set one up before translating.";
    trAlert.classList.remove("hidden");
    if (staleBanner) staleBanner.classList.add("hidden");
    setTranslating(false);
    if (!cameraRunning) setTranslatorIdleState("no_model");
  }

  renderManualKeys(modelStatus.labels || []);
  renderVersionsTable(modelStatus.versions || []);
  renderMetricsBlock(modelStatus);
  renderRecommendedSigns();
}

async function arrayBufferToBase64(buffer) {
  const bytes = new Uint8Array(buffer);
  let binary = "";
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    binary += String.fromCharCode(...bytes.subarray(i, i + chunk));
  }
  return btoa(binary);
}

async function importModelBundle() {
  const fb = $("imp-model-feedback");
  const btn = $("btn-import-model");
  const modelFile = $("imp-model-file").files && $("imp-model-file").files[0];
  const lmFile = $("imp-label-map-file").files && $("imp-label-map-file").files[0];
  const ppFile = $("imp-preproc-file").files && $("imp-preproc-file").files[0];

  if (!modelFile) {
    fb.className = "alert alert-danger";
    fb.textContent = "Please choose a .joblib, .pkl, or .zip model bundle file first.";
    fb.classList.remove("hidden");
    return;
  }

  btn.disabled = true;
  fb.className = "alert alert-info";
  fb.textContent = `Validating and importing '${modelFile.name}'…`;
  fb.classList.remove("hidden");

  try {
    const modelB64 = await arrayBufferToBase64(await modelFile.arrayBuffer());
    const lmText = lmFile ? await lmFile.text() : null;
    const ppText = ppFile ? await ppFile.text() : null;
    const modelName = ($("imp-model-name").value || modelFile.name.replace(/\.(joblib|pkl|zip)$/i, "") || "imported_model").trim();

    const res = await api("/api/models/import", {
      method: "POST",
      body: JSON.stringify({
        model_name: modelName,
        model_filename: modelFile.name,
        model_b64: modelB64,
        label_map_json: lmText,
        preprocessing_json: ppText,
        activate: Boolean($("chk-imp-activate").checked),
      }),
    });
    if (!res.ok) {
      fb.className = "alert alert-danger";
      fb.textContent = `Import failed: ${res.data.detail || "Incompatible or incomplete model file."}`;
      return;
    }
    const v = res.data.imported_version;
    const classes = (v.supported_letters || []).join(", ");
    fb.className = "alert alert-success";
    fb.textContent =
      `Imported '${v.version_tag}' (${v.model_type}, ${(v.supported_letters || []).length} classes: ${classes}).` +
      (res.data.activated ? " Activated and loaded for live prediction." : " Saved to registry — click Activate when ready.");
    toast(`Imported model ${v.version_tag}`);
    $("imp-model-file").value = "";
    $("imp-label-map-file").value = "";
    $("imp-preproc-file").value = "";
    await loadModelStatus();
    await loadDatasetSummary();
  } catch (err) {
    fb.className = "alert alert-danger";
    fb.textContent = `Import error: ${err.message || err}`;
  } finally {
    btn.disabled = false;
  }
}

async function trainModels() {
  const fb = $("train-feedback");
  const btn = $("btn-train-models");
  btn.disabled = true;
  $("train-model-state").textContent = "training_in_progress";
  $("train-model-state").className = "badge badge-info";
  fb.className = "alert alert-info";
  fb.textContent = "Training new versioned ASL artifact(s) without overwriting the active model…";
  fb.classList.remove("hidden");

  const testRaw = $("train-test-participants").value.trim();
  const payload = {
    model_choice: $("train-model-choice").value,
    test_participants: testRaw ? testRaw.split(",").map((s) => s.trim()).filter(Boolean) : null,
    rf_n_estimators: Number($("train-rf-trees").value) || 200,
    knn_n_neighbors: Number($("train-knn-k").value) || 5,
    confidence_threshold: Number(userSettings.confidence_threshold ?? 0.8),
    min_eval_accuracy: 0.50,
    allow_non_participant_split: $("chk-allow-sample-split").checked,
    activate_if_passed: $("chk-activate-if-passed").checked,
  };

  try {
    const res = await api("/api/models/train", {
      method: "POST",
      body: JSON.stringify(payload),
    });
    if (!res.ok) {
      fb.className = "alert alert-danger";
      fb.textContent = res.data.detail || "Training failed.";
      loadModelStatus();
      return;
    }
    const created = res.data.created_versions || [];
    const activated = res.data.activated_version;
    fb.className = "alert alert-success";
    fb.textContent = `Saved ${created.length} new version(s). ${activated ? `Activated '${activated}' (passed evaluation gate).` : "Previous active model preserved."}`;
    await loadModelStatus();
    await loadDatasetSummary();
  } finally {
    btn.disabled = false;
  }
}

// ------------------------------------------------------------------
// Init & Event Wiring
// ------------------------------------------------------------------
async function init() {
  mountCameraCard("translator");

  const cfgRes = await api("/api/config");
  if (cfgRes.ok) {
    appConfig = cfgRes.data;
    const staticOpts = appConfig.alphabet
      .filter((item) => !item.is_motion)
      .map((item) => `<option value="${esc(item.letter)}">ASL Letter ${esc(item.letter)} (${esc(item.difficulty)})</option>`)
      .join("");
    $("train-letter-select").innerHTML = staticOpts;
    $("guide-alphabet-tbody").innerHTML = appConfig.alphabet
      .map(
        (item) => `<tr>
          <td><strong>${esc(item.letter)}</strong></td>
          <td>${item.is_motion ? `<span class="badge badge-warn">Practice only — motion recognition unavailable</span>` : `<span class="badge badge-success">Static single-hand</span>`}</td>
          <td>${esc(item.instructions)}</td>
        </tr>`
      )
      .join("");
    updateSelectedLetterNote();
    renderManualKeys([]);
  }

  document.querySelectorAll(".nav-item").forEach((btn) => btn.addEventListener("click", () => navigateTo(btn.dataset.page)));
  document.querySelectorAll("[data-goto]").forEach((btn) => btn.addEventListener("click", () => navigateTo(btn.dataset.goto)));
  $("btn-mobile-menu").addEventListener("click", () => {
    $("sidebar").classList.add("open");
    $("sidebar-backdrop").classList.add("open");
  });
  $("sidebar-backdrop").addEventListener("click", closeMobileSidebar);

  $("quick-search").addEventListener("keydown", (e) => {
    if (e.key !== "Enter") return;
    const q = e.target.value.trim().toLowerCase();
    const map = [
      ["translat", "translator"], ["live", "translator"],
      ["data", "dataset"], ["collect", "dataset"],
      ["train", "training"], ["model", "training"],
      ["word", "builder"], ["build", "builder"],
      ["set", "settings"], ["help", "help"], ["guide", "help"],
    ];
    const hit = map.find(([k]) => q.includes(k));
    if (hit) {
      navigateTo(hit[1]);
      e.target.value = "";
    } else toast("Try: translator, dataset, training, builder, settings, or help.");
  });

  $("btn-cam-start").addEventListener("click", () => startCamera());
  $("btn-cam-stop").addEventListener("click", async () => {
    if (cameraSource === "mobile") {
      // Stop streaming cleanly while KEEPING the mobile device paired!
      if (remoteMobileClient) await remoteMobileClient.stopStreamOnly();
      stopCamera({ keepMobilePanel: true, keepRecognizerText: true });
      setMobileConnBadge("stopped_by_user", "Disconnected");
    } else {
      stopCamera();
    }
  });
  $("btn-cam-switch").addEventListener("click", switchCamera);
  $("camera-source-select").addEventListener("change", (e) => {
    if (e.target.value === "mobile") connectMobileCamera();
    else {
      disconnectMobileCamera();
      setCameraSourceUI("pc");
    }
  });
  $("btn-connect-mobile").addEventListener("click", connectMobileCamera);
  $("btn-fallback-mobile").addEventListener("click", connectMobileCamera);
  $("btn-new-qr").addEventListener("click", connectMobileCamera);
  $("btn-mobile-disconnect").addEventListener("click", disconnectMobileCamera);
  if ($("btn-mobile-switch-lens")) {
    $("btn-mobile-switch-lens").addEventListener("click", async () => {
      if (remoteMobileClient) await remoteMobileClient.switchMobileCamera();
    });
  }
  if ($("btn-mobile-stop")) {
    $("btn-mobile-stop").addEventListener("click", async () => {
      if (remoteMobileClient) await remoteMobileClient.stopStreamOnly();
      stopCamera({ keepMobilePanel: true, keepRecognizerText: true });
      setMobileConnBadge("stopped_by_user", "Disconnected");
    });
  }
  $("btn-mobile-retry").addEventListener("click", () => {
    if (remoteMobileClient) remoteMobileClient.retryConnection();
  });
  $("btn-switch-to-pc").addEventListener("click", () => {
    disconnectMobileCamera();
    setCameraSourceUI("pc");
    startCamera();
  });
  $("btn-copy-mobile-url").addEventListener("click", async () => {
    const val = $("mobile-pair-url").value;
    if (!val) return;
    try { await navigator.clipboard.writeText(val); toast("Copied mobile pairing link."); }
    catch (_e) { $("mobile-pair-url").select(); document.execCommand("copy"); toast("Copied pairing link."); }
  });
  $("chk-mirror").addEventListener("change", (e) => {
    userSettings.mirror_preview = e.target.checked;
    $("set-mirror").checked = e.target.checked;
    $("webcam-video").classList.toggle("mirrored", e.target.checked);
  });
  $("chk-overlay").addEventListener("change", (e) => {
    userSettings.show_overlay = e.target.checked;
    $("set-overlay").checked = e.target.checked;
  });

  $("output-text").addEventListener("input", () => syncBuilderText());
  $("builder-textarea").addEventListener("input", () => {
    $("output-text").value = $("builder-textarea").value;
    syncBuilderText();
  });
  ["btn-space", "btn-b-space"].forEach((id) => $(id).addEventListener("click", () => appendText(" ")));
  ["btn-backspace", "btn-b-backspace"].forEach((id) => $(id).addEventListener("click", doBackspace));
  ["btn-undo", "btn-b-undo"].forEach((id) => $(id).addEventListener("click", doUndo));
  ["btn-copy", "btn-b-copy"].forEach((id) => $(id).addEventListener("click", doCopy));
  ["btn-clear-text", "btn-b-clear"].forEach((id) => $(id).addEventListener("click", doClearText));
  $("btn-speak").addEventListener("click", () => doSpeak("tts-status"));
  $("btn-b-speak").addEventListener("click", () => doSpeak("builder-tts-status"));
  ["btn-stop-speak", "btn-b-stop"].forEach((id) => $(id).addEventListener("click", () => speech.stop()));

  $("set-confidence").addEventListener("input", (e) => { $("set-conf-lbl").textContent = `${Math.round(Number(e.target.value) * 100)}%`; });
  $("set-margin").addEventListener("input", (e) => { $("set-margin-lbl").textContent = `${Math.round(Number(e.target.value) * 100)}%`; });
  $("tts-rate").addEventListener("input", (e) => { $("tts-rate-lbl").textContent = `${Number(e.target.value).toFixed(1)}x`; });
  $("tts-pitch").addEventListener("input", (e) => { $("tts-pitch-lbl").textContent = Number(e.target.value).toFixed(1); });
  $("btn-test-voice").addEventListener("click", () => {
    const res = speech.speak("SignSpeak ASL voice test ready.", {
      lang: $("tts-lang").value, voiceURI: $("tts-voice").value,
      rate: Number($("tts-rate").value), pitch: Number($("tts-pitch").value),
    });
    toast(res.ok ? `Testing voice: ${res.voiceName}` : res.error);
  });
  $("btn-save-settings").addEventListener("click", () => saveSettings());
  $("btn-reset-settings").addEventListener("click", resetSettings);

  $("train-letter-select").addEventListener("change", updateSelectedLetterNote);
  $("btn-capture-burst").addEventListener("click", startBurstCapture);
  $("btn-capture-stop").addEventListener("click", stopBurstCapture);
  $("btn-capture-one").addEventListener("click", () => {
    if (!cameraRunning || !lastDetection.detected) {
      toast("Start camera and show one clear hand pose first.");
      return;
    }
    captureSample(lastDetection, false);
  });
  $("btn-refresh-samples").addEventListener("click", loadRecentSamples);
  $("btn-delete-letter").addEventListener("click", async () => {
    const ltr = $("train-letter-select").value;
    if (!window.confirm(`Delete all saved samples for ASL letter '${ltr}'? Active model will be marked stale.`)) return;
    const res = await api(`/api/dataset/letters/${encodeURIComponent(ltr)}`, { method: "DELETE" });
    if (res.ok) {
      toast(`Deleted ${res.data.removed_samples} sample(s) for ${ltr}.`);
      loadDatasetSummary(); loadRecentSamples(); loadModelStatus();
    } else toast(res.data.detail || "No samples to delete.");
  });
  $("btn-reset-dataset").addEventListener("click", async () => {
    if (!window.confirm("Delete ALL collected ASL samples? Active model will be marked stale.")) return;
    const res = await api("/api/dataset/clear", { method: "POST", body: JSON.stringify({ confirm: "DELETE_ALL_SAMPLES" }) });
    if (res.ok) {
      toast("Dataset cleared.");
      loadDatasetSummary(); loadRecentSamples(); loadModelStatus();
    }
  });
  $("import-csv-input").addEventListener("change", async (e) => {
    const file = e.target.files && e.target.files[0];
    if (!file) return;
    try {
      const csvContent = await file.text();
      const res = await api("/api/dataset/import", {
        method: "POST",
        body: JSON.stringify({ csv_content: csvContent, filename: file.name || "uploaded.csv" }),
      });
      if (!res.ok) { toast(res.data.detail || "CSV import failed."); return; }
      toast(`Imported ${res.data.imported} sample(s) (skipped ${res.data.skipped_duplicates} dup, ${res.data.error_count} err).`);
      loadDatasetSummary(); loadRecentSamples(); loadModelStatus();
    } finally { e.target.value = ""; }
  });

  if ($("btn-import-model")) {
    $("btn-import-model").addEventListener("click", importModelBundle);
  }
  $("btn-train-models").addEventListener("click", trainModels);
  if ($("btn-cleanup-unnormalized")) {
    $("btn-cleanup-unnormalized").addEventListener("click", async () => {
      if (!window.confirm("Delete ONLY corrupted/unnormalized sample rows while keeping valid normalized rows?")) return;
      const res = await api("/api/dataset/cleanup-unnormalized", { method: "POST" });
      if (!res.ok) {
        toast(res.data.detail || "Cleanup failed.");
        return;
      }
      toast(`Removed ${res.data.removed_samples} unnormalized sample(s).`);
      await loadDatasetSummary();
      await loadRecentSamples();
      await loadModelStatus();
    });
  }
  $("btn-sample-detail-close").addEventListener("click", () => $("sample-detail-panel").classList.add("hidden"));
  $("btn-train-dynamic").addEventListener("click", trainDynamicModel);

  // Hand Movement Recorder & Playback controls
  $("btn-mov-start").addEventListener("click", startRecording);
  $("btn-mov-pause").addEventListener("click", pauseRecording);
  $("btn-mov-resume").addEventListener("click", resumeRecording);
  $("btn-mov-stop").addEventListener("click", stopAndSaveRecording);
  $("btn-mov-reset").addEventListener("click", resetRecorder);
  $("btn-refresh-recordings").addEventListener("click", loadRecordings);
  $("btn-replay-close").addEventListener("click", () => {
    stopReplayTimer();
    $("replay-panel").classList.add("hidden");
  });
  $("replay-scrubber").addEventListener("input", (e) => {
    stopReplayTimer();
    renderReplayAt(Number(e.target.value));
  });
  $("btn-replay-toggle").addEventListener("click", () => {
    if (!replayData || !replayData.frames || replayData.frames.length === 0) return;
    if (replayPlaying) {
      stopReplayTimer();
      return;
    }
    replayPlaying = true;
    $("btn-replay-toggle").textContent = "Pause";
    replayTimer = setInterval(() => {
      const next = (replayIndex + 1) % replayData.frames.length;
      renderReplayAt(next);
    }, 65);
  });
  $("btn-download-metrics").addEventListener("click", () => {
    if (!modelStatus) return;
    const blob = new Blob([JSON.stringify(modelStatus, null, 2)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `${modelStatus.active_version || "signspeak_asl"}_metrics.json`;
    a.click();
    URL.revokeObjectURL(a.href);
  });

  // Practice Mode & DB Profile controls
  $("rec-filter-input").addEventListener("input", renderRecommendedSigns);
  $("btn-practice-close").addEventListener("click", closePracticeMode);
  $("btn-practice-next").addEventListener("click", () => {
    const trainedLabels = (modelStatus && modelStatus.ready ? modelStatus.labels : []) || [];
    const sorted = sortAslRecommendations((appConfig && appConfig.alphabet) || [], practiceProgress, trainedLabels);
    const next = sorted.find((s) => s.letter !== practiceTargetLetter) || sorted[0];
    if (next) openPracticeMode(next.letter);
  });
  $("btn-switch-profile").addEventListener("click", async () => {
    const pid = activeProfileId();
    await saveSettings({ learner_profile: pid });
    await loadPracticeProgress();
    toast(`Loaded progress for profile '${pid}'.`);
  });
  $("btn-reset-progress").addEventListener("click", async () => {
    const pid = activeProfileId();
    if (!window.confirm(`Reset all database practice attempts for profile '${pid}'?`)) return;
    const res = await api(`/api/practice/reset?profile_id=${encodeURIComponent(pid)}`, { method: "POST" });
    if (res.ok) {
      await loadPracticeProgress();
      toast(`Reset progress for '${pid}'.`);
    }
  });

  loadVoices();
  if (speech.supported && "onvoiceschanged" in window.speechSynthesis) {
    window.speechSynthesis.onvoiceschanged = loadVoices;
  }
  await loadSettings();
  await populateCameraDevices();
  await loadDatasetSummary();
  await loadRecentSamples();
  await loadRecordings();
  await loadModelStatus();
  await loadDynamicModelStatus();
  await loadPracticeProgress();
  updateRecorderUI();

  // Resume an active paired mobile camera session automatically after PC browser refresh
  const rc = await ensureRemoteClient();
  const resumed = await rc.resumeSession();
  if (resumed) {
    setCameraSourceUI("mobile");
    $("mobile-pair-code").textContent = resumed.pairing_code || "—";
    $("mobile-pair-url").value = resumed.mobile_url || "";
    if (resumed.qr_svg_data_url) {
      $("mobile-qr-img").src = resumed.qr_svg_data_url;
      $("mobile-qr-img").style.display = "block";
      $("mobile-qr-placeholder").style.display = "none";
    }
    $("btn-mobile-disconnect").disabled = false;
    $("btn-mobile-retry").disabled = false;
  }
}

document.addEventListener("DOMContentLoaded", init);
