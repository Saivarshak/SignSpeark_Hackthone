/**
 * Browser-side MediaPipe Tasks Vision Hand Landmarker + virtual hand skeleton overlay.
 * Loads locally vendored @mediapipe/tasks-vision WASM and hand_landmarker.task.
 * Tracks 21 3D landmarks, handedness, detection confidence, finger state,
 * hand orientation, and frame-to-frame wrist movement speed.
 */

export const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [0, 17], [17, 18], [18, 19], [19, 20],
];

/**
 * Shared deterministic normalization matching backend/preprocessing.py EXACTLY:
 * - Translate 21 (x, y, z) landmarks relative to wrist (index 0)
 * - Scale by 3D distance from wrist (0) to middle MCP (9)
 * - Preserves orientation and depth (z)
 * - Appends handedness code (Right=1.0, Left=-1.0, Unknown=0.0) -> 64 floats
 */
export function preprocessLandmarksClient(landmarks, handedness = "Unknown", minScale = 1e-4) {
  if (!Array.isArray(landmarks) || landmarks.length !== 21) return null;
  const wrist = landmarks[0];
  const mid = landmarks[9];
  if (!wrist || !mid) return null;
  const dx = mid.x - wrist.x;
  const dy = mid.y - wrist.y;
  const dz = mid.z - wrist.z;
  const scale = Math.hypot(dx, dy, dz);
  if (!Number.isFinite(scale) || scale < minScale) return null;

  const features = [];
  for (let i = 0; i < 21; i++) {
    const pt = landmarks[i];
    const x = (pt.x - wrist.x) / scale;
    const y = (pt.y - wrist.y) / scale;
    const z = (pt.z - wrist.z) / scale;
    if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) return null;
    features.push(x, y, z);
  }
  const h = String(handedness || "Unknown").toLowerCase();
  features.push(h === "right" ? 1.0 : h === "left" ? -1.0 : 0.0);
  return features;
}

/**
 * Compute lightweight real-time telemetry from 21 normalized MediaPipe landmarks.
 */
export function computeHandTelemetry(lms, handedness = "Unknown") {
  if (!lms || lms.length !== 21) {
    return { orientationLabel: "—", orientationDeg: 0, fingersExtended: 0, fingerStates: {} };
  }
  const wrist = lms[0];
  const midMcp = lms[9];
  // Screen-space angle from wrist to middle MCP (negative Y is up)
  const rad = Math.atan2(-(midMcp.y - wrist.y), midMcp.x - wrist.x);
  const deg = Math.round((rad * 180) / Math.PI);
  let orientationLabel = "Up";
  if (deg >= 45 && deg <= 135) orientationLabel = "Up";
  else if (deg <= -45 && deg >= -135) orientationLabel = "Down";
  else if (deg > -45 && deg < 45) orientationLabel = "Right";
  else orientationLabel = "Left";

  // Simple distance-from-wrist finger extension heuristic (for live telemetry only)
  const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z);
  const fingers = {
    Thumb: dist(lms[4], lms[17]) > dist(lms[3], lms[17]) * 1.08,
    Index: dist(lms[8], wrist) > dist(lms[6], wrist) * 1.12,
    Middle: dist(lms[12], wrist) > dist(lms[10], wrist) * 1.12,
    Ring: dist(lms[16], wrist) > dist(lms[14], wrist) * 1.12,
    Pinky: dist(lms[20], wrist) > dist(lms[18], wrist) * 1.12,
  };
  const fingersExtended = Object.values(fingers).filter(Boolean).length;
  return {
    orientationLabel,
    orientationDeg: deg,
    fingersExtended,
    fingerStates: fingers,
  };
}

export class HandDetector {
  constructor() {
    this.landmarker = null;
    this.loading = false;
    this.ready = false;
    this.error = null;
    this.lastTimestampMs = 0;
    this.prevWrist = null;
    this.prevTimeMs = 0;
  }

  async init(modelAssetUrl = "/assets/hand_landmarker.task") {
    if (this.ready) return true;
    if (this.loading) return false;
    this.loading = true;
    this.error = null;
    try {
      const visionModule = await import("/vendor/mediapipe/vision_bundle.mjs");
      const { FilesetResolver, HandLandmarker } = visionModule;
      const vision = await FilesetResolver.forVisionTasks("/vendor/mediapipe/wasm");
      this.landmarker = await HandLandmarker.createFromOptions(vision, {
        baseOptions: { modelAssetPath: modelAssetUrl, delegate: "GPU" },
        runningMode: "VIDEO",
        numHands: 1,
        minHandDetectionConfidence: 0.5,
        minHandPresenceConfidence: 0.5,
        minTrackingConfidence: 0.5,
      });
      this.ready = true;
      return true;
    } catch (_gpuErr) {
      try {
        const visionModule = await import("/vendor/mediapipe/vision_bundle.mjs");
        const { FilesetResolver, HandLandmarker } = visionModule;
        const vision = await FilesetResolver.forVisionTasks("/vendor/mediapipe/wasm");
        this.landmarker = await HandLandmarker.createFromOptions(vision, {
          baseOptions: { modelAssetPath: modelAssetUrl, delegate: "CPU" },
          runningMode: "VIDEO",
          numHands: 1,
          minHandDetectionConfidence: 0.5,
          minHandPresenceConfidence: 0.5,
          minTrackingConfidence: 0.5,
        });
        this.ready = true;
        return true;
      } catch (cpuErr) {
        this.error = `MediaPipe HandLandmarker failed to load: ${cpuErr.message || cpuErr}`;
        this.ready = false;
        return false;
      }
    } finally {
      this.loading = false;
    }
  }

  detectVideoFrame(videoEl) {
    if (!this.ready || !this.landmarker || !videoEl || videoEl.readyState < 2) {
      this.prevWrist = null;
      return {
        detected: false, landmarkCount: 0, landmarks: null, landmarksArray: null,
        features: null, handedness: "Unknown", detectionConfidence: null,
        motionSpeed: 0, orientationLabel: "—", orientationDeg: 0, fingersExtended: 0, fingerStates: {},
      };
    }
    let ts = Math.round(performance.now());
    if (ts <= this.lastTimestampMs) ts = this.lastTimestampMs + 1;
    this.lastTimestampMs = ts;

    const result = this.landmarker.detectForVideo(videoEl, ts);
    if (!result.landmarks || result.landmarks.length === 0) {
      this.prevWrist = null;
      return {
        detected: false, landmarkCount: 0, landmarks: null, landmarksArray: null,
        features: null, handedness: "Unknown", detectionConfidence: null,
        motionSpeed: 0, orientationLabel: "—", orientationDeg: 0, fingersExtended: 0, fingerStates: {},
      };
    }

    const lms = result.landmarks[0];
    let handedness = "Unknown";
    let detectionConfidence = null;
    if (result.handednesses && result.handednesses[0] && result.handednesses[0][0]) {
      const cat = result.handednesses[0][0];
      const name = cat.categoryName || cat.displayName || "";
      if (name.toLowerCase() === "left") handedness = "Left";
      else if (name.toLowerCase() === "right") handedness = "Right";
      if (typeof cat.score === "number" && Number.isFinite(cat.score)) {
        detectionConfidence = cat.score;
      }
    }

    // Frame-to-frame wrist movement speed (normalized units/sec)
    let motionSpeed = 0;
    const wrist = lms[0];
    if (this.prevWrist && ts > this.prevTimeMs) {
      const dt = (ts - this.prevTimeMs) / 1000.0;
      motionSpeed = Math.hypot(wrist.x - this.prevWrist.x, wrist.y - this.prevWrist.y, wrist.z - this.prevWrist.z) / dt;
    }
    this.prevWrist = { x: wrist.x, y: wrist.y, z: wrist.z };
    this.prevTimeMs = ts;

    const landmarksArray = lms.map((p) => [p.x, p.y, p.z]);
    const features = preprocessLandmarksClient(lms, handedness);
    const telemetry = computeHandTelemetry(lms, handedness);

    return {
      detected: lms.length === 21,
      landmarkCount: lms.length,
      landmarks: lms,
      landmarksArray,
      features,
      handedness,
      detectionConfidence,
      motionSpeed,
      ...telemetry,
    };
  }

  drawOverlay(canvasEl, videoEl, detection, mirror = false) {
    const ctx = canvasEl.getContext("2d");
    const width = videoEl.videoWidth || 640;
    const height = videoEl.videoHeight || 480;
    if (canvasEl.width !== width || canvasEl.height !== height) {
      canvasEl.width = width;
      canvasEl.height = height;
    }
    ctx.clearRect(0, 0, width, height);
    if (!detection || !detection.detected || !detection.landmarks) return;

    const lms = detection.landmarks;
    const mapX = (x) => (mirror ? (1 - x) * width : x * width);
    const mapY = (y) => y * height;

    // Virtual hand skeleton connections
    ctx.lineWidth = 3;
    ctx.strokeStyle = "#4f46e5";
    ctx.lineCap = "round";
    for (const [start, end] of HAND_CONNECTIONS) {
      const a = lms[start];
      const b = lms[end];
      ctx.beginPath();
      ctx.moveTo(mapX(a.x), mapY(a.y));
      ctx.lineTo(mapX(b.x), mapY(b.y));
      ctx.stroke();
    }

    // 21 landmark joints
    for (let i = 0; i < lms.length; i++) {
      const px = mapX(lms[i].x);
      const py = mapY(lms[i].y);
      const isKey = i === 0 || i === 4 || i === 8 || i === 12 || i === 16 || i === 20;
      ctx.beginPath();
      ctx.arc(px, py, isKey ? 6 : 3.8, 0, Math.PI * 2);
      ctx.fillStyle = i === 0 ? "#f59e0b" : isKey ? "#22d3ee" : "#ffffff";
      ctx.fill();
      ctx.lineWidth = 1.6;
      ctx.strokeStyle = "#0f172a";
      ctx.stroke();
    }
  }
}

/**
 * Draw a single recorded virtual hand skeleton frame onto a replay canvas.
 */
export function drawReplayFrame(canvasEl, frame, { mirror = true, trail = [] } = {}) {
  const ctx = canvasEl.getContext("2d");
  const w = canvasEl.width;
  const h = canvasEl.height;
  ctx.fillStyle = "#0f172a";
  ctx.fillRect(0, 0, w, h);

  // Subtle grid
  ctx.strokeStyle = "rgba(148,163,184,0.12)";
  ctx.lineWidth = 1;
  for (let x = 0; x < w; x += 40) {
    ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, h); ctx.stroke();
  }
  for (let y = 0; y < h; y += 40) {
    ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke();
  }

  const mapX = (x) => (mirror ? (1 - x) * w : x * w);
  const mapY = (y) => y * h;

  // Draw index fingertip motion trail
  if (trail.length > 1) {
    ctx.strokeStyle = "rgba(34, 211, 238, 0.55)";
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    trail.forEach((pt, idx) => {
      const px = mapX(pt[0]);
      const py = mapY(pt[1]);
      if (idx === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    });
    ctx.stroke();
  }

  if (!frame || !frame.landmarks || frame.landmarks.length !== 21) {
    ctx.fillStyle = "#94a3b8";
    ctx.font = "14px system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("No hand detected in this frame", w / 2, h / 2);
    return;
  }

  const lms = frame.landmarks;
  ctx.lineWidth = 3;
  ctx.strokeStyle = "#6366f1";
  ctx.lineCap = "round";
  for (const [a, b] of HAND_CONNECTIONS) {
    ctx.beginPath();
    ctx.moveTo(mapX(lms[a][0]), mapY(lms[a][1]));
    ctx.lineTo(mapX(lms[b][0]), mapY(lms[b][1]));
    ctx.stroke();
  }
  for (let i = 0; i < lms.length; i++) {
    const px = mapX(lms[i][0]);
    const py = mapY(lms[i][1]);
    const isKey = i === 0 || i === 4 || i === 8 || i === 12 || i === 16 || i === 20;
    ctx.beginPath();
    ctx.arc(px, py, isKey ? 5.5 : 3.5, 0, Math.PI * 2);
    ctx.fillStyle = i === 0 ? "#f59e0b" : isKey ? "#22d3ee" : "#f8fafc";
    ctx.fill();
    ctx.lineWidth = 1.4;
    ctx.strokeStyle = "#0f172a";
    ctx.stroke();
  }
}
