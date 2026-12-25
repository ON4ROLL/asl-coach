// Shared camera + MediaPipe setup for the live page and the recording tool.
// Runs fully in the browser. No video ever leaves the device.
const params = new URLSearchParams(location.search);
// ?mp=<url> overrides where the MediaPipe bundle is loaded from (used by tests).
const MP_BASE =
  params.get("mp") ||
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.5.0";
const MODEL_BASE = "https://storage.googleapis.com/mediapipe-models";

import { USED_MESH } from "./face_models.js";
import { BROW_DOTS } from "./markers.js";
const BROW_DOT_POINTS = Object.values(BROW_DOTS).flat();

export const vision = await import(`${MP_BASE}/vision_bundle.mjs`);
const { FilesetResolver, HandLandmarker, FaceLandmarker, DrawingUtils } = vision;

// The blendshapes and pose values the four grammar markers depend on.
export const BROW_SHAPES = [
  "browInnerUp",
  "browOuterUpLeft",
  "browOuterUpRight",
  "browDownLeft",
  "browDownRight",
];

// Face points we keep when recording: brows, eyes, irises, lips and face oval.
export const FACE_KEEP = (() => {
  const sets = [
    FaceLandmarker.FACE_LANDMARKS_LEFT_EYEBROW,
    FaceLandmarker.FACE_LANDMARKS_RIGHT_EYEBROW,
    FaceLandmarker.FACE_LANDMARKS_LEFT_EYE,
    FaceLandmarker.FACE_LANDMARKS_RIGHT_EYE,
    FaceLandmarker.FACE_LANDMARKS_LEFT_IRIS,
    FaceLandmarker.FACE_LANDMARKS_RIGHT_IRIS,
    FaceLandmarker.FACE_LANDMARKS_LIPS,
    FaceLandmarker.FACE_LANDMARKS_FACE_OVAL,
  ];
  // Nose tip (origin for hand position) plus every point the trained face models measure.
  const keep = new Set([1, ...USED_MESH, ...BROW_DOT_POINTS]);
  for (const s of sets) for (const c of s) keep.add(c.start).add(c.end);
  return [...keep].sort((a, b) => a - b);
})();

export async function createTrackers() {
  const files = await FilesetResolver.forVisionTasks(`${MP_BASE}/wasm`);
  const make = async (Task, options) => {
    try {
      return await Task.createFromOptions(files, {
        ...options,
        baseOptions: { ...options.baseOptions, delegate: "GPU" },
      });
    } catch {
      return await Task.createFromOptions(files, {
        ...options,
        baseOptions: { ...options.baseOptions, delegate: "CPU" },
      });
    }
  };
  const hands = await make(HandLandmarker, {
    baseOptions: {
      modelAssetPath: `${MODEL_BASE}/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task`,
    },
    runningMode: "VIDEO",
    numHands: 2,
  });
  const face = await make(FaceLandmarker, {
    baseOptions: {
      modelAssetPath: `${MODEL_BASE}/face_landmarker/face_landmarker/float16/latest/face_landmarker.task`,
    },
    runningMode: "VIDEO",
    numFaces: 1,
    outputFaceBlendshapes: true,
    outputFacialTransformationMatrixes: true,
  });
  return { hands, face };
}

export async function startCamera(video) {
  const stream = await navigator.mediaDevices.getUserMedia({
    video: { width: 640, height: 480, facingMode: "user" },
    audio: false,
  });
  video.srcObject = stream;
  await video.play();
}

// Head yaw and pitch in degrees from MediaPipe's 4x4 column-major face matrix.
export function headAngles(matrix) {
  if (!matrix) return null;
  const m = matrix.data;
  const deg = 180 / Math.PI;
  return {
    yaw: Math.atan2(m[8], m[10]) * deg,
    pitch: Math.asin(Math.max(-1, Math.min(1, -m[9]))) * deg,
  };
}

// One frame in a plain shape that is easy to draw, record and feed to a model.
export function readFrame(trackers, video, now) {
  const h = trackers.hands.detectForVideo(video, now);
  const f = trackers.face.detectForVideo(video, now);
  const blend = {};
  for (const c of f.faceBlendshapes?.[0]?.categories ?? [])
    blend[c.categoryName] = c.score;
  return {
    t: now,
    hands: h.landmarks.map((points, i) => ({
      // MediaPipe names hands as seen in a mirrored selfie image.
      side: h.handedness?.[i]?.[0]?.categoryName ?? "Unknown",
      points,
    })),
    face: f.faceLandmarks?.[0] ?? null,
    blend,
    head: headAngles(f.facialTransformationMatrixes?.[0]),
  };
}

export function drawFrame(canvas, video, frame) {
  if (canvas.width !== video.videoWidth) {
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
  }
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  const draw = new DrawingUtils(ctx);
  if (frame.face) {
    const line = (set, color, lineWidth = 1) =>
      draw.drawConnectors(frame.face, set, { color, lineWidth });
    line(FaceLandmarker.FACE_LANDMARKS_TESSELATION, "#ffffff30", 0.5);
    line(FaceLandmarker.FACE_LANDMARKS_FACE_OVAL, "#e0e0e0");
    line(FaceLandmarker.FACE_LANDMARKS_LIPS, "#e0e0e0");
    line(FaceLandmarker.FACE_LANDMARKS_LEFT_EYE, "#e0e0e0");
    line(FaceLandmarker.FACE_LANDMARKS_RIGHT_EYE, "#e0e0e0");
    line(FaceLandmarker.FACE_LANDMARKS_LEFT_EYEBROW, "#ffd23f", 3);
    line(FaceLandmarker.FACE_LANDMARKS_RIGHT_EYEBROW, "#ffd23f", 3);
  }
  if (frame.face) {
    // The three dots the brow measure uses on each brow: outer end, middle, inner end.
    const dots = BROW_DOT_POINTS.map((i) => frame.face[i]).filter(Boolean);
    draw.drawLandmarks(dots, { color: "#ff4d6d", fillColor: "#ffffff", radius: 4, lineWidth: 2 });
  }
  for (const hand of frame.hands) {
    draw.drawConnectors(hand.points, HandLandmarker.HAND_CONNECTIONS, {
      color: "#3ddc97",
      lineWidth: 3,
    });
    draw.drawLandmarks(hand.points, { color: "#ffffff", radius: 2 });
  }
}

// Calls onFrame once per new camera frame until the returned stop() is called.
export function runLoop(trackers, video, onFrame) {
  let last = -1;
  let running = true;
  const tick = () => {
    if (!running) return;
    if (video.readyState >= 2 && video.currentTime !== last) {
      last = video.currentTime;
      onFrame(readFrame(trackers, video, performance.now()));
    }
    requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
  return () => (running = false);
}
