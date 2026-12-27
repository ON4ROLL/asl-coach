// YOU is not one of the 25 signs the hand model learned, and the training data
// has no clips of it. It is a plain point: the index finger aimed at the person
// you are talking to, which for a learner at a webcam is the camera. So it is
// checked with a rule on the hand points, not with the model, and it is not
// part of the model's accuracy figure.
// Sources: Lifeprint's indexing page ("you just point at the person you are
// talking to") and Handspeak's YOU entry (index finger pointing toward a listener).
export const POINT = {
  straight: 0.8, // tip-to-knuckle distance over the finger's own length: above this the finger is straight
  curled: 0.75, // below this a finger counts as curled
  forward: 0.45, // share of the index finger's direction that must aim at the camera
  minimum: 200, // milliseconds the point must last
  gap: 250, // breaks shorter than this do not end a point
};

const FINGERS = { index: [5, 6, 7, 8], middle: [9, 10, 11, 12], ring: [13, 14, 15, 16], pinky: [17, 18, 19, 20] };

// Points in one unit for all three directions. MediaPipe gives x and z as
// shares of the picture's width and y as a share of its height.
const scaled = (points, aspect) => points.map((p) => [(p.x ?? p[0]) * aspect, p.y ?? p[1], (p.z ?? p[2] ?? 0) * aspect]);
const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);

// How straight one finger is: 1 when fully extended, well under 1 when curled.
function straightness(p, [mcp, pip, dip, tip]) {
  const length = dist(p[mcp], p[pip]) + dist(p[pip], p[dip]) + dist(p[dip], p[tip]);
  return length > 0 ? dist(p[mcp], p[tip]) / length : 0;
}

// Is this hand pointing its index finger at the camera, with the other fingers curled?
export function pointsAtCamera(points, aspect = 4 / 3, rules = POINT) {
  if (!points || points.length < 21) return false;
  const p = scaled(points, aspect);
  if (straightness(p, FINGERS.index) < rules.straight) return false;
  const others = ["middle", "ring", "pinky"].filter((f) => straightness(p, FINGERS[f]) < rules.curled).length;
  if (others < 2) return false; // one stray finger is forgiven
  const [mcp, , , tip] = FINGERS.index;
  const length = dist(p[mcp], p[tip]);
  // MediaPipe's z gets smaller toward the camera.
  return length > 0 && (p[mcp][2] - p[tip][2]) / length >= rules.forward;
}

// Stretches of time [start, end] where some hand points at the camera.
export function pointStretches(frames, aspect = 4 / 3, rules = POINT) {
  const out = [];
  for (const f of frames) {
    if (!f.hands?.some((h) => pointsAtCamera(h.points, aspect, rules))) continue;
    const last = out.at(-1);
    if (last && f.t - last[1] <= rules.gap) last[1] = f.t;
    else out.push([f.t, f.t]);
  }
  return out.filter(([a, b]) => b - a >= rules.minimum);
}
