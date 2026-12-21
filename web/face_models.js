// Trained face models: brow state per frame and emotion per clip.
//
// Both were trained on RAVDESS Facial Landmark Tracking (training/train_ravdess.py)
// from the standard 68 face points. Here MediaPipe's mesh is converted to the
// same 68 points and measured with the same formulas as training/face_features.py.
// Keep the two files in step: tests/face_features_parity.test.mjs checks them.

// MediaPipe mesh index for each of the 68 points, in order.
export const MESH_TO_68 = [
  162, 234, 93, 58, 172, 136, 149, 148, 152, 377, 378, 365, 397, 288, 323, 454, 389, // jaw 0-16
  70, 63, 105, 66, 107, // right brow 17-21, outer to inner
  336, 296, 334, 293, 300, // left brow 22-26, inner to outer
  168, 197, 5, 4, // nose bridge 27-30
  75, 97, 2, 326, 305, // nose base 31-35
  33, 160, 158, 133, 153, 144, // right eye 36-41
  362, 385, 387, 263, 373, 380, // left eye 42-47
  61, 39, 37, 0, 267, 269, 291, 405, 314, 17, 84, 181, // outer lips 48-59
  78, 82, 13, 312, 308, 317, 14, 87, // inner lips 60-67
];
// The only points the measurements use. The recording tool keeps these.
export const USED_68 = [17, 19, 21, 22, 24, 26, 27, 33, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 51, 54, 57, 62, 66];
export const USED_MESH = USED_68.map((i) => MESH_TO_68[i]);

// `at(meshIndex)` returns a point as { x, y } or [x, y]. Returns the 68 points
// as [x, y] pairs (only the used ones are filled in), or null if any is missing.
// `aspect` is image width / height: MediaPipe gives x and y as shares of the
// image, so x is stretched back to make distances true to shape.
export function to68(at, aspect = 1) {
  const pts = new Array(68).fill(null);
  for (const i of USED_68) {
    const p = at(MESH_TO_68[i]);
    if (!p) return null;
    pts[i] = [(p.x ?? p[0]) * aspect, p.y ?? p[1]];
  }
  return pts;
}

// Same nine measurements as measure() in training/face_features.py.
export function measure(pts) {
  const dx = pts[45][0] - pts[36][0];
  const dy = pts[45][1] - pts[36][1];
  const angle = Math.atan2(dy, dx);
  const cos = Math.cos(angle);
  const sin = Math.sin(angle);
  const x = (i) => pts[i][0] * cos + pts[i][1] * sin;
  const y = (i) => -pts[i][0] * sin + pts[i][1] * cos;
  const mean = (f, ...idx) => idx.reduce((sum, i) => sum + f(i), 0) / idx.length;
  const width = Math.max(Math.abs(x(45) - x(36)), 1e-6);
  const height = Math.max(Math.abs(y(33) - y(27)), 1e-6);
  const eyeY = mean(y, 36, 39, 42, 45);
  return [
    (eyeY - mean(y, 21, 22)) / height,
    (eyeY - mean(y, 19, 24)) / height,
    (eyeY - mean(y, 17, 26)) / height,
    Math.abs(x(22) - x(21)) / width,
    (mean(y, 40, 41, 46, 47) - mean(y, 37, 38, 43, 44)) / height,
    Math.abs(x(54) - x(48)) / width,
    (y(66) - y(62)) / height,
    (mean(y, 51, 57) - mean(y, 48, 54)) / height,
    (y(51) - y(33)) / height,
  ];
}

// Measurements for a live frame (whole mesh) or a recorded one (kept points).
export function frameMeasure(frame, where = null, aspect = 4 / 3) {
  if (!frame.face) return null;
  const pts = to68((i) => (where ? frame.face[where.get(i)] : frame.face[i]), aspect);
  return pts && measure(pts);
}

const column = (rows, j) => rows.map((r) => r[j]);
function percentile(values, q) {
  const v = [...values].sort((a, b) => a - b);
  const pos = (v.length - 1) * q;
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  return v[lo] + (v[hi] - v[lo]) * (pos - lo);
}

// The person's neutral face: the median of each measurement.
export function neutralMeasure(rows) {
  const ok = rows.filter(Boolean);
  return ok.length ? ok[0].map((_, j) => percentile(column(ok, j), 0.5)) : null;
}

export const relative = (m, neutral) => m.map((v, j) => v - neutral[j]);

// One row of 36 for a clip: mean, spread, low and high of each measurement.
export function clipSummary(rel) {
  const n = rel.length;
  const cols = rel[0].map((_, j) => column(rel, j));
  const means = cols.map((c) => c.reduce((a, b) => a + b, 0) / n);
  const stds = cols.map((c, j) => Math.sqrt(c.reduce((a, b) => a + (b - means[j]) ** 2, 0) / n));
  return [...means, ...stds, ...cols.map((c) => percentile(c, 0.1)), ...cols.map((c) => percentile(c, 0.9))];
}

// Runs a small exported network. Returns { label, scores } with scores summing to 1.
export function run(model, input) {
  const z = input.map((v, j) => (v - model.mean[j]) / model.scale[j]);
  const hidden = model.w1.map((w, i) => Math.max(0, w.reduce((sum, wj, j) => sum + wj * z[j], model.b1[i])));
  const logits = model.w2.map((w, i) => w.reduce((sum, wj, j) => sum + wj * hidden[j], model.b2[i]));
  const top = Math.max(...logits);
  const exp = logits.map((v) => Math.exp(v - top));
  const total = exp.reduce((a, b) => a + b, 0);
  const scores = exp.map((v) => v / total);
  return { label: model.outputs[scores.indexOf(Math.max(...scores))], scores, logits };
}

export async function loadModels(url = "face_models.json") {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`could not load ${url}`);
  return response.json();
}

// Brow state for one frame: "neutral", "raised" or "furrowed".
export function browState(models, m, neutral) {
  return run(models.brow, relative(m, neutral).slice(0, models.brow.inputs.length));
}

// Emotion over a stretch of frames. Needs about a second of face to be meaningful.
export function emotion(models, rows, neutral) {
  const rel = rows.filter(Boolean).map((m) => relative(m, neutral));
  return rel.length >= 5 ? run(models.emotion, clipSummary(rel)) : null;
}

// The facial marker for a clip using the brow model in place of the brow rules.
// Head shake still comes from the rule, since the training data has none.
export function markerFromModel(models, rows, neutral, headSwings, rules) {
  const states = rows.filter(Boolean).map((m) => browState(models, m, neutral).label);
  if (states.length < 3) return { marker: null };
  const share = (s) => states.filter((v) => v === s).length / states.length;
  const raised = share("raised");
  const furrowed = share("furrowed");
  let marker = "neutral";
  if (headSwings >= rules.swings) marker = "negation";
  else if (raised >= rules.held && raised >= furrowed) marker = "yes_no";
  else if (furrowed >= rules.held) marker = "wh";
  return { marker, raised, furrowed };
}
