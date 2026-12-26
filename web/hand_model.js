// The hand sign model in plain JavaScript: features from MediaPipe landmarks
// and the small network trained by training/train_hand.py. No ML library.
// Everything here mirrors training/data.py and train_hand.py; a parity test
// checks that both sides give the same numbers.

export const FRAMES = 32;
export const FEATURES = 45;
const NOSE = 1, EYE_A = 33, EYE_B = 263;

// MediaPipe names hands as if the camera image were mirrored. Our camera
// frames are not mirrored, so its "Left" is the signer's own right hand.
export const ownSide = (label) => (label === "Left" ? "right" : label === "Right" ? "left" : label);

const xy = (p) => (p ? [p.x ?? p[0], p.y ?? p[1]] : null);
const median = (values) => {
  const v = values.filter(Number.isFinite).sort((a, b) => a - b);
  if (!v.length) return NaN;
  const mid = v.length >> 1;
  return v.length % 2 ? v[mid] : (v[mid - 1] + v[mid]) / 2;
};
// numpy rounds halves to the nearest even number; Math.round does not.
const roundEven = (v) => {
  const r = Math.round(v);
  return Math.abs(v % 1) === 0.5 && r % 2 !== 0 ? r - 1 : r;
};

// Turns a stretch of frames into the model's input: FRAMES rows of FEATURES.
// Each frame is { hands: [{ side: "left" | "right", points }], face }, where
// side is the signer's own hand and face is indexable by mesh point number.
// Returns null if no hand was seen at all.
export function clipFeatures(frames) {
  const hand = (frame, side) => frame.hands?.find((h) => h.side === side)?.points ?? null;
  const count = (side) => frames.filter((f) => hand(f, side)).length;
  const useLeft = count("left") > count("right");
  const side = useLeft ? "left" : "right";

  const noses = frames.map((f) => xy(f.face?.[NOSE]));
  const gaps = frames.map((f) => {
    const a = xy(f.face?.[EYE_A]), b = xy(f.face?.[EYE_B]);
    return a && b ? Math.hypot(a[0] - b[0], a[1] - b[1]) : NaN;
  });
  // Frames where the face was lost use the clip's typical values.
  const seenNoses = noses.filter(Boolean);
  const typicalNose = seenNoses.length
    ? [median(seenNoses.map((n) => n[0])), median(seenNoses.map((n) => n[1]))]
    : [0.5, 0.5];
  const typicalGap = gaps.some(Number.isFinite) ? median(gaps) : 0.1;

  const rows = [];
  frames.forEach((frame, i) => {
    const points = hand(frame, side);
    if (!points) return; // only frames where the signing hand is visible
    const p = points.map(xy);
    const wrist = p[0];
    const nose = noses[i] ?? typicalNose;
    const gap = Math.max(Number.isFinite(gaps[i]) ? gaps[i] : typicalGap, 1e-3);
    let size = 1e-3;
    for (const q of p) size = Math.max(size, Math.abs(q[0] - wrist[0]), Math.abs(q[1] - wrist[1]));
    const flip = useLeft ? -1 : 1; // mirror so the model only ever sees a right hand
    const row = new Float32Array(FEATURES);
    p.forEach((q, k) => {
      row[k * 2] = (flip * (q[0] - wrist[0])) / size;
      row[k * 2 + 1] = (q[1] - wrist[1]) / size;
    });
    row[42] = (flip * (wrist[0] - nose[0])) / gap;
    row[43] = (wrist[1] - nose[1]) / gap;
    row[44] = 1;
    rows.push(row);
  });
  if (!rows.length) return null;
  const out = [];
  for (let t = 0; t < FRAMES; t++)
    out.push(rows[roundEven((t * (rows.length - 1)) / (FRAMES - 1))]);
  return out;
}

// The model learned from tall phone videos (9 wide by 16 high; measured on the
// data as 0.58). MediaPipe gives x and y as shares of the picture's width and
// height, so the same hand looks about three times narrower in those numbers
// on a wide webcam picture. Live frames are stretched back to the shape the
// model knows before it sees them.
export const TRAIN_ASPECT = 9 / 16;

// Live and recorded frames from landmarks.js carry MediaPipe's own hand labels.
// `aspect` is the camera picture's width / height.
export const asModelFrame = (frame, swapHands = false, aspect = TRAIN_ASPECT) => {
  const k = aspect / TRAIN_ASPECT;
  const fit = (p) => (p ? [(p.x ?? p[0]) * k, p.y ?? p[1]] : p);
  const face = frame.face ? { [NOSE]: fit(frame.face[NOSE]), [EYE_A]: fit(frame.face[EYE_A]), [EYE_B]: fit(frame.face[EYE_B]) } : frame.face;
  return {
    face,
    hands: frame.hands.map((h) => {
      const side = ownSide(h.side);
      return { side: swapHands ? (side === "left" ? "right" : "left") : side, points: h.points.map(fit) };
    }),
  };
};

function float16s(base64) {
  const bytes = Uint8Array.from(atob(base64), (c) => c.charCodeAt(0));
  const out = new Float32Array(bytes.length / 2);
  for (let i = 0; i < out.length; i++) {
    const h = bytes[2 * i] | (bytes[2 * i + 1] << 8);
    const sign = h & 0x8000 ? -1 : 1, exp = (h >> 10) & 0x1f, frac = h & 0x3ff;
    out[i] = sign * (exp === 0 ? frac * 2 ** -24 : exp === 31 ? (frac ? NaN : Infinity) : (1 + frac / 1024) * 2 ** (exp - 15));
  }
  return out;
}

// Unpacks the JSON written by train_hand.py into typed arrays.
export function prepare(file) {
  if (file.format !== "asl-coach-hand/1") throw new Error("not a hand model file");
  const t = Object.fromEntries(Object.entries(file.tensors).map(([k, v]) => [k, float16s(v.data)]));
  return { signs: file.signs, width: file.width, metrics: file.metrics ?? {}, t };
}

export async function loadHandModel(url = "hand_model.json") {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`could not load ${url}`);
  return prepare(await response.json());
}

// Convolution over time with a kernel of 3, then ReLU. x is rows of `inputs` values.
function conv(x, weight, bias, inputs, outputs) {
  const steps = x.length;
  const out = [];
  for (let s = 0; s < steps; s++) {
    const row = new Float32Array(outputs);
    for (let o = 0; o < outputs; o++) {
      let sum = bias[o];
      for (let k = 0; k < 3; k++) {
        const source = x[s + k - 1];
        if (!source) continue; // zero padding at both ends
        const base = (o * inputs) * 3 + k;
        for (let c = 0; c < inputs; c++) sum += weight[base + c * 3] * source[c];
      }
      row[o] = sum > 0 ? sum : 0;
    }
    out.push(row);
  }
  return out;
}

const sigmoid = (v) => 1 / (1 + Math.exp(-v));

// One direction of the GRU. Returns the hidden state at every step.
function gru(x, t, way, size, reverse) {
  const wi = t[`gru${way}.weight_ih`], wh = t[`gru${way}.weight_hh`];
  const bi = t[`gru${way}.bias_ih`], bh = t[`gru${way}.bias_hh`];
  let h = new Float32Array(size);
  const out = new Array(x.length);
  const a = new Float32Array(3 * size), b = new Float32Array(3 * size);
  for (let n = 0; n < x.length; n++) {
    const s = reverse ? x.length - 1 - n : n;
    const input = x[s];
    for (let g = 0; g < 3 * size; g++) {
      let sa = bi[g], sb = bh[g];
      const base = g * size;
      for (let j = 0; j < size; j++) {
        sa += wi[base + j] * input[j];
        sb += wh[base + j] * h[j];
      }
      a[g] = sa;
      b[g] = sb;
    }
    const next = new Float32Array(size);
    for (let j = 0; j < size; j++) {
      const r = sigmoid(a[j] + b[j]);
      const z = sigmoid(a[size + j] + b[size + j]);
      const candidate = Math.tanh(a[2 * size + j] + r * b[2 * size + j]);
      next[j] = (1 - z) * candidate + z * h[j];
    }
    out[s] = h = next;
  }
  return out;
}

// Scores one clip of features. Returns { sign, scores, logits }; scores sum to 1.
export function classifySign(model, features) {
  const { t, width, signs } = model;
  const h1 = conv(features, t["conv1.weight"], t["conv1.bias"], FEATURES, width);
  const h2 = conv(h1, t["conv2.weight"], t["conv2.bias"], width, width);
  const forward = gru(h2, t, "", width, false);
  const backward = gru(h2, t, "_reverse", width, true);
  const mean = new Float32Array(2 * width);
  for (let s = 0; s < h2.length; s++)
    for (let j = 0; j < width; j++) {
      mean[j] += forward[s][j] / h2.length;
      mean[width + j] += backward[s][j] / h2.length;
    }
  const logits = signs.map((_, c) => {
    let sum = t["head.bias"][c];
    for (let j = 0; j < 2 * width; j++) sum += t["head.weight"][c * 2 * width + j] * mean[j];
    return sum;
  });
  const top = Math.max(...logits);
  const exp = logits.map((v) => Math.exp(v - top));
  const total = exp.reduce((x, y) => x + y, 0);
  const scores = exp.map((v) => v / total);
  return { sign: signs[scores.indexOf(Math.max(...scores))], scores, logits };
}
