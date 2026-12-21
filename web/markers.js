// Rule-based check of the four facial grammar markers. No training data.
//
// It reads three signals that MediaPipe already gives us for every frame:
// brows raised, brows furrowed, and head yaw (turning left and right). Each is
// compared with the learner's own neutral face, so a person whose resting
// brows sit low is not read as asking a wh-question all the time.

export const MARKERS = ["neutral", "yes_no", "wh", "negation"];
export const MARKER_NAMES = {
  neutral: "Neutral statement",
  yes_no: "Yes/no question",
  wh: "Wh-question",
  negation: "Negation",
};

// Starting values, to be tuned against real test clips.
export const RULES = {
  browUp: 0.15, // rise in the raised-brow signal above neutral that counts
  browDown: 0.12, // rise in the furrowed-brow signal above neutral that counts
  held: 0.4, // share of the clip a brow position must be held
  swing: 5, // degrees of head turn that count as one swing of a shake
  swings: 2, // swings needed for a head shake (left, right, left is 2)
};

const median = (values) => {
  const v = values.filter(Number.isFinite).sort((a, b) => a - b);
  if (!v.length) return 0;
  const mid = v.length >> 1;
  return v.length % 2 ? v[mid] : (v[mid - 1] + v[mid]) / 2;
};

// Works on live frames and on recorded frames: both carry { blend, head }.
export function signals(frame) {
  const b = frame.blend ?? {};
  if (b.browInnerUp === undefined) return null; // face not seen
  return {
    up: Math.max(b.browInnerUp, ((b.browOuterUpLeft ?? 0) + (b.browOuterUpRight ?? 0)) / 2),
    down: ((b.browDownLeft ?? 0) + (b.browDownRight ?? 0)) / 2,
    yaw: frame.head?.yaw ?? NaN,
  };
}

// The learner's resting face, from frames where they look at the camera relaxed.
export function calibrate(frames) {
  const s = frames.map(signals).filter(Boolean);
  if (!s.length) return null;
  return { up: median(s.map((x) => x.up)), down: median(s.map((x) => x.down)), frames: s.length };
}

// Counts left-right swings of at least `threshold` degrees in a yaw series.
export function countSwings(yaw, threshold = RULES.swing) {
  const y = yaw.filter(Number.isFinite);
  if (y.length < 3) return 0;
  // Light smoothing so landmark jitter is not counted as movement.
  const smooth = y.map((_, i) => (y[Math.max(0, i - 1)] + y[i] + y[Math.min(y.length - 1, i + 1)]) / 3);
  let swings = 0;
  let direction = 0; // +1 turning one way, -1 the other, 0 not moving yet
  let high = smooth[0]; // furthest point reached while turning one way
  let low = smooth[0]; // furthest point reached while turning the other way
  for (const v of smooth) {
    if (direction >= 0) high = Math.max(high, v);
    if (direction <= 0) low = Math.min(low, v);
    if (direction >= 0 && high - v >= threshold) {
      if (direction > 0) swings++;
      direction = -1;
      low = v;
    } else if (direction <= 0 && v - low >= threshold) {
      if (direction < 0) swings++;
      direction = 1;
      high = v;
    }
  }
  return swings;
}

// Decides which marker a clip shows and says why.
export function classify(frames, baseline, rules = RULES) {
  const s = frames.map(signals).filter(Boolean);
  if (s.length < 3 || !baseline) return { marker: null, reason: "Face not seen for long enough." };
  const share = (test) => s.filter(test).length / s.length;
  const evidence = {
    browsUpShare: share((x) => x.up - baseline.up >= rules.browUp),
    browsDownShare: share((x) => x.down - baseline.down >= rules.browDown),
    headSwings: countSwings(s.map((x) => x.yaw), rules.swing),
  };
  let marker = "neutral";
  let reason = "Brows stayed near your neutral face and your head stayed still.";
  if (evidence.headSwings >= rules.swings) {
    marker = "negation";
    reason = `Your head shook side to side (${evidence.headSwings} swings).`;
  } else if (evidence.browsUpShare >= rules.held && evidence.browsUpShare >= evidence.browsDownShare) {
    marker = "yes_no";
    reason = `Brows were raised for ${Math.round(evidence.browsUpShare * 100)}% of the clip.`;
  } else if (evidence.browsDownShare >= rules.held) {
    marker = "wh";
    reason = `Brows were furrowed for ${Math.round(evidence.browsDownShare * 100)}% of the clip.`;
  }
  return { marker, reason, evidence };
}

// Scores a downloaded clips file from the recording tool. The person's own
// neutral clips set the baseline; every clip is then classified by the rules.
export function evaluateClips(file, rules = RULES) {
  const neutral = file.clips.filter((c) => c.marker === "neutral").flatMap((c) => c.frames);
  const baseline = calibrate(neutral);
  if (!baseline) return { error: "The file needs at least one neutral clip to set the baseline." };
  const matrix = Object.fromEntries(MARKERS.map((m) => [m, Object.fromEntries(MARKERS.map((n) => [n, 0]))]));
  const rows = file.clips.map((clip, i) => {
    const result = classify(clip.frames, baseline, rules);
    if (result.marker) matrix[clip.marker][result.marker]++;
    return { clip: i + 1, sentence: clip.sentence, expected: clip.marker, got: result.marker, reason: result.reason };
  });
  const scored = rows.filter((r) => r.got);
  const correct = scored.filter((r) => r.got === r.expected).length;
  return { baseline, matrix, rows, correct, total: scored.length, accuracy: scored.length ? correct / scored.length : 0 };
}
