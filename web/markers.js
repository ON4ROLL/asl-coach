// Rule-based check of the four facial grammar markers. No training data.
//
// It reads the signals MediaPipe already gives us for every frame: brows
// raised, brows furrowed, and head yaw (turning left and right). For the furrow
// it also measures the brows directly: the muscle that furrows them pulls the
// inner ends of the brows toward each other, and a camera can see that even
// when the furrow is too slight for MediaPipe's own furrow score. Each is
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
  browDown: 0.08, // rise in the furrowed-brow signal above neutral that counts
  held: 0.4, // share of the clip a brow position must be held
  swing: 5, // degrees of head turn that count as one swing of a shake
  swings: 2, // swings needed for a head shake (left, right, left is 2)
  squeeze: 0.05, // how much narrower the gap between the brows must get (5%)
  minimumSqueeze: 0.02, // noise floor for the brow gap
  personalShare: 0.5, // share of a learner's own brow range that counts, once measured
  minimum: 0.03, // never go below this, or camera noise would count as movement
  lift: 0.035, // rise of the three brow dots, as a share of the distance between the eyes
  headTilt: 8, // degrees the head may tilt from its resting position before the point-based furrow signs are ignored
  innerDrop: 0.02, // how far the inner dot must sink compared with the outer dot for a furrow
};

// Thresholds tuned on this device (see "Score test clips") replace the starting values.
export const TUNED_KEY = "asl-coach-rules";
try {
  const saved = globalThis.localStorage?.getItem(TUNED_KEY);
  if (saved) Object.assign(RULES, JSON.parse(saved), { tuned: true });
} catch {
  // no storage (tests, private mode): keep the starting values
}

const median = (values) => {
  const v = values.filter(Number.isFinite).sort((a, b) => a - b);
  if (!v.length) return 0;
  const mid = v.length >> 1;
  return v.length % 2 ? v[mid] : (v[mid - 1] + v[mid]) / 2;
};

// Face mesh points: the inner end of each brow (two points per brow) and the
// outer corner of each eye.
const BROW_INNER = [[55, 285], [107, 336]];
const EYE_OUTER = [33, 263];

// Three dots on each brow: outer end, middle and inner end (face mesh points).
export const BROW_DOTS = { outer: [70, 300], middle: [105, 334], inner: [107, 336] };

// Height of each brow dot above the line through the outer eye corners, as a
// share of the distance between the eyes, averaged over the two brows.
// Returns { outer, middle, inner, lift, tilt }: lift is the mean of the three
// and rises when the brows go up; tilt is inner minus outer and falls when the
// inner ends are pulled down in a furrow. `at` is as for browGap.
export function browDots(at) {
  const xy = (i) => { const p = at(i); return p ? [p.x ?? p[0], p.y ?? p[1]] : null; };
  const a = xy(EYE_OUTER[0]), b = xy(EYE_OUTER[1]);
  if (!a || !b) return null;
  const dx = b[0] - a[0], dy = b[1] - a[1];
  const eyes2 = dx * dx + dy * dy;
  if (!(eyes2 > 0)) return null;
  const height = (i) => { const p = xy(i); return p ? Math.abs(dx * (p[1] - a[1]) - dy * (p[0] - a[0])) / eyes2 : NaN; };
  const out = {};
  for (const [name, [right, left]] of Object.entries(BROW_DOTS)) out[name] = (height(right) + height(left)) / 2;
  if (![out.outer, out.middle, out.inner].every(Number.isFinite)) return null;
  out.lift = (out.outer + out.middle + out.inner) / 3;
  out.tilt = out.inner - out.outer;
  return out;
}

// Gap between the inner brow ends as a share of the distance between the eyes.
// Dividing by the eye distance keeps it steady when the learner moves closer,
// further away or turns their head a little. `at` returns the point for a mesh
// index, as { x, y } or [x, y].
export function browGap(at) {
  const xy = (i) => { const p = at(i); return p ? [p.x ?? p[0], p.y ?? p[1]] : null; };
  const dist = (i, j) => { const a = xy(i), b = xy(j); return a && b ? Math.hypot(a[0] - b[0], a[1] - b[1]) : NaN; };
  const eyes = dist(...EYE_OUTER);
  if (!(eyes > 0)) return NaN;
  return (dist(...BROW_INNER[0]) + dist(...BROW_INNER[1])) / 2 / eyes;
}

// Works on live frames and on recorded frames: both carry { blend, head }.
// Live frames carry the whole face mesh; recorded ones get `gap` filled in by
// evaluateClips because they only keep some of the points.
export function signals(frame) {
  const b = frame.blend ?? {};
  if (b.browInnerUp === undefined) return null; // face not seen
  const dots = frame.dots ?? (frame.face ? browDots((i) => frame.face[i]) : null);
  return {
    lift: dots?.lift ?? NaN,
    tilt: dots?.tilt ?? NaN,
    gap: frame.gap ?? (frame.face ? browGap((i) => frame.face[i]) : NaN),
    up: Math.max(b.browInnerUp, ((b.browOuterUpLeft ?? 0) + (b.browOuterUpRight ?? 0)) / 2),
    down: ((b.browDownLeft ?? 0) + (b.browDownRight ?? 0)) / 2,
    yaw: frame.head?.yaw ?? NaN,
    pitch: frame.head?.pitch ?? NaN,
  };
}

// The learner's resting face, from frames where they look at the camera relaxed.
export function calibrate(frames) {
  const s = frames.map(signals).filter(Boolean);
  if (!s.length) return null;
  return {
    up: median(s.map((x) => x.up)),
    down: median(s.map((x) => x.down)),
    gap: median(s.map((x) => x.gap)), // 0 if the brow points were not available
    lift: median(s.map((x) => x.lift)), // 0 if the brow dots were not available
    tilt: median(s.map((x) => x.tilt)),
    pitch: median(s.map((x) => x.pitch).filter(Number.isFinite)), // head tilt while relaxed
    frames: s.length,
  };
}

// How far this learner's brows actually move. Faces differ a lot here: many
// people can raise their brows much further than they can furrow them. So the
// learner shows us their own raise and furrow once, and the bar for each is set
// at a share of that personal range instead of one number for everybody. The
// bar only ever gets easier than the default, never harder.
export function personalise(neutral, raisedFrames, furrowedFrames, rules = RULES) {
  if (!neutral) return null;
  const strong = (frames, key) => {
    const v = frames.map(signals).filter(Boolean).map((x) => x[key]).sort((a, b) => a - b);
    return v.length ? v[Math.floor(v.length * 0.8)] : NaN; // a held position, not one spike
  };
  const bar = (range, standard) =>
    Number.isFinite(range) ? Math.max(rules.minimum, Math.min(standard, range * rules.personalShare)) : standard;
  const upRange = strong(raisedFrames, "up") - neutral.up;
  const downRange = strong(furrowedFrames, "down") - neutral.down;
  // How much narrower the brow gap got while furrowing, as a share of neutral.
  const gaps = furrowedFrames.map(signals).filter(Boolean).map((x) => x.gap).filter(Number.isFinite).sort((a, b) => b - a);
  const squeezeRange = neutral.gap && gaps.length ? 1 - gaps[Math.floor(gaps.length * 0.8)] / neutral.gap : NaN;
  return {
    ...neutral,
    upRange,
    downRange,
    browUp: bar(upRange, rules.browUp),
    browDown: bar(downRange, rules.browDown),
    squeezeRange,
    browSqueeze: Number.isFinite(squeezeRange)
      ? Math.max(rules.minimumSqueeze, Math.min(rules.squeeze, squeezeRange * rules.personalShare))
      : rules.squeeze,
  };
}

// Finds left-right swings of at least `threshold` degrees in a yaw series.
// Returns the position in the series where each swing was completed.
export function swingIndexes(yaw, threshold = RULES.swing) {
  const index = yaw.map((v, i) => i).filter((i) => Number.isFinite(yaw[i]));
  const y = index.map((i) => yaw[i]);
  if (y.length < 3) return [];
  // Light smoothing so landmark jitter is not counted as movement.
  const smooth = y.map((_, i) => (y[Math.max(0, i - 1)] + y[i] + y[Math.min(y.length - 1, i + 1)]) / 3);
  const found = [];
  let direction = 0; // +1 turning one way, -1 the other, 0 not moving yet
  let high = smooth[0]; // furthest point reached while turning one way
  let low = smooth[0]; // furthest point reached while turning the other way
  smooth.forEach((v, i) => {
    if (direction >= 0) high = Math.max(high, v);
    if (direction <= 0) low = Math.min(low, v);
    if (direction >= 0 && high - v >= threshold) {
      if (direction > 0) found.push(index[i]);
      direction = -1;
      low = v;
    } else if (direction <= 0 && v - low >= threshold) {
      if (direction < 0) found.push(index[i]);
      direction = 1;
      high = v;
    }
  });
  return found;
}

export const countSwings = (yaw, threshold = RULES.swing) => swingIndexes(yaw, threshold).length;

// The two brow tests, shared by the clip check and the timeline. A brow counts
// as raised if MediaPipe's own score rose or the three dots rose; as furrowed
// if the furrow score rose, the brows pulled together, or the inner dot sank
// compared with the outer one. Raised wins when both fire.
export function browTests(baseline, rules = RULES) {
  const bar = bars(baseline, rules);
  const hasDots = baseline.lift > 0;
  // Tilting the head forward or back, as signers do with a question, changes how
  // the brow points sit in the flat picture and can look like a furrow. The
  // point-based furrow signs only count while the head is near its resting tilt.
  const level = (x) => !Number.isFinite(baseline.pitch) || !Number.isFinite(x.pitch) || Math.abs(x.pitch - baseline.pitch) <= rules.headTilt;
  const squeezed = (x) => baseline.gap > 0 && Number.isFinite(x.gap) && 1 - x.gap / baseline.gap >= bar.squeeze;
  const lifted = (x) => hasDots && x.lift - baseline.lift >= rules.lift;
  const innerSank = (x) => hasDots && baseline.tilt - x.tilt >= rules.innerDrop && !(x.lift - baseline.lift >= rules.lift / 2);
  const raised = (x) => x.up - baseline.up >= bar.up || lifted(x);
  const furrowed = (x) => x.down - baseline.down >= bar.down || (level(x) && (squeezed(x) || innerSank(x)));
  return { raised, furrowed, squeezed, lifted, innerSank };
}

// The bars a learner's brows must pass. Their own calibrated bars are used
// unless thresholds were tuned on this device, which then take over.
export function bars(baseline, rules = RULES) {
  const own = (key, standard) => (rules.tuned ? standard : baseline[key] ?? standard);
  return { up: own("browUp", rules.browUp), down: own("browDown", rules.browDown), squeeze: own("browSqueeze", rules.squeeze) };
}

// What the face is doing in every frame, for the timeline: brows raised,
// brows furrowed, and the stretches of time the head was shaking.
export function faceTrack(frames, baseline, rules = RULES) {
  const test = browTests(baseline, rules);
  const states = frames.map((frame) => {
    const x = signals(frame);
    if (!x) return { t: frame.t, seen: false, up: false, down: false, yaw: NaN };
    const up = test.raised(x);
    return { t: frame.t, seen: true, up, down: !up && test.furrowed(x), yaw: x.yaw };
  });
  const runs = (key) => {
    const out = [];
    let start = null;
    states.forEach((s, i) => {
      if (s[key] && start === null) start = s.t;
      const last = i === states.length - 1;
      if (start !== null && (!s[key] || last)) {
        const end = s[key] ? s.t : states[i - 1].t;
        out.push([start, end]);
        start = null;
      }
    });
    // A brow hovering at the bar switches on and off. Stretches less than a
    // third of a second apart are one stretch; what is left under 150 ms is a flicker.
    const joined = [];
    for (const run of out) {
      if (joined.length && run[0] - joined.at(-1)[1] <= 350) joined.at(-1)[1] = run[1];
      else joined.push([...run]);
    }
    return joined.filter(([a, b]) => b - a >= 150);
  };
  // Swings less than 1.2 seconds apart belong to the same head shake.
  const swings = swingIndexes(states.map((s) => s.yaw), rules.swing).map((i) => states[i].t);
  const shakes = [];
  for (const t of swings) {
    const current = shakes.at(-1);
    if (current && t - current.end <= 1200) { current.end = t; current.swings++; }
    else shakes.push({ start: t, end: t, swings: 1 });
  }
  return {
    states,
    raised: runs("up"),
    furrowed: runs("down"),
    shakes: shakes.filter((s) => s.swings >= rules.swings).map((s) => [s.start - 400, s.end]),
  };
}

// Decides which marker a clip shows and says why.
export function classify(frames, baseline, rules = RULES) {
  const s = frames.map(signals).filter(Boolean);
  if (s.length < 3 || !baseline) return { marker: null, reason: "Face not seen for long enough." };
  const share = (test) => s.filter(test).length / s.length;
  const test = browTests(baseline, rules);
  const evidence = {
    browsUpShare: share(test.raised),
    browsDownShare: share((x) => !test.raised(x) && test.furrowed(x)),
    browsSqueezedShare: share(test.squeezed),
    browsLiftedShare: share(test.lifted),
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
// If the person calibrated on the live page first, the file carries their
// personal brow bars and those are used with the clips' own neutral baseline.
export function evaluateClips(file, rules = RULES) {
  // Recorded frames keep only some face points, listed in face_indices.
  const where = new Map((file.face_indices ?? []).map((meshIndex, position) => [meshIndex, position]));
  for (const clip of file.clips)
    for (const frame of clip.frames)
      if (frame.face) {
        frame.gap ??= browGap((i) => frame.face[where.get(i)]);
        frame.dots ??= browDots((i) => frame.face[where.get(i)]);
      }
  const neutral = file.clips.filter((c) => c.marker === "neutral").flatMap((c) => c.frames);
  const measured = calibrate(neutral);
  const personal = file.calibration ?? {};
  const baseline = measured && {
    ...measured,
    browUp: personal.browUp,
    browDown: personal.browDown,
    browSqueeze: personal.browSqueeze,
  };
  if (!baseline) return { error: "The file needs at least one neutral clip to set the baseline." };
  const matrix = Object.fromEntries(MARKERS.map((m) => [m, Object.fromEntries(MARKERS.map((n) => [n, 0]))]));
  const rows = file.clips.map((clip, i) => {
    const result = classify(clip.frames, baseline, rules);
    if (result.marker) matrix[clip.marker][result.marker]++;
    return { clip: i + 1, sentence: clip.sentence, expected: clip.marker, got: result.marker, reason: result.reason,
      headSwings: result.evidence?.headSwings ?? 0, frames: clip.frames };
  });
  const scored = rows.filter((r) => r.got);
  const correct = scored.filter((r) => r.got === r.expected).length;
  return { baseline, matrix, rows, correct, total: scored.length, accuracy: scored.length ? correct / scored.length : 0 };
}

// Searches for the thresholds that score best on a clips file. Runs in the
// browser, so the clips never leave the device. With few clips the result
// fits those clips more than it fits the person, so treat it as a suggestion.
export function tune(file, start = RULES) {
  const grid = {
    browUp: [0.06, 0.09, 0.12, 0.15, 0.2],
    browDown: [0.03, 0.05, 0.08, 0.11],
    squeeze: [0.02, 0.03, 0.05, 0.08],
    lift: [0.02, 0.035, 0.05, 0.08],
    innerDrop: [0.012, 0.02, 0.03, 0.05],
    held: [0.25, 0.4, 0.55],
    swing: [3, 5, 7],
  };
  const score = (rules) => evaluateClips(file, { ...rules, tuned: true }).correct;
  let best = { ...start };
  let bestScore = score(best);
  const before = evaluateClips(file, start);
  // Two passes over one threshold at a time; a change must beat the current score to be kept.
  for (let pass = 0; pass < 2; pass++)
    for (const [key, values] of Object.entries(grid))
      for (const value of values) {
        const got = score({ ...best, [key]: value });
        if (got > bestScore) { bestScore = got; best = { ...best, [key]: value }; }
      }
  const rules = Object.fromEntries(Object.keys(grid).map((k) => [k, best[k]]));
  return { rules, correct: bestScore, total: before.total, before: before.correct };
}
