// One practice round: checks the hands and the face of a recording together.
// Pure functions, no page or camera, so they can be tested on their own.
import { classify, faceTrack, MARKER_NAMES, RULES } from "./markers.js";
import { asModelFrame } from "./hand_model.js";
import { scoreWindows, alignSigns, seenSigns, scoreWith, ALIGN } from "./align.js";
import { emotion } from "./face_models.js";
import { pointStretches } from "./point.js";

const FACE_DOES = {
  neutral: "relaxed brows and a still head",
  yes_no: "raised brows",
  wh: "furrowed brows",
  negation: "a head shake",
};
const FEELING_SIGNS = ["happy", "sick"];
const PAD = 300; // the face may start a little before the hands and end a little after

// Share of [start, end] covered by the given [from, to] stretches.
export function coverage(stretches, start, end) {
  if (!(end > start)) return 0;
  const covered = stretches.reduce((sum, [a, b]) => sum + Math.max(0, Math.min(b, end) - Math.max(a, start)), 0);
  return Math.min(1, covered / (end - start));
}

// frames: live frames from landmarks.js (each with t, hands, face, blend, head
//   and, for the emotion model, shape).
// task: { signs: [ids the hand model should find, in order], marker }.
// handModel and faceModels may be null; the round then checks what it can.
export function analyseRound({ frames, baseline, task, handModel = null, faceModels = null, swapHands = false, aspect, rules = RULES }) {
  const out = { task, duration: frames.length ? frames.at(-1).t - frames[0].t : 0 };

  // Hands: find each expected sign in the recording.
  let span = null;
  // Signs checked by rule (YOU, a point at the camera) are set apart from the model's signs.
  const ruleSigns = new Set(task.ruleSigns ?? []);
  const modelSigns = task.signs.filter((id) => !ruleSigns.has(id));
  const points = ruleSigns.size ? pointStretches(frames, aspect ?? 4 / 3) : [];
  // The hand moving into and out of a point is part of the point, so a little time either side counts too.
  const AROUND = 300;
  const pointing = (t) => points.some(([a, b]) => t >= a - AROUND && t <= b + AROUND);
  if (handModel && task.signs.length) {
    // The camera cannot be trusted to say which hand is the left one, and a
    // mixed-up side turns most signs into other signs. So the recording is
    // scored both ways and the reading the model is surer about is kept.
    // `swapHands` picks the other one, in case that guess is wrong.
    // Frames where the learner is pointing are kept away from the model: it never learned a point.
    const forModel = frames.map((f) => (pointing(f.t) ? { ...f, hands: [] } : f));
    const read = (swap) => scoreWindows(forModel.map((f) => ({ ...asModelFrame(f, swap, aspect), t: f.t })), scoreWith(handModel));
    const sureness = (windows) => {
      const tops = windows.map((w) => Math.max(...w.scores)).sort((a, b) => b - a).slice(0, 3);
      return tops.length ? tops.reduce((a, b) => a + b, 0) / tops.length : 0;
    };
    const both = [read(false), read(true)];
    const guess = sureness(both[1]) > sureness(both[0]) ? 1 : 0;
    out.sidesSwapped = Boolean(swapHands ? 1 - guess : guess);
    const windows = both[out.sidesSwapped ? 1 : 0];
    const found = alignSigns(windows, modelSigns, handModel.signs);
    // Put the rule signs back in sentence order. A point counts when it comes
    // on the right side of the model signs next to it.
    let next = 0;
    out.signs = task.signs.map((id, i) => {
      if (!ruleSigns.has(id)) return found[next++];
      const before = found.slice(0, next).filter((s) => s.start !== undefined).at(-1);
      const after = found.slice(next).find((s) => s.start !== undefined);
      const stretch = points.find(([a, b]) => (!before || b > before.start) && (!after || a < after.end));
      return stretch ? { sign: id, rule: true, start: stretch[0], end: stretch[1], made: true } : { sign: id, rule: true, made: false };
    });
    // What the coach saw: the model's signs, with each point shown as YOU. A model
    // reading that sits mostly inside a point is the point itself and is left out.
    const inPoint = (w) => points.some(([a, b]) => Math.min(w.end, b + AROUND) - Math.max(w.start, a - AROUND) > (w.end - w.start) / 2);
    out.seen = [
      ...seenSigns(windows, handModel.signs).filter((w) => !inPoint(w)),
      ...out.signs.filter((x) => x.rule && x.made).map((x) => ({ sign: x.sign, start: x.start, end: x.end, rule: true })),
    ].sort((a, b) => a.start - b.start);
    // "While signing" is the time the hands were up. It does not depend on
    // whether the signs themselves were recognised.
    const up = frames.filter((f) => f.hands.length > 0);
    if (up.length >= ALIGN.minimumFrames) span = [up[0].t, up.at(-1).t];
    out.handsSeen = frames.some((f) => f.hands.length > 0);
  }

  // Face: judged over the time the learner was signing, when we know it.
  const during = span ? frames.filter((f) => f.t >= span[0] - PAD && f.t <= span[1] + PAD) : frames;
  out.span = span ?? (frames.length ? [frames[0].t, frames.at(-1).t] : null);
  out.judgedOverSigning = Boolean(span);
  out.face = classify(during, baseline, rules);
  out.track = faceTrack(frames, baseline, rules);
  out.faceCorrect = out.face.marker === task.marker;
  if (out.span) {
    const [a, b] = out.span;
    out.timing = {
      raised: coverage(out.track.raised, a, b),
      furrowed: coverage(out.track.furrowed, a, b),
      shaking: coverage(out.track.shakes, a, b),
    };
  }

  // Extra: what feeling the face showed. Shown, never scored.
  if (faceModels && baseline.shape) {
    const feeling = emotion(faceModels, during.map((f) => f.shape), baseline.shape);
    if (feeling) out.emotion = { label: feeling.label, score: Math.max(...feeling.scores) };
  }

  // The face only counts as right when it was also held while the hands were up.
  const heldShare = out.timing && { yes_no: out.timing.raised, wh: out.timing.furrowed, negation: out.timing.shaking }[task.marker];
  out.held = out.judgedOverSigning && heldShare !== undefined ? { share: heldShare, ok: heldShare >= rules.held } : null;
  if (out.held && !out.held.ok) out.faceCorrect = false;

  out.signsCorrect = out.signs ? out.signs.every((s) => s.made) : null;
  out.correct = out.faceCorrect && out.signsCorrect !== false;
  return out;
}

const percent = (v) => `${Math.round(v * 100)}%`;

// Plain-language feedback for a finished round. `gloss(id)` names a sign.
export function feedback(result, gloss) {
  const { task } = result;
  const lines = { signs: [], face: [], mirror: [] };
  for (const s of result.signs ?? []) {
    if (s.rule) lines.signs.push(s.made
      ? { ok: true, text: `${gloss(s.sign)}: seen, you pointed at the camera` }
      : { ok: false, text: `${gloss(s.sign)}: not seen. Point your index finger at the camera, other fingers closed.` });
    else if (s.made) lines.signs.push({ ok: true, text: `${gloss(s.sign)}: seen (${percent(s.score)} sure)` });
    else if (s.start === undefined) lines.signs.push({ ok: false, text: `${gloss(s.sign)}: not found in the recording` });
    else if (s.looksLike !== s.sign) lines.signs.push({ ok: false, text: `${gloss(s.sign)}: not clear, it looked more like ${gloss(s.looksLike)}` });
    else lines.signs.push({ ok: false, text: `${gloss(s.sign)}: not clear enough (${percent(s.score)} sure)` });
  }

  const got = result.face.marker;
  const markerRight = got === task.marker;
  if (!got) lines.face.push({ ok: false, text: result.face.reason });
  else if (markerRight) lines.face.push({ ok: true, text: `${MARKER_NAMES[got]}: ${result.face.reason}` });
  else lines.face.push({ ok: false, text: `The coach saw ${FACE_DOES[got]}, but this needs ${FACE_DOES[task.marker]}. ${result.face.reason}` });

  if (markerRight && result.held) {
    const what = { yes_no: "Brows were raised", wh: "Brows were furrowed", negation: "Your head was shaking" }[task.marker];
    lines.face.push({
      ok: result.held.ok,
      text: `${what} for ${percent(result.held.share)} of the time your hands were up.${result.held.ok ? "" : " Keep it going from the first sign to the last."}`,
    });
  }

  if (result.seen?.length) lines.mirror.push(`Signs the coach saw: ${result.seen.map((s) => gloss(s.sign)).join(", ")}.`);
  else if (result.signs) lines.mirror.push(result.handsSeen ? "The coach could not make out a sign it knows." : "No hand was seen in the recording.");
  if (got) lines.mirror.push(`Your face showed ${FACE_DOES[got]}, which marks a ${MARKER_NAMES[got].toLowerCase()}.`);
  if (got && !markerRight)
    lines.mirror.push(`So it reads as a ${MARKER_NAMES[got].toLowerCase()}, not a ${MARKER_NAMES[task.marker].toLowerCase()}.`);
  // The feeling model is a rough extra. It is only shown where the task has a feeling sign,
  // because raised brows on a question can look like fear or surprise to it.
  if (result.emotion && task.signs.some((id) => FEELING_SIGNS.includes(id))) lines.mirror.push(`Feeling the face model read: ${result.emotion.label} (${percent(result.emotion.score)}). This is a rough extra and is not scored.`);
  return lines;
}

export { ALIGN, FACE_DOES };
