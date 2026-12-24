// One practice round: checks the hands and the face of a recording together.
// Pure functions, no page or camera, so they can be tested on their own.
import { classify, faceTrack, MARKER_NAMES, RULES } from "./markers.js";
import { asModelFrame } from "./hand_model.js";
import { scoreWindows, alignSigns, seenSigns, scoreWith, ALIGN } from "./align.js";
import { emotion } from "./face_models.js";

const FACE_DOES = {
  neutral: "relaxed brows and a still head",
  yes_no: "raised brows",
  wh: "furrowed brows",
  negation: "a head shake",
};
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
export function analyseRound({ frames, baseline, task, handModel = null, faceModels = null, swapHands = false, rules = RULES }) {
  const out = { task, duration: frames.length ? frames.at(-1).t - frames[0].t : 0 };

  // Hands: find each expected sign in the recording.
  let span = null;
  if (handModel && task.signs.length) {
    const windows = scoreWindows(frames.map((f) => ({ ...asModelFrame(f, swapHands), t: f.t })), scoreWith(handModel));
    out.signs = alignSigns(windows, task.signs, handModel.signs);
    out.seen = seenSigns(windows, handModel.signs);
    const placed = out.signs.filter((s) => s.start !== undefined);
    if (placed.length) span = [Math.min(...placed.map((s) => s.start)), Math.max(...placed.map((s) => s.end))];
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
    if (s.made) lines.signs.push({ ok: true, text: `${gloss(s.sign)}: seen (${percent(s.score)} sure)` });
    else if (s.start === undefined) lines.signs.push({ ok: false, text: `${gloss(s.sign)}: not found in the recording` });
    else if (s.looksLike !== s.sign) lines.signs.push({ ok: false, text: `${gloss(s.sign)}: not clear, it looked more like ${gloss(s.looksLike)}` });
    else lines.signs.push({ ok: false, text: `${gloss(s.sign)}: not clear enough (${percent(s.score)} sure)` });
  }

  const got = result.face.marker;
  if (!got) lines.face.push({ ok: false, text: result.face.reason });
  else if (result.faceCorrect) lines.face.push({ ok: true, text: `${MARKER_NAMES[got]}: ${result.face.reason}` });
  else lines.face.push({ ok: false, text: `The coach saw ${FACE_DOES[got]}, but this needs ${FACE_DOES[task.marker]}. ${result.face.reason}` });

  const t = result.timing;
  if (t && got && result.judgedOverSigning) {
    const held = { yes_no: ["Brows were raised", t.raised], wh: ["Brows were furrowed", t.furrowed], negation: ["Your head was shaking", t.shaking] }[task.marker];
    if (held) lines.face.push({ ok: held[1] >= RULES.held, text: `${held[0]} for ${percent(held[1])} of the time your hands were signing.` });
  }

  if (result.seen?.length) lines.mirror.push(`Signs the coach saw: ${result.seen.map((s) => gloss(s.sign)).join(", ")}.`);
  else if (result.signs) lines.mirror.push(result.handsSeen ? "The coach could not make out a sign it knows." : "No hand was seen in the recording.");
  if (got) lines.mirror.push(`Your face showed ${FACE_DOES[got]}, which marks a ${MARKER_NAMES[got].toLowerCase()}.`);
  if (got && !result.faceCorrect)
    lines.mirror.push(`So it reads as a ${MARKER_NAMES[got].toLowerCase()}, not a ${MARKER_NAMES[task.marker].toLowerCase()}.`);
  if (result.emotion) lines.mirror.push(`Feeling the face model read: ${result.emotion.label} (${percent(result.emotion.score)}). This is a rough extra and is not scored.`);
  return lines;
}

export { ALIGN, FACE_DOES };
