// Finds the signs inside a longer recording.
//
// The hand model was trained on clips of one sign each. To use it on a whole
// sentence we score many short windows of the recording, then pick the
// windows that best match the signs the learner was asked for, in order.
import { clipFeatures, classifySign } from "./hand_model.js";

export const ALIGN = {
  lengths: [700, 1200, 1800], // window lengths in milliseconds; the whole stretch with a hand is always tried too
  hop: 200, // step between window starts
  minimumFrames: 4, // hand frames a window needs before it is scored
  overlap: 150, // neighbouring signs may share this much time
  match: 0.5, // score a sign needs to count as made
  seen: 0.6, // score a window needs to show up in "what the coach saw"
};

// Scores every window. `frames` are model frames with a time `t` in ms.
// `score(features)` returns { scores } over model.signs; passed in so tests can fake it.
export function scoreWindows(frames, score, options = ALIGN) {
  const withHand = frames.filter((f) => f.hands?.length);
  if (!withHand.length) return [];
  const first = withHand[0].t, last = withHand.at(-1).t;
  const windows = [];
  for (const length of options.lengths)
    for (let start = first; start === first || start + length <= last + options.hop; start += options.hop) {
      const end = Math.min(start + length, last);
      const inside = frames.filter((f) => f.t >= start && f.t <= end);
      if (inside.filter((f) => f.hands?.length).length < options.minimumFrames) continue;
      const features = clipFeatures(inside);
      if (features) windows.push({ start, end, scores: score(features).scores });
    }
  // The model was trained on whole clips of one sign, so also score everything from the
  // first to the last frame with a hand. For a single sign this is usually the best fit.
  if (withHand.length >= options.minimumFrames && !windows.some((w) => w.start === first && w.end === last)) {
    const features = clipFeatures(frames.filter((f) => f.t >= first && f.t <= last));
    if (features) windows.push({ start: first, end: last, scores: score(features).scores });
  }
  return windows;
}

// Picks one window per expected sign, in order and without overlap, so that
// the signs fit as well as they can. Returns one entry per expected sign:
// { sign, start, end, score, made, looksLike } or { sign, made: false } if no
// window was left for it.
export function alignSigns(windows, expected, signs, options = ALIGN) {
  const column = expected.map((id) => signs.indexOf(id));
  const order = [...windows].sort((a, b) => a.end - b.end);
  const log = (w, k) => Math.log(Math.max(w.scores[column[k]], 1e-6));
  // best[k][w]: best total when sign k sits in window w.
  const best = [], from = [];
  expected.forEach((_, k) => {
    best.push(order.map((w, i) => {
      if (k === 0) return log(w, 0);
      let top = -Infinity, arg = -1;
      order.forEach((prev, j) => {
        if (prev.end <= w.start + options.overlap && prev.start < w.start && best[k - 1][j] > top) { top = best[k - 1][j]; arg = j; }
      });
      (from[k] ??= [])[i] = arg;
      return arg < 0 ? -Infinity : top + log(w, k);
    }));
  });
  const result = expected.map((sign) => ({ sign, made: false }));
  // Use as many of the signs as the recording has room for, starting from the first.
  for (let count = expected.length; count > 0; count--) {
    let i = best[count - 1].reduce((arg, v, j, all) => (v > (all[arg] ?? -Infinity) ? j : arg), 0);
    if (!order.length || best[count - 1][i] === -Infinity) continue;
    for (let k = count - 1; k >= 0; k--) {
      const w = order[i];
      const score = w.scores[column[k]];
      const top = w.scores.indexOf(Math.max(...w.scores));
      result[k] = { sign: expected[k], start: w.start, end: w.end, score, made: score >= options.match, looksLike: signs[top] };
      i = from[k]?.[i] ?? -1;
    }
    break;
  }
  return result;
}

// What the coach saw without being told what to expect: the most confident
// windows that do not overlap, in time order, with repeats merged.
export function seenSigns(windows, signs, options = ALIGN) {
  const ranked = windows
    .map((w) => ({ ...w, score: Math.max(...w.scores) }))
    .map((w) => ({ ...w, sign: signs[w.scores.indexOf(w.score)] }))
    .filter((w) => w.score >= options.seen)
    .sort((a, b) => b.score - a.score);
  const kept = [];
  for (const w of ranked)
    if (kept.every((k) => w.end <= k.start + options.overlap || w.start >= k.end - options.overlap)) kept.push(w);
  kept.sort((a, b) => a.start - b.start);
  return kept.filter((w, i) => i === 0 || w.sign !== kept[i - 1].sign).map(({ sign, start, end, score }) => ({ sign, start, end, score }));
}

export const scoreWith = (model) => (features) => classifySign(model, features);
