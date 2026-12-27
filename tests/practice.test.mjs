// Sign alignment, face timing and the practice round, on made-up recordings.
import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { alignSigns, seenSigns, scoreWindows } from "../web/align.js";
import { analyseRound, feedback, coverage } from "../web/practice.js";
import { faceTrack, swingIndexes, countSwings, tune, evaluateClips, RULES } from "../web/markers.js";
import { prepare } from "../web/hand_model.js";
import { SENTENCES } from "../web/sentences.js";
import { SIGNS } from "../web/signs.js";

const SIGN_IDS = ["mom", "dad", "dog"];
const one = (sign, p = 0.9) => SIGN_IDS.map((s) => (s === sign ? p : (1 - p) / 2));
const win = (start, end, sign, p) => ({ start, end, scores: one(sign, p) });

test("signs are placed in order on the windows that fit them best", () => {
  const windows = [win(0, 700, "mom"), win(400, 1100, "dog", 0.5), win(800, 1500, "dad"), win(1600, 2300, "dog")];
  const got = alignSigns(windows, ["mom", "dad", "dog"], SIGN_IDS);
  assert.deepEqual(got.map((s) => [s.start, s.made]), [[0, true], [800, true], [1600, true]]);
});

test("a wrong sign is reported with what it looked like", () => {
  const got = alignSigns([win(0, 700, "mom"), win(800, 1500, "dog")], ["mom", "dad"], SIGN_IDS);
  assert.equal(got[0].made, true);
  assert.equal(got[1].made, false);
  assert.equal(got[1].looksLike, "dog");
});

test("a recording with room for only one sign leaves the second unplaced", () => {
  const got = alignSigns([win(0, 700, "mom")], ["mom", "dad"], SIGN_IDS);
  assert.equal(got[0].made, true);
  assert.deepEqual(got[1], { sign: "dad", made: false });
  assert.deepEqual(alignSigns([], ["mom"], SIGN_IDS), [{ sign: "mom", made: false }]);
});

test("what the coach saw keeps confident windows, in time order, without repeats", () => {
  const windows = [win(900, 1600, "dad", 0.95), win(0, 700, "mom", 0.8), win(200, 900, "mom", 0.7), win(1700, 2400, "dad", 0.7), win(2500, 3200, "dog", 0.4)];
  assert.deepEqual(seenSigns(windows, SIGN_IDS).map((s) => s.sign), ["mom", "dad"]);
});

test("windows are only scored where a hand is visible", () => {
  const frames = [];
  for (let t = 0; t <= 3000; t += 50)
    frames.push({ t, face: null, hands: t >= 1000 && t <= 2000 ? [{ side: "right", points: Array.from({ length: 21 }, (_, k) => [0.5 + k * 0.01, 0.5]) }] : [] });
  const windows = scoreWindows(frames, () => ({ scores: [1, 0, 0] }));
  assert.ok(windows.length > 0);
  assert.ok(windows.every((w) => w.start >= 1000 && w.end <= 2000));
  assert.deepEqual(scoreWindows(frames.map((f) => ({ ...f, hands: [] })), () => ({ scores: [1] })), []);
});

// A made-up face recording: 30 frames a second, with brows and head as given.
const blend = (up, down) => ({ browInnerUp: up, browOuterUpLeft: up, browOuterUpRight: up, browDownLeft: down, browDownRight: down });
const face = (seconds, at) =>
  Array.from({ length: seconds * 30 }, (_, i) => {
    const t = (i * 1000) / 30;
    const { up = 0.1, down = 0.1, yaw = 0 } = at(t);
    return { t, blend: blend(up, down), head: { yaw, pitch: 0 }, hands: [], face: null, gap: 0.3 };
  });
const baseline = { up: 0.1, down: 0.1, gap: 0.3 };

test("the face track finds when brows were raised and when the head shook", () => {
  const frames = face(4, (t) => ({ up: t >= 1000 && t < 2000 ? 0.6 : 0.1, yaw: t >= 2500 && t < 3500 ? 12 * Math.sin((t - 2500) / 80) : 0 }));
  const track = faceTrack(frames, baseline);
  assert.equal(track.raised.length, 1);
  assert.ok(Math.abs(track.raised[0][0] - 1000) < 50 && Math.abs(track.raised[0][1] - 2000) < 50);
  assert.equal(track.furrowed.length, 0);
  assert.equal(track.shakes.length, 1);
  assert.ok(track.shakes[0][0] >= 2000 && track.shakes[0][1] <= 3600);
});

test("swing positions agree with the swing count and skip missing values", () => {
  const yaw = Array.from({ length: 60 }, (_, i) => (i % 7 === 0 ? NaN : 10 * Math.sin(i / 5)));
  assert.equal(swingIndexes(yaw).length, countSwings(yaw));
  assert.ok(swingIndexes(yaw).every((i) => Number.isFinite(yaw[i])));
});

test("coverage is the share of the span the stretches fill", () => {
  assert.equal(coverage([[0, 500], [900, 2000]], 0, 1000), 0.6);
  assert.equal(coverage([], 0, 1000), 0);
});

test("a face-only round is right when the face matches and says why when it does not", () => {
  const raised = face(3, () => ({ up: 0.6 }));
  const task = { signs: ["hungry"], marker: "yes_no" };
  const good = analyseRound({ frames: raised, baseline, task });
  assert.equal(good.faceCorrect, true);
  assert.equal(good.signsCorrect, null);
  assert.equal(good.correct, true);
  const bad = analyseRound({ frames: face(3, () => ({})), baseline, task });
  assert.equal(bad.correct, false);
  const lines = feedback(bad, (id) => id.toUpperCase());
  assert.match(lines.face[0].text, /needs raised brows/);
  assert.match(lines.mirror.join(" "), /reads as a neutral statement, not a yes\/no question/);
});

test("a round with the hand model runs end to end and reports a missing hand", () => {
  const model = prepare(JSON.parse(readFileSync(new URL("./fixtures/hand_model_tiny.json", import.meta.url))));
  const frames = face(3, () => ({ up: 0.6 }));
  const none = analyseRound({ frames, baseline, task: { signs: ["hungry"], marker: "yes_no" }, handModel: model });
  assert.equal(none.signsCorrect, false);
  assert.equal(none.correct, false);
  assert.match(feedback(none, (id) => id).mirror[0], /No hand was seen/);
  // With a hand in view every expected sign gets a window and a score.
  for (const f of frames) if (f.t > 500 && f.t < 2500) f.hands = [{ side: "Left", points: Array.from({ length: 21 }, (_, k) => ({ x: 0.4 + 0.01 * k, y: 0.5 + 0.005 * ((k * 7) % 5) })) }];
  const some = analyseRound({ frames, baseline, task: { signs: ["hungry"], marker: "yes_no" }, handModel: model });
  assert.equal(typeof some.signs[0].score, "number");
  assert.equal(some.judgedOverSigning, true);
  assert.ok(some.timing.raised > 0.9);
});

test("every sentence has a source, a marker and only known sign ids", async () => {
  const { RULE_SIGNS } = await import("../web/signs.js");
  const ids = new Set([...SIGNS, ...RULE_SIGNS].map((s) => s.id));
  for (const s of SENTENCES) {
    assert.match(s.source, /^https:\/\/www\.lifeprint\.com\//);
    assert.ok(["yes_no", "wh"].includes(s.marker));
    assert.equal(s.reviewed, false);
    assert.ok(s.words.some((w) => w.sign), `${s.gloss} has a sign the coach can check`);
    for (const w of s.words) assert.ok(w.sign === null || ids.has(w.sign));
    assert.equal(s.marker === "wh", s.words.some((w) => ["who", "where", "why"].includes(w.sign)));
  }
});

test("tuning on a clips file never scores worse than the starting thresholds", () => {
  // Someone whose raised brows only reach 0.2: the starting bar of 0.15 above a 0.1 rest misses them.
  const clip = (marker, at) => ({ marker, frames: face(2, at) });
  const file = { clips: [clip("neutral", () => ({})), clip("neutral", () => ({})), clip("yes_no", () => ({ up: 0.2 })), clip("yes_no", () => ({ up: 0.21 })), clip("wh", () => ({ down: 0.25 }))] };
  const before = evaluateClips(file, RULES).correct;
  const got = tune(file);
  assert.equal(before, 3);
  assert.equal(got.before, 3);
  assert.equal(got.correct, 5);
  assert.ok(got.rules.browUp < RULES.browUp);
});

import { torso } from "../web/replay.js";
test("the estimated torso sits below the shoulders, chest above stomach above hips", () => {
  const body = torso([400, 300], [600, 300]);
  assert.deepEqual(body.chest, [500, 360]);
  assert.ok(body.chest[1] < body.stomach[1] && body.stomach[1] < body.hipL[1]);
  assert.ok(body.hipL[0] > 400 && body.hipR[0] < 600 && body.hipL[0] < body.hipR[0]);
  // Same result whichever shoulder comes first, and tilted shoulders tilt the torso.
  assert.deepEqual(torso([600, 300], [400, 300]).stomach, body.stomach);
  assert.ok(torso([400, 280], [600, 320]).stomach[0] < 500);
  assert.equal(torso(null, [1, 1]), null);
});

test("every sign has a cue, and a missing part is null, never an empty guess", () => {
  for (const s of SIGNS) {
    assert.deepEqual(Object.keys(s.cue), ["hand", "where", "move"], s.id);
    assert.ok(Object.values(s.cue).some(Boolean), `${s.id} says something`);
    for (const v of Object.values(s.cue)) assert.ok(v === null || (typeof v === "string" && v.length > 2 && v.length < 60));
  }
  assert.equal(SIGNS.find((s) => s.id === "hungry").cue.hand, "C hand");
});

test("a handshape drawing is shown only where the note names that handshape and the file exists", async () => {
  const { shapePicture } = await import("../web/signs.js");
  const { existsSync } = await import("node:fs");
  for (const s of SIGNS) {
    const p = shapePicture(s);
    if (!p) continue;
    assert.ok(existsSync(new URL(`../web/${p.src}`, import.meta.url)), p.src);
    assert.ok(s.cue.hand, s.id);
  }
  assert.equal(shapePicture(SIGNS.find((s) => s.id === "hungry")).name, "C hand");
  assert.equal(shapePicture(SIGNS.find((s) => s.id === "mom")), null);
});

test("the whole stretch with a hand is scored as one window too", async () => {
  const { scoreWindows } = await import("../web/align.js");
  const points = Array.from({ length: 21 }, (_, i) => [0.5 + i * 0.002, 0.5 + i * 0.001]);
  const frames = Array.from({ length: 30 }, (_, i) => ({ t: i * 100, hands: i >= 5 && i <= 20 ? [{ side: "right", points }] : [], face: { 1: [0.5, 0.3], 33: [0.45, 0.28], 263: [0.55, 0.28] } }));
  const windows = scoreWindows(frames, () => ({ scores: [1] }));
  assert.ok(windows.some((w) => w.start === 500 && w.end === 2000));
});

test("a round keeps whichever hand side the model is surer about", () => {
  const model = prepare(JSON.parse(readFileSync(new URL("./fixtures/hand_model_tiny.json", import.meta.url))));
  const points = Array.from({ length: 21 }, (_, i) => ({ x: 0.5 + i * 0.004, y: 0.5 + i * 0.002 }));
  const face = []; face[1] = { x: 0.5, y: 0.3 }; face[33] = { x: 0.45, y: 0.28 }; face[263] = { x: 0.55, y: 0.28 };
  const frames = Array.from({ length: 20 }, (_, i) => ({ t: i * 100, hands: [{ side: "Left", points }], face, blend: {} }));
  const a = analyseRound({ frames, baseline, task: { signs: ["hungry"], marker: "yes_no" }, handModel: model });
  const b = analyseRound({ frames, baseline, task: { signs: ["hungry"], marker: "yes_no" }, handModel: model, swapHands: true });
  assert.equal(typeof a.sidesSwapped, "boolean");
  assert.equal(b.sidesSwapped, !a.sidesSwapped);
});

test("YOU is found by the pointing rule, kept away from the model, and placed after HUNGRY", () => {
  const model = prepare(JSON.parse(readFileSync(new URL("./fixtures/hand_model_tiny.json", import.meta.url))));
  const flat = Array.from({ length: 21 }, (_, k) => ({ x: 0.4 + 0.01 * k, y: 0.5 + 0.005 * ((k * 7) % 5), z: 0 }));
  // A point at the camera: index finger straight along -z, other fingers folded.
  const point = Array.from({ length: 21 }, () => ({ x: 0.5, y: 0.6, z: 0 }));
  for (const [m, x] of [[5, 0.47], [9, 0.49], [13, 0.51], [17, 0.53]]) {
    point[m] = { x, y: 0.5, z: 0 };
    (m === 5 ? [1, 2, 3] : [1, 1.2, 0.4]).forEach((k, i) => { point[m + 1 + i] = { x, y: 0.5, z: -0.03 * k }; });
  }
  const frames = face(4, () => ({ up: 0.6 }));
  for (const f of frames) f.hands = f.t > 300 && f.t < 2000 ? [{ side: "Left", points: flat }] : f.t >= 2000 && f.t < 3000 ? [{ side: "Left", points: point }] : [];
  const task = { signs: ["hungry", "you"], ruleSigns: ["you"], marker: "yes_no" };
  const r = analyseRound({ frames, baseline, task, handModel: model, aspect: 1 });
  assert.equal(r.signs.length, 2);
  assert.equal(r.signs[1].sign, "you");
  assert.equal(r.signs[1].made, true);
  assert.ok(r.signs[0].end === undefined || r.signs[0].end < 2000, "HUNGRY is not scored on the pointing frames");
  const lines = feedback(r, (id) => id.toUpperCase());
  assert.match(lines.signs[1].text, /YOU: seen/);
  assert.ok(r.seen.some((x) => x.sign === "you"), "the point shows up as YOU in what the coach saw");
  assert.ok(r.seen.every((x) => x.rule || x.end <= 2000 + 300), "no model sign is reported inside the point");
  // Without the point, YOU is reported as missing and the hands are not right.
  for (const f of frames) if (f.t >= 2000) f.hands = [];
  const none = analyseRound({ frames, baseline, task, handModel: model, aspect: 1 });
  assert.equal(none.signs[1].made, false);
  assert.equal(none.signsCorrect, false);
});
