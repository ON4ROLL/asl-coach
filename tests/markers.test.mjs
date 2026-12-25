// Run with: node --test tests/markers.test.mjs
import test from "node:test";
import assert from "node:assert/strict";
import { browGap, calibrate, classify, countSwings, evaluateClips, personalise } from "../web/markers.js";

// Builds a made-up clip. These check the logic, not real-world accuracy.
function clip({ up = 0.05, down = 0.3, yaw = () => 0, n = 45 } = {}) {
  return Array.from({ length: n }, (_, i) => ({
    blend: {
      browInnerUp: up + 0.01 * Math.sin(i),
      browOuterUpLeft: up, browOuterUpRight: up,
      browDownLeft: down + 0.01 * Math.cos(i), browDownRight: down,
    },
    head: { yaw: yaw(i) + 0.4 * Math.sin(i * 1.7), pitch: 0 },
  }));
}
const shake = (i) => 12 * Math.sin((i / 45) * Math.PI * 4);
const base = calibrate(clip());

test("baseline is the resting brow position", () => {
  assert.ok(Math.abs(base.up - 0.05) < 0.02 && Math.abs(base.down - 0.3) < 0.02);
});
test("still face with resting brows is neutral", () => {
  assert.equal(classify(clip(), base).marker, "neutral");
});
test("raised brows is a yes/no question", () => {
  assert.equal(classify(clip({ up: 0.5 }), base).marker, "yes_no");
});
test("furrowed brows is a wh-question", () => {
  assert.equal(classify(clip({ down: 0.6 }), base).marker, "wh");
});
test("head shake is negation, even with furrowed brows", () => {
  assert.equal(classify(clip({ yaw: shake }), base).marker, "negation");
  assert.equal(classify(clip({ yaw: shake, down: 0.6 }), base).marker, "negation");
});
test("a brief brow flash is not held long enough", () => {
  const frames = clip();
  for (let i = 0; i < 8; i++) frames[i].blend.browInnerUp = 0.6;
  assert.equal(classify(frames, base).marker, "neutral");
});
test("one slow head turn or a head held to the side is not a shake", () => {
  assert.equal(countSwings(Array.from({ length: 45 }, (_, i) => i * 0.5)), 0);
  assert.equal(classify(clip({ yaw: () => 15 }), base).marker, "neutral");
  assert.equal(classify(clip({ yaw: (i) => (i < 20 ? 0 : 14) }), base).marker, "neutral");
});
test("a resting face that scores high on furrow is not read as wh", () => {
  const lowBrows = calibrate(clip({ down: 0.7 }));
  assert.equal(classify(clip({ down: 0.72 }), lowBrows).marker, "neutral");
});
test("no face gives no answer", () => {
  assert.equal(classify([{ blend: {}, head: null }], base).marker, null);
});
test("a clips file is scored against its own neutral clips", () => {
  const file = { clips: [
    { marker: "neutral", frames: clip() }, { marker: "yes_no", frames: clip({ up: 0.5 }) },
    { marker: "wh", frames: clip({ down: 0.6 }) }, { marker: "negation", frames: clip({ yaw: shake }) },
    { marker: "wh", frames: clip({ up: 0.5 }) },
  ] };
  const r = evaluateClips(file);
  assert.equal(r.correct, 4);
  assert.equal(r.total, 5);
  assert.equal(r.matrix.wh.yes_no, 1);
});

// A learner who can raise their brows a lot but furrow only a little.
const weakFurrow = personalise(base, clip({ up: 0.6 }), clip({ down: 0.38 }));
test("a weak furrow counts once the learner has shown their own range", () => {
  assert.equal(classify(clip({ down: 0.37 }), base).marker, "neutral"); // missed by the standard bar
  assert.equal(classify(clip({ down: 0.37 }), weakFurrow).marker, "wh");
  assert.equal(classify(clip(), weakFurrow).marker, "neutral");
  assert.equal(classify(clip({ up: 0.5 }), weakFurrow).marker, "yes_no");
});
test("personal bars never get harder than the standard or lower than the noise floor", () => {
  assert.ok(weakFurrow.browDown < 0.08 && weakFurrow.browDown >= 0.03);
  assert.equal(weakFurrow.browUp, 0.15); // big range keeps the standard bar
  const noRange = personalise(base, clip(), clip());
  assert.equal(noRange.browDown, 0.03);
  assert.equal(classify(clip(), noRange).marker, "neutral");
});
test("a clips file uses the personal bars it carries", () => {
  const clips = [{ marker: "neutral", frames: clip() }, { marker: "wh", frames: clip({ down: 0.37 }) }];
  assert.equal(evaluateClips({ clips }).correct, 1);
  assert.equal(evaluateClips({ clips, calibration: weakFurrow }).correct, 2);
});

// Brow gap tests. A made-up face: eyes 0.2 apart, inner brows `gap` apart.
function face(gap) {
  const pts = [];
  pts[33] = { x: 0.4, y: 0.5 }; pts[263] = { x: 0.6, y: 0.5 };
  pts[55] = { x: 0.5 - gap / 2, y: 0.45 }; pts[285] = { x: 0.5 + gap / 2, y: 0.45 };
  pts[107] = { x: 0.5 - gap / 2, y: 0.43 }; pts[336] = { x: 0.5 + gap / 2, y: 0.43 };
  return pts;
}
const withFace = (frames, gap) => frames.map((f, i) => ({ ...f, face: face(gap + 0.0003 * Math.sin(i)) }));
const baseGap = calibrate(withFace(clip(), 0.05));

test("brow gap is measured relative to the eyes, so distance from the camera does not matter", () => {
  assert.ok(Math.abs(browGap((i) => face(0.05)[i]) - 0.25) < 1e-9);
  const closer = face(0.05).map((p) => p && { x: p.x * 2, y: p.y * 2 });
  assert.ok(Math.abs(browGap((i) => closer[i]) - 0.25) < 1e-9);
});
test("brows pulling together is a wh-question even when the furrow score does not move", () => {
  assert.equal(classify(withFace(clip(), 0.05), baseGap).marker, "neutral");
  const r = classify(withFace(clip(), 0.046), baseGap); // 8% narrower, furrow score unchanged
  assert.equal(r.marker, "wh");
  assert.ok(r.evidence.browsSqueezedShare > 0.9);
});
test("the brow gap bar is personal too, and raised brows still win when the gap is unchanged", () => {
  const p = personalise(baseGap, withFace(clip({ up: 0.6 }), 0.05), withFace(clip(), 0.048)); // only 4% squeeze
  assert.ok(p.browSqueeze < 0.05 && p.browSqueeze >= 0.02);
  assert.equal(classify(withFace(clip(), 0.0485), p).marker, "wh");
  assert.equal(classify(withFace(clip(), 0.05), p).marker, "neutral");
  assert.equal(classify(withFace(clip({ up: 0.5 }), 0.05), p).marker, "yes_no");
});
test("recorded clips get the brow gap from the points they kept", () => {
  const face_indices = [33, 55, 107, 263, 285, 336];
  const packed = (frames, gap) => frames.map((f) => ({ ...f, face: face_indices.map((i) => [face(gap)[i].x, face(gap)[i].y, 0]) }));
  const r = evaluateClips({ face_indices, clips: [
    { marker: "neutral", frames: packed(clip(), 0.05) }, { marker: "wh", frames: packed(clip(), 0.046) },
  ] });
  assert.equal(r.correct, 2);
});

// Three dots per brow. A made-up face: eyes level at y 0.5, brows above them.
import { browDots, BROW_DOTS } from "../web/markers.js";
const dotFace = ({ raise = 0, innerDrop = 0, scale = 1 } = {}) => {
  const f = {};
  const put = (i, x, y) => (f[i] = { x: 0.5 + (x - 0.5) * scale, y: 0.5 + (y - 0.5) * scale });
  put(33, 0.4, 0.5); put(263, 0.6, 0.5);
  put(70, 0.39, 0.46 - raise); put(300, 0.61, 0.46 - raise);
  put(105, 0.43, 0.45 - raise); put(334, 0.57, 0.45 - raise);
  put(107, 0.47, 0.455 - raise + innerDrop); put(336, 0.53, 0.455 - raise + innerDrop);
  put(55, 0.47, 0.47); put(285, 0.53, 0.47);
  return f;
};
const dotClip = (options, n = 30) => Array.from({ length: n }, (_, i) => ({
  t: i * 33, blend: { browInnerUp: 0.1, browOuterUpLeft: 0.1, browOuterUpRight: 0.1, browDownLeft: 0.1, browDownRight: 0.1 },
  head: { yaw: 0, pitch: 0 }, face: dotFace(options),
}));

test("brow dots give heights that do not change with distance from the camera", () => {
  const near = browDots((i) => dotFace()[i]);
  const far = browDots((i) => dotFace({ scale: 0.5 })[i]);
  assert.ok(Math.abs(near.outer - 0.2) < 1e-9 && Math.abs(near.middle - 0.25) < 1e-9);
  assert.ok(Math.abs(near.lift - far.lift) < 1e-9);
  assert.ok(Math.abs(near.tilt - far.tilt) < 1e-9);
  assert.equal(browDots(() => undefined), null);
  assert.deepEqual(Object.keys(BROW_DOTS), ["outer", "middle", "inner"]);
});

test("raised dots read as a yes/no question even when MediaPipe's brow score stays flat", () => {
  const base = calibrate(dotClip());
  assert.ok(base.lift > 0);
  const got = classify(dotClip({ raise: 0.012 }), base); // 6% of the eye distance
  assert.equal(got.marker, "yes_no");
  assert.equal(got.evidence.browsLiftedShare, 1);
});

test("an inner dot that sinks reads as a wh-question, and small wobble reads as neutral", () => {
  const base = calibrate(dotClip());
  assert.equal(classify(dotClip({ innerDrop: 0.006 }), base).marker, "wh"); // 3% of the eye distance
  assert.equal(classify(dotClip({ raise: 0.002, innerDrop: 0.001 }), base).marker, "neutral");
});

test("a baseline saved before the dots existed still works", () => {
  const old = { up: 0.1, down: 0.1, gap: 0.3 };
  assert.equal(classify(dotClip({ raise: 0.012 }), old).marker, "neutral");
});
