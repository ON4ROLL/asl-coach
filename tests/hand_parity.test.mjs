// Checks that the browser's hand features and network match the Python ones.
// The fixture comes from tests/make_hand_fixture.py.
import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { clipFeatures, prepare, classifySign, ownSide, asModelFrame, FRAMES, FEATURES } from "../web/hand_model.js";

const read = (name) => JSON.parse(readFileSync(new URL(`./fixtures/${name}`, import.meta.url)));
const { cases } = read("hand_parity.json");
const model = prepare(read("hand_model_tiny.json"));

const worst = (a, b) => Math.max(...a.map((v, i) => Math.abs(v - b[i])));

test("features match Python for a right-handed and a left-handed clip", () => {
  for (const c of cases) {
    const got = clipFeatures(c.frames);
    assert.equal(got.length, FRAMES);
    assert.equal(got[0].length, FEATURES);
    const gap = Math.max(...got.map((row, i) => worst([...row], c.features[i])));
    assert.ok(gap < 1e-4, `largest difference ${gap}`);
  }
});

test("the network gives the same scores as PyTorch", () => {
  for (const c of cases) {
    const { logits, scores } = classifySign(model, c.features.map((r) => Float32Array.from(r)));
    assert.ok(worst(logits, c.logits) < 1e-3, `largest difference ${worst(logits, c.logits)}`);
    assert.ok(Math.abs(scores.reduce((a, b) => a + b, 0) - 1) < 1e-6);
  }
});

test("no hand in the clip gives no features", () => {
  assert.equal(clipFeatures([{ hands: [], face: null }, { hands: [], face: null }]), null);
});

test("MediaPipe's mirrored hand labels are turned into the signer's own side", () => {
  assert.equal(ownSide("Left"), "right");
  assert.equal(ownSide("Right"), "left");
  const frame = { face: null, hands: [{ side: "Left", points: [] }] };
  assert.equal(asModelFrame(frame).hands[0].side, "right");
  assert.equal(asModelFrame(frame, true).hands[0].side, "left");
});

test("a wide webcam picture is stretched back to the tall picture the model learned from", async () => {
  const { TRAIN_ASPECT } = await import("../web/hand_model.js");
  const points = Array.from({ length: 21 }, (_, i) => ({ x: 0.5 + i * 0.001, y: 0.5 }));
  const face = []; face[1] = { x: 0.5, y: 0.3 }; face[33] = { x: 0.45, y: 0.28 }; face[263] = { x: 0.55, y: 0.28 };
  const frame = { hands: [{ side: "Left", points }], face };
  const same = asModelFrame(frame, false, TRAIN_ASPECT);
  assert.ok(Math.abs(same.hands[0].points[20][0] - 0.52) < 1e-9);
  const wide = asModelFrame(frame, false, 16 / 9);
  const k = (16 / 9) / TRAIN_ASPECT;
  assert.ok(Math.abs(wide.hands[0].points[20][0] - 0.52 * k) < 1e-9);
  assert.equal(wide.hands[0].points[20][1], 0.5);
  assert.ok(Math.abs(wide.face[263][0] - 0.55 * k) < 1e-9);
});
