// Checks that the browser measures a face exactly as the training code does,
// and that the exported models give the same answers in both.
// Fixture made with training/face_features.py. Run: node --test tests/face_features_parity.test.mjs
import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { measure, neutralMeasure, relative, clipSummary, run, to68, MESH_TO_68, USED_68, USED_MESH } from "../web/face_models.js";

const fx = JSON.parse(readFileSync(new URL("./fixtures/face_parity.json", import.meta.url)));
const models = JSON.parse(readFileSync(new URL("../web/face_models.json", import.meta.url)));
const close = (a, b, tol = 1e-6) => a.forEach((v, i) => assert.ok(Math.abs(v - b[i]) < tol, `index ${i}: ${v} vs ${b[i]}`));
const rows = fx.points.map(measure);

test("measurements match the training code", () => {
  rows.forEach((r, i) => close(r, fx.measure[i]));
});
test("neutral face and clip summary match the training code", () => {
  const neutral = neutralMeasure(rows.slice(0, 10));
  close(neutral, fx.neutral);
  close(clipSummary(rows.map((r) => relative(r, neutral))), fx.summary);
});
test("exported models give the same outputs as in training", () => {
  const rel = rows.map((r) => relative(r, fx.neutral));
  fx.brow_logits.forEach((expected, i) => close(run(models.brow, rel[i].slice(0, 5)).logits, expected, 1e-4));
  close(run(models.emotion, clipSummary(rel)).logits, fx.emotion_logits, 1e-4);
});
test("mesh conversion fills every point the measurements use", () => {
  assert.equal(MESH_TO_68.length, 68);
  assert.equal(new Set(USED_MESH).size, USED_68.length);
  const pts = to68((i) => ({ x: i / 500, y: i / 700 }));
  assert.ok(USED_68.every((i) => pts[i]));
  assert.ok(measure(pts).every(Number.isFinite));
  assert.equal(to68((i) => (i === 168 ? undefined : { x: 0, y: 0 })), null);
});
