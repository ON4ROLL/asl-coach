import test from "node:test";
import assert from "node:assert/strict";
import { pointsAtCamera, pointStretches } from "../web/point.js";

// A made-up hand. Each finger is a chain of three bones from its knuckle.
// `aim` is the direction a straight finger points; a curled finger folds back on itself.
function hand({ index = "straight", others = "curled", aim = [0, 0, -1] } = {}) {
  const p = Array.from({ length: 21 }, () => ({ x: 0.5, y: 0.6, z: 0 }));
  const knuckles = { 5: 0.47, 9: 0.49, 13: 0.51, 17: 0.53 };
  for (const [mcp, x] of Object.entries(knuckles)) {
    const m = Number(mcp), state = m === 5 ? index : others, bone = 0.03;
    p[m] = { x, y: 0.5, z: 0 };
    const steps = state === "straight" ? [1, 2, 3] : [1, 1.2, 0.4]; // curled: the tip comes back toward the knuckle
    steps.forEach((k, i) => { p[m + 1 + i] = { x: x + aim[0] * bone * k, y: 0.5 + aim[1] * bone * k, z: aim[2] * bone * k }; });
  }
  return p;
}

test("an index finger aimed at the camera with the other fingers curled is a point", () => {
  assert.equal(pointsAtCamera(hand(), 1), true);
});

test("a finger pointing sideways or up is not a point at the camera", () => {
  assert.equal(pointsAtCamera(hand({ aim: [1, 0, 0] }), 1), false);
  assert.equal(pointsAtCamera(hand({ aim: [0, -1, 0] }), 1), false);
});

test("an open hand toward the camera and a closed fist are not points", () => {
  assert.equal(pointsAtCamera(hand({ others: "straight" }), 1), false);
  assert.equal(pointsAtCamera(hand({ index: "curled" }), 1), false);
});

test("a point must last, and short breaks do not end it", () => {
  const at = (t, pointing) => ({ t, hands: [{ points: pointing ? hand() : hand({ index: "curled" }) }] });
  const frames = [at(0, false), at(100, true), at(200, true), at(300, false), at(400, true), at(500, true), at(900, true)];
  assert.deepEqual(pointStretches(frames, 1), [[100, 500]]);
});
