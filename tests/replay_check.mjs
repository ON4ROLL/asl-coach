// Runs the shipped hand model on the local replay clips (web/demo_clips.json, not in the repo):
//   node tests/replay_check.mjs
// For each sign it prints what the model reads with the hand on its true side
// and with left and right mixed up, which is what a wrong camera mapping would do.
// The replay clips may have been in the training set, so this checks the browser
// code path, not accuracy.
import { readFileSync } from "node:fs";
import { prepare, clipFeatures, classifySign } from "../web/hand_model.js";
import { unpack } from "../web/replay.js";

const read = (name) => JSON.parse(readFileSync(new URL(`../web/${name}`, import.meta.url)));
const model = prepare(read("hand_model.json"));
const demo = read("demo_clips.json");
const FACE = [1, 33, 263, 61, 291, 152, 10];

const frames = (clip, swap) => clip.map((flat) => {
  const g = unpack(flat, demo.layout);
  const face = {};
  FACE.forEach((index, i) => { if (g.face[i]) face[index] = g.face[i].map((v) => v / 1000); });
  const hands = [];
  for (const [side, points] of [["left", g.left], ["right", g.right]])
    if (points.some(Boolean)) hands.push({ side: swap ? (side === "left" ? "right" : "left") : side, points: points.map((p) => p.map((v) => v / 1000)) });
  return { hands, face };
});
const readAs = (clip, swap) => {
  const r = classifySign(model, clipFeatures(frames(clip, swap)));
  return `${r.sign} ${(Math.max(...r.scores) * 100).toFixed(0)}%`;
};
let right = 0, rightSwapped = 0, n = 0;
for (const [sign, clip] of Object.entries(demo.signs)) {
  const a = readAs(clip, false), b = readAs(clip, true);
  n++; if (a.startsWith(sign + " ")) right++; if (b.startsWith(sign + " ")) rightSwapped++;
  console.log(`${sign.padEnd(8)} true side: ${a.padEnd(14)} sides mixed up: ${b}`);
}
console.log(`\nRight with the true side: ${right}/${n}. Right with sides mixed up: ${rightSwapped}/${n}.`);
