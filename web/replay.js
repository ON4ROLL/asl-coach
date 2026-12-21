// Plays a recorded sign as a moving stick figure on a canvas.
// Clips come from web/demo_clips.json (see training/export_demo_clips.py).

const HAND_LINES = [
  [0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [17, 18], [18, 19], [19, 20], [0, 17],
];

// Splits one frame's flat [x0, y0, x1, y1, …] list into named groups of points.
export function unpack(frame, layout) {
  const pts = [];
  for (let i = 0; i < frame.length; i += 2) pts.push(frame[i] === null ? null : [frame[i], frame[i + 1]]);
  let at = 0;
  const take = (n) => pts.slice(at, (at += n));
  return { face: take(layout.face), pose: take(layout.pose), left: take(layout.left_hand), right: take(layout.right_hand) };
}

// The box that holds every point of the clip, so the figure fills the canvas.
export function bounds(frames) {
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (const f of frames)
    for (let i = 0; i < f.length; i += 2) {
      if (f[i] === null) continue;
      x0 = Math.min(x0, f[i]); x1 = Math.max(x1, f[i]);
      y0 = Math.min(y0, f[i + 1]); y1 = Math.max(y1, f[i + 1]);
    }
  return { x0, y0, x1, y1 };
}

export function drawFigure(canvas, frame, layout, box) {
  const ctx = canvas.getContext("2d");
  const pad = 14;
  const scale = Math.min((canvas.width - 2 * pad) / (box.x1 - box.x0 || 1), (canvas.height - 2 * pad) / (box.y1 - box.y0 || 1));
  const ox = (canvas.width - (box.x1 - box.x0) * scale) / 2;
  const oy = (canvas.height - (box.y1 - box.y0) * scale) / 2;
  const at = (p) => [ox + (p[0] - box.x0) * scale, oy + (p[1] - box.y0) * scale];
  const line = (a, b, color, width) => {
    if (!a || !b) return;
    ctx.strokeStyle = color; ctx.lineWidth = width; ctx.lineCap = "round";
    ctx.beginPath(); ctx.moveTo(...at(a)); ctx.lineTo(...at(b)); ctx.stroke();
  };
  const dot = (p, color, r) => {
    if (!p) return;
    ctx.fillStyle = color; ctx.beginPath(); ctx.arc(...at(p), r, 0, Math.PI * 2); ctx.fill();
  };
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  const g = unpack(frame, layout);
  const [nose, eyeA, eyeB, mouthA, mouthB, chin, forehead] = g.face;
  const [shoulderL, shoulderR, elbowL, elbowR] = g.pose;

  // Body first, so the hands are drawn on top of it.
  line(shoulderL, shoulderR, "#4a5663", 4);
  line(shoulderL, elbowL, "#4a5663", 4);
  line(shoulderR, elbowR, "#4a5663", 4);
  line(elbowL, g.left[0], "#4a5663", 4);
  line(elbowR, g.right[0], "#4a5663", 4);
  if (chin && forehead) {
    const [cx, cy] = at([(chin[0] + forehead[0]) / 2, (chin[1] + forehead[1]) / 2]);
    const r = (Math.hypot(chin[0] - forehead[0], chin[1] - forehead[1]) * scale) / 2;
    ctx.strokeStyle = "#9aa4ae"; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.ellipse(cx, cy, r * 0.75, r, 0, 0, Math.PI * 2); ctx.stroke();
  }
  dot(eyeA, "#9aa4ae", 2.5); dot(eyeB, "#9aa4ae", 2.5); dot(nose, "#9aa4ae", 2);
  line(mouthA, mouthB, "#9aa4ae", 2);
  for (const [hand, color] of [[g.left, "#3ddc97"], [g.right, "#ffd23f"]]) {
    for (const [a, b] of HAND_LINES) line(hand[a], hand[b], color, 2.5);
    for (const p of hand) dot(p, "#ffffff", 1.6);
  }
}

// Loops a clip on a canvas, with a short pause before each repeat. Returns stop().
export function play(canvas, frames, layout, fps = 12) {
  const box = bounds(frames);
  const pause = Math.round(fps * 0.7);
  let i = 0;
  const tick = () => {
    drawFigure(canvas, frames[Math.min(i, frames.length - 1)], layout, box);
    i = (i + 1) % (frames.length + pause);
  };
  tick();
  const timer = setInterval(tick, 1000 / fps);
  return () => clearInterval(timer);
}
