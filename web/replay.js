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

// The recordings have shoulders but no hips, so the torso is an estimate from
// the shoulder line: chest a little below it, stomach about one shoulder width
// below it. Good enough to show where on the body a sign happens.
export function torso(shoulderL, shoulderR) {
  if (!shoulderL || !shoulderR) return null;
  const mid = [(shoulderL[0] + shoulderR[0]) / 2, (shoulderL[1] + shoulderR[1]) / 2];
  const ax = shoulderR[0] - shoulderL[0], ay = shoulderR[1] - shoulderL[1];
  const width = Math.hypot(ax, ay);
  if (!(width > 0)) return null;
  // Unit vector pointing down the body: at right angles to the shoulders, toward the bottom of the picture.
  let dx = -ay / width, dy = ax / width;
  if (dy < 0) { dx = -dx; dy = -dy; }
  const down = (from, k) => [from[0] + dx * width * k, from[1] + dy * width * k];
  const toward = (p, k) => [mid[0] + (p[0] - mid[0]) * k, mid[1] + (p[1] - mid[1]) * k];
  return {
    chest: down(mid, 0.3),
    stomach: down(mid, 0.95),
    hipL: down(toward(shoulderL, 0.75), 1.4),
    hipR: down(toward(shoulderR, 0.75), 1.4),
  };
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
  const body = torso(shoulderL, shoulderR);
  if (body) {
    ctx.fillStyle = "#1f2731";
    ctx.beginPath();
    for (const p of [shoulderL, shoulderR, body.hipR, body.hipL]) ctx.lineTo(...at(p));
    ctx.closePath(); ctx.fill();
    line(shoulderL, body.hipL, "#4a5663", 2); line(shoulderR, body.hipR, "#4a5663", 2); line(body.hipL, body.hipR, "#4a5663", 2);
    ctx.font = `${Math.max(11, Math.round(canvas.width / 11))}px system-ui, sans-serif`;
    ctx.textAlign = "center"; ctx.textBaseline = "middle";
    for (const [name, p] of [["chest", body.chest], ["stomach", body.stomach]]) {
      const [x, y] = at(p);
      ctx.strokeStyle = "#5d6b7a"; ctx.lineWidth = 1; ctx.setLineDash([3, 3]);
      ctx.beginPath(); ctx.ellipse(x, y, canvas.width * 0.19, canvas.width * 0.075, 0, 0, Math.PI * 2); ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = "#c3ccd6"; ctx.fillText(name, x, y);
    }
  }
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

// A close-up of the hands alone, so the handshape is easy to read. Returns a
// draw(canvas, frame) function that keeps the hands centred at a steady size.
export function handCloseUp(frames, layout) {
  const hands = (frame) => { const g = unpack(frame, layout); return [g.left, g.right]; };
  const box = (points) => {
    const p = points.filter(Boolean);
    if (!p.length) return null;
    const xs = p.map((q) => q[0]), ys = p.map((q) => q[1]);
    return { x0: Math.min(...xs), x1: Math.max(...xs), y0: Math.min(...ys), y1: Math.max(...ys) };
  };
  // One scale for the whole clip, from the largest the hands ever get.
  let extent = 1;
  for (const f of frames) {
    const b = box(hands(f).flat());
    if (b) extent = Math.max(extent, b.x1 - b.x0, b.y1 - b.y0);
  }
  return (canvas, frame) => {
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    const [left, right] = hands(frame);
    const b = box([...left, ...right]);
    if (!b) return;
    const scale = (canvas.width - 24) / extent;
    const at = (p) => [canvas.width / 2 + (p[0] - (b.x0 + b.x1) / 2) * scale, canvas.height / 2 + (p[1] - (b.y0 + b.y1) / 2) * scale];
    for (const [hand, color] of [[left, "#3ddc97"], [right, "#ffd23f"]]) {
      ctx.strokeStyle = color; ctx.lineWidth = Math.max(3, canvas.width / 50); ctx.lineCap = "round"; ctx.lineJoin = "round";
      for (const [i, j] of HAND_LINES) {
        if (!hand[i] || !hand[j]) continue;
        ctx.beginPath(); ctx.moveTo(...at(hand[i])); ctx.lineTo(...at(hand[j])); ctx.stroke();
      }
      ctx.fillStyle = "#ffffff";
      for (const p of hand) { if (!p) continue; ctx.beginPath(); ctx.arc(...at(p), Math.max(2, canvas.width / 70), 0, Math.PI * 2); ctx.fill(); }
    }
  };
}

// Loops a clip on a canvas, with a short pause before each repeat. Returns stop().
// `views` adds more canvases that follow the same clock: [[canvas, draw(canvas, frame)], …].
export function play(canvas, frames, layout, fps = 12, views = []) {
  const box = bounds(frames);
  // Make room for the estimated torso, which reaches below the recorded points.
  for (const f of frames) {
    const [shoulderL, shoulderR] = unpack(f, layout).pose;
    const body = torso(shoulderL, shoulderR);
    for (const p of body ? [body.hipL, body.hipR] : []) {
      box.x0 = Math.min(box.x0, p[0]); box.x1 = Math.max(box.x1, p[0]);
      box.y0 = Math.min(box.y0, p[1]); box.y1 = Math.max(box.y1, p[1]);
    }
  }
  const pause = Math.round(fps * 0.7);
  let i = 0;
  const tick = () => {
    const frame = frames[Math.min(i, frames.length - 1)];
    drawFigure(canvas, frame, layout, box);
    for (const [other, draw] of views) draw(other, frame);
    i = (i + 1) % (frames.length + pause);
  };
  tick();
  const timer = setInterval(tick, 1000 / fps);
  return () => clearInterval(timer);
}
