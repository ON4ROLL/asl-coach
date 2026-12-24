"""Writes the fixture that checks the browser's hand code against the Python code.

    python tests/make_hand_fixture.py

It holds a tiny untrained model, one made-up clip, the features Python builds
from that clip and the scores the model gives. The JavaScript must match both.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

root = Path(__file__).parents[1]
sys.path.insert(0, str(root / "training"))
from data import FEATURES, FRAMES, clip_features, load_signs  # noqa: E402
from train_hand import HandNet, export  # noqa: E402

out = root / "tests" / "fixtures"
torch.manual_seed(0)
rng = np.random.default_rng(0)
signs = load_signs()
model = HandNet(len(signs), width=12)
for m in model.modules():  # give batch norm non-trivial statistics
    if isinstance(m, torch.nn.BatchNorm1d):
        m.running_mean.normal_(0, 0.3)
        m.running_var.uniform_(0.5, 1.5)
        m.weight.data.uniform_(0.5, 1.5)
        m.bias.data.normal_(0, 0.3)
# Round to the 16-bit floats the export stores, so both sides use the same numbers.
state = {k: (v.half().float() if v.is_floating_point() else v) for k, v in model.state_dict().items()}
model.load_state_dict(state)
model.eval()
torch.save({"state": model.state_dict(), "signs": signs, "frames": FRAMES, "features": FEATURES, "width": 12}, "/tmp/hand_tiny.pt")
export("/tmp/hand_tiny.pt", out / "hand_model_tiny.json")

cases = []
for left in (False, True):
    n = 41
    clip = np.full((n, 543, 3), np.nan, np.float32)
    clip[:, :468] = 0.5 + rng.normal(0, 0.05, (1, 468, 3)) + rng.normal(0, 0.003, (n, 468, 3))
    clip[rng.random(n) < 0.1, :468] = np.nan  # face sometimes lost
    hand = slice(468, 489) if left else slice(522, 543)
    other = slice(522, 543) if left else slice(468, 489)
    clip[:, hand] = rng.uniform(0.3, 0.7, 3) + rng.normal(0, 0.04, (n, 21, 3))
    clip[rng.random(n) < 0.2, hand] = np.nan
    clip[:6, other] = rng.uniform(0.2, 0.8, (6, 21, 3))  # the other hand shows up briefly
    features = clip_features(clip)
    with torch.no_grad():
        logits = model(torch.from_numpy(features)[None])[0]
    frames = []
    for f in clip:
        hands = []
        for side, rows in (("left", slice(468, 489)), ("right", slice(522, 543))):
            if not np.isnan(f[rows][0, 0]):
                hands.append({"side": side, "points": [[float(x), float(y)] for x, y in f[rows][:, :2]]})
        face = None if np.isnan(f[1, 0]) else {str(i): [float(f[i, 0]), float(f[i, 1])] for i in (1, 33, 263)}
        frames.append({"hands": hands, "face": face})
    cases.append({"frames": frames, "features": features.tolist(), "logits": logits.tolist()})
(out / "hand_parity.json").write_text(json.dumps({"cases": cases}))
print("wrote hand_model_tiny.json and hand_parity.json")
