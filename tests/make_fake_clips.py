"""Writes made-up clip files in the recording tool's format, for smoke tests only.

    python tests/make_fake_clips.py /tmp/fake-clips

Each made-up person has a different resting face and moves by a different
amount. It checks that the pipeline runs, and says nothing about real accuracy.
"""
import json
import sys
from pathlib import Path

import numpy as np

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)
indices = [33, 55, 107, 263, 285, 336]
for person in range(5):
    rest_up, rest_down, rest_gap = rng.uniform(0, 0.2), rng.uniform(0.1, 0.7), rng.uniform(0.045, 0.055)
    strength = rng.uniform(0.5, 1.2)  # how far this person's face moves
    clips = []
    for marker in ["neutral", "yes_no", "wh", "negation"]:
        for _ in range(12):
            n = int(rng.integers(40, 90))
            t = np.arange(n) / n
            up = rest_up + (0.4 * strength if marker == "yes_no" else 0) + rng.normal(0, 0.02, n)
            down = rest_down + (0.12 * strength if marker == "wh" else 0) + rng.normal(0, 0.02, n)
            gap = rest_gap * (1 - (0.07 * strength if marker == "wh" else 0)) + rng.normal(0, 0.0003, n)
            yaw = rng.uniform(-8, 8) + (12 * strength * np.sin(t * np.pi * rng.uniform(4, 8)) if marker == "negation" else 0) + rng.normal(0, 0.5, n)
            frames = []
            for i in range(n):
                pts = {33: [0.4, 0.5], 263: [0.6, 0.5], 55: [0.5 - gap[i] / 2, 0.45], 285: [0.5 + gap[i] / 2, 0.45],
                       107: [0.5 - gap[i] / 2, 0.43], 336: [0.5 + gap[i] / 2, 0.43]}
                frames.append({
                    "t": i * 33,
                    "face": [[*pts[k], 0.0] for k in indices],
                    "blend": {"browInnerUp": float(up[i]), "browOuterUpLeft": float(up[i]), "browOuterUpRight": float(up[i]),
                              "browDownLeft": float(down[i]), "browDownRight": float(down[i])},
                    "head": {"yaw": float(yaw[i]), "pitch": float(rng.normal(0, 0.5))},
                    "hands": [],
                })
            clips.append({"marker": marker, "sentence": "", "frames": frames})
    (out / f"clips_p{person}.json").write_text(json.dumps(
        {"format": "asl-coach-clips/1", "participant": f"p{person}", "face_indices": indices, "calibration": None, "clips": clips}))
print(f"wrote 5 people to {out}")
