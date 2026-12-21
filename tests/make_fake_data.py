"""Writes a tiny made-up dataset in the Kaggle asl-signs layout, for smoke tests only.

    python tests/make_fake_data.py /tmp/fake-asl

Each sign gets its own random hand shape and location, so a working pipeline
should score far above chance on it. It says nothing about real accuracy.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(sys.argv[1])
signs = json.loads((Path(__file__).parents[1] / "training" / "signs.json").read_text())["signs"]
rng = np.random.default_rng(0)
types = ["face"] * 468 + ["left_hand"] * 21 + ["pose"] * 33 + ["right_hand"] * 21
index = list(range(468)) + list(range(21)) + list(range(33)) + list(range(21))
rows = []
for s, sign in enumerate(signs):
    shape = rng.normal(0, 0.03, (21, 3))
    spot = rng.uniform(0.3, 0.7, 3)
    for person in range(8):
        for rep in range(6):
            n = int(rng.integers(12, 40))
            clip = np.full((n, 543, 3), np.nan, np.float32)
            clip[:, :468] = 0.5 + rng.normal(0, 0.05, (1, 468, 3)) + rng.normal(0, 0.002, (n, 468, 3))
            clip[:, 489:522] = rng.uniform(0, 1, (n, 33, 3))
            hand = slice(468, 489) if person % 4 == 0 else slice(522, 543)
            pts = spot + shape + rng.normal(0, 0.004, (n, 21, 3))
            if person % 4 == 0:
                pts[..., 0] = 1 - pts[..., 0]
            clip[:, hand] = pts
            clip[rng.random(n) < 0.15, hand] = np.nan  # hand sometimes lost
            seq = len(rows)
            rel = f"train_landmark_files/{person}/{seq}.parquet"
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame({
                "frame": np.repeat(np.arange(n), 543),
                "row_id": "x", "type": types * n, "landmark_index": index * n,
                "x": clip[..., 0].ravel(), "y": clip[..., 1].ravel(), "z": clip[..., 2].ravel(),
            }).to_parquet(root / rel)
            rows.append({"path": rel, "participant_id": person, "sequence_id": seq, "sign": sign})
pd.DataFrame(rows).to_csv(root / "train.csv", index=False)
print(f"wrote {len(rows)} clips to {root}")
