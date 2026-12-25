"""Picks one clear example clip per sign and saves it as a small landmark replay.

    python training/export_demo_clips.py --data /kaggle/input/competitions/asl-signs --out web/demo_clips.json

The Learn page (web/learn.html) plays these as moving stick figures. Only a
few points per frame are kept: both hands, a handful of face points and the
shoulders and elbows.

Most recordings only track one hand. For signs made with two hands, a second
file can replace those replays with clips where both hands were tracked:

    python training/export_demo_clips.py --data ... --signs book,have,go,sick,that --both-hands \
        --candidates 400 --out web/demo_clips_two_hands.json

The competition data is licensed CC BY 4.0, so these
excerpts can be shared with credit.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from data import LEFT_HAND, RIGHT_HAND, load_signs, read_clip

FACE = [1, 33, 263, 61, 291, 152, 10]  # nose, eye corners, mouth corners, chin, forehead
POSE = [489 + i for i in (11, 12, 13, 14)]  # shoulders and elbows
FRAMES = 24
CANDIDATES = 40  # clips looked at per sign


def hands_seen(clip: np.ndarray) -> np.ndarray:
    return ~np.isnan(clip[:, LEFT_HAND, 0]).all(1) | ~np.isnan(clip[:, RIGHT_HAND, 0]).all(1)


def both_hands_seen(clip: np.ndarray) -> np.ndarray:
    return ~np.isnan(clip[:, LEFT_HAND, 0]).all(1) & ~np.isnan(clip[:, RIGHT_HAND, 0]).all(1)


def pack(clip: np.ndarray) -> list[list[int | None]]:
    """Trims to the part where a hand is visible and keeps FRAMES frames of x, y."""
    seen = np.flatnonzero(hands_seen(clip))
    clip = clip[seen[0] : seen[-1] + 1]
    pick = np.linspace(0, len(clip) - 1, FRAMES).round().astype(int)
    keep = FACE + POSE + list(range(LEFT_HAND.start, LEFT_HAND.stop)) + list(range(RIGHT_HAND.start, RIGHT_HAND.stop))
    xy = clip[pick][:, keep, :2].reshape(FRAMES, -1)
    return [[None if np.isnan(v) else int(round(float(np.clip(v, -0.5, 1.5)) * 1000)) for v in row] for row in xy]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="web/demo_clips.json")
    ap.add_argument("--signs", help="comma-separated sign ids; default is every sign")
    ap.add_argument("--both-hands", action="store_true",
                    help="for two-handed signs: prefer clips where both hands are tracked together")
    ap.add_argument("--candidates", type=int, default=CANDIDATES)
    args = ap.parse_args()
    only = set(args.signs.split(",")) if args.signs else None
    data_dir = Path(args.data)
    table = pd.read_csv(data_dir / "train.csv")
    signs = {}
    for sign in load_signs():
        if only and sign not in only:
            continue
        best, best_score = None, -1.0
        for path in table[table["sign"] == sign]["path"].head(args.candidates):
            clip = read_clip(data_dir / path)
            seen = hands_seen(clip)
            if not 15 <= seen.sum() <= 90:
                continue
            face_ok = ~np.isnan(clip[:, 1, 0])
            score = seen.mean() + face_ok.mean()  # a hand and the face visible most of the time
            if args.both_hands:
                both = both_hands_seen(clip)[seen]
                if both.mean() < 0.5:
                    continue
                score += 2 * both.mean()
            if score > best_score:
                best, best_score = clip, score
        if best is None:
            print(f"  no usable clip for {sign}")
            continue
        signs[sign] = pack(best)
        both = both_hands_seen(best)[hands_seen(best)].mean()
        print(f"  {sign}: {len(best)} frames, score {best_score:.2f}, both hands in {both:.0%} of hand frames", flush=True)
    out = {
        "source": "Google - Isolated Sign Language Recognition (Kaggle, 2023), data from the PopSign project "
                  "by Georgia Tech, Deaf Professional Arts Network and Google. Licensed CC BY 4.0. "
                  "https://www.kaggle.com/competitions/asl-signs",
        "layout": {"face": len(FACE), "pose": len(POSE), "left_hand": 21, "right_hand": 21},
        "fps": 12,
        "signs": signs,
    }
    Path(args.out).write_text(json.dumps(out, separators=(",", ":")))
    print(f"Saved {len(signs)} signs to {args.out} ({Path(args.out).stat().st_size // 1024} kB)")


if __name__ == "__main__":
    main()
