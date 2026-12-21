"""Loader for the Kaggle "Google - Isolated Sign Language Recognition" data.

https://www.kaggle.com/competitions/asl-signs

Each parquet file is one clip of one sign. Every frame has 543 landmarks in a
fixed order: 468 face, 21 left hand, 33 pose, 21 right hand. Hand rows are NaN
when the hand was not detected.

The features are built only from things the browser can also compute from
MediaPipe HandLandmarker and FaceLandmarker, so the trained model can run on
the live page later.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROWS_PER_FRAME = 543
LEFT_HAND = slice(468, 489)
RIGHT_HAND = slice(522, 543)
NOSE_TIP, EYE_A, EYE_B = 1, 33, 263  # face mesh indices, same in the browser
FRAMES = 32  # every clip is resampled to this many frames
FEATURES = 21 * 2 + 2 + 1  # hand shape (x, y), hand position vs face, hand-present flag

SIGNS_FILE = Path(__file__).with_name("signs.json")


def load_signs() -> list[str]:
    return json.loads(SIGNS_FILE.read_text())["signs"]


def read_clip(path: str | Path) -> np.ndarray:
    """Returns the clip as (frames, 543, 3) float32 with NaN for missing points."""
    xyz = pd.read_parquet(path, columns=["x", "y", "z"]).to_numpy(np.float32)
    return xyz.reshape(-1, ROWS_PER_FRAME, 3)


def clip_features(clip: np.ndarray) -> np.ndarray:
    """Turns one clip into a (FRAMES, FEATURES) array.

    Per frame: the signing hand's 21 points centred on the wrist and scaled by
    hand size (shape), the wrist position relative to the nose in units of the
    distance between the eyes (location, which is what separates signs such as
    MOM and DAD), and a flag saying whether the hand was seen.
    """
    left, right = clip[:, LEFT_HAND, :2], clip[:, RIGHT_HAND, :2]
    left_seen = ~np.isnan(left[:, 0, 0])
    right_seen = ~np.isnan(right[:, 0, 0])
    use_left = left_seen.sum() > right_seen.sum()
    hand, seen = (left, left_seen) if use_left else (right, right_seen)

    face = clip[:, :468, :2]
    nose = face[:, NOSE_TIP]
    eye_gap = np.linalg.norm(face[:, EYE_A] - face[:, EYE_B], axis=-1)
    # Fill frames where the face was lost with the clip's typical values.
    nose = np.where(np.isnan(nose), np.nanmedian(nose, axis=0) if np.isfinite(nose).any() else 0.5, nose)
    eye_gap = np.where(np.isnan(eye_gap), np.nanmedian(eye_gap) if np.isfinite(eye_gap).any() else 0.1, eye_gap)
    eye_gap = np.maximum(eye_gap, 1e-3)

    wrist = hand[:, :1]
    shape = hand - wrist
    size = np.maximum(np.abs(shape).max(axis=(1, 2), keepdims=True), 1e-3)
    shape = shape / size
    where = (wrist[:, 0] - nose) / eye_gap[:, None]
    if use_left:  # mirror so the model only ever sees a right hand
        shape[..., 0] *= -1
        where[:, 0] *= -1

    frames = np.concatenate(
        [shape.reshape(len(clip), -1), where, seen[:, None].astype(np.float32)], axis=1
    )
    frames = frames[seen]  # keep only frames where the signing hand is visible
    out = np.zeros((FRAMES, FEATURES), np.float32)
    if len(frames) == 0:
        return out
    pick = np.linspace(0, len(frames) - 1, FRAMES).round().astype(int)
    return np.nan_to_num(frames[pick]).astype(np.float32)


def build_dataset(data_dir: str | Path, cache: str | Path | None = None, limit_per_sign: int | None = None):
    """Reads every clip of the chosen signs.

    Returns (X, y, signer, signs): features (clips, FRAMES, FEATURES), label
    index, the signer id of each clip and the list of sign names.
    """
    signs = load_signs()
    if cache and Path(cache).exists():
        z = np.load(cache, allow_pickle=False)
        if list(z["signs"]) == signs:
            return z["X"], z["y"], z["signer"], signs

    data_dir = Path(data_dir)
    table = pd.read_csv(data_dir / "train.csv")
    missing = sorted(set(signs) - set(table["sign"]))
    if missing:
        raise ValueError(f"signs not in the dataset: {missing}")
    table = table[table["sign"].isin(signs)]
    if limit_per_sign:
        table = table.groupby("sign").head(limit_per_sign)

    index = {s: i for i, s in enumerate(signs)}
    X = np.zeros((len(table), FRAMES, FEATURES), np.float32)
    for n, path in enumerate(table["path"]):
        X[n] = clip_features(read_clip(data_dir / path))
        if (n + 1) % 500 == 0:
            print(f"  read {n + 1} of {len(table)} clips", flush=True)
    y = table["sign"].map(index).to_numpy(np.int64)
    signer = table["participant_id"].to_numpy(np.int64)
    if cache:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, X=X, y=y, signer=signer, signs=np.array(signs))
    return X, y, signer, signs
