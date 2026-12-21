"""Trains the brow model and the emotion model on RAVDESS Facial Landmark Tracking.

    python training/train_ravdess.py --data /kaggle/input/ravdess-facial-landmark-tracking --out runs/ravdess

Data: Swanson, Livingstone and Russo (2019), RAVDESS Facial Landmark Tracking,
https://doi.org/10.5281/zenodo.3255102, licensed CC BY-NC-SA 4.0. 2,452 clips
of 24 actors, tracked with OpenFace. The exported models are derived from it
and are shared under the same licence.

Brow model, per frame: raised, furrowed or neutral. The targets are OpenFace's
own brow scores (AU01 and AU02 for raising, AU04 for lowering), which are
software estimates, not human labels. Frames in between are left out.

Emotion model, per clip: the emotion the actor was asked to perform.

Both are scored on actors held out of training, in five rounds so that every
actor is held out once. Each actor's neutral clips set their baseline, the
same way a learner calibrates in the browser.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from face_features import BROW_FEATURES, FEATURES, clip_summary, measure, relative

BROW_STATES = ["neutral", "raised", "furrowed"]
# RAVDESS emotion codes. Neutral and calm are merged: they look alike.
EMOTIONS = ["neutral", "happy", "sad", "angry", "fearful", "disgust", "surprised"]
EMOTION_OF_CODE = {1: 0, 2: 0, 3: 1, 4: 2, 5: 3, 6: 4, 7: 5, 8: 6}
COLUMNS = ["confidence", "AU01_r", "AU02_r", "AU04_r"] + [f"x_{i}" for i in range(68)] + [f"y_{i}" for i in range(68)]


def load(data_dir: str, cache: Path):
    """Returns per-frame arrays: measurements, brow scores and clip details."""
    if cache.exists():
        z = np.load(cache)
        return z["m"], z["au"], z["clip"], z["emotion"], z["actor"]
    files = sorted(glob.glob(os.path.join(data_dir, "**", "*.csv"), recursive=True))
    files = [f for f in files if len(os.path.basename(f)[:-4].split("-")) == 7]
    if not files:
        raise SystemExit(f"No RAVDESS tracking CSV files found under {data_dir}")
    m, au, clip, emotion, actor = [], [], [], [], []
    for n, f in enumerate(files):
        d = pd.read_csv(f, skipinitialspace=True, usecols=COLUMNS)[COLUMNS].to_numpy(np.float64)
        d = d[d[:, 0] >= 0.9]  # drop frames where the tracker was unsure
        code = [int(v) for v in os.path.basename(f)[:-4].split("-")]
        pts = np.stack([d[:, 4:72], d[:, 72:140]], axis=-1)
        m.append(measure(pts))
        au.append(d[:, 1:4])
        clip.append(np.full(len(d), n))
        emotion.append(np.full(len(d), EMOTION_OF_CODE[code[2]]))
        actor.append(np.full(len(d), code[6]))
        if (n + 1) % 500 == 0:
            print(f"  read {n + 1} of {len(files)} clips", flush=True)
    out = [np.concatenate(v) for v in (m, au, clip, emotion, actor)]
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, m=out[0], au=out[1], clip=out[2], emotion=out[3], actor=out[4])
    return out


def to_relative(m, emotion, actor, clip):
    """Subtracts each actor's neutral face (median over their neutral clips)."""
    rel = np.zeros_like(m)
    for a in np.unique(actor):
        mine = actor == a
        neutral_clips = np.unique(clip[mine & (emotion == 0)])
        base = np.median(m[np.isin(clip, neutral_clips)], axis=0)
        rel[mine] = relative(m[mine], base)
    return rel


def brow_targets(au):
    """0 neutral, 1 raised, 2 furrowed, -1 for in-between frames that are left out."""
    up, down = au[:, :2].mean(1), au[:, 2]
    y = np.full(len(au), -1)
    y[(up < 0.3) & (down < 0.3)] = 0
    y[(up >= 1.5) & (down < 0.5)] = 1
    y[(down >= 1.5) & (up < 0.5)] = 2
    return y


def fit(X, y, classes, hidden, epochs, seed):
    """Small network on standardised inputs. Returns (model, mean, scale)."""
    torch.manual_seed(seed)
    mean, scale = X.mean(0), X.std(0) + 1e-6
    Xt = torch.tensor((X - mean) / scale, dtype=torch.float32)
    yt = torch.tensor(y)
    model = nn.Sequential(nn.Linear(X.shape[1], hidden), nn.ReLU(), nn.Linear(hidden, classes))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
    counts = np.bincount(y, minlength=classes)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(len(y) / (classes * np.maximum(counts, 1)), dtype=torch.float32))
    for _ in range(epochs):
        for idx in torch.randperm(len(Xt)).split(1024):
            loss = loss_fn(model(Xt[idx]), yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval(), mean, scale


@torch.no_grad()
def predict(fitted, X):
    model, mean, scale = fitted
    return model(torch.tensor((X - mean) / scale, dtype=torch.float32)).argmax(1).numpy()


def held_out_actors(X, y, groups, classes, hidden, epochs, seed, folds=5):
    """Every actor is held out once. Returns accuracy and the confusion table."""
    people = np.random.default_rng(seed).permutation(np.unique(groups))
    table = np.zeros((classes, classes), int)
    for part in np.array_split(people, folds):
        test = np.isin(groups, part)
        pred = predict(fit(X[~test], y[~test], classes, hidden, epochs, seed), X[test])
        np.add.at(table, (y[test], pred), 1)
    return float(np.trace(table) / table.sum()), table


def show(title, names, accuracy, table):
    print(f"\n{title}: {accuracy:.1%} on actors held out of training ({table.sum()} examples)")
    print("actual \\ model said".ljust(20) + "".join(n[:9].rjust(10) for n in names))
    for name, row in zip(names, table):
        print(name.ljust(20) + "".join(str(v).rjust(10) for v in row) + f"   {row[names.index(name)] / max(row.sum(), 1):.0%}")


def export(fitted, inputs, outputs, extra):
    model, mean, scale = fitted
    first, last = model[0], model[2]
    return {
        "inputs": inputs, "outputs": outputs, "mean": mean.tolist(), "scale": scale.tolist(),
        "w1": first.weight.tolist(), "b1": first.bias.tolist(), "w2": last.weight.tolist(), "b2": last.bias.tolist(),
        **extra,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder with the RAVDESS tracking CSV files")
    ap.add_argument("--out", default="runs/ravdess")
    ap.add_argument("--export", default=None, help="where to write the browser model file (web/face_models.json)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out)

    print("Reading clips…", flush=True)
    m, au, clip, emotion, actor = load(args.data, out / "frames.npz")
    rel = to_relative(m, emotion, actor, clip)
    print(f"{len(np.unique(clip))} clips, {len(m)} frames, {len(np.unique(actor))} actors")

    # Brow model: one decision per frame.
    y = brow_targets(au)
    keep = y >= 0
    Xb, yb, gb = rel[keep][:, : len(BROW_FEATURES)], y[keep], actor[keep]
    brow_acc, brow_table = held_out_actors(Xb, yb, gb, 3, 16, 6, args.seed)
    show("Brow model", BROW_STATES, brow_acc, brow_table)
    brow = fit(Xb, yb, 3, 16, 6, args.seed)

    # Emotion model: one decision per clip.
    ids = np.unique(clip)
    Xe = np.stack([clip_summary(rel[clip == c]) for c in ids])
    first = np.array([np.argmax(clip == c) for c in ids])
    ye, ge = emotion[first], actor[first]
    emo_acc, emo_table = held_out_actors(Xe, ye, ge, len(EMOTIONS), 48, 150, args.seed)
    show("Emotion model", EMOTIONS, emo_acc, emo_table)
    emo = fit(Xe, ye, len(EMOTIONS), 48, 150, args.seed)

    licence = {
        "source": "RAVDESS Facial Landmark Tracking, Swanson, Livingstone and Russo (2019), https://doi.org/10.5281/zenodo.3255102",
        "licence": "CC BY-NC-SA 4.0",
    }
    models = {
        **licence,
        "features": FEATURES,
        "brow": export(brow, BROW_FEATURES, BROW_STATES, {"held_out_actor_accuracy": brow_acc}),
        "emotion": export(emo, [f"{s}:{f}" for s in ("mean", "std", "p10", "p90") for f in FEATURES], EMOTIONS,
                          {"held_out_actor_accuracy": emo_acc}),
    }
    metrics = {
        **licence,
        "brow": {"accuracy": brow_acc, "states": BROW_STATES, "table": brow_table.tolist(), "frames": int(keep.sum())},
        "emotion": {"accuracy": emo_acc, "emotions": EMOTIONS, "table": emo_table.tolist(), "clips": len(ids)},
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    target = Path(args.export) if args.export else out / "face_models.json"
    target.write_text(json.dumps(models))
    print(f"\nSaved metrics.json to {out}/ and the browser models to {target}")


if __name__ == "__main__":
    main()
