"""Trains the facial marker model on clip files from the recording tool.

    python training/train_face.py --train clips/friend_*.json --test clips/me.json --out runs/face

Files given to --test are never trained on. Without --test, each person is
held out in turn and the average is reported. The rule-based checker in
web/markers.js stays as the fallback, and this model should only replace it if
it scores better on the same test clips (see web/evaluate.html).

Every feature is measured against that person's own neutral face, the same way
the rules work, so the model sees movement rather than face shape.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

MARKERS = ["neutral", "yes_no", "wh", "negation"]
FRAMES = 32
FEATURES = 7  # brows up, brows down, brow gap, yaw, yaw speed, pitch, face seen
BROW_INNER, EYE_OUTER = [(55, 285), (107, 336)], (33, 263)


def frame_signals(frame: dict, where: dict[int, int]) -> list[float] | None:
    """Raw signals for one recorded frame, or None if the face was not seen."""
    b = frame.get("blend") or {}
    if "browInnerUp" not in b or not frame.get("face"):
        return None
    pt = lambda i: np.array(frame["face"][where[i]][:2])
    eyes = np.linalg.norm(pt(EYE_OUTER[0]) - pt(EYE_OUTER[1]))
    gap = np.mean([np.linalg.norm(pt(a) - pt(c)) for a, c in BROW_INNER]) / max(eyes, 1e-6)
    up = max(b["browInnerUp"], (b.get("browOuterUpLeft", 0) + b.get("browOuterUpRight", 0)) / 2)
    down = (b.get("browDownLeft", 0) + b.get("browDownRight", 0)) / 2
    head = frame.get("head") or {}
    return [up, down, gap, head.get("yaw", 0.0), head.get("pitch", 0.0)]


def clip_features(signals: list[list[float] | None], neutral: np.ndarray) -> np.ndarray:
    """(FRAMES, FEATURES) for one clip, relative to the person's neutral face."""
    seen = [s for s in signals if s is not None]
    out = np.zeros((FRAMES, FEATURES), np.float32)
    if len(seen) < 3:
        return out
    s = np.array(seen, np.float32)
    up, down = s[:, 0] - neutral[0], s[:, 1] - neutral[1]
    squeeze = 1 - s[:, 2] / max(neutral[2], 1e-6)  # how much narrower the brow gap is
    yaw = (s[:, 3] - np.median(s[:, 3])) / 30  # turn relative to where the head rests
    speed = np.gradient(yaw) * 5
    pitch = (s[:, 4] - np.median(s[:, 4])) / 30
    feats = np.stack([up, down, squeeze * 5, yaw, speed, pitch, np.ones_like(up)], axis=1)
    pick = np.linspace(0, len(feats) - 1, FRAMES).round().astype(int)
    return feats[pick]


def load_person(path: str | Path):
    """Returns (X, y) for one clips file, using its own neutral clips as baseline."""
    data = json.loads(Path(path).read_text())
    where = {mesh: pos for pos, mesh in enumerate(data["face_indices"])}
    clips = [(c["marker"], [frame_signals(f, where) for f in c["frames"]]) for c in data["clips"]]
    neutral = [s for marker, sig in clips if marker == "neutral" for s in sig if s is not None]
    if not neutral:
        raise ValueError(f"{path}: needs at least one neutral clip to set the baseline")
    base = np.median(np.array(neutral, np.float32), axis=0)
    X = np.stack([clip_features(sig, base) for _, sig in clips])
    y = np.array([MARKERS.index(marker) for marker, _ in clips], np.int64)
    return X, y


class FaceNet(nn.Module):
    """Tiny on purpose: there will only be a few hundred clips to learn from."""

    def __init__(self, width: int = 32):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(FEATURES, width, 5, padding=2), nn.ReLU(),
            nn.Conv1d(width, width, 5, padding=2), nn.ReLU(), nn.Dropout(0.2),
        )
        self.head = nn.Linear(width * 2, len(MARKERS))

    def forward(self, x):  # x: (batch, FRAMES, FEATURES)
        h = self.conv(x.transpose(1, 2))
        return self.head(torch.cat([h.mean(dim=2), h.amax(dim=2)], dim=1))


def fit(X: np.ndarray, y: np.ndarray, epochs: int, seed: int) -> FaceNet:
    torch.manual_seed(seed)
    model = FaceNet()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
    Xt, yt = torch.from_numpy(X), torch.from_numpy(y)
    weights = torch.tensor([len(y) / max(1, (y == i).sum()) for i in range(len(MARKERS))], dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss(weight=weights / weights.sum() * len(MARKERS))
    for _ in range(epochs):
        model.train()
        for idx in torch.randperm(len(Xt)).split(32):
            xb = Xt[idx] * (1 + (torch.rand(len(idx), 1, 1) - 0.5) * 0.4)  # people move by different amounts
            xb = torch.roll(xb, int(torch.randint(-3, 4, (1,))), dims=1)
            loss = loss_fn(model(xb), yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval()


@torch.no_grad()
def score(model: FaceNet, X: np.ndarray, y: np.ndarray):
    pred = model(torch.from_numpy(X)).argmax(1).numpy()
    matrix = np.zeros((len(MARKERS), len(MARKERS)), int)
    for t, p in zip(y, pred):
        matrix[t, p] += 1
    return float((pred == y).mean()), matrix


def show(name: str, accuracy: float, matrix: np.ndarray):
    print(f"\n{name}: {accuracy:.1%} of {matrix.sum()} clips")
    print("recorded \\ model said".ljust(22) + "".join(m.rjust(10) for m in MARKERS))
    for marker, row in zip(MARKERS, matrix):
        print(marker.ljust(22) + "".join(str(v).rjust(10) for v in row))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", required=True, help="clip files to learn from, one per person")
    ap.add_argument("--test", nargs="*", default=[], help="clip files that are only ever tested on")
    ap.add_argument("--out", default="runs/face")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    overlap = {Path(p).resolve() for p in args.train} & {Path(p).resolve() for p in args.test}
    if overlap:
        raise SystemExit(f"These files are in both --train and --test: {sorted(str(p) for p in overlap)}")
    people = {Path(p).stem: load_person(p) for p in args.train}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    metrics = {"markers": MARKERS, "train_people": list(people), "train_clips": int(sum(len(y) for _, y in people.values()))}

    if len(people) >= 2:  # how well does it carry over to a person it has not seen?
        total = np.zeros((len(MARKERS), len(MARKERS)), int)
        for held in people:
            X = np.concatenate([x for name, (x, _) in people.items() if name != held])
            y = np.concatenate([t for name, (_, t) in people.items() if name != held])
            total += score(fit(X, y, args.epochs, args.seed), *people[held])[1]
        accuracy = float(np.trace(total) / total.sum())
        show("Each training person held out in turn", accuracy, total)
        metrics["leave_one_person_out"] = {"accuracy": accuracy, "matrix": total.tolist()}

    X = np.concatenate([x for x, _ in people.values()])
    y = np.concatenate([t for _, t in people.values()])
    model = fit(X, y, args.epochs, args.seed)
    torch.save({"state": model.state_dict(), "markers": MARKERS, "frames": FRAMES, "features": FEATURES}, out / "face_model.pt")

    for path in args.test:
        accuracy, matrix = score(model, *load_person(path))
        show(f"Test only: {Path(path).name}", accuracy, matrix)
        metrics.setdefault("test", {})[Path(path).name] = {"accuracy": accuracy, "matrix": matrix.tolist()}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"\nSaved face_model.pt and metrics.json to {out}/")


if __name__ == "__main__":
    main()
