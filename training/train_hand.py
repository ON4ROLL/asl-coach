"""Trains the hand sign model and measures it on signers it has never seen.

    python training/train_hand.py --data /kaggle/input/competitions/asl-signs --out runs/hand

Signers are split three ways. The model trains on most of them, the best epoch
is picked on a few validation signers, and the reported score comes from test
signers that played no part in training or in that choice.

Writes hand_model.pt, hand_model.json (for the browser), metrics.json and a
per-epoch log to the --out folder.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from data import FEATURES, FRAMES, build_dataset


class HandNet(nn.Module):
    """Small 1D conv net over time followed by a GRU. Small enough for the browser."""

    def __init__(self, classes: int, width: int = 128):
        super().__init__()
        self.width = width
        self.conv = nn.Sequential(
            nn.Conv1d(FEATURES, width, 3, padding=1), nn.BatchNorm1d(width), nn.ReLU(),
            nn.Conv1d(width, width, 3, padding=1), nn.BatchNorm1d(width), nn.ReLU(),
            nn.Dropout(0.2),
        )
        self.gru = nn.GRU(width, width, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(width * 2, classes))

    def forward(self, x):  # x: (batch, FRAMES, FEATURES)
        h = self.conv(x.transpose(1, 2)).transpose(1, 2)
        h, _ = self.gru(h)
        return self.head(h.mean(dim=1))


def export(checkpoint: str | Path, out: str | Path, metrics: dict | None = None):
    """Writes the model as JSON the browser can run without any ML library.

    Batch norm is folded into the convolutions. Weights are stored as 16-bit
    floats in base64, which keeps the file under a megabyte.
    """
    import base64

    saved = torch.load(checkpoint, map_location="cpu")
    state = {k: v.double() for k, v in saved["state"].items()}
    tensors = {}
    for n, (conv, norm) in enumerate([("conv.0", "conv.1"), ("conv.3", "conv.4")], start=1):
        scale = state[f"{norm}.weight"] / torch.sqrt(state[f"{norm}.running_var"] + 1e-5)
        tensors[f"conv{n}.weight"] = state[f"{conv}.weight"] * scale[:, None, None]
        tensors[f"conv{n}.bias"] = (state[f"{conv}.bias"] - state[f"{norm}.running_mean"]) * scale + state[f"{norm}.bias"]
    for way in ("", "_reverse"):
        for part in ("weight_ih", "weight_hh", "bias_ih", "bias_hh"):
            tensors[f"gru{way}.{part}"] = state[f"gru.{part}_l0{way}"]
    tensors["head.weight"], tensors["head.bias"] = state["head.1.weight"], state["head.1.bias"]
    packed = {
        name: {"shape": list(t.shape),
               "data": base64.b64encode(t.numpy().astype("<f2").tobytes()).decode()}
        for name, t in tensors.items()
    }
    Path(out).write_text(json.dumps({
        "format": "asl-coach-hand/1", "signs": saved["signs"], "frames": saved["frames"],
        "features": saved["features"], "width": saved.get("width", 128),
        "source": "Trained on the Google Isolated Sign Language Recognition data (CC BY 4.0).",
        "metrics": metrics or {}, "tensors": packed,
    }))


def split_by_signer(signer: np.ndarray, held_out: int, validation: int, seed: int):
    """Holds out whole signers so the score reflects people the model has not seen.

    Returns masks for train, validation and test, and the signer ids in the last two.
    The test signers for a given seed do not depend on how many validation signers there are.
    """
    people = np.unique(signer)
    if len(people) <= held_out + validation:
        raise ValueError(f"need more than {held_out + validation} signers, found {len(people)}")
    order = np.random.default_rng(seed).permutation(people)
    test_people, val_people = order[:held_out], order[held_out : held_out + validation]
    test, val = np.isin(signer, test_people), np.isin(signer, val_people)
    return ~(test | val), val, test, sorted(int(p) for p in val_people), sorted(int(p) for p in test_people)


def ablate(X: np.ndarray, without: str | None) -> np.ndarray:
    """Removes one ingredient from every clip, for the ablation runs."""
    X = X.copy()
    if without == "shape":
        X[:, :, :42] = 0  # the model no longer sees the handshape
    elif without == "location":
        X[:, :, 42:44] = 0  # nor where the hand is relative to the face
    elif without == "motion":
        X[:] = X[:, FRAMES // 2 : FRAMES // 2 + 1]  # one still frame, repeated
    return X


def augment(x: torch.Tensor) -> torch.Tensor:
    """Light changes a webcam would also cause: small rotation, scale, and a clip that
    starts a little late or ends a little early, as a live window around a sign does."""
    b = x.shape[0]
    shape = x[:, :, :42].reshape(b, FRAMES, 21, 2)
    angle = (torch.rand(b, device=x.device) - 0.5) * 0.5  # about ±14 degrees
    cos, sin = torch.cos(angle), torch.sin(angle)
    rot = torch.stack([torch.stack([cos, -sin], -1), torch.stack([sin, cos], -1)], -2)
    shape = torch.einsum("bij,btkj->btki", rot, shape)
    where = x[:, :, 42:44] * (1 + (torch.rand(b, 1, 1, device=x.device) - 0.5) * 0.3)
    where = where + torch.randn(b, 1, 2, device=x.device) * 0.15
    out = torch.cat([shape.reshape(b, FRAMES, 42), where, x[:, :, 44:]], dim=2)
    start = torch.rand(b, 1, device=x.device) * 0.2
    end = 1 - torch.rand(b, 1, device=x.device) * 0.2
    steps = torch.linspace(0, 1, FRAMES, device=x.device)[None]
    pick = ((start + (end - start) * steps) * (FRAMES - 1)).round().long()
    return torch.gather(out, 1, pick[:, :, None].expand(-1, -1, out.shape[2]))


@torch.no_grad()
def evaluate(model, X, y, device):
    model.eval()
    preds = torch.cat([model(X[i : i + 512].to(device)).argmax(1).cpu() for i in range(0, len(X), 512)])
    return preds.numpy(), float((preds == y).float().mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder that contains train.csv")
    ap.add_argument("--out", default="runs/hand")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--held-out-signers", type=int, default=4, help="test signers, only used for the final score")
    ap.add_argument("--validation-signers", type=int, default=3, help="signers used to pick the best epoch")
    ap.add_argument("--limit-per-sign", type=int, default=None, help="for quick smoke tests")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--without", choices=["shape", "location", "motion", "augment"], default=None,
                    help="ablation: train and score without one ingredient, to see what it adds")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("Reading clips…", flush=True)
    X, y, signer, signs = build_dataset(args.data, cache=out / "features.npz", limit_per_sign=args.limit_per_sign)
    X = ablate(X, args.without)
    train, val, test, val_people, test_people = split_by_signer(
        signer, args.held_out_signers, args.validation_signers, args.seed)
    print(f"{len(X)} clips, {len(signs)} signs, {len(np.unique(signer))} signers. Train {train.sum()}, "
          f"validation {val.sum()} (signers {val_people}), test {test.sum()} (signers {test_people}). "
          f"Device: {device}", flush=True)

    Xtr, ytr = torch.from_numpy(X[train]), torch.from_numpy(y[train])
    Xva, yva = torch.from_numpy(X[val]), torch.from_numpy(y[val])
    Xte, yte = torch.from_numpy(X[test]), torch.from_numpy(y[test])
    model = HandNet(len(signs), args.width).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    steps = args.epochs * max(1, len(Xtr) // args.batch + 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)

    best, log, start = -1.0, [], time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(len(Xtr))
        total = 0.0
        for i in range(0, len(order), args.batch):
            idx = order[i : i + args.batch]
            if len(idx) < 2:
                continue
            xb, yb = Xtr[idx].to(device), ytr[idx].to(device)
            if args.without != "augment":
                xb = augment(xb)
            loss = loss_fn(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(idx)
        _, val_acc = evaluate(model, Xva, yva, device)
        log.append({"epoch": epoch, "train_loss": total / len(Xtr), "validation_accuracy": val_acc})
        print(f"epoch {epoch:3d}  loss {total / len(Xtr):.3f}  validation signer accuracy {val_acc:.3f}", flush=True)
        if val_acc >= best:
            best = val_acc
            torch.save({"state": model.state_dict(), "signs": signs, "frames": FRAMES, "features": FEATURES,
                        "width": args.width}, out / "hand_model.pt")

    # Score the chosen epoch once on the test signers.
    model.load_state_dict(torch.load(out / "hand_model.pt")["state"])
    preds, test_acc = evaluate(model, Xte, yte, device)
    truth = yte.numpy()
    per_sign = {s: float((preds[truth == i] == i).mean()) for i, s in enumerate(signs) if (truth == i).any()}
    confusion = np.zeros((len(signs), len(signs)), int)
    np.add.at(confusion, (truth, preds), 1)
    metrics = {
        "test_signer_accuracy": test_acc, "validation_signer_accuracy": best,
        "test_signers": test_people, "validation_signers": val_people,
        "train_clips": int(train.sum()), "validation_clips": int(val.sum()), "test_clips": int(test.sum()),
        "width": args.width, "epochs": args.epochs, "without": args.without, "per_sign_accuracy": per_sign,
        "confusion": confusion.tolist(), "log": log,
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    if not args.without:  # ablation models are for the chart, not for the app
        export(out / "hand_model.pt", out / "hand_model.json",
               {k: metrics[k] for k in ("test_signer_accuracy", "validation_signer_accuracy", "test_clips", "per_sign_accuracy")})
    worst = sorted(per_sign, key=per_sign.get)[:5]
    print(f"Done in {time.time() - start:.0f}s. Without: {args.without}. Validation {best:.3f}. Test signer accuracy: {test_acc:.3f}.")
    print("Hardest signs: " + ", ".join(f"{s} {per_sign[s]:.2f}" for s in worst))
    print(f"Saved to {out}/ (hand_model.json is the file the web app loads)")


if __name__ == "__main__":
    main()
