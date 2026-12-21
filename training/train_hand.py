"""Trains the hand sign model and measures it on signers it has never seen.

    python training/train_hand.py --data /kaggle/input/competitions/asl-signs --out runs/hand

Writes hand_model.pt, metrics.json and a per-epoch log to the --out folder.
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


def split_by_signer(signer: np.ndarray, held_out: int, seed: int):
    """Holds out whole signers so the score reflects people the model has not seen."""
    people = np.unique(signer)
    if len(people) <= held_out:
        raise ValueError(f"need more than {held_out} signers, found {len(people)}")
    test_people = np.random.default_rng(seed).permutation(people)[:held_out]
    test = np.isin(signer, test_people)
    return ~test, test, sorted(int(p) for p in test_people)


def augment(x: torch.Tensor) -> torch.Tensor:
    """Light changes a webcam would also cause: small rotation, scale and time shift."""
    b = x.shape[0]
    shape = x[:, :, :42].reshape(b, FRAMES, 21, 2)
    angle = (torch.rand(b, device=x.device) - 0.5) * 0.5  # about ±14 degrees
    cos, sin = torch.cos(angle), torch.sin(angle)
    rot = torch.stack([torch.stack([cos, -sin], -1), torch.stack([sin, cos], -1)], -2)
    shape = torch.einsum("bij,btkj->btki", rot, shape)
    where = x[:, :, 42:44] * (1 + (torch.rand(b, 1, 1, device=x.device) - 0.5) * 0.3)
    where = where + torch.randn(b, 1, 2, device=x.device) * 0.15
    out = torch.cat([shape.reshape(b, FRAMES, 42), where, x[:, :, 44:]], dim=2)
    shift = int(torch.randint(-3, 4, (1,)))
    return torch.roll(out, shift, dims=1)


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
    ap.add_argument("--held-out-signers", type=int, default=4)
    ap.add_argument("--limit-per-sign", type=int, default=None, help="for quick smoke tests")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("Reading clips…", flush=True)
    X, y, signer, signs = build_dataset(args.data, cache=out / "features.npz", limit_per_sign=args.limit_per_sign)
    train, test, test_people = split_by_signer(signer, args.held_out_signers, args.seed)
    print(f"{len(X)} clips, {len(signs)} signs, {len(np.unique(signer))} signers. "
          f"Train {train.sum()}, held-out {test.sum()} (signers {test_people}). Device: {device}", flush=True)

    Xtr, ytr = torch.from_numpy(X[train]), torch.from_numpy(y[train])
    Xte, yte = torch.from_numpy(X[test]), torch.from_numpy(y[test])
    model = HandNet(len(signs)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    steps = args.epochs * max(1, len(Xtr) // args.batch + 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)

    best, log, start = 0.0, [], time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(len(Xtr))
        total = 0.0
        for i in range(0, len(order), args.batch):
            idx = order[i : i + args.batch]
            if len(idx) < 2:
                continue
            xb, yb = augment(Xtr[idx].to(device)), ytr[idx].to(device)
            loss = loss_fn(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(idx)
        preds, acc = evaluate(model, Xte, yte, device)
        log.append({"epoch": epoch, "train_loss": total / len(Xtr), "held_out_accuracy": acc})
        print(f"epoch {epoch:3d}  loss {total / len(Xtr):.3f}  held-out signer accuracy {acc:.3f}", flush=True)
        if acc >= best:
            best = acc
            torch.save({"state": model.state_dict(), "signs": signs, "frames": FRAMES, "features": FEATURES}, out / "hand_model.pt")
            per_sign = {s: float((preds[yte.numpy() == i] == i).mean()) for i, s in enumerate(signs) if (yte.numpy() == i).any()}
            (out / "metrics.json").write_text(json.dumps({
                "held_out_signer_accuracy": acc, "epoch": epoch, "held_out_signers": test_people,
                "train_clips": int(train.sum()), "held_out_clips": int(test.sum()),
                "per_sign_accuracy": per_sign, "log": log,
            }, indent=2))
    print(f"Done in {time.time() - start:.0f}s. Best held-out signer accuracy: {best:.3f}. Saved to {out}/")


if __name__ == "__main__":
    main()
