"""Train the cell-classification head on saved CLIP features.

Validation split: training images are grouped into ~1 km squares and whole squares
are held out, so near-duplicate frames from the same street never sit on both sides.

Optional --geo-smoothing TAU (km): instead of a one-hot target, nearby cells also get
credit, weighted by exp(-(d(cell, photo) - d(true cell, photo)) / TAU). Guessing the
cell next door is then penalised less than guessing another continent.
"""
import argparse
import json

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.model_selection import GroupShuffleSplit

from geo_utils import haversine_km, latlon_to_xyz
from model import GeoHead, decode


def soft_targets(true_xyz, labels, centroids_xyz, tau_km):
    cos = torch.clamp(true_xyz @ centroids_xyz.T, -1, 1)
    d = torch.arccos(cos) * 6371.0088                               # (B, C) km
    d_true = d.gather(1, labels[:, None])
    return torch.softmax(-(d - d_true) / tau_km, dim=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="data/train_index.csv")
    ap.add_argument("--feats", default="data/train_feats.npy")
    ap.add_argument("--cells", default="data/cells.npz")
    ap.add_argument("--out", default="data/head.pt")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--dropout", type=float, default=0.2)
        ap.add_argument("--label-smoothing", type=float, default=0.1,
                    help="ignored when --geo-smoothing is used")
    ap.add_argument("--geo-smoothing", type=float, default=0.0, help="tau in km, 0 = off")
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    df = pd.read_csv(args.index, dtype={"id": str})
    X = np.load(args.feats).astype(np.float32)
    cells = np.load(args.cells)
    y = cells["train_labels"]
    cxyz = cells["centroids_xyz"]
    assert len(X) == len(df) == len(y), "index, features and cells are out of sync"

    keep = np.abs(X).sum(1) > 0                        # drop unreadable images
    groups = (df["latitude"].round(2).astype(str) + "_" + df["longitude"].round(2).astype(str))
    idx = np.where(keep)[0]
    tr, va = next(GroupShuffleSplit(1, test_size=args.val_frac, random_state=args.seed)
                  .split(idx, groups=groups.values[idx]))
    tr, va = idx[tr], idx[va]
    print(f"train {len(tr):,} | val {len(va):,} | cells {len(cxyz)} | device {device}")

    Xt = torch.tensor(X, device=device)
    yt = torch.tensor(y, device=device, dtype=torch.long)
    true_xyz = torch.tensor(latlon_to_xyz(df["latitude"], df["longitude"]),
                            device=device, dtype=torch.float32)
    cxyz_t = torch.tensor(cxyz, device=device, dtype=torch.float32)

    head = GeoHead(X.shape[1], len(cxyz), args.hidden, args.dropout).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * int(np.ceil(len(tr) / args.batch_size))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=steps)

    best, history = float("inf"), []
    for epoch in range(1, args.epochs + 1):
        head.train()
        perm = torch.tensor(rng.permutation(tr), device=device)
        total = 0.0
        for b in perm.split(args.batch_size):
            logits = head(Xt[b])
            if args.geo_smoothing > 0:
                tgt = soft_targets(true_xyz[b], yt[b], cxyz_t, args.geo_smoothing)
                loss = -(tgt * F.log_softmax(logits, 1)).sum(1).mean()
            else:
                loss = F.cross_entropy(logits, yt[b], label_smoothing=args.label_smoothing)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(b)

        head.eval()
        with torch.no_grad():
            probs = torch.cat([head(Xt[torch.tensor(c, device=device)]).softmax(1).cpu()
                               for c in np.array_split(va, max(1, len(va) // 4096))]).numpy()
        lat, lon = decode(probs, cxyz, mode="avg")
        d = haversine_km(df["latitude"].values[va], df["longitude"].values[va], lat, lon)
        cell_acc = (probs.argmax(1) == y[va]).mean()
        med = float(np.median(d))
        history.append(dict(epoch=epoch, loss=total / len(tr), val_median_km=med,
                            val_cell_acc=float(cell_acc)))
        flag = ""
        if med < best:
            best, flag = med, "  <- saved"
            torch.save(dict(state_dict=head.state_dict(), in_dim=X.shape[1],
                            n_cells=len(cxyz), hidden=args.hidden, dropout=args.dropout,
                            args=vars(args)), args.out)
        print(f"epoch {epoch:2d} | loss {total / len(tr):.3f} | val cell acc {cell_acc:.3f} "
              f"| val median {med:,.0f} km{flag}")

       with open(args.out.rsplit(".", 1)[0] + "_history.json", "w") as f:
        json.dump(history, f, indent=2)
    print(f"Best val median error: {best:,.0f} km")


if __name__ == "__main__":
    main()
