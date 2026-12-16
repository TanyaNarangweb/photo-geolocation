"""Evaluate on the held-out OSV-5M test images.

Compares three predictors:
  knn_baseline  copy the location of the most similar training image (CLIP cosine)
  head_top1     centroid of the most likely cell
  head_avg      probability-weighted average of nearby top cells

Metrics: mean / median distance error, accuracy within 1/25/200/750/2500 km,
mean Geoscore, and country accuracy. The predicted country is the country of the
training photo closest to the predicted point.

Writes to results/: metrics.json, metrics.md, predictions.csv,
country_confusions.csv, error_map.png, error_hist.png
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.neighbors import BallTree

from geo_utils import THRESHOLDS_KM, geoscore, haversine_km
from model import decode, load_head


def knn_predict(test_X, train_X, train_lat, train_lon, device, chunk=2048):
    tr = torch.tensor(train_X, device=device)
    idx = []
    for i in range(0, len(test_X), chunk):
        q = torch.tensor(test_X[i:i + chunk], device=device)
        idx.append((q @ tr.T).argmax(1).cpu().numpy())
    idx = np.concatenate(idx)
    return train_lat[idx], train_lon[idx]


def metrics(true_lat, true_lon, lat, lon, true_country, pred_country):
    d = haversine_km(true_lat, true_lon, lat, lon)
    m = {"mean_km": float(d.mean()), "median_km": float(np.median(d)),
         "geoscore": float(geoscore(d).mean()),
         "country_acc": float((true_country == pred_country).mean())}
    for t in THRESHOLDS_KM:
        m[f"acc@{t}km"] = float((d <= t).mean())
    return m, d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-index", default="data/train_index.csv")
    ap.add_argument("--test-index", default="data/test_index.csv")
    ap.add_argument("--train-feats", default="data/train_feats.npy")
    ap.add_argument("--test-feats", default="data/test_feats.npy")
    ap.add_argument("--cells", default="data/cells.npz")
    ap.add_argument("--head", default="data/head.pt")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--radius-km", type=float, default=500)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    tr_df = pd.read_csv(args.train_index, dtype={"id": str})
    te_df = pd.read_csv(args.test_index, dtype={"id": str})
    tr_X = np.load(args.train_feats).astype(np.float32)
    te_X = np.load(args.test_feats).astype(np.float32)
    ok = np.abs(te_X).sum(1) > 0
    te_df, te_X = te_df[ok].reset_index(drop=True), te_X[ok]
    cells = np.load(args.cells)
    head, _ = load_head(args.head, device)

    with torch.no_grad():
        probs = torch.cat([head(torch.tensor(c, device=device)).softmax(1).cpu()
                           for c in np.array_split(te_X, max(1, len(te_X) // 4096))]).numpy()

    preds = {
        "knn_baseline": knn_predict(te_X, tr_X, tr_df["latitude"].values,
                                    tr_df["longitude"].values, device),
        "head_top1": decode(probs, cells["centroids_xyz"], mode="top1"),
        "head_avg": decode(probs, cells["centroids_xyz"], mode="avg",
                           top_k=args.top_k, radius_km=args.radius_km),
    }

    # Country lookup: nearest training photo to each predicted point.
    tree = BallTree(np.radians(tr_df[["latitude", "longitude"]].values), metric="haversine")
    tr_country = tr_df["country"].astype(str).values
    true_country = te_df["country"].astype(str).values

    results, table = {}, te_df[["id", "latitude", "longitude", "country"]].copy()
    for name, (lat, lon) in preds.items():
        _, nn = tree.query(np.radians(np.c_[lat, lon]), k=1)
        pc = tr_country[nn[:, 0]]
        results[name], d = metrics(te_df["latitude"].values, te_df["longitude"].values,
                                   lat, lon, true_country, pc)
        table[f"{name}_lat"], table[f"{name}_lon"] = lat, lon
        table[f"{name}_km"], table[f"{name}_country"] = d, pc

    with open(out / "metrics.json", "w") as f:
        json.dump(results, f, indent=2)
    table.to_csv(out / "predictions.csv", index=False)

    cols = ["median_km", "mean_km", "geoscore", "country_acc"] + [f"acc@{t}km" for t in THRESHOLDS_KM]
    lines = ["| method | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for name, m in results.items():
        vals = [f"{m[c]:,.0f}" if c.endswith("km") and not c.startswith("acc") else
                f"{m[c]:,.0f}" if c == "geoscore" else f"{100 * m[c]:.1f}%" for c in cols]
        lines.append(f"| {name} | " + " | ".join(vals) + " |")
    md = "\n".join(lines)
    (out / "metrics.md").write_text(md + "\n")
    print(f"\nTest images: {len(te_df):,}\n\n{md}\n")

    # Which countries get mixed up most? (best model only)
    wrong = table[table["head_avg_country"] != table["country"]]
    conf = (wrong.groupby(["country", "head_avg_country"]).size()
            .rename("count").sort_values(ascending=False).reset_index()
            .rename(columns={"country": "true_country", "head_avg_country": "predicted_country"}))
    conf.head(50).to_csv(out / "country_confusions.csv", index=False)
    print("Most common country confusions (true -> predicted):")
    print(conf.head(10).to_string(index=False) if len(conf) else "  none")

    # Plots
    fig, ax = plt.subplots(figsize=(12, 6))
    sc = ax.scatter(te_df["longitude"], te_df["latitude"], c=np.log10(table["head_avg_km"] + 1),
                    s=2, cmap="viridis_r")
    ax.set(xlim=(-180, 180), ylim=(-60, 85), xlabel="longitude", ylabel="latitude",
           title="Test photos coloured by error (head_avg)")
    cb = fig.colorbar(sc, ax=ax)
    cb.set_label("log10(error km + 1)")
    fig.tight_layout()
    fig.savefig(out / "error_map.png", dpi=150)

    fig, ax = plt.subplots(figsize=(8, 4))
    bins = np.logspace(-1, np.log10(20000), 60)
    for name in preds:
        ax.hist(table[f"{name}_km"], bins=bins, histtype="step", label=name, linewidth=1.5)
    ax.set(xscale="log", xlabel="error (km)", ylabel="test photos", title="Error distribution")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "error_hist.png", dpi=150)
    print(f"\nSaved results to {out}/")


if __name__ == "__main__":
    main()
