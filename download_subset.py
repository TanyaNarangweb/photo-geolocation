"""Download a small slice of OpenStreetView-5M and build index CSVs.

The full dataset is 259 GB (98 train zips + 5 test zips, roughly 2.5 GB each).
By default this grabs 2 train zips and 1 test zip (about 7-8 GB), spread across
the shard range in case shards are ordered in some way.

Output:
  data/osv5m/images/{train,test}/...   extracted JPEGs
  data/train_index.csv, data/test_index.csv
      columns: id, path, latitude, longitude, country, region, city
"""
import argparse
import os
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download

REPO = "osv5m/osv5m"
N_TRAIN_SHARDS, N_TEST_SHARDS = 98, 5
IMG_EXT = {".jpg", ".jpeg", ".png", ".webp"}
META_COLS = ["id", "latitude", "longitude", "country", "region", "city"]


def pick_shards(n_wanted, n_total):
    return sorted(set(np.linspace(0, n_total - 1, n_wanted).round().astype(int).tolist()))


def fetch_and_extract(split, shard, root):
    fname = f"images/{split}/{shard:02d}.zip"
    print(f"Downloading {fname} ...", flush=True)
    zpath = hf_hub_download(repo_id=REPO, repo_type="dataset", filename=fname, local_dir=root)
    out_dir = Path(root) / "images" / split
    with zipfile.ZipFile(zpath) as zf:
        zf.extractall(out_dir)
    os.remove(zpath)                      # free disk space straight away


def list_images(folder):
    rows = []
    for p in Path(folder).rglob("*"):
        if p.suffix.lower() in IMG_EXT:
            rows.append((p.stem, str(p)))
    return pd.DataFrame(rows, columns=["id", "path"])


def join_metadata(images, csv_path):
    """Read the (large) metadata CSV in chunks and keep only rows we have images for."""
    wanted = set(images["id"])
    keep = []
    for chunk in pd.read_csv(csv_path, usecols=lambda c: c in META_COLS,
                             dtype={"id": str}, chunksize=500_000):
        keep.append(chunk[chunk["id"].isin(wanted)])
    meta = pd.concat(keep, ignore_index=True)
    df = images.merge(meta, on="id", how="inner")
    return df.dropna(subset=["latitude", "longitude"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/osv5m")
    ap.add_argument("--train-shards", type=int, default=2, help="out of 98")
    ap.add_argument("--test-shards", type=int, default=1, help="out of 5")
    ap.add_argument("--max-test", type=int, default=20000,
                    help="randomly keep this many test images (0 = all)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    Path(args.root).mkdir(parents=True, exist_ok=True)

    for csv in ["train.csv", "test.csv"]:
        print(f"Downloading {csv} ...", flush=True)
        hf_hub_download(repo_id=REPO, repo_type="dataset", filename=csv, local_dir=args.root)

    for split, n, total in [("train", args.train_shards, N_TRAIN_SHARDS),
                            ("test", args.test_shards, N_TEST_SHARDS)]:
        for shard in pick_shards(n, total):
            fetch_and_extract(split, shard, args.root)

    for split in ["train", "test"]:
        imgs = list_images(Path(args.root) / "images" / split)
        df = join_metadata(imgs, Path(args.root) / f"{split}.csv")
        n_missing = len(imgs) - len(df)          # count before any sampling
        if split == "test" and args.max_test and len(df) > args.max_test:
            df = df.sample(args.max_test, random_state=args.seed)
        df = df.sort_values("id").reset_index(drop=True)
        out = Path(args.root).parent / f"{split}_index.csv"
        df.to_csv(out, index=False)
        print(f"{split}: {len(df):,} images, {df['country'].nunique()} countries -> {out}")
        if n_missing:
            print(f"  ({n_missing:,} images had no usable metadata and were skipped)")


if __name__ == "__main__":
    main()
