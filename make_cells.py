"""Cluster training coordinates into geographic cells with k-means on the globe.

Coordinates become 3D unit vectors, so k-means measures straight-line (chord)
distance through the Earth, which ranks points the same way as great-circle
distance. Dense areas (Europe, US cities) get small cells; sparse areas get big ones.

Output: data/cells.npz with
  centroids_xyz (C, 3), centroids_lat (C,), centroids_lon (C,), train_labels (N,)
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans

from geo_utils import haversine_km, latlon_to_xyz, xyz_to_latlon


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="data/train_index.csv")
    ap.add_argument("--n-cells", type=int, default=1000)
    ap.add_argument("--out", default="data/cells.npz")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    df = pd.read_csv(args.index, dtype={"id": str})
    xyz = latlon_to_xyz(df["latitude"], df["longitude"])
    n_cells = min(args.n_cells, len(df) // 20)       # keep ~20+ images per cell
    if n_cells < args.n_cells:
        print(f"Only {len(df):,} training images: using {n_cells} cells instead of {args.n_cells}")

    km = MiniBatchKMeans(n_clusters=n_cells, random_state=args.seed, n_init=3,
                         batch_size=10_000, max_iter=200).fit(xyz)
    labels = km.predict(xyz)

    # Drop empty clusters and renumber 0..C-1.
    used = np.unique(labels)
    remap = -np.ones(n_cells, dtype=int)
    remap[used] = np.arange(len(used))
    labels = remap[labels]
    centroids = km.cluster_centers_[used]
    centroids /= np.linalg.norm(centroids, axis=1, keepdims=True)   # back onto the sphere
    lat, lon = xyz_to_latlon(centroids)

    d = haversine_km(df["latitude"], df["longitude"], lat[labels], lon[labels])
    sizes = np.bincount(labels)
    print(f"{len(used)} cells | images per cell: min {sizes.min()}, median {int(np.median(sizes))}, "
          f"max {sizes.max()} | median distance to own centroid: {np.median(d):.0f} km")
    np.savez(args.out, centroids_xyz=centroids, centroids_lat=lat, centroids_lon=lon,
             train_labels=labels)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
