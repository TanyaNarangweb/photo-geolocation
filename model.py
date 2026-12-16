"""Classification head on top of frozen CLIP features, plus cell -> coordinate decoding."""
import numpy as np
import torch
import torch.nn as nn

from geo_utils import xyz_to_latlon


class GeoHead(nn.Module):
    def __init__(self, in_dim, n_cells, hidden=1024, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, n_cells))

    def forward(self, x):
        return self.net(x)


def load_head(path, device="cpu"):
    ckpt = torch.load(path, map_location=device)
    head = GeoHead(ckpt["in_dim"], ckpt["n_cells"], ckpt["hidden"], ckpt["dropout"])
    head.load_state_dict(ckpt["state_dict"])
    return head.to(device).eval(), ckpt


def decode(probs, centroids_xyz, mode="avg", top_k=5, radius_km=500):
    """Turn cell probabilities (N, C) into (lat, lon) predictions.

    mode="top1": centroid of the most likely cell.
    mode="avg":  start from the most likely cell, then take a probability-weighted
                 average of the top-k cells that lie within radius_km of it. Averaging
                 only nearby cells avoids landing in the ocean between two far-apart guesses.
    """
    probs = np.asarray(probs, dtype=np.float64)
    top = np.argsort(-probs, axis=1)[:, :top_k]
    best = centroids_xyz[top[:, 0]]
    if mode == "top1":
        return xyz_to_latlon(best)

    cand = centroids_xyz[top]                                       # (N, k, 3)
    cos = np.clip(np.einsum("nkd,nd->nk", cand, best), -1, 1)
    near = np.arccos(cos) * 6371.0088 <= radius_km                 # always includes best
    w = np.take_along_axis(probs, top, axis=1) * near
    xyz = (w[..., None] * cand).sum(1)
    return xyz_to_latlon(xyz)
