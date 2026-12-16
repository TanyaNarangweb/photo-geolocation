"""Quick end-to-end check that needs no GPU, no dataset and no internet.

It makes fake "CLIP features" for photos clustered around six countries, then runs
make_cells -> train_head -> evaluate on them and checks the outputs make sense.

  python tests/smoke_test.py
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from geo_utils import haversine_km, latlon_to_xyz  # noqa: E402

CENTERS = {"FR": (46, 2), "US": (39, -98), "IN": (22, 79),
           "BR": (-10, -52), "JP": (36, 138), "ZA": (-29, 24)}


def fake_split(n, prefix, rng, W):
    country = rng.choice(list(CENTERS), n)
    lat = np.array([CENTERS[c][0] for c in country]) + rng.normal(0, 4, n)
    lon = np.array([CENTERS[c][1] for c in country]) + rng.normal(0, 6, n)
    df = pd.DataFrame(dict(id=[f"{prefix}{i:06d}" for i in range(n)], path="none",
                           latitude=lat, longitude=lon, country=country,
                           region="r", city="c"))
    X = latlon_to_xyz(lat, lon) @ W * 3 + rng.normal(size=(n, W.shape[1]))
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    return df, X.astype(np.float16)


def run(script, *args, cwd):
    cmd = [sys.executable, str(ROOT / script), *args]
    print("$", " ".join(cmd[1:]))
    subprocess.run(cmd, cwd=cwd, check=True)


def main():
    # Unit checks on the geometry helpers
    assert abs(haversine_km(0, 0, 0, 1) - 111.2) < 0.5, "1 degree at the equator ~ 111 km"
    assert haversine_km(48.8566, 2.3522, 48.8566, 2.3522) == 0

    rng, W = np.random.default_rng(0), np.random.default_rng(1).normal(size=(3, 128))
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "data").mkdir()
        for split, n in [("train", 6000), ("test", 1000)]:
            df, X = fake_split(n, split[:2], rng, W)
            df.to_csv(f"{tmp}/data/{split}_index.csv", index=False)
            np.save(f"{tmp}/data/{split}_feats.npy", X)

        run("make_cells.py", "--n-cells", "200", cwd=tmp)
        run("train_head.py", "--epochs", "8", cwd=tmp)
        run("evaluate.py", cwd=tmp)

        m = json.load(open(f"{tmp}/results/metrics.json"))
        for f in ["metrics.md", "predictions.csv", "error_map.png", "error_hist.png"]:
            assert (Path(tmp) / "results" / f).exists(), f"missing results/{f}"
        # Random guessing on a globe gives a median error of ~10,000 km.
        assert m["head_avg"]["median_km"] < 2000, m["head_avg"]
        assert m["head_avg"]["country_acc"] > 0.8, m["head_avg"]

    print("\nSMOKE TEST PASSED")


if __name__ == "__main__":
    main()
