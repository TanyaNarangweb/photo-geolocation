"""Run every image in an index CSV through frozen CLIP and save the embeddings.

Usage:
  python extract_features.py --index data/train_index.csv --out data/train_feats.npy
  python extract_features.py --index data/test_index.csv  --out data/test_feats.npy

Rows stay in the same order as the index CSV. Unreadable images get a zero
vector and are listed in <out>.bad.txt.
"""
import argparse

import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from clip_utils import DEFAULT_MODEL, embed_pixels, load_clip


class ImageList(Dataset):
    def __init__(self, paths, processor):
        self.paths, self.processor = list(paths), processor

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        try:
            img = Image.open(self.paths[i]).convert("RGB")
            ok = True
        except Exception:
            img, ok = Image.new("RGB", (224, 224)), False
        px = self.processor(images=img, return_tensors="pt")["pixel_values"][0]
        return px, ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    df = pd.read_csv(args.index, dtype={"id": str})
    model, processor, device = load_clip(args.model)
    loader = DataLoader(ImageList(df["path"], processor), batch_size=args.batch_size,
                        num_workers=args.workers, pin_memory=(device == "cuda"))

    feats, oks = [], []
    for px, ok in tqdm(loader, desc="CLIP features"):
        emb = embed_pixels(model, px, device)
        emb[~ok.to(emb.device)] = 0
        feats.append(emb.cpu().numpy().astype(np.float16))
        oks.append(ok.numpy())

    feats, oks = np.concatenate(feats), np.concatenate(oks)
    np.save(args.out, feats)
    bad = df.loc[~oks, "id"]
    if len(bad):
        bad.to_csv(args.out + ".bad.txt", index=False, header=False)
    print(f"Saved {feats.shape} to {args.out} ({len(bad)} unreadable images)")


if __name__ == "__main__":
    main()
