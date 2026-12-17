"""Gradio demo: upload a street photo, get a guessed location on a 3D globe.

  python app.py            # local
  python app.py --share    # public link (handy in Colab)
"""
import argparse

import gradio as gr
import numpy as np
import pandas as pd
import torch
from sklearn.neighbors import BallTree

from clip_utils import DEFAULT_MODEL, embed_pixels, load_clip
from globe_view import globe_html
from model import decode, load_head

ap = argparse.ArgumentParser()
ap.add_argument("--head", default="data/head.pt")
ap.add_argument("--cells", default="data/cells.npz")
ap.add_argument("--train-index", default="data/train_index.csv")
ap.add_argument("--model", default=DEFAULT_MODEL)
ap.add_argument("--share", action="store_true")
args = ap.parse_args()

clip, processor, device = load_clip(args.model)
head, _ = load_head(args.head, device)
cells = np.load(args.cells)
train = pd.read_csv(args.train_index, usecols=["latitude", "longitude", "country"])
tree = BallTree(np.radians(train[["latitude", "longitude"]].values), metric="haversine")


def place_name(lat, lon, fallback_cc):
    """Nearest town / state / country to the guessed point (offline lookup)."""
    try:
        import reverse_geocoder as rg
        hit = rg.search([(lat, lon)], mode=1, verbose=False)[0]
        town, state, cc = hit["name"], hit["admin1"], hit["cc"]
    except Exception:
        town, state, cc = None, None, fallback_cc
    try:
        import pycountry
        country = pycountry.countries.get(alpha_2=cc).name
    except Exception:
        country = cc
    return ", ".join(p for p in [town, state, country] if p)


def predict(image):
    if image is None:
        return "Upload a photo first.", globe_html()
    px = processor(images=image.convert("RGB"), return_tensors="pt")["pixel_values"]
    with torch.no_grad():
        probs = head(embed_pixels(clip, px, device)).softmax(1).cpu().numpy()
    lat, lon = decode(probs, cells["centroids_xyz"], mode="avg")
    lat, lon = float(lat[0]), float(lon[0])
    _, nn = tree.query(np.radians([[lat, lon]]), k=1)
    country = train["country"].iloc[nn[0, 0]]

    top = np.argsort(-probs[0])[:5]
    cand = [{"lat": float(cells["centroids_lat"][c]), "lng": float(cells["centroids_lon"][c]),
             "p": float(probs[0, c])} for c in top]

    place = place_name(lat, lon, country)
    md = (f"### 📍 {place}\n\n"
          f"*Nearest town to the guessed point. The real spot may be tens or hundreds of km away.*\n\n"
          f"**Coordinates:** {lat:.4f}, {lon:.4f}\n\n"
          f"[Open in Google Maps](https://www.google.com/maps?q={lat},{lon})\n\n"
          f"Top cell confidence: {100 * probs[0, top[0]]:.1f}%. "
          "This is an estimate for exploration, not evidence of where a photo was taken.")
    globe = globe_html(lat, lon, place=place, cells=cand)
    return md, globe


demo = gr.Interface(
    fn=predict, inputs=gr.Image(type="pil", label="Street-level photo"),
    outputs=[gr.Markdown(),
             gr.HTML(value=globe_html(), label="Where the model thinks it is")],
    title="Where was this photo taken?",
    description="Frozen CLIP features + a geocell classifier trained on OpenStreetView-5M.",
    flagging_mode="never")

if __name__ == "__main__":
    demo.launch(share=args.share)
