<div align="center">

# 🌍 Where Was This Photo Taken?

**Predict the GPS location of any street-level photo using frozen CLIP features and a geographic-cell classifier.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![CLIP](https://img.shields.io/badge/Model-CLIP%20ViT--L%2F14-412991)](https://huggingface.co/openai/clip-vit-large-patch14)
[![Dataset](https://img.shields.io/badge/Data-OpenStreetView--5M-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/datasets/osv5m/osv5m)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/TanyaNarangweb/photo-geolocation/blob/main/notebooks/run_in_colab.ipynb)

*Upload a photo → get the nearest town, coordinates, and a world map of the model's best guesses.*

</div>

---

## 📑 Contents

- [Highlights](#-highlights)
- [How it works](#-how-it-works)
- [Results](#-results)
- [Demo](#-demo)
- [Quick start](#-quick-start)
- [Project structure](#-project-structure)
- [Design choices](#%EF%B8%8F-design-choices)
- [Limitations & responsible use](#%EF%B8%8F-limitations--responsible-use)
- [Data, license & citation](#-data-license--citation)

---

## ✨ Highlights

- 🌐 **Worldwide:** trained on street photos from **190 countries**
- ⚡ **Runs on a free GPU:** the CLIP encoder is frozen and features are cached, so training takes minutes
- 🎯 **Half of all guesses within ~760 km**, with the right country picked **~51%** of the time (out of ~190)
- 🌍 **Interactive demo** with place names, a Google Maps link and a 3D Earth globe that spins and zooms to the guess
- 🔬 **Honest evaluation:** an official held-out test set, a nearest-neighbour baseline, and an error analysis
- ✅ **Self-test** that checks cell building, training and evaluation on fake data, without a GPU, dataset or internet

---

## 🧠 How it works


<div align="center">

| 📷 | ➜ | 🧊 | ➜ | 🧠 | ➜ | 🗺️ | ➜ | 📍 |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Street photo** | | **CLIP ViT-L/14** | | **MLP head** | | **~1,000 geocells** | | **Location** |
| <sub>input image</sub> | | <sub>frozen encoder<br/>→ 768-d embedding</sub> | | <sub>trained on<br/>OSV-5M</sub> | | <sub>probability for<br/>each region</sub> | | <sub>weighted average<br/>+ nearest town</sub> |

</div>

| | Step | What happens | Trained? |
|:---:|---|---|:---:|
| 🗺️ | **Geocells** | Training coordinates become 3D points on the globe and are clustered with **k-means** into ~1,000 cells. Dense areas get small cells; empty areas get big ones. | ⚙️ Computed once |
| 🧊 | **Features** | Every photo passes **once** through a frozen CLIP encoder. The 768-number embeddings are cached to disk, so training takes minutes, not hours. | ❄️ Frozen |
| 🧠 | **Classifier** | A small **MLP** predicts which cell a photo belongs to, using cross-entropy with label smoothing. Optional *geographic* smoothing gives nearby cells partial credit. | ✅ Trained |
| 🎯 | **Decoding** | Instead of only the best cell's centre, the guess is a **probability-weighted average** of the top cells within 500 km of the best one. | 📐 Formula |
| 📍 | **Place name** | The predicted point is turned into the **nearest town, state and country** with an offline reverse-geocoder. | 📖 Lookup |

---

## 📊 Results

> Trained on **50,000** images (1 of 98 training shards, 190 countries) · tested on **2,000** OSV-5M test images (158 countries) · CLIP ViT-L/14 · 1,000 cells ·
>  20 epochs

Reproduce with:
```bash
python download_subset.py --train-shards 1 --test-shards 1 --max-test 2000
```

| Method | Median error ↓ | Mean error ↓ | Geoscore ↑ | Country ↑ | ≤ 25 km ↑ | ≤ 200 km ↑ | ≤ 750 km ↑ | ≤ 2500 km ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| kNN baseline | 799 km | 2,517 km | 2,631 | **53.0%** | **5.9%** | **23.1%** | 48.7% | 74.9% |
| Cell classifier (top-1) | 766 km | 2,285 km | 2,652 | 51.2% | 1.5% | 20.1% | 49.0% | **76.6%** |
| **Cell classifier (avg)** | **757 km** | **2,279 km** | **2,667** | 51.2% | 0.7% | 20.9% | **49.6%** | 76.5% |

<details>
<summary><b>What do these metrics mean?</b></summary>

| Metric | Meaning |
|---|---|
| Median / mean error | Great-circle distance between the guess and the true location |
| ≤ 25 / 200 / 750 / 2500 km | Share of guesses within roughly city / region / country / continent distance |
| Geoscore | GeoGuessr-style score `5000 · exp(−d / 1492.7)`, averaged (max 5000) |
| Country | Country of the predicted point matches the true country |
| kNN baseline | Copies the location of the most similar training photo in CLIP space |

</details>

### Key findings

- 🗺️ **The classifier wins at coarse scales** (mean error, Geoscore, continent level).
- 🏙️ **The kNN baseline wins at fine scales** (city level). It can copy the exact coordinates of a near-identical training photo, while the classifier is limited to the centre of a cell that is often hundreds of km wide. *A hybrid (classify the cell, then retrieve the nearest photo inside it) is a natural next step.*
- ➕ Averaging nearby top cells beats taking only the single best cell.
- 📏 With 2,000 test images, differences of 1–2 points are within noise.

### Error analysis: which countries get confused?

| True country | Predicted as | Count | Likely reason |
|---|---|---:|---|
| 🇨🇦 Canada | 🇺🇸 USA | 28 | Same road design, signage and vegetation |
| 🇨🇩 DR Congo | 🇸🇱 Sierra Leone | 16 | Red-earth roads, tropical vegetation, few training photos |
| 🇨🇩 DR Congo | 🇿🇲 Zambia | 14 | Neighbours with similar landscapes |
| 🇧🇼 Botswana | 🇿🇦 South Africa | 12 | Shared road markings and dry savanna |
| 🇷🇺 Russia | 🇺🇸 USA | 11 | Wide roads and open landscapes |
| 🇳🇴 Norway | 🇸🇪 Sweden | 10 | Very similar Scandinavian scenery |
| 🇰🇿 Kazakhstan | 🇰🇬 Kyrgyzstan | 10 | Neighbours with similar steppe and mountains |
| 🇨🇳 China | 🇹🇼 Taiwan | 9 | Similar script on signs |

Most mistakes are between **neighbours** or regions with **few training photos**.

<!-- After adding results/error_map.png, uncomment the next line -->
<!-- ![Error map](results/error_map.png) -->

For context, see the benchmarks in the [OSV-5M paper](https://arxiv.org/abs/2404.18873). This run uses about **1%** of the training data and a frozen encoder, so it is expected to score below models trained on all 4.9M images.

---

## 🎮 Demo

```bash
python app.py --share
```

Upload a street photo and the app shows the **nearest town**, the coordinates, a **Google Maps link**, and a **3D Earth globe** (clouds, terrain, atmosphere) that spins, flies to the guess and zooms in, with the top-5 candidate cells marked. Press **Replay** to watch it again. The globe loads its textures from a CDN, so the browser needs internet access.

**Example:** a road beside the Kerala backwaters (coconut palms, flat water, a narrow road) was placed at **Chalakudi, Kerala, India**, the right state and only about **100 km** off, with 30% confidence in the top cell.

![Demo: a Kerala backwaters photo placed in Kerala, India](results/Demo.jpg)

---

## 🚀 Quick start

### Option A: Google Colab (recommended, free GPU)

1. Click the **Open in Colab** badge at the top.
2. **Runtime → Change runtime type → T4 GPU**.
3. Run the cells top to bottom (about 1–1.5 hours with the default subset).

### Option B: Local machine 

```bash
git clone https://github.com/TanyaNarangweb/photo-geolocation.git
cd photo-geolocation
pip install -r requirements.txt

# 1. Download a slice of OSV-5M (~7–8 GB)
python download_subset.py --train-shards 2 --test-shards 1

# 2. Extract CLIP features (slowest step)
python extract_features.py --index data/train_index.csv --out data/train_feats.npy
python extract_features.py --index data/test_index.csv  --out data/test_feats.npy

# 3. Build geocells and train
python make_cells.py --n-cells 1000
python train_head.py --epochs 20

# 4. Evaluate and launch the demo
python evaluate.py
python app.py
```



### Check that everything works 

```bash
python tests/smoke_test.py
```

---

## 📁 Project structure

```
photo-geolocation/
├── download_subset.py     # Download OSV-5M shards + metadata, build index CSVs
├── extract_features.py    # Frozen CLIP → cached embeddings (.npy)
├── make_cells.py          # k-means on the globe → geographic cells
├── train_head.py          # Train the MLP head (location-grouped validation)
├── evaluate.py            # Metrics, country confusions, plots → results/
├── app.py                 # Gradio demo with globe and place names
├── globe_view.py          # 3D Earth globe (globe.gl) used by the demo
├── model.py               # Head architecture + cell → coordinate decoding
├── geo_utils.py           # Haversine distance, sphere conversions, Geoscore
├── clip_utils.py          # Load CLIP and embed images
├── notebooks/
│   └── run_in_colab.ipynb # One-click Colab pipeline
├── tests/
│   └── smoke_test.py      # End-to-end check on fake data
└── results/               # Metrics and plots (created by evaluate.py)
```

---

## 🛠️ Design choices

- **No data leakage.** OSV-5M's official test split is used for testing. The dataset authors keep test photos at least 1 km away from training photos and keep only one image per capture sequence. For the internal validation split, photos are grouped into ~1 km squares and whole squares are held out.
- **Frozen encoder.** Fine-tuning CLIP would help but costs much more compute. Freezing it keeps the project runnable on a free GPU.
- **Spherical k-means.** Clustering 3D unit vectors instead of raw lat/lon avoids distortion near the poles and the ±180° date line.
- **Even shard sampling.** Shards are picked evenly across the range in case the files are ordered in some way.

---

## ⚠️ Limitations & responsible use

- Accuracy drops for indoor photos, close-ups, and regions with few training photos.
- The place name is the **nearest town to the guess**, not a confirmed location.
- **Predictions are estimates, not evidence.** Treat any location as a lead for a human to verify. Do not use this to locate private individuals or their homes.

---

## 📜 Data, license & citation

- **Data:** [OpenStreetView-5M](https://huggingface.co/datasets/osv5m/osv5m), CC BY-SA 4.0, built from Mapillary imagery. **The dataset is not included in this repository.** The scripts download it from Hugging Face.

```bibtex
@inproceedings{osv5m,
  title     = {OpenStreetView-5M: The Many Roads to Global Visual Geolocation},
  author    = {Astruc, Guillaume and Dufour, Nicolas and Siglidis, Ioannis and others},
  booktitle = {CVPR},
  year      = {2024}
}
```

---
<p align="center"><i>Built as a learning project in computer vision and geolocation.</i></p>
