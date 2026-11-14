# Methodology — Mapping Galamsey in Bono / Bono East and Linking It to Cashew-Farmer Outcomes

This is the central methodology document for the bachelor thesis in this repository. It describes the complete workflow end to end: data, models, training, transfer to a new region, labeling, evaluation, wall-to-wall inference, spatial linkage with household survey data, and the econometric analysis. For file-level detail, see `README.md` (German, step-by-step) and `REPO_OVERVIEW.md` (base training scripts).

---

## 1. Research Questions and Overall Design

The thesis answers two consecutive questions:

1. **Remote sensing:** Can a geospatial foundation model (Prithvi-EO v2 300M), fine-tuned on the SmallMinesDS dataset (south-west Ghana, 2016/2022), be transferred to a new, unseen region (Bono / Bono East, January 2025) to map artisanal and small-scale gold mining (ASGM, "Galamsey")?
2. **Economics:** Is a cashew farmer's spatial exposure to mapped Galamsey associated with economic and attitudinal outcomes (cashew income share, environmental worry, participation in sustainability activities)?

The map produced in part 1 is the treatment input for part 2.

```
PART 1: REMOTE SENSING                         PART 2: ECONOMETRICS
Base model -> manual labeling ->       map     Exposure per farmer (distance/area)
fine-tuning -> wall-to-wall          ------>   -> OLS with district FE and
inference                                      clustered standard errors
```

**Task definition:** binary semantic segmentation. Every pixel of a 128 x 128 patch is classified as *Mining* (1) or *Non-Mining* (0).

---

## 2. Data

### 2.1 Source dataset: SmallMinesDS (not part of my own contribution)

- Ofori-Ampofo et al. (2025), IEEE GRSL, DOI 10.1109/LGRS.2025.3566356; data on [Hugging Face](https://huggingface.co/datasets/ellaampy/SmallMinesDS).
- Study area: 5 districts in south-west Ghana (about 3,200 km2); epochs January 2016 and January 2022 (dry season).
- 4,270 patches (2,175 per year), each 13 x 128 x 128 pixels plus a binary mask. The 13 bands are Sentinel-2 optical bands, Sentinel-1 SAR (VV, VH) and a DEM.
- Official train/test split CSVs are in `Hugging_Face_Input/`.

### 2.2 Band selection

Prithvi-EO v2 expects 6 bands. From the 13-band stack the indices `[0, 1, 2, 7, 8, 9]` are extracted (`scripts/01_prepare_dataset.py`):

| Band | Sentinel-2 | Mean | Std |
|---|---|---|---|
| Blue | B2 | 1473.81 | 223.44 |
| Green | B3 | 1703.35 | 285.54 |
| Red | B4 | 1696.68 | 413.82 |
| VNIR_5 | B8A | 3832.40 | 389.61 |
| SWIR_1 | B11 | 3156.11 | 451.50 |
| SWIR_2 | B12 | 2226.07 | 468.27 |

These statistics (computed on SmallMinesDS, digital-number scale) are used for normalization in every training and inference step, including Bono.

*Lesson learned:* an earlier version copied the 13-band files unchanged, so TerraTorch silently used bands 0-5 instead of the intended six. SWIR was missing and predictions were wrong. The band extraction is now explicit, and `scripts/verify_training_band_selection.py` checks it.

### 2.3 New region: Bono / Bono East, January 2025

Created in Google Earth Engine (`GEE_data_Export_Bono_Bono-East_Region.js`):

| Aspect | Choice |
|---|---|
| Region | FAO/GAUL level-1 boundaries: `Bono`, `Bono East` and the historic `Brong Ahafo` (split in 2018) |
| Period | January 2025 (dry season / Harmattan, little cloud, high soil contrast), analogous to SmallMinesDS |
| Collection | `COPERNICUS/S2_SR_HARMONIZED` (surface reflectance) |
| Cloud handling | `CLOUDY_PIXEL_PERCENTAGE < 10` plus QA60 bitmask (bits 10/11) |
| Composite | Per-pixel median of all remaining scenes |
| Bands | B2, B3, B4, B8A, B11, B12 (same as SmallMinesDS) |
| Scaling | GEE export divided by 10,000, **reversed (x 10,000) before inference** so values match the DN scale of the training data |
| Resolution / CRS | 10 m, EPSG:32630 (UTM 30N) |

Output: `Bono_Merged_2025.tif`, a mosaic of about 24 GB. It is not versioned; the scene list is in `Sentinel2_Bono_Januar2025_Szenen.csv`.

---

## 3. Model

- **Architecture:** Prithvi-EO v2 300M (ViT encoder with 24 blocks) with a UperNet decoder and a segmentation head, built with **TerraTorch** and orchestrated by **PyTorch Lightning**.
- **Input / output:** 6 bands, 2 classes.
- **Loss:** cross-entropy. **Optimizer:** AdamW.
- Only Prithvi-EO v2 300M is used for the thesis. It performed best in the SmallMinesDS paper. The other models in the root `scripts/` (Prithvi 600M, ResNet50, SAM2) belong to the original paper.
- **Compute:** training and inference run on Kaggle GPUs (P100/T4) with `terratorch==0.99.7` and pinned `numpy` and `torchgeo>=0.6,<0.7`. Local work (data preparation, maps, econometrics) runs in conda environments `terratorch` and `smallmines`.

---

## 4. Step 1 — Base Training on SmallMinesDS

Notebook: `Kaggle_Notebook/BA_Thesis_01_Training_SmallMinesDS.ipynb`.

- Backbone **frozen**, only the decoder is trained.
- AdamW, lr = 1e-3, weight decay 0.05 (paper setting), early stopping with patience 10, up to 50 epochs, mixed precision.
- Augmentation: horizontal and vertical flips.
- Evaluation with `trainer.test()` (mIoU for Mining / Non-Mining).
- Result: the base checkpoint (`models/prithvi-v2-300-epoch=16-...ckpt`), which only knows the original region.

**Sanity check ("model proof"):** `Model_Proof_Training/generate_proof_images.py` renders four-panel figures (image | ground truth | P(Mining) | binary prediction) for training patches with 0% to about 80% mining share. This confirms that the model works on known data before it is applied to a new region.

---

## 5. Step 2 — Preliminary Domain Shift Diagnostics

**Test area (`scripts/02_extract_bono_test_patches.py`):** a known Galamsey site (centre lat 8.054635, lon -2.025502) is cut out as a 5 x 5 km window from the mosaic (windowed read, the 24 GB file is never loaded fully), converted from WGS84 to UTM 30N, rescaled x 10,000, padded to a multiple of 128 and tiled into 128 x 128 patches. `patch_index.csv` stores positions for reassembly.

**Naive inference (`scripts/04_inference_bono.py`):** the base model with SmallMinesDS statistics fails in two ways. On the labeled Bono validation patches it predicts no mining at all (mining IoU 0.000). On the 5 x 5 km test area it produces a diffuse, spatially incoherent probability field (mean P(Mining) 54.7%) that does not follow visible mining features. See `RESULTS.md`, section 4.

**Diagnosis: domain shift.** The Bono image statistics differ strongly from the training region (Bono is darker):

| Band | Train mean | Bono mean (2025) |
|---|---|---|
| Blue | 1473.81 | 583.63 |
| Green | 1703.35 | 851.72 |
| Red | 1696.68 | 1241.71 |
| VNIR_5 | 3832.40 | 2411.21 |
| SWIR_1 | 3156.11 | 3027.37 |
| SWIR_2 | 2226.07 | 2290.58 |

**Statistical alignment attempt (`scripts/04_inference_bono_2.0.py`):** z-score alignment, i.e. `z = (x - mu_Bono) / sigma_Bono`, then `x_aligned = z * sigma_train + mu_train`. This helps somewhat but cannot fix differences in land-cover spectra. The conclusion is that real labels from the new region are needed.

---

## 6. Step 3 — Manual Labeling of Bono

No ground truth exists for Bono, so labels were digitised manually in QGIS (`labels_incoming/`, final layer `richtige_labels_v1` with field `Mining-y-n`). Mining areas were identified visually in the 2025 mosaic as bare, unvegetated ground with typical Galamsey shapes (pits, settling ponds, irregular clearings).

**Candidate generation (`20260723_final_Label_GT_Preview/`):**

- `generate_unique_patches.py`: one 128 x 128 window per geographic location that contains at least one mining polygon. The ground truth contains all polygons in the window. This gives 39 unique mining patches, 33 of them with more than one polygon.
- Additional random non-mining windows: at least 200 m from any mine and at least 95% valid pixels.
- `generate_gt_preview.py` renders preview images (image plus polygon overlay) for visual quality control. `patch_to_labels.csv` maps patch ID to pixel position and label IDs.

**Final selection:** 65 patches, namely 35 Mining and 30 Non-Mining (`final_selection/MANIFEST.txt`). They are the only labeled data for Bono.

---

## 7. Step 4 — Fine-Tuning on Bono

**Dataset export (`scripts/export_bono_finetune_dataset.py`):**

- Same format as SmallMinesDS: `BONO_XXXX_IMG.tif` (6 bands, float32, DN scale) and `BONO_XXXX_MASK.tif` (uint8, 0/1). All polygons intersecting the window are rasterised.
- **80/20 split stratified by Mining/Non-Mining** (seed 23), giving a 13-patch validation set. Random non-mining windows (IDs >= 122) are reproduced with the original sampler (seed 23, 200 m minimum distance).

**Training (`Kaggle_Notebook/BA_Thesis_02_Finetuning_Bono.ipynb`).** With only 65 patches, overfitting is the main risk. The strategy is *partial unfreezing*:

| Component | Status |
|---|---|
| Encoder blocks 0-19 | frozen (generic features such as edges and textures) |
| Encoder blocks 20-23 and final LayerNorm | trainable |
| UperNet decoder and head | trainable |
| Learning rate | 5e-4 |
| Class weights | [0.2, 0.8] (Non-Mining / Mining) to counter the pixel imbalance |
| Checkpoint monitor | `val/Multiclass_Jaccard_Index` (overall IoU); F1 and per-class IoU/F1 are also logged |
| Early stopping | patience 8, maximum 40 epochs |

Best epoch: 13, with validation overall IoU 0.7155 and F1 0.9477, mining IoU 0.4861 and non-mining IoU 0.9449 (`reports/02_Finetuning_Bono/tables/metrics.csv`). Checkpoint: `models/prithvi-v2-300-bono-ep13-iou0.7155.ckpt`.

---

## 8. Step 5 — Model Evaluation and Performance

Notebook: `Notebooks/03_Inference_and_Evaluation_Comparison.ipynb`; results in `reports/03_Inference_and_Evaluation_Comparison/`. Both models are evaluated on the same 13-patch Bono validation set.

| Metric | Base (zero-shot) | Fine-tuned |
|---|---|---|
| Mining IoU | 0.000 | 0.486 |
| Mining accuracy | 0.000 | 0.668 |
| Overall IoU | 0.463 | 0.716 |
| Overall F1 | 0.926 | 0.948 |
| Test loss | 0.800 | 0.203 |

The base model finds no mining area in the new region (pure domain shift). After fine-tuning on 65 labels, mining IoU reaches about 0.49. Note that the validation set is very small (13 patches) and spatially close to the training patches, so the numbers are indicative only.

---

## 9. Step 6 — Wall-to-Wall Inference

Notebook: `Kaggle_Notebook/BA_Thesis_03_Full_Bono_Inference.ipynb` (local smoke-test version: `scripts/05_inference_bono_full.py` with `LIMIT_PATCHES`).

- Sliding window over the whole mosaic, non-overlapping 128 x 128 patches, processed block-wise (never fully in RAM).
- Per patch: normalization with the SmallMinesDS means/stds, model forward pass, softmax, P(Mining).
- Georeferenced outputs written block-wise: `prediction_prob.tif` (float32, P(Mining)) and `prediction_binary.tif` (uint8, threshold 0.5).
- Result: 60,270 patches processed, mining share of about 0.28% of the total area (`reports/05_Full_Bono_Inference/tables/inference_stats_full.txt`).
- Overview maps: `scripts/06_ghana_map_galamsey_bono.py` (national map with GADM boundaries) and `scripts/07_regional_maps_bono.py` (regional maps at 50% / 75% confidence thresholds).

### Post-processing for the econometrics

To limit false positives in the exposure measures, a conservative mask is derived from `prediction_prob.tif`:

1. Threshold **P(Mining) >= 0.90** (instead of 0.5).
2. **Sieve filter:** connected components of fewer than 10 pixels are removed.

Result: `prediction_mining_conf90_sieve.tif` (10 m raster).

---

## 10. Step 7 — Spatial Linkage with Household Survey Data

Notebook: `01_Microdata/20260724_Analysis/04_Spatial_Linkage.ipynb`. The folder `01_Microdata/` is git-ignored because it contains personal data.

**Data:** a survey of **411 cashew farmers** in Bono / Bono East (carbon-farming project survey, about 290 variables) with GPS coordinates per farmer. The survey contains no free-text mention of gold or Galamsey, so exposure comes solely from the remote-sensing map.

**Procedure:**

1. Transform farmer coordinates into the raster CRS (UTM 30N).
2. Build the 90% + sieve mining mask.
3. Compute exposure variables, with nearest-neighbour distances via `scipy.spatial.cKDTree` on mining pixel centres and buffer-based area sums.

| Variable | Definition | Role |
|---|---|---|
| `dist_to_galamsey_km` | distance to the nearest mining pixel | baseline distance |
| `dist_to_galamsey_min50px_km` | distance to the nearest connected mining patch of at least 50 pixels (0.5 ha) | robustness check against isolated noise pixels |
| `galamsey_area_5km_ha` | mining area within a 5 km radius | local area exposure |
| `galamsey_area_20km_ha` | mining area within a 20 km radius | regional area exposure |

Output: `Data_CarbonFarming_Linked.csv` / `.xlsx` (the original survey plus the 4 exposure columns).

---

## 11. Step 8 — Econometric Analysis

Scripts (in `01_Microdata/20260724_Analysis/`): `05_Econometric_Analysis.py` (log baseline distance), `06_Econometric_Analysis_min50px.py` (log distance to patches of at least 50 pixels) and `07_Econometric_Analysis_area.py` (area within 5 km and 20 km). Outputs go to `reports/06_...` to `reports/09_...`.

### 11.1 Specification

For each outcome an OLS regression is estimated:

```
Y_i = b0 + b1 * Exposure_i + b' * Controls_i (+ District FE) + e_i
```

- **Outcomes (Y):**
  1. `perc_cashew_income`: share of cashew income in total income
  2. `worry_env`: self-reported environmental worry (scale 0-10)
  3. `sust_participation`: participation in sustainability / carbon activities (0/1, estimated as a linear probability model)
  - `carbon_interest` is excluded because it has almost no variance.
- **Exposure:** one of the four variables above (distances enter as logs).
- **Controls:** age, gender, education, `num_plots` (proxy for farm size, because `farm_size` is missing for about 80% of respondents), land ownership and farming experience.
- **Spec A:** with district fixed effects (within-district comparison). **Spec B:** without fixed effects (also uses between-district variation).
- **Standard errors:** clustered at community level (9 clusters).

### 11.2 Headline result (area within 5 km)

Coefficients per additional hectare of mapped mining area (`reports/08_Econometric_Analysis_area5km/tables/regression_results_summary.csv`):

| Outcome | Spec A (district FE) | Spec B (no FE) |
|---|---|---|
| Cashew income share | +0.019 (p = 0.005) | +0.019 (p = 0.084) |
| Environmental worry | +0.011 (p = 0.107) | +0.012 (p = 0.007) |
| Sustainability participation | -0.014 (p = 0.015) | -0.006 (p = 0.017) |

The other exposure definitions (distance, distance with at least 50 pixels, 20 km area) serve as robustness checks. They are in the `regression_results_summary.csv` of the corresponding report folders. Publication-style tables are exported as CSV/Markdown/LaTeX, and `reports/tables/all_regressions.docx` consolidates all main tables with plain-language explanations.

### 11.3 Limitations

- Only **9 clusters**, and community and district are perfectly nested. Cluster-robust inference is unreliable with so few clusters, so p-values should be read with caution.
- Estimates are **associations, not causal effects**. Exposure is not randomly assigned, and unobserved factors (e.g. road access, soil quality) may influence both mining location and farmer outcomes.
- Exposure is measured from a model with limited accuracy (mining IoU about 0.49 on a small validation set). Misclassification adds noise and may bias estimates, which the 90% threshold, the sieve filter and the 50-pixel check only partly address.
- The labeled data covers 65 patches. Generalisation to all of Bono / Bono East is untested because no independent labeled region exists.
- Mining is mapped for January 2025 only, while the survey refers to a different period.

---

## 12. Reproducibility Summary

| # | Step | Where | Environment |
|---|---|---|---|
| 1 | Prepare 6-band training data | `scripts/01_prepare_dataset.py` | local `terratorch` |
| 2 | Base training | Kaggle notebook 01 | Kaggle GPU |
| 3 | Export Bono mosaic | GEE script | Earth Engine |
| 4 | Preliminary domain-shift diagnosis | `scripts/02_...`, `04_...` | local |
| 5 | Manual labeling and candidate patches | QGIS, `20260723_final_Label_GT_Preview/` | local |
| 6 | Export fine-tuning dataset | `scripts/export_bono_finetune_dataset.py` | local |
| 7 | Fine-tuning | Kaggle notebook 02 | Kaggle GPU |
| 8 | Evaluation | `Notebooks/03_...ipynb` | local / Kaggle |
| 9 | Wall-to-wall inference | Kaggle notebook 03 | Kaggle GPU |
| 10 | Maps | `scripts/06_...`, `07_...` | local |
| 11 | Spatial linkage | `04_Spatial_Linkage.ipynb` | local `smallmines` |
| 12 | Econometrics | `05_...py`, `06_...py`, `07_...py` | local `smallmines` |

Fixed seed: 23 (split and random non-mining sampling). Large and sensitive files (`data/raw/`, `models/`, `01_Microdata/`) are not versioned.

---

## References

- Ofori-Ampofo, Zappacosta, Kuzu, Schauer, Willberg, Zhu (2025). *SmallMinesDS: A Multi-Modal Dataset for Mapping Artisanal and Small-Scale Gold Mines.* IEEE GRSL. DOI: 10.1109/LGRS.2025.3566356
- Prithvi-EO v2: NASA/IBM geospatial foundation model
- TerraTorch: <https://github.com/IBM/terratorch>
