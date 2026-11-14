# Results — Mapping Galamsey in Bono / Bono East and Linking It to Cashew-Farmer Outcomes

Companion to [`METHODOLOGY.md`](METHODOLOGY.md): same structure, but showing the results with all tables and figures embedded. Image paths are relative to this file. Figures from `../data/patches_bono_test/` are git-ignored, so they only render on the local machine.

---

## 1. Overview of Main Findings

| # | Finding |
|---|---|
| 1 | Baseline models trained strictly on southwestern Ghana face substantial domain shift in Bono, confirming the need for targeted regional adaptation. |
| 2 | Fine-tuning on 65 locally annotated patches yields a mining IoU of **0.486** and overall IoU of **0.716**, providing high spatial segmentation fidelity. |
| 3 | Wall-to-wall inference over 60,270 patches reveals an active mining footprint of **about 0.28%** (~112 km²), concentrated along the southwestern border corridors. |
| 4 | In the econometric analysis, **local Galamsey area (5 km)** is strongly associated with an increased cashew income share (+0.019 per ha, district FE, p = 0.005) and reduced sustainability participation (-0.014, p = 0.015). Distance-based measures show no robust association under district FE. |

---

## 2. Data Preparation

### 2.1 Labeled Bono patches (65 patches: 35 Mining, 30 Non-Mining)

Each preview shows the satellite image with all mining polygons in the window (left) and the rasterised ground truth (right). Example:

![Label preview, patch 000](20260723_final_Label_GT_Preview/final_selection/patch_000_mining.png)

All candidate and selected previews are in `20260723_final_Label_GT_Preview/patches/` and `20260723_final_Label_GT_Preview/final_selection/`. The mapping from patch ID to polygons is in `20260723_final_Label_GT_Preview/patch_to_labels.csv`.

### 2.2 Domain shift in band statistics

| Band | Train mean (SmallMinesDS) | Bono mean (2025) |
|---|---:|---:|
| Blue | 1473.81 | 583.63 |
| Green | 1703.35 | 851.72 |
| Red | 1696.68 | 1241.71 |
| VNIR_5 | 3832.40 | 2411.21 |
| SWIR_1 | 3156.11 | 3027.37 |
| SWIR_2 | 2226.07 | 2290.58 |

Bono is much darker in the visible bands, which explains the failure of direct transfer.

---

## 3. Base Model on the Original Region (Sanity Check)

The base model reproduces the ground truth on known SmallMinesDS patches. Patches with 66-80% mining reach 83-94% mean mining probability, and patches with 0% mining stay at 2.5-2.8%.

![Model proof on training patches](../data/model_proof_on_training_patches.png)

Further proof variants from Kaggle checkpoints:

![Model proof, Kaggle checkpoint](Kaggle_Notebook/model_proof_on_training_patches_kaggle_ckpt.png)

![Model proof, last checkpoint](Kaggle_Notebook/model_proof_on_training_patches_last_ckpt.png)

Individual four-panel proof images for 10 training patches are in `Model_Proof_Training/patches/` (for example `GH_0001_2016.png`, `GH_0865_2016.png`).

---

## 4. Preliminary Transfer Diagnostics on Bono

### 4.1 5 x 5 km test area (known Galamsey site)

The base model produces a diffuse, spatially incoherent probability field (mean P(Mining) 54.7%) that does not follow visible mining features, and tile borders are visible. The result is not plausible.

![Zero-shot test, base model](../data/patches_bono_test/bono_test_comparison.png)

### 4.2 Z-score domain alignment

Aligning the Bono statistics to the training statistics does not change the picture (mean P(Mining) again 54.7%).

![Zero-shot test with z-score alignment](../data/patches_bono_test/bono_test_comparison_aligned.png)

Supporting figures: `../data/patches_bono_test/full_test_area_truecolor.png`, `prediction_visualization.png`, `prediction_visualization_aligned.png` and `galamsey_probability_map.png` (same folder).

### 4.3 Target-site coverage checks (Kaggle)

![Bono coverage check](Kaggle_Notebook/bono_coverage_check.png)

![Bono coverage with targets](Kaggle_Notebook/bono_coverage_with_targets.png)

![Targeted Galamsey sites](Kaggle_Notebook/bono_targeted_galamsey_sites.png)

![Inference with Kaggle checkpoint](Kaggle_Notebook/bono_inference_kaggle_ckpt.png)

---

## 5. Fine-Tuning Results

Best epoch 13 of the fine-tuning run (`reports/02_Finetuning_Bono/tables/metrics.csv`, full Lightning log with 256 rows):

| Metric (validation) | Value |
|---|---:|
| Overall IoU (`Multiclass_Jaccard_Index`) | 0.7155 |
| Overall F1 | 0.9477 |
| Mining IoU | 0.4861 |
| Mining accuracy | 0.6685 |
| Non-Mining IoU | 0.9449 |

Checkpoint: `models/prithvi-v2-300-bono-ep13-iou0.7155.ckpt`.

---

## 6. Model Evaluation and Performance

Same 13-patch Bono validation set for both models (`reports/03_Inference_and_Evaluation_Comparison/tables/bono_evaluation_comparison.csv`):

| Metric | Base (zero-shot) | Fine-tuned | Delta | Delta (%) |
|---|---:|---:|---:|---:|
| Mining IoU | 0.000 | 0.486 | +0.486 | n/a |
| Mining accuracy | 0.000 | 0.668 | +0.668 | n/a |
| Overall IoU | 0.463 | 0.716 | +0.253 | +54.6 |
| Overall F1 | 0.926 | 0.948 | +0.022 | +2.3 |
| Test loss | 0.800 | 0.203 | -0.597 | -74.6 |

(Mining F1 is empty in the source CSV and therefore not reported.)

Visual comparison (RGB | ground truth | base | fine-tuned). The fine-tuned model recovers the shape and location of mining areas and mostly slightly underestimates their extent (for example 25.0% predicted against 32.1% true in `BONO_0011`). The base model predicts nothing in any patch. The two bottom rows are non-mining patches where the fine-tuned model produces only 0.5% and about 0% false positives.

![Base vs fine-tuned on Bono validation patches](reports/03_Inference_and_Evaluation_Comparison/figures/bono_visual_comparison.png)

More examples of mining and non-mining patches:

![Mining vs non-mining examples](reports/05_Full_Bono_Inference/figures/examples/examples_mining_vs_nonmining.png)

Individual patches in `reports/05_Full_Bono_Inference/figures/examples/`: `mining_BONO_0010/0011/0024/0034.png` and `nonmining_BONO_0008/0018/0040/0041.png`.

**Caveat:** the validation set is small (13 patches) and drawn from the same labeled area as the training patches, so these numbers are indicative, not a robust estimate of generalisation.

---

## 7. Wall-to-Wall Inference

| Quantity | Value |
|---|---:|
| Patches processed | 60,270 |
| Mining share (P >= 0.5) | 0.284% |
| Smoke-test run (100 patches, local) | 0.033% |

Source: `reports/05_Full_Bono_Inference/tables/inference_stats_full.txt` and `inference_stats.txt`.

### 7.1 Examples from the full inference

Mining hotspots show a coherent P(Mining) field and sharp binary masks, including a large open-pit-like structure (second row). The non-mining example (an urban area) peaks at P = 0.42 and is classified as 0% mining.

![Satellite vs inference](reports/05_Full_Bono_Inference/figures/examples_full_inference/examples_satellite_vs_inference.png)

Individual windows are in `reports/05_Full_Bono_Inference/figures/examples_full_inference/` (`mining_r060_c072`, `mining_r117_c078`, `mining_r150_c066`, `mining_r171_c069`, `nonmining_r123_c072`).

### 7.2 Maps

Overview of the inference footprint on a national map of Ghana:

![Ghana map with Bono inference](reports/05_Full_Bono_Inference/figures/ghana_map_galamsey_bono_ft.png)

Regional hotspot map for Bono and Bono East (P >= 90%, sieve filtered). Detections cluster in the western and south-western districts (for example around Jaman North, Berekum, Sunyani West and Dormaa) and in a band north of Techiman. The far east of Bono East shows almost none.

![Regional map, Bono and Bono East combined](reports/05_Full_Bono_Inference/figures/regional_map_bono_combined.png)

Threshold variants:

| P >= 0.5 | P >= 0.75 |
|---|---|
| ![Combined, 50%](reports/05_Full_Bono_Inference/figures/regional_map_bono_combined_conf50.png) | ![Combined, 75%](reports/05_Full_Bono_Inference/figures/regional_map_bono_combined_conf75.png) |

Per-region maps:

| | Default | 50% | 75% |
|---|---|---|---|
| Bono | ![](reports/05_Full_Bono_Inference/figures/regional_map_bono.png) | ![](reports/05_Full_Bono_Inference/figures/regional_map_bono_conf50.png) | ![](reports/05_Full_Bono_Inference/figures/regional_map_bono_conf75.png) |
| Bono East | ![](reports/05_Full_Bono_Inference/figures/regional_map_bono_east.png) | ![](reports/05_Full_Bono_Inference/figures/regional_map_bono_east_conf50.png) | ![](reports/05_Full_Bono_Inference/figures/regional_map_bono_east_conf75.png) |

---

## 8. Econometric Results

N is 405-410 farmers in 9 communities. All models include controls (age, gender, education, number of plots, land ownership, experience) and community-clustered standard errors. Spec A has district fixed effects, Spec B does not. Stars: \* p<0.1, \*\* p<0.05, \*\*\* p<0.01. The table values are computed from the `regression_results_summary.csv` of each report folder.

### 8.1 Local area exposure: Galamsey area within 5 km (ha)

![Coefficients, 5 km area](reports/08_Econometric_Analysis_area5km/figures/regression_coefficients.png)

| Outcome | Spec | Coef. | SE | p | 95% CI | R2 adj | N |
|---|---|---:|---:|---:|---|---:|---:|
| Cashew income share | A (district FE) | 0.0192*** | 0.0069 | 0.005 | [0.0058, 0.0327] | 0.144 | 410 |
| Sustainability participation | A (district FE) | -0.0137** | 0.0056 | 0.015 | [-0.0247, -0.0027] | 0.016 | 409 |
| Environmental worry | A (district FE) | 0.0110 | 0.0069 | 0.107 | [-0.0024, 0.0245] | -0.007 | 405 |
| Cashew income share | B (no FE) | 0.0194* | 0.0113 | 0.084 | [-0.0026, 0.0415] | 0.068 | 410 |
| Sustainability participation | B (no FE) | -0.0062** | 0.0026 | 0.017 | [-0.0112, -0.0011] | 0.007 | 409 |
| Environmental worry | B (no FE) | 0.0120*** | 0.0045 | 0.007 | [0.0032, 0.0207] | -0.003 | 405 |

Publication-style table (Spec A):

| Variable | (1) Cashew income | (2) Env. worry | (3) Sust. participation |
|---|---:|---:|---:|
| Galamsey area within 5 km (ha) | 0.019*** | 0.011 | -0.014** |
| | (0.007) | (0.007) | (0.006) |
| Controls / District FE | Yes / Yes | Yes / Yes | Yes / Yes |
| N | 410 | 405 | 409 |
| R2 | 0.176 | 0.031 | 0.052 |

![Publication table image, 5 km](reports/08_Econometric_Analysis_area5km/figures/regression_table.png)

### 8.2 Regional area exposure: Galamsey area within 20 km (ha)

![Coefficients, 20 km area](reports/09_Econometric_Analysis_area20km/figures/regression_coefficients.png)

| Outcome | Spec | Coef. | SE | p | 95% CI | R2 adj | N |
|---|---|---:|---:|---:|---|---:|---:|
| Cashew income share | A (district FE) | 0.0003 | 0.0027 | 0.909 | [-0.0049, 0.0055] | 0.135 | 410 |
| Sustainability participation | A (district FE) | -0.0004 | 0.0019 | 0.821 | [-0.0043, 0.0034] | -0.001 | 409 |
| Environmental worry | A (district FE) | 0.0039** | 0.0017 | 0.024 | [0.0005, 0.0073] | -0.001 | 405 |
| Cashew income share | B (no FE) | 0.0026* | 0.0015 | 0.089 | [-0.0004, 0.0055] | 0.073 | 410 |
| Sustainability participation | B (no FE) | -0.0005 | 0.0004 | 0.277 | [-0.0014, 0.0004] | 0.001 | 409 |
| Environmental worry | B (no FE) | 0.0016* | 0.0009 | 0.070 | [-0.0001, 0.0034] | -0.001 | 405 |

![Publication table image, 20 km](reports/09_Econometric_Analysis_area20km/figures/regression_table.png)

### 8.3 Distance to nearest mining pixel (log km), baseline

![Coefficients, baseline distance](reports/06_Econometric_Analysis/figures/regression_coefficients.png)

| Outcome | Spec | Coef. | SE | p | 95% CI | R2 adj | N |
|---|---|---:|---:|---:|---|---:|---:|
| Cashew income share | A (district FE) | 0.0036 | 0.1184 | 0.975 | [-0.2284, 0.2356] | 0.135 | 410 |
| Sustainability participation | A (district FE) | 0.0715 | 0.0555 | 0.197 | [-0.0372, 0.1803] | 0.003 | 409 |
| Environmental worry | A (district FE) | -0.0641 | 0.1678 | 0.702 | [-0.3931, 0.2648] | -0.009 | 405 |
| Cashew income share | B (no FE) | -0.1921 | 0.1378 | 0.163 | [-0.4622, 0.0779] | 0.072 | 410 |
| Sustainability participation | B (no FE) | 0.0531** | 0.0248 | 0.032 | [0.0045, 0.1016] | 0.005 | 409 |
| Environmental worry | B (no FE) | -0.0310 | 0.0498 | 0.533 | [-0.1285, 0.0665] | -0.012 | 405 |

### 8.4 Distance to nearest mining patch of at least 50 pixels (log km), robustness

![Coefficients, min 50 px distance](reports/07_Econometric_Analysis_min50px/figures/regression_coefficients.png)

| Outcome | Spec | Coef. | SE | p | 95% CI | R2 adj | N |
|---|---|---:|---:|---:|---|---:|---:|
| Cashew income share | A (district FE) | 0.0462 | 0.0911 | 0.612 | [-0.1323, 0.2247] | 0.136 | 410 |
| Sustainability participation | A (district FE) | 0.0062 | 0.0343 | 0.857 | [-0.0611, 0.0735] | -0.002 | 409 |
| Environmental worry | A (district FE) | -0.0575 | 0.1184 | 0.627 | [-0.2896, 0.1746] | -0.008 | 405 |
| Cashew income share | B (no FE) | -0.1198 | 0.1048 | 0.253 | [-0.3253, 0.0857] | 0.062 | 410 |
| Sustainability participation | B (no FE) | 0.0309 | 0.0212 | 0.146 | [-0.0107, 0.0725] | 0.002 | 409 |
| Environmental worry | B (no FE) | -0.0292 | 0.0440 | 0.506 | [-0.1155, 0.0570] | -0.012 | 405 |

### 8.5 Summary across exposure definitions

Only entries significant at the 10% level are listed (direction in brackets; + means more exposure goes with a higher outcome).

| Exposure | Cashew income share | Environmental worry | Sustainability participation |
|---|---|---|---|
| Area 5 km | + (A: p = 0.005, B: p = 0.084) | + (B only: p = 0.007) | - (A: p = 0.015, B: p = 0.017) |
| Area 20 km | + (B only: p = 0.089) | + (A: p = 0.024, B: p = 0.070) | none |
| log distance, baseline | none | none | + (B only: p = 0.032), i.e. farther away goes with more participation |
| log distance, >= 50 px | none | none | none |

Consolidated tables with plain-language explanations are in `reports/tables/all_regressions.docx`. Full coefficient tables including controls are in `regression_coefficients_full.csv` in each report folder.

---

## 9. Interpretation

1. **Remote sensing.** Fine-tuning a foundation model on a small, targeted label set is enough to make it usable in a new region, which a pure statistical correction could not do. Predicted shapes match the labels well, but areas are slightly underestimated, and mining IoU (0.49) leaves room for error.
2. **Mapped extent.** About 0.28% of the Bono / Bono East area is classified as mining at P >= 0.5, with hotspots in the west and south-west.
3. **Economics.** The robust signal sits in the **local area** measure (5 km): more Galamsey area nearby goes with a higher cashew income share and lower sustainability participation. The 20 km measure and the distance measures show weaker or no associations, so the pattern is local and not consistent across all exposure definitions.

### Limitations

- Only 9 clusters, with community nested in district, so inference is fragile. A few of the stars are borderline and should be treated as exploratory.
- Associations only, no causal identification.
- Model-derived exposure with limited accuracy (mining IoU about 0.49, small validation set, no independent test region) can introduce measurement error.
- The mining map is a January 2025 snapshot, while farmer outcomes reflect a different period.
- Several outcomes show low R2 (for example worry 0.03 and sustainability 0.05), so the models explain little of the variation.
