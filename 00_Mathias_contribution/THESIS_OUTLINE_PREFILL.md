# Thesis Outline — Pre-filled Draft (English)

**Purpose:** Copy-paste starting point for the Google Doc structure (sections 1–6).  
**Status legend:** `READY` = substantive text from the repo; `DRAFT` = derived but needs polishing; `TODO` = you must add external sources or new prose.  
**Companion files:** [`METHODOLOGY.md`](METHODOLOGY.md), [`RESULTS.md`](RESULTS.md), [`README.md`](README.md) (German, full pipeline).

---

## How to use this file

| Google Doc section | Prefill status | Primary repo sources |
|---|---|---|
| 1 Introduction | DRAFT | `METHODOLOGY.md` §1, root `README.md`, `RESULTS.md` §1 |
| 2 Literature Review | TODO + stub | SmallMinesDS paper only in repo |
| 3 Research objectives | READY | `METHODOLOGY.md` §1 |
| 4 Methodology | READY | `METHODOLOGY.md` (full) |
| 5 Contributions & Limitations | DRAFT | `RESULTS.md` §1, §9; `METHODOLOGY.md` §11.3 |
| 6 References | DRAFT | `METHODOLOGY.md` § References; expand manually |

---

# 1. Introduction

## 1.1 Broader topic — `DRAFT`

Artisanal and small-scale gold mining (ASGM), often referred to as *Galamsey* in Ghana, drives deforestation, water pollution, and land degradation. It affects communities whose livelihoods depend on agriculture and environmental quality. At the same time, monitoring ASGM from the ground is costly and often incomplete because sites are scattered, mobile, and sometimes illegal.

Remote sensing offers a scalable way to map mining footprints from satellite imagery. Recent geospatial foundation models—such as NASA/IBM’s Prithvi-EO—are pretrained on large volumes of Earth-observation data and can be adapted to domain-specific tasks such as mining segmentation. Public datasets like **SmallMinesDS** (Ofori-Ampofo et al., 2025) provide labeled patches for southwestern Ghana and benchmark several deep-learning architectures.

This thesis sits at the intersection of **environmental remote sensing**, **transfer learning to new regions**, and **applied microeconomics**: it asks whether a model trained on one part of Ghana can be adapted to map Galamsey in Bono / Bono East, and whether that map can be linked to outcomes of cashew farmers surveyed in the same regions.

> **TODO (optional enrichment):** Ghana-specific policy context (Galamsey bans, cashew sector), 1–2 sentences on carbon-farming / sustainability programmes if your survey documents them.

**Figures you may cite in the introduction:** root `figs/study_area.png` (original SmallMinesDS area); `reports/05_Full_Bono_Inference/figures/ghana_map_galamsey_bono_ft.png` (thesis study extent).

---

## 1.2 Research problem — `READY` (polish tone)

Existing ASGM mapping work—including SmallMinesDS—focuses on **southwestern Ghana** in **2016 and 2022**. The **Bono** and **Bono East** regions (administratively part of the former Brong Ahafo, split in 2018) are a different geographic and radiometric setting. There is **no public ground-truth dataset** for Galamsey in Bono comparable to SmallMinesDS.

The primary research challenge is evaluating the socio-economic and behavioral externalities of artisanal gold mining on smallholder agriculture in an environment lacking official mining records. To quantify exposure objectively, the remote sensing workflow adapts a geospatial foundation model (Prithvi-EO v2 300M) to the Bono / Bono East transition zone using targeted local annotations, generating a high-resolution regional mining inventory.

The economic problem directly investigates how this spatial exposure influences smallholder livelihoods: **household survey data** from 411 cashew farmers in Bono / Bono East are linked with pixel-level mining footprints. The thesis tests whether localized exposure correlates with cashew income specialization, self-reported environmental concern, and participation in voluntary sustainability initiatives.

---

## 1.3 Scientific and practical relevance — `DRAFT`

**Scientific relevance**

- Demonstrates **sample-efficient adaptation of a geospatial foundation model** to an unmapped agro-ecological transition zone using a minimal manual annotation protocol (65 patches).
- Provides the first wall-to-wall high-resolution satellite inventory of artisanal gold mining across Bono and Bono East for January 2025.
- Connects **pixel-level remote-sensing output** directly to **household microdata** via reproducible spatial linkage to rigorously examine smallholder economic and environmental behavior.

**Practical relevance**

- Produces a **regional Galamsey map** for Bono / Bono East (~0.28% of area classified as mining at P ≥ 0.5 over 60,270 patches; hotspots concentrated in the south-west; see `RESULTS.md` §7).
- Offers a workflow—GEE export, QGIS labeling, Kaggle fine-tuning, wall-to-wall inference, conservative masking for analysis—that could be repeated for other districts or time steps.
- Informs **sustainability and agricultural programmes** operating in cashew-growing areas: local mining exposure (5 km buffer) is associated with a higher cashew income share and lower sustainability participation in the survey sample (associations only; see §5 below).

> **TODO:** Tie “practical relevance” to your specific internship/thesis host (DLR, TUM, carbon-farming project) if required by your faculty template.

---

# 2. Literature Review

> **Overall status: `TODO`** — the repository does not contain a curated bibliography beyond SmallMinesDS and tooling. Below are **stubs** you should expand with papers from your reading list (ASGM mapping, Ghana, foundation models, spatial econometrics / environmental health).

## 2.1 Overview of literature & findings — `TODO` (suggested structure)

**Suggested sub-paragraphs to write (with one anchor citation each):**

1. **ASGM in Ghana** — scale, environmental impacts, policy responses. *(No repo text; add government/NGO/academic sources.)*
2. **Remote sensing for mining** — optical/SAR/DEM fusion, patch-based deep learning, class imbalance. *(Anchor: Ofori-Ampofo et al., 2025.)*
3. **Geospatial foundation models** — Prithvi-EO, transfer learning, decoder-only vs partial fine-tuning. *(Add IBM/NASA Prithvi papers.)*
4. **Linking environmental change to farmer behaviour** — proximity to mining/pollution and income, attitudes, programme uptake. *(Add economics/environmental studies; your survey instrument.)*

**From the repo you can already state (for subsection 2):**

SmallMinesDS provides 4,270 patches (128 × 128, 13 channels) over ~3,200 km² in southwestern Ghana for January 2016 and 2022. The published benchmark shows that **Prithvi-EO v2 300M** with a frozen ViT backbone and trainable UperNet decoder performs best among the compared architectures for binary mining segmentation (root `README.md`, paper). The dataset is available on [Hugging Face](https://huggingface.co/datasets/ellaampy/SmallMinesDS).

---

## 2.2 Discussion of existing research — `TODO` (technical anchor only)

**DRAFT paragraph (expand with comparisons to other papers):**

Prior work bundled in this repository trains or fine-tunes segmentation models on SmallMinesDS using TerraTorch and PyTorch Lightning. Training uses six Sentinel-2 bands (B2, B3, B4, B8A, B11, B12), cross-entropy loss, AdamW, and flip augmentation. That setup establishes a **strong in-region baseline** but does not address **geographic transfer** to Bono/Bono East or **integration with household surveys**. Your thesis fills that operational gap; cite additional literature on domain adaptation and small-sample fine-tuning of ViTs.

---

## 2.3 Research gap — `READY` (concise)

1. **Geographic gap:** No labeled ASGM dataset or published model evaluation for **Bono / Bono East** at **January 2025** in the same pipeline as SmallMinesDS.
2. **Methodological gap:** Limited evidence on whether **lightweight fine-tuning** (65 patches, partial unfreeze) is enough to overcome **radiometric domain shift** between southwestern Ghana and Bono.
3. **Applied gap:** Few studies **jointly** deliver a **wall-to-wall mining map** and **farmer-level exposure variables** derived from it for **economic outcomes** in the same region.

---

# 3. Research objectives & questions — `READY`

## General objective

Develop and evaluate a remote-sensing pipeline to map Galamsey in Bono / Bono East using Prithvi-EO v2 300M, and use the resulting map to construct spatial exposure measures for cashew farmers and analyse their association with survey outcomes.

## Specific research questions

**RQ1 (Agricultural Specialization):** Among cashew farmers in Bono / Bono East, is localized spatial exposure to Galamsey (within a 5 km buffer) associated with a higher share of household income derived from cashew cultivation at the expense of vulnerable food crops?

**RQ2 (Sustainability Program Disengagement):** Does localized spatial exposure to Galamsey reduce smallholder willingness to participate in voluntary environmental sustainability and carbon-farming initiatives?

## Hypotheses

- **H1 (Agricultural Specialization & Defensive Adaptation):** Greater localized mining exposure (5 km buffer area) is positively associated with the cashew share in household income *(coefficient +0.019 per ha, p = 0.005 with district FE; `RESULTS.md` §8.1)*. Driven by: (1) water and soil degradation rendering annual food crops unviable while drought-tolerant cashew trees persist; (2) rural wage inflation incentivizing a shift away from labor-intensive annuals to labor-saving tree crops; and (3) tree planting to physically defend customary land usufruct rights against mining appropriation.
- **H2 (Programmatic Disengagement & Institutional Cynicism):** Greater localized mining exposure (5 km buffer area) is associated with **lower** smallholder participation in environmental sustainability and carbon-farming programs *(coefficient −0.014 per ha, p = 0.015 with district FE; `RESULTS.md` §8.1)*. Driven by institutional cynicism regarding environmental enforcement and elevated subjective discount rates induced by environmental and tenure insecurity.

---

# 4. Methodology

> **Overall status: `READY`** — full detail in `METHODOLOGY.md`. Below is thesis-ready prose; copy and shorten as needed.

## 4.1 Research Design — `READY`

The study uses a **sequential mixed design**:

1. **Part A — Computer vision:** Binary semantic segmentation (Mining vs Non-Mining) on 128 × 128 pixel patches, 10 m resolution, six spectral bands.
2. **Part B — Spatial econometrics:** Link model-derived exposure to cross-sectional household survey data (N ≈ 411, 9 communities).

```
Base model pretraining (SmallMinesDS)
    → Target domain annotation (65 patches in QGIS)
    → Fine-tuning (partial unfreezing of ViT blocks 20–23 + UperNet)
    → Wall-to-wall regional inference (60,270 patches)
    → Conservative high-confidence mask (P ≥ 90%, sieve filter)
    → Spatial linkage to 411 cashew farmers (cKDTree & buffer areas)
    → Econometric estimation (OLS with district FE + clustered SEs)
```

**Model:** Prithvi-EO v2 **300M** parameters; ViT encoder (24 blocks) + UperNet decoder; TerraTorch + PyTorch Lightning. Only this architecture is used for the thesis (best in SmallMinesDS paper).

**Compute:** GPU training and full inference on **Kaggle** (`terratorch==0.99.7`); local conda envs `terratorch` (geospatial ML) and `smallmines` (econometrics).

---

## 4.2 Data collection & Data Sources — `READY`

### 4.2.1 SmallMinesDS (training region)

- Source: Ofori-Ampofo et al. (2025); [Hugging Face dataset](https://huggingface.co/datasets/ellaampy/SmallMinesDS).
- 4,270 patches, southwestern Ghana, January **2016** and **2022**.
- Preprocessing: extract six bands via indices `[0,1,2,7,8,9]` → B2, B3, B4, B8A, B11, B12 (`scripts/01_prepare_dataset.py`).
- Normalisation means/stds (DN scale) fixed for all later steps—see `METHODOLOGY.md` §2.2.

### 4.2.2 Bono / Bono East satellite mosaic (target region)

- **Google Earth Engine** script: `GEE_data_Export_Bono_Bono-East_Region.js`.
- Sentinel-2 SR Harmonized; January **2025**; median composite; cloud filter < 10%; same six bands; EPSG:32630, 10 m.
- Export scaled by 1/10,000 in GEE; **×10,000** before model input to match training DN scale.
- Output: `Bono_Merged_2025.tif` (~24 GB, not in git); scene list: `Sentinel2_Bono_Januar2025_Szenen.csv`.

### 4.2.3 Manual labels (Bono)

- Digitised in **QGIS** (`labels_incoming/`, layer `richtige_labels_v1`, field `Mining-y-n`).
- **65 patches** selected for fine-tuning: 35 Mining, 30 Non-Mining (`20260723_final_Label_GT_Preview/final_selection/`).
- Candidate generation: `generate_unique_patches.py`, `generate_gt_preview.py`; mapping `patch_to_labels.csv`.

### 4.2.4 Household microdata

- **411 cashew farmers**, Bono / Bono East; carbon-farming project survey (~290 variables); GPS coordinates.
- Stored under `01_Microdata/` (**git-ignored**, personal data).
- No direct survey question on Galamsey; exposure built only from the remote-sensing map.

---

## 4.3 Data Analysis — `READY`

### 4.3.1 Base model training

- Notebook: `Kaggle_Notebook/BA_Thesis_01_Training_SmallMinesDS.ipynb`.
- Frozen backbone; train decoder; AdamW lr 1e-3; early stopping; augmentations: flips.
- Sanity check: `Model_Proof_Training/` (four-panel proofs on training patches).

### 4.3.2 Target domain adaptation and normalization

- Target domain composite generated via GEE (Sentinel-2 L2A surface reflectance, January 2025 median composite).
- Input standardization matching the 6-band multispectral DN scale of the foundation model.

### 4.3.3 Fine-tuning on Bono

- Export: `scripts/export_bono_finetune_dataset.py` (IMG/MASK GeoTIFFs, 80/20 stratified split, seed 23).
- Notebook: `Kaggle_Notebook/BA_Thesis_02_Finetuning_Bono.ipynb`.
- Partial unfreeze: blocks 20–23 + decoder trainable; lr 5e-4; class weights [0.2, 0.8]; early stopping patience 8.
- Best checkpoint: epoch 13, val overall IoU **0.7155**, mining IoU **0.4861** (`reports/02_Finetuning_Bono/tables/metrics.csv`).

### 4.3.4 Model evaluation

- Notebook: `Notebooks/03_Inference_and_Evaluation_Comparison.ipynb`.
- Same 13-patch validation set for base vs fine-tuned (`reports/03_Inference_and_Evaluation_Comparison/tables/bono_evaluation_comparison.csv`).
- Key result: mining IoU **0.000 → 0.486**; figures in `RESULTS.md` §6.

### 4.3.5 Wall-to-wall inference

- Notebook: `Kaggle_Notebook/BA_Thesis_03_Full_Bono_Inference.ipynb`; **60,270** patches; mining share **~0.28%** at threshold 0.5.
- Maps: `scripts/06_ghana_map_galamsey_bono.py`, `scripts/07_regional_maps_bono.py`; figures under `reports/05_Full_Bono_Inference/figures/`.

### 4.3.6 Exposure construction for econometrics

- Mask: P(Mining) ≥ **0.90**, sieve < **10** connected pixels (`prediction_mining_conf90_sieve.tif`).
- Variables: `dist_to_galamsey_km`, `dist_to_galamsey_min50px_km`, `galamsey_area_5km_ha`, `galamsey_area_20km_ha`.
- Notebook: `01_Microdata/20260724_Analysis/04_Spatial_Linkage.ipynb` (cKDTree, buffer sums).

### 4.3.7 Econometric models

- OLS: `Y_i = β₀ + β₁ Exposure_i + β′Controls_i + District FE + ε_i` (Spec A); Spec B without district FE.
- Outcomes: `perc_cashew_income`, `worry_env`, `sust_participation`.
- Controls: age, gender, education, `num_plots`, land ownership, experience.
- SEs clustered at **community** (9 clusters).
- Scripts: `05_Econometric_Analysis.py`, `06_Econometric_Analysis_min50px.py`, `07_Econometric_Analysis_area.py`; tables in `reports/06_`–`09_`.

**Insert results tables/figures in the thesis results chapter from `RESULTS.md` §8.**

---

# 5. Expected Contributions & Limitations

## 5.1 Expected / actual contributions — `DRAFT`

**Methodological**

- End-to-end, documented pipeline from GEE mosaic to farmer-level exposure (reproducibility table: `METHODOLOGY.md` §12).
- Evidence that **targeted fine-tuning with 65 labels** provides an effective, low-resource pathway to map artisanal mining in an unmapped agro-ecological region.

**Empirical**

- A **January 2025 mining footprint estimate** for Bono / Bono East with hotspot maps and confidence-threshold variants (`RESULTS.md` §7).
- **Econometric associations** suggesting that **local mining area (5 km)** correlates with higher cashew income share and lower sustainability participation (district FE models); environmental worry significant only in some specifications (`RESULTS.md` §8.5).

**Relation to SmallMinesDS**

- Reuses the public dataset and Prithvi training recipe from Ofori-Ampofo et al. (2025) but extends it to a **new region**, **new epoch**, **manual labels**, and **downstream survey linkage**—contributions not present in the original paper.

> **TODO:** State contributions in one short numbered list matching your faculty’s “Contributions” subsection style.

---

## 5.2 Limitations — `READY` (from `METHODOLOGY.md` §11.3 / `RESULTS.md` §9)

1. **Small validation set:** 13 Bono validation patches, spatially related to training patches; mining IoU ~0.49 is indicative, not a rigorous generalisation estimate.
2. **No independent test region** for segmentation; no temporal validation beyond January 2025.
3. **Domain shift** may persist in unlabeled parts of Bono; wall-to-wall map error propagates into exposure variables.
4. **Econometrics:** N ≈ 410, only **9 clusters**; community nested in district; cluster-robust inference is fragile; **associations ≠ causation**; unobserved confounders (roads, soil, market access).
5. **Exposure measurement error** from model false positives/negatives; partly mitigated by 90% threshold, sieve, and ≥50-pixel distance robustness check—not a full correction.
6. **Temporal mismatch:** map = January 2025; survey period may differ.
7. **Low R²** on some outcomes (e.g. environmental worry, sustainability participation); models explain little total variance.
8. **Sensitive microdata** not shared in the public repository.

---

# 6. References — `DRAFT` (expand)

## 6.1 Citations already used in the repo

```bibtex
@ARTICLE{10982207,
  author={Ofori-Ampofo, Stella and Zappacosta, Antony and Kuzu, Rıdvan Salih and Schauer, Peter and Willberg, Martin and Zhu, Xiao Xiang},
  journal={IEEE Geoscience and Remote Sensing Letters},
  title={SmallMinesDS: A Multi-Modal Dataset for Mapping Artisanal and Small-Scale Gold Mines},
  year={2025},
  doi={10.1109/LGRS.2025.3566356}
}
```

**Additional entries to add manually (suggested, not verified in repo):**

- IBM/NASA **Prithvi-EO v2** model card / technical report.
- **TerraTorch** (IBM): <https://github.com/IBM/terratorch>
- **Sentinel-2** product documentation (Copernicus).
- Ghana ASGM / Galamsey policy and impact literature (your choice).
- Spatial econometrics / clustering with few clusters (Cameron & Miller, or faculty standard).
- Carbon-farming / cashew sector sources tied to your survey.

> **TODO:** Merge with your Zotero/Word bibliography; remove duplicates; apply faculty citation style (APA, Harvard, etc.).

---

## Appendix: Key numbers for quick copy into Abstract / Conclusion

| Item | Value | Source |
|---|---|---|
| Labeled Bono patches | 65 (35 Mining, 30 Non-Mining) | `final_selection/MANIFEST.txt` |
| Fine-tune best epoch | 13; val IoU 0.7155; mining IoU 0.4861 | `reports/02_Finetuning_Bono/tables/metrics.csv` |
| Base vs FT mining IoU | 0.000 vs 0.486 | `reports/03_.../bono_evaluation_comparison.csv` |
| Full inference patches | 60,270 | `reports/05_.../inference_stats_full.txt` |
| Mining area share (P≥0.5) | ~0.28% | same |
| Survey farmers | 411 (410–409 in regressions) | `METHODOLOGY.md` §10–11 |
| Main econ result (5 km, Spec A) | Cashew share +0.019/ha (p=0.005); sust. part. −0.014 (p=0.015) | `reports/08_.../regression_results_summary.csv` |

## Appendix: Figures and tables to paste from the repo

See **`RESULTS.md`** for embedded paths to all main figures (fine-tuned model proofs, regional maps, regression coefficient plots, publication tables). Consolidated regression Word file: `reports/tables/all_regressions.docx`.

---

*Generated as a working draft from repository contents. Literature sections marked `TODO` require your external reading list.*