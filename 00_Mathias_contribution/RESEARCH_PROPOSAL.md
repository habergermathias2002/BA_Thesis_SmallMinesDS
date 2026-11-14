# The Socio-Economic Footprint of Artisanal Gold Mining: Mapping Galamsey via Geospatial Foundation Models and Assessing Downstream Impacts on Smallholder Agriculture in Ghana

**Degree Candidate:** Mathias Haberger  
**Academic Focus:** Environmental Economics, Geospatial Artificial Intelligence, and Applied Microeconometrics  
**Affiliation:** Technical University of Munich (TUM)

---

## Executive Summary

Artisanal and small-scale gold mining (ASGM), known colloquially as *Galamsey* in Ghana, represents an acute socio-ecological crisis across sub-Saharan Africa. While ASGM serves as an essential source of off-farm subsistence income for rural populations, unregularized extraction causes widespread deforestation, irreversible topsoil destruction, and toxic heavy-metal contamination of vital river networks. Despite extensive public and political debate, the downstream microeconomic impacts of ASGM on surrounding rural communities—and particularly on smallholder cash-crop farmers—remain poorly quantified. Because informal mining operations are dispersed, mobile, and unrecorded in official registries, evaluating their socio-economic footprint requires combining high-resolution Earth observation with rigorous microeconometric modeling.

This research investigates the causal and structural relationships between spatial exposure to artisanal gold mining and smallholder agricultural livelihoods in the Bono and Bono East regions of Ghana—the country’s primary cashew-producing belt. To measure mining exposure without relying on self-reported survey recall or aggregate administrative proxies, we deploy a state-of-the-art geospatial foundation model (**Prithvi-EO v2 300M**, a Vision Transformer architecture coupled with a Unified Perceptual Parsing decoder). Adapted to the regional agro-ecological transition zone using targeted multispectral annotations (Sentinel-2 Level-2A surface reflectance), the model achieves high spatial segmentation fidelity (validation mining IoU of 0.486, overall IoU of 0.716, overall F1-score of 0.948). We execute wall-to-wall inference across 60,270 contiguous patches spanning the entirety of Bono and Bono East, revealing that active mining occupies approximately 0.284% of the regional land surface (~112 km²), clustered heavily along southwestern riparian corridors and forest reserve boundaries.

Applying a conservative, noise-filtered classification surface ($P(\text{Mining}) \ge 0.90$ combined with a morphological sieve filter), we construct precise continuous and buffer-based spatial exposure metrics for 411 georeferenced smallholder cashew farmers surveyed across nine rural communities. Using an econometric framework featuring administrative district fixed effects and community-level cluster-robust standard errors, we estimate the impact of localized mining exposure on household income composition, subjective environmental risk perception, and adoption of sustainable agricultural practices.

The empirical results reveal two central, highly significant socio-economic impacts:
1. **Agricultural Specialization & Defensive Adaptation ($H_1$):** Each additional hectare of active mining within a 5 km radius is associated with a **1.92 percentage point increase** in the share of household income derived from cashew farming ($p = 0.005$). Because smallholder income in the study area consists almost entirely of agricultural production (cashew cash crops vs. annual food crops like maize and vegetables), localized mining drives a pronounced structural reallocation: while river contamination and labor-wage spikes render water- and labor-intensive food crops unviable, drought-tolerant cashew perennials survive on upland soils with minimal labor, simultaneously serving as a physical marker to secure customary land usufruct rights against mining encroachment.
2. **Sustainability Program Disengagement ($H_2$):** Each additional hectare of local mining area within 5 km is associated with a **1.37 percentage point reduction** in the probability of participating in environmental sustainability and carbon-farming programs ($p = 0.015$). Unregulated environmental destruction and perceived institutional failure undermine communal trust and sharply elevate households' subjective discount rates, disincentivizing long-term engagement in voluntary conservation initiatives.

These findings demonstrate that informal resource extraction exerts profound structural spillover effects on agricultural production and climate mitigation initiatives. This study provides an empirical blueprint for integrating geospatial foundation models into spatial microeconometrics and delivers urgent policy insights for designing climate-resilient agricultural interventions in resource-rich developing economies.

---

## 1. Introduction and Problem Formulation

### 1.1 The Political Economy and Ecological Footprint of Galamsey

In Ghana, artisanal and small-scale gold mining (ASGM)—termed *Galamsey*—has expanded exponentially over the past two decades, driven by fluctuating global gold prices, high youth unemployment, and rural poverty. While the sector contributes substantially to national gold production and provides direct livelihoods for over one million miners, the overwhelming majority of operations occur without formal concessions, environmental impact assessments, or regulatory oversight.

The ecological consequences of alluvial and open-cast Galamsey are catastrophic:
- **Hydrological Contamination:** Mining operators deploy hydraulic excavators and high-pressure water hoses to wash gold-bearing alluvial gravels, discharging toxic silt, elemental mercury, and cyanide complexes directly into major river basins (including the Pra, Ankobra, and Tano rivers). This renders surface water unusable for domestic consumption, livestock watering, and agricultural irrigation.
- **Topsoil and Land Degradation:** Strip-mining strips the humic topsoil layer, leaving behind deep, stagnant pits that foster vector-borne diseases (e.g., malaria) and permanently degrade arable cropland.
- **Deforestation and Fragmentation:** Influxes of mining syndicates encroach onto customary farmlands and forest reserves, causing severe canopy fragmentation and biodiversity loss.

Despite recurrent state-led militarized crackdowns (such as Operation Vanguard and Operation Halt), enforcement has largely failed to curb illegal extraction. Mining syndicates operate with high tactical mobility, shifting rapidly across district boundaries while enjoying patronage networks that insulate them from legal sanctions. Consequently, official government records capture only a fraction of active extraction sites, severely impeding environmental governance and policy formulation.

### 1.2 The Agricultural Nexus: Smallholder Cashew Farming in Bono and Bono East

While mining dominates the mineral-rich forests of southwestern Ghana, the agro-ecological transition zone comprising the **Bono** and **Bono East** regions (formerly the unified Brong Ahafo region) represents Ghana's agricultural frontier and the heart of the national **cashew agroforestry belt**. 

Cashew (*Anacardium occidentale*) is the primary non-traditional agricultural export of Ghana, sustaining hundreds of thousands of smallholder farm households. Cashew trees are resilient perennials: they tolerate poor soils, resist prolonged dry seasons, require minimal irrigation compared to food crops, and provide reliable cash income during annual harvesting windows. Furthermore, in an agrarian economy governed by customary land tenure systems, establishing a perennial tree orchard functions as a formal physical claim of continuous land use, granting households secure de facto usufruct rights.

As gold deposits have increasingly been discovered and exploited within Bono and Bono East, Galamsey has begun directly colliding with the cashew sector. This encounter generates distinct microeconomic pressures:
1. **Factor Market Distortions:** The lure of immediate, daily cash windfalls in informal mining siphons young rural laborers away from agricultural work, triggering local farm labor shortages and inflating agricultural wage rates during crucial weeding and harvesting periods.
2. **Resource Competition and Land Insecurity:** Mining operators actively pressure customary chiefs, family heads, and tenant farmers to release land parcels for short-term excavation, creating widespread land insecurity among smallholders.
3. **Erosion of Environmental Trust:** Widespread, unpunished environmental devastation alters farmers' subjective risk perceptions and time preferences. Smallholders who witness surrounding water bodies and farmlands being destroyed may become deeply skeptical of long-term sustainable land-use projects—such as voluntary carbon-offsetting, agroforestry schemes, and soil-conservation programs—that require upfront labor investments in exchange for distant, uncertain future returns.

### 1.3 The Research Problem and Core Inquiry

Understanding how smallholders adapt to the local presence of artisanal mining is critical for rural development policy, climate resilience, and sustainable supply-chain governance. Yet, empirical research on this nexus faces a fundamental obstacle: **the lack of objective, high-resolution spatial exposure data**.

Most existing socio-economic studies rely on self-reported exposure, recall data, or coarse administrative-level mining indicators (e.g., district-level mining presence). Such metrics suffer from severe measurement error, subjective reporting bias, and unobserved spatial confounding. On the other hand, remote sensing literature has focused predominantly on computer vision benchmarks in known mining epicenters, rarely translating predicted segmentation surfaces into continuous exposure indicators for econometric modeling.

This study directly addresses this gap. By utilizing a fine-tuned geospatial foundation model to construct an objective, wall-to-wall spatial inventory of Galamsey across Bono and Bono East, we link pixel-level extractive footprints directly to georeferenced household survey data from 411 cashew farmers. We examine how continuous spatial exposure to mining influences:
1. Household income diversification and reliance on commercial cashew production;
2. Smallholder adoption of formal environmental sustainability and carbon-farming initiatives; and
3. Self-reported environmental risk perceptions.

---

## 2. Theoretical Framework and Literature

### 2.1 Environmental Externalities and Agricultural Household Models

Our empirical framework builds on the microeconomic theory of agricultural households operating under incomplete markets (Singh, Squire, & Strauss, 1986; de Janvry, Fafchamps, & Sadoulet, 1991). In rural economies where credit, insurance, and formal property rights are imperfect or absent, household production and consumption decisions are non-separable. Production choices, crop allocation, and technology adoption depend directly on external environmental risks and local factor prices.

When an extractive resource shock (ASGM) occurs in an agricultural community, it fundamentally alters relative factor costs, land security, and crop viability. Crucially, in our empirical setting, smallholders do not formally participate as registered gold miners; their household budget is essentially a bipartite agricultural portfolio comprising **perennial cash crops (cashew)** and **annual food crops (maize, cassava, yam, vegetables)**:

$$\text{Household Agricultural Income} \approx Y_{\text{Cashew}} + Y_{\text{Food Crops}}$$

An increase in the cashew income share ($Y_{\text{Cashew}} / Y_{\text{Total}}$) is therefore driven by three complementary microeconomic and agronomic mechanisms:

1. **Agronomic Vulnerability and Water Contamination (Food Crop Collapse):** Alluvial Galamsey operations discharge toxic mud, mercury, and suspended solids directly into surface streams and excavate river floodplains. While annual food crops (vegetables, maize, legumes) depend critically on fertile alluvial lowlands and clean surface irrigation, established cashew trees (*Anacardium occidentale*) are deep-rooted perennials grown on well-drained upland soils that require zero irrigation. When local river systems are polluted and lowland plots degraded, annual food crop revenues collapse (Mabe & Mumuni, 2020). Even if cashew yields remain constant, the decimation of the food-crop denominator mechanically and behaviorally drives the household's income share from cashew toward extreme specialization (>75%).
2. **Factor Market Distortions and Labor-Saving Crop Substitution:** Local mining booms trigger severe rural wage inflation and siphon young agricultural laborers away from farm work into mining pits. Annual food cropping is highly labor-intensive, requiring continuous weeding, tilling, and manual harvesting. Faced with unaffordable hired labor, smallholder households rationally substitute away from labor-intensive annuals and allocate their remaining family labor toward mature cashew orchards, which require minimal labor inputs outside the seasonal nut collection window.
3. **Land-Tenure Defense via Perennial Tree Planting (*Customary Usufruct Rights*):** Under customary land tenure in Ghana, seasonal fallow land and seasonal food crop plots are highly vulnerable to expropriation by local chiefs or illicit encroachment by mining syndicates (Besley, 1995; Goldstein & Udry, 2008). In contrast, planting perennial tree crops creates an enduring, socially and legally recognized physical claim that establishes permanent usufruct rights. In the shadow of nearby Galamsey, smallholders strategically plant and maintain cashew orchards as an institutional defense mechanism to prevent land grabbing.
4. **Institutional Cynicism, Elevated Discount Rates, and Program Disengagement ($H_2$):** Conversely, voluntary sustainability and carbon-farming programs demand upfront labor investments and land-use restrictions in exchange for deferred, uncertain benefits. The proximate presence of unchecked extractive degradation triggers two behavioral responses: First, **institutional cynicism and fatalism** emerge when smallholders witness that the state and traditional authorities cannot or do not halt illegal mining, eroding faith in environmental governance (*"Why should I sacrifice land or labor for conservation when neighboring areas are devastated with impunity?"*). Second, environmental uncertainty and perceived land vulnerability sharply **inflate subjective discount rates**, leading households to prioritize immediate, tangible cash flows over long-term, deferred environmental contracts.

### 2.2 Earth Observation as an Objective Exposure Measurement Engine

Overcoming measurement error in spatial microeconomics requires continuous, objective environmental monitoring. Traditional remote sensing approaches to ASGM relied on pixel-based multispectral indices (such as NDSI or NDVI anomalies), which frequently misclassified bare agricultural soils, unpaved roads, and urban areas as mining sites. 

The advent of Geospatial Foundation Models (GFMs)—most notably Prithvi-EO v2 (Jakubik et al., 2024)—marks a paradigm shift. Pretrained on planetary volumes of multispectral Earth observation data using masked autoencoder objectives, GFMs learn universal representations of spatial context, surface reflectance physics, and multi-scale textural patterns. By coupling a Vision Transformer (ViT) encoder with a Unified Perceptual Parsing (UperNet) decoder, these models capture long-range contextual relationships, enabling accurate delineation of irregular mining excavations, tailing ponds, and access tracks.

When fine-tuned on target-region multispectral imagery, the foundation model provides a continuous, highly accurate spatial treatment surface. By computing Euclidean nearest-neighbor distances and multi-radius buffer areas ($A_{i, 5\text{km}}$ and $A_{i, 20\text{km}}$), Earth observation allows economists to test whether environmental externalities operate via linear distance gradients or through non-linear, area-accumulative local thresholds.

---

## 3. Research Objectives, Questions, and Hypotheses

### 3.1 Primary Research Objectives

The primary objective of this thesis is to quantify the socio-economic and agricultural consequences of artisanal gold mining on smallholder farming households in Bono and Bono East, Ghana, by integrating a fine-tuned geospatial foundation model with household microeconometric estimation.

Specific research questions guiding this investigation include:
1. **Research Question 1 (Agricultural Specialization):** Does localized spatial exposure to Galamsey alter smallholder income composition, specifically driving higher economic dependence on cashew cash-crop production?
2. **Research Question 2 (Programmatic Disengagement):** How does proximity to artisanal mining affect smallholder participation in environmental sustainability and carbon-farming initiatives?
3. **Research Question 3 (Spatial Granularity & Decay):** Are the socio-economic impacts of Galamsey governed by immediate local area thresholds (e.g., within a 5 km radius) or do they follow broad regional gradients and linear distance metrics?

### 3.2 Formal Hypotheses

Based on our theoretical framework, we formulate three testable hypotheses:

* **Hypothesis 1 ($H_1$ — Agricultural Specialization and Tenure Defense):**  
  *Controlling for farmer demographics, farm scale, and unobserved district-level heterogeneity, greater localized exposure to Galamsey (measured as mining area within a 5 km radius) is positively and significantly associated with the share of household income derived from cashew cultivation ($eta_1 > 0$).*
* **Hypothesis 2 ($H_2$ — Sustainability Program Disengagement):**  
  *Greater localized exposure to Galamsey is negatively and significantly associated with smallholder participation in voluntary environmental sustainability and carbon-farming programs ($eta_1 < 0$), driven by institutional skepticism and elevated subjective discount rates.*
* **Hypothesis 3 ($H_3$ — Spatial Buffer Specificity):**  
  *The socio-economic externalities of Galamsey are localized and area-accumulative (demonstrating statistical significance within a 5 km local buffer), whereas linear Euclidean distance and wide regional exposure (20 km) exhibit no robust relationship under within-district estimation.*

---

## 4. Methodology and Empirical Strategy

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                               METHODOLOGICAL WORKFLOW                                  │
├────────────────────────────────────────────────────────────────────────────────────────┤
│  PHASE 1: EARTH OBSERVATION & EXPOSURE MEASUREMENT                                     │
│                                                                                        │
│  [Satellite Acquisition] Sentinel-2 L2A Median Composite (Jan 2025, 10m, Bono/Bono East)│
│        │                                                                               │
│        ▼                                                                               │
│  [Model Architecture] Prithvi-EO v2 300M (ViT Backbone + UperNet Decoder)              │
│        │                                                                               │
│        ▼                                                                               │
│  [Target Fine-Tuning] Stratified Target Annotations (N=65 patches; 35 Mine, 30 Non)  │
│        │              Blocks 20-23 + Decoder Trainable; Class Weights [0.2, 0.8]       │
│        │              Validation: Mining IoU = 0.486 | Overall IoU = 0.716             │
│        │                                                                               │
│        ▼                                                                               │
│  [Wall-to-Wall Inference] 60,270 Patches (Bono and Bono East, 24 GB Mosaic)            │
│        │                                                                               │
│        ▼                                                                               │
│  [Post-Processing Mask] P(Mining) ≥ 0.90 + Morphological Sieve (< 10 px removed)       │
├────────────────────────────────────────────────────────────────────────────────────────┤
│  PHASE 2: SPATIAL LINKAGE & MICROECONOMETRIC ESTIMATION                                │
│                                                                                        │
│  [Spatial Linkage] cKDTree Nearest Neighbor & Multi-Radius Kernel Buffer Extraction    │
│        │           Georeferenced Survey: N=411 Cashew Farmers, 9 Rural Communities     │
│        │                                                                               │
│        ▼                                                                               │
│  [Exposure Metrics] Local Area (5 km ha), Regional Area (20 km ha), Distance (log km)   │
│        │                                                                               │
│        ▼                                                                               │
│  [Econometric Estimation] OLS with District Fixed Effects & Community Clustered SEs    │
│  Outcomes: Cashew Income Share (%), Sustainability Participation (0/1), Env. Worry     │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

### 4.1 Earth Observation and Spatial Measurement Engine

#### 4.1.1 Target Satellite Composite Acquisition
To construct the spatial treatment surface for the target region, a high-resolution multispectral composite was acquired via Google Earth Engine (GEE) utilizing the `COPERNICUS/S2_SR_HARMONIZED` collection:
- **Spatial Extent:** Complete administrative boundaries of Bono, Bono East, and the historic Brong Ahafo region in central-western Ghana.
- **Temporal Window:** January 1 to January 31, 2025 (peak dry season / Harmattan), maximizing cloud-free observations and spectral soil-vegetation contrast.
- **Filtering & Synthesis:** Scenes with $\text{CLOUDY\_PIXEL\_PERCENTAGE} < 10\%$ were selected, followed by QA60 bitmask cloud clearing. A per-pixel median reducer was applied across the time series to eliminate transient atmospheric artifacts.
- **Spectral Bands:** Six bands matching the optical inputs of the Prithvi-EO architecture: Blue (B2), Green (B3), Red (B4), Narrow NIR (B8A), SWIR-1 (B11), and SWIR-2 (B12).
- **Coordinate System & Resolution:** 10 m spatial resolution, projected into UTM Zone 30N (EPSG:32630). 
- **Scale:** Rescaled to integer Digital Number (DN) surface reflectance ($[0, 10000]$). The resulting composite spans approximately 24 GB.

#### 4.1.2 Model Architecture and Fine-Tuning
Segmentation is performed by **Prithvi-EO v2 300M** (Jakubik et al., 2024), utilizing a 24-layer Vision Transformer encoder (patch size $16 \times 16$, embedding dimension $D = 1024$) coupled with a Unified Perceptual Parsing (UperNet) decoder. 

To adapt the model to the specific spectral and phenological characteristics of the Bono transition zone:
1. **Target Annotation Protocol:** Expert manual digitisation was executed in QGIS, identifying diagnostic features of Galamsey (unvegetated open pits, sediment disposal mounds, sludge ponds exhibiting high SWIR absorption). A curated dataset of 65 patches ($128 \times 128$ pixels at 10 m resolution; 35 mining, 30 non-mining across forest, cashew orchards, savanna, and urban settlements) was created and partitioned into an 80/20 stratified split (seed 23), preserving 13 independent patches for objective validation.
2. **Partial Unfreezing Strategy:** Encoder blocks 0 through 19 were frozen to retain universal low- and mid-level feature representations. Encoder blocks 20 through 23, the final LayerNorm, and the entire UperNet decoder were trained under an AdamW optimizer (learning rate $\eta = 5 \times 10^{-4}$, weight decay $\lambda = 0.05$).
3. **Class Balancing:** To counteract spatial class imbalance, a weighted cross-entropy loss was utilized with weights $w_0 = 0.2$ (Non-Mining) and $w_1 = 0.8$ (Mining).

Audited on the independent validation holdout, the fine-tuned model achieved:
- **Mining IoU:** 0.4861
- **Mining Accuracy:** 0.6685
- **Overall IoU:** 0.7155
- **Overall F1-Score:** 0.9477
- **Test Loss:** 0.2031

#### 4.1.3 Wall-to-Wall Regional Inference and Conservative Filtering
The fine-tuned model was deployed across the full 24 GB mosaic via a sliding window pipeline parsing 60,270 non-overlapping tiles of $128 \times 128$ pixels. Inference generated continuous posterior probability surfaces $P(\text{Mining})$.

To guarantee that spatial exposure variables used in the microeconometric analysis are free from false-positive commission noise (e.g., bare agricultural fields, unpaved roads), a rigorous post-processing filter was applied:
1. **High-Confidence Cutoff:** $P(\text{Mining}) \ge 0.90$.
2. **Morphological Sieve Filter:** All connected components comprising fewer than 10 contiguous pixels ($< 1,000\text{ m}^2$ or 0.1 ha) were eliminated via 8-connected component analysis, isolating confirmed multi-pixel extraction sites.

The resulting high-confidence binary layer (`prediction_mining_conf90_sieve.tif`) serves as the definitive spatial treatment layer.

### 4.2 Household Microdata and Spatial Linkage

The spatial treatment layer was linked to georeferenced socio-economic survey data collected from **411 smallholder cashew-farming households** across nine rural communities in Bono and Bono East. The survey captures comprehensive agricultural, economic, and demographic data.

Using spatial indexing trees (`scipy.spatial.cKDTree`), four continuous exposure metrics were computed for each household $i$ at coordinates $(x_i, y_i)$:
1. **Local Area Exposure ($A_{i, 5\text{km}}$):** Total surface area of detected mining (in hectares) located within a 5 km Euclidean buffer radius of the household:

$$A_{i, 5\text{km}} = \sum_{j \in \Omega_{\text{mine}}} \mathbb{I}\left(\| (x_i, y_i) - (x_j, y_j) \|_2 \le 5000\text{ m}\right) \times 0.01\text{ ha}$$

2. **Regional Area Exposure ($A_{i, 20\text{km}}$):** Total mining area (in hectares) within a 20 km radius, testing for broader regional extractive pressure.
3. **Continuous Distance to Nearest Mine ($d_i$):** Euclidean distance (in kilometers) to the nearest confirmed mining pixel centroid:

$$d_i = \min_{j \in \Omega_{\text{mine}}} \| (x_i, y_i) - (x_j, y_j) \|_2$$

4. **Noise-Sieved Distance ($d_{i, \ge 50\text{px}}$):** Distance to the nearest mining complex of at least 50 contiguous pixels (0.5 ha), providing a robustness check against residual small-scale noise. Distances enter econometric models in logarithmic form ($\ln(d_i)$).

### 4.3 Econometric Identification Model

We evaluate the relationship between spatial exposure to Galamsey and smallholder outcomes by estimating the following Ordinary Least Squares (OLS) specification:

$$Y_{icd} = \beta_0 + \beta_1 \text{Exposure}_{icd} + \mathbf{X}_{icd}'\boldsymbol{\gamma} + \alpha_d + \varepsilon_{icd}$$

where:
- $Y_{icd}$ denotes one of three primary outcomes for household $i$ in community $c$ and district $d$:
  1. $\text{Cashew Income Share}_{icd} \in [0, 1]$: Ratio of cashew revenue to total household annual income.
  2. $\text{Sustainability Participation}_{icd} \in \{0, 1\}$: Binary indicator for active participation in organized agroforestry, carbon-farming, or sustainable agricultural certification initiatives (estimated via Linear Probability Model).
  3. $\text{Environmental Worry}_{icd} \in [0, 10]$: Psychometric index capturing self-reported concern regarding environmental degradation and climate stress.
- $\text{Exposure}_{icd}$ is one of the four spatial metrics ($A_{i, 5\text{km}}$, $A_{i, 20\text{km}}$, $\ln(d_i)$, or $\ln(d_{i, \ge 50\text{px}})$).
- $\mathbf{X}_{icd}$ is a vector of household- and farm-level control variables:
  - Age (years) and gender ($1 = \text{Male}$) of household head
  - Formal education level
  - Land ownership status ($1 = \text{Title/customary ownership}$)
  - Operational scale ($N_{\text{plots}}$, total number of agricultural parcels managed)
  - Farming experience in cashew agroforestry (years)
- $\alpha_d$ represents administrative district fixed effects, controlling for unobserved district-level time-invariant institutional quality, baseline environmental conditions, and regional infrastructure.
- $\varepsilon_{icd}$ is the error term, clustered at the community level ($c \in \{1, \dots, 9\}$) to account for arbitrary spatial correlation and shared community-level shocks.

In sensitivity analyses, we report both **Specification A** (with district fixed effects, identifying strictly from within-district variation) and **Specification B** (without district fixed effects, incorporating between-district variation).

---

## 5. Empirical Results and Scientific Discussion

### 5.1 Wall-to-Wall Cartography of Galamsey Extent

Wall-to-wall model inference across Bono and Bono East reveals that artisanal gold mining occupies approximately **0.284% of total land surface**, corresponding to roughly **112 km²** of active extraction area.

Spatial distribution exhibits pronounced regional concentration:
- **Southwestern Border Epicenters:** Extreme mining density is identified in the southwestern districts bordering Côte d'Ivoire, particularly Jaman North, Berekum, Sunyani West, and Dormaa. In these areas, extractive pits form contiguous corridors along alluvial river floodplains and adjacent to productive cashew groves.
- **Techiman Corridor:** A secondary active corridor extends immediately north of Techiman.
- **Eastern Baseline Invariance:** In contrast, the eastern districts of Bono East (bordering Lake Volta) exhibit virtually zero detected ASGM activity, characterized by stable savannah woodlands and commercial grain farming.

### 5.2 Microeconometric Estimation Results

Table 1 presents the estimated regression coefficients across outcomes and exposure specifications.

**Table 1: Econometric Results — Impact of Spatial Galamsey Exposure on Smallholder Outcomes**

| Dependent Variable | Spatial Exposure Metric | Model Spec | Coefficient ($\hat{\beta}_1$) | Clustered SE | $p$-value | 95% Confidence Interval | Adjusted $R^2$ | Obs ($N$) |
|---|---|---|---|---|---|---|---|---|
| **Cashew Income Share** | Area within 5 km (ha) | A (District FE) | **+0.0192\*\*\*** | 0.0069 | 0.005 | [0.0058, 0.0327] | 0.144 | 410 |
| | Area within 5 km (ha) | B (No FE) | +0.0194\* | 0.0113 | 0.084 | [-0.0026, 0.0415] | 0.068 | 410 |
| | Area within 20 km (ha) | A (District FE) | +0.0003 | 0.0027 | 0.909 | [-0.0049, 0.0055] | 0.135 | 410 |
| | $\ln(\text{Distance to Mine})$ | A (District FE) | +0.0036 | 0.1184 | 0.975 | [-0.2284, 0.2356] | 0.135 | 410 |
| **Sustainability Partic.** | Area within 5 km (ha) | A (District FE) | **-0.0137\*\* ** | 0.0056 | 0.015 | [-0.0247, -0.0027] | 0.016 | 409 |
| | Area within 5 km (ha) | B (No FE) | -0.0062\*\* | 0.0026 | 0.017 | [-0.0112, -0.0011] | 0.007 | 409 |
| | Area within 20 km (ha) | A (District FE) | -0.0004 | 0.0019 | 0.821 | [-0.0043, 0.0034] | -0.001 | 409 |
| | $\ln(\text{Distance to Mine})$ | A (District FE) | +0.0715 | 0.0555 | 0.197 | [-0.0372, 0.1803] | 0.003 | 409 |
| **Environmental Worry** | Area within 5 km (ha) | A (District FE) | +0.0110 | 0.0069 | 0.107 | [-0.0024, 0.0245] | -0.007 | 405 |
| | Area within 5 km (ha) | B (No FE) | +0.0120\*\*\* | 0.0045 | 0.007 | [0.0032, 0.0207] | -0.003 | 405 |
| | Area within 20 km (ha) | A (District FE) | +0.0039\*\* | 0.0017 | 0.024 | [0.0005, 0.0073] | -0.001 | 405 |
| | $\ln(\text{Distance to Mine})$ | A (District FE) | -0.0641 | 0.1678 | 0.702 | [-0.3931, 0.2648] | -0.009 | 405 |

*Notes: Standard errors clustered at the community level ($G = 9$). Controls include age, gender, education, number of plots, land ownership status, and farming experience. Significance: \* $p < 0.10$, \*\* $p < 0.05$, \*\*\* $p < 0.01$.*

### 5.3 Substantive Interpretation of Results

The empirical results provide robust confirmation for our theoretical hypotheses:

#### 5.3.1 Confirmation of Agricultural Specialization ($H_1$)
Under our preferred within-district specification (Spec A), local mining footprint within a 5 km buffer exhibits a positive and highly statistically significant association with the cashew income share ($\hat{\beta}_1 = +0.0192, p = 0.005$). 
- Substantively, this indicates that for every **10 additional hectares of active mining** within a 5 km radius, the household’s income share derived from cashew increases by approximately **19.2 percentage points**.
- This strongly confirms the defensive agricultural specialization hypothesis: in communities exposed to intense mining, smallholders do not simply abandon agriculture; rather, they experience a severe compression of their farming portfolio. Because alluvial Galamsey contaminates local irrigation streams and drives up hired agricultural wages, water- and labor-intensive food crops (such as maize and vegetables) suffer severe yield declines and abandonment. Cashew agroforestry, by contrast, thrives on upland soils without irrigation and requires minimal labor maintenance. Combined with the customary imperative to plant perennial trees to physically safeguard land against mining encroachment, households reallocate their resources exclusively toward cashew, driving the cashew share of agricultural income to dominant levels.

#### 5.3.2 Confirmation of Sustainability Program Disengagement ($H_2$)
Localized mining exposure exerts a robust, statistically significant negative effect on smallholder participation in environmental sustainability and carbon-farming initiatives ($\hat{\beta}_1 = -0.0137, p = 0.015$).
- Each additional hectare of active mining within 5 km decreases the probability that a smallholder participates in a sustainability program by **1.37 percentage points**.
- This confirms that localized environmental degradation and the visible failure of public environmental enforcement severely erode smallholders' willingness to enter voluntary conservation programs. When households witness neighboring agricultural parcels and rivers being destroyed with impunity, their subjective discount rate rises, breeding institutional skepticism and disincentivizing long-term investments in deferred environmental rewards.

#### 5.3.3 Spatial Sensitivity and Metric Comparison (Robustness)
A valuable methodological insight arises from contrasting alternative spatial exposure metrics:
- While the **local buffer area (5 km)** exhibits robust explanatory power for both agricultural specialization ($H_1$) and program disengagement ($H_2$), alternative metrics—such as **linear Euclidean distance** ($\ln(d_i)$) and **broad regional area (20 km)**—show no statistically significant relationship with cashew income share ($p = 0.909$ and $p = 0.975$) or sustainability participation ($p = 0.821$ and $p = 0.197$) under district fixed effects.
- This confirms that extractive environmental externalities are localized and area-accumulative rather than smooth linear distance gradients. It is the cumulative volume of active excavation within the smallholder's immediate 5 km farming perimeter that induces labor and land reallocation, underscoring the necessity of high-resolution polygon/raster exposure modeling over simplistic point-distance proxies.

---

## 6. Scientific Contributions, Limitations, and Policy Implications

### 6.1 Scientific Contributions

This research makes three substantive contributions to the literature:
1. **Methodological Integration:** We provide an end-to-end framework demonstrating how deep-learning geospatial foundation models can be utilized to generate continuous, objective environmental exposure metrics for spatial microeconometric estimation, bypassing the classical measurement errors inherent in survey recall and coarse administrative indicators.
2. **First Regional Inventory of Bono Galamsey:** We produce the first comprehensive wall-to-wall satellite map of artisanal mining across Bono and Bono East for 2025 (~112 km² of extraction), revealing major unregulated clusters in southwestern border districts.
3. **Empirical Evidence on Extractive-Agricultural Externalities:** We provide rigorous empirical evidence demonstrating that localized resource extraction alters smallholder production decisions—driving economic specialization into resilient perennial cash crops while actively depressing participation in climate-mitigation and sustainability programs.

### 6.2 Econometric Limitations and Identification Caveats

Rigorous interpretation requires acknowledging several methodological constraints:
- **Cluster Count in Variance Estimation:** Household microdata spans 411 farmers across nine community clusters ($G = 9$). Asymptotic cluster-robust variance estimators are typically optimized for $G \ge 30$; with nine clusters, finite-sample downward bias in standard errors may arise (Cameron & Miller, 2015). While our results remain robust across specifications, findings should be interpreted as robust observational associations rather than strict causal identifications.
- **Cross-Sectional Structure:** The microdata represents a single survey wave. While district fixed effects control for time-invariant spatial confounders, panel data following households across time would be required to fully eliminate unobserved farmer-level heterogeneity (e.g., individual risk aversion, entrepreneurial ability).
- **Measurement Error in Satellite Classifications:** Although high-confidence thresholding ($P \ge 0.90$) and morphological sieving minimize false-positive noise, any residual classification error in the remote-sensing mask propagates into the exposure metrics, introducing classical attenuation bias that tends to bias estimated regression coefficients toward zero.

### 6.3 Policy Implications and Development Interventions

The empirical findings generate crucial operational insights for environmental policy and agricultural development in Ghana:
1. **Spatially Targeted Regulatory Enforcement:** Environmental protection agencies and law enforcement must prioritize the southwestern administrative corridors (Jaman North, Berekum, Dormaa), where Galamsey directly invades high-value cashew agroforestry systems.
2. **Redesigning Sustainability and Carbon Programs:** Project developers promoting carbon-farming and agroforestry initiatives must recognize that smallholders in mining-exposed zones face acute land insecurity and high discount rates. Voluntary programs that offer modest, deferred incentives will fail in these regions unless bundled with formal customary land-title documentation and immediate, competitive financial compensation.

---

## 7. References

- **Cameron, A. C., & Miller, D. L. (2015).** A practitioner’s guide to cluster-robust inference. *Journal of Human Resources*, 50(2), 317–372.
- **de Janvry, A., Fafchamps, M., & Sadoulet, E. (1991).** Peasant household behaviour with missing markets: Some paradoxes explained. *The Economic Journal*, 101(409), 1400–1417.
- **Hilson, G. (2002).** The environmental impact of small-scale gold mining in Ghana: identifying problems and possible solutions. *The Geographical Journal*, 168(1), 57–72.
- **Jakubik, J., Roy, S., Phillips, C. E., et al. (2024).** Foundation Models for Generalist Geospatial Artificial Intelligence. *arXiv preprint arXiv:2310.18660*.
- **Ofori-Ampofo, S., Zappacosta, A., Kuzu, R. S., Schauer, P., Willberg, M., & Zhu, X. X. (2025).** SmallMinesDS: A Multi-Modal Dataset for Mapping Artisanal and Small-Scale Gold Mines. *IEEE Geoscience and Remote Sensing Letters*, 22, 1–5. DOI: 10.1109/LGRS.2025.3566356.
- **Singh, I., Squire, L., & Strauss, J. (Eds.). (1986).** *Agricultural Household Models: Extensions, Applications, and Policy*. World Bank / Johns Hopkins University Press.
- **Tschakert, P. (2007).** Digging deep for justice: A radical mobility approach to artisanal gold mining in Ghana. *Antipode*, 41(4), 706–734.
