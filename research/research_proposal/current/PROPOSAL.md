# A Geospatial Assessment of Artisanal and Small-Scale Gold Mining Exposure and Its Associations with Smallholder Farmers in Ghana

Research proposal

Mathias Haberger

University of Passau

School of Business, Economics and Information Systems

Bioeconomy Economics Research Group

Reviewer: Dr. Terese Venus

Advisor: Franziska Jäckel

29.11.2026

## 1. Introduction

In Ghana, artisanal and small-scale gold mining is economically substantial. The small-scale sector accounted for 39.4% of reported gold output in 2024 (Ghana Chamber of Mines, 2025). This figure covers the sector as a whole, including licensed production, and uses exports through licensed buyers as a production proxy. Unlicensed mining, commonly known as galamsey, features prominently in debates about environmental damage. Regulatory difficulties also extend to reclamation: an audit covering 2016–2020 documented shortcomings in reclamation bonds, operating plans and monitoring at small-scale mining sites (Ghana Audit Service, 2021).

For rural households, small-scale gold mining can offer cash income where farming provides seasonal and uncertain returns. It can also remove productive land, contaminate water and draw labour away from agriculture. For households that continue farming near mining sites, these opportunities and costs coexist: additional earnings may help maintain cultivation, even as extraction damages the resources on which it depends (Hilson, 2016; Ofosu et al., 2020). Understanding this relationship is important for agricultural development in mining regions, where protecting farming livelihoods requires attention to both environmental conditions and households’ economic alternatives.

The agricultural setting matters for how households respond. Cashew growers in Bono and Bono East cultivate a perennial crop, tying land and resources to production over several years. A household can therefore continue tending its trees while relying increasingly on other earnings. In Ghana’s forest–savannah transition zone, Hashmiu et al. (2022) show that market security helps explain crop choices: relatively secure cocoa markets encourage renewed cocoa cultivation despite production risks, while uncertain cashew and food-crop markets shape the alternatives. This makes the relationship between local mining and dependence on cashew earnings a substantive question, beyond whether farming and mining occupy neighbouring land.

This study will examine how mapped mining exposure is associated with cashew’s share of household income and previous participation in sustainable farming projects. It will extend research on mining and agriculture to sampled communities in Bono and Bono East, building on evidence from settings such as East Akim in southeastern Ghana (Hilson & Garforth, 2012). The perennial-crop setting will allow the study to examine whether continued cashew cultivation coexists with lower income dependence and different histories of project engagement. Producing a locally adapted mining map will be a substantial contribution: manual interpretation of satellite images and adaptation of an Earth-observation model will provide spatial exposure measures that can be linked to the household survey.

## 2. Literature and hypotheses

Research on agricultural losses provides one reason to expect lower cashew-income dependence near mining. Aragón and Rud (2016) compare changes in agricultural productivity near Ghana’s large-scale gold mines with changes farther away. They estimate a decline of almost 40% in total factor productivity near mines, with their analysis supporting pollution as an explanation. Vashold et al. (2026) study exposure along African river networks, comparing locations upstream and downstream of mines. Their estimated reductions of approximately 1.3–1.5% in peak vegetation indices downstream highlight a specific environmental pathway. Together, these studies show how spatially linked mining activity can weaken agricultural production. They motivate the agricultural-loss mechanism in the present study, while their different exposure definitions inform how the spatial measures should be interpreted.

Livelihood research explains why mining may nevertheless attract farming households. In southwest Mali and southeast Ghana, Hilson and Garforth (2012) describe households supplementing insufficient, seasonal agricultural earnings through artisanal mining. Hilson’s (2016) review develops the complementary side of this relationship: farming and mining often remain parts of the same livelihood, and mining earnings can finance cultivation. Ofosu et al. (2020) place greater emphasis on the tension between these financial links and competition for land and labour. Their review documents farmland loss, water pollution and labour moving towards mining, alongside cases in which mining supports farming. These reviews synthesise related evidence from varied settings; their different emphases explain why the net relationship can vary across households.

The implication for cashew’s income share depends on both cashew earnings and other household earnings. The share would fall if other earnings increased while cashew earnings remained stable, or if cashew earnings fell more strongly than other earnings. Barrett et al. (2001) distinguish diversification into attractive opportunities from diversification undertaken in response to hardship; either process could produce this pattern. Conversely, financing from mining could help sustain cashew production. The proposed expectation is that agricultural losses and opportunities outside cashew will outweigh this financing channel in more exposed locations. Greater mapped mining exposure is associated with lower reported cashew-income dependence. The income-share measure will capture relative dependence on cashew; it will not identify whether other earnings come from mining.

A second question concerns participation in sustainable farming projects. Research on agricultural investment helps distinguish the constraints that might make such engagement difficult. In an experiment with farmers in northern Ghana, Karlan et al. (2014) find that rainfall insurance substantially increases agricultural investment, whereas cash grants have comparatively small effects. Insured farmers can mobilise resources themselves, indicating that uninsured risk can bind even when lack of capital appears to be the obvious obstacle. Goldstein and Udry (2008) identify a different constraint: farmers with more secure land rights in Ghana leave plots fallow longer and obtain higher output. The ability to retain land, and hence the future benefits of soil-fertility investment, matters. These studies explain distinct reasons why agricultural commitments depend on more than available cash.

Evidence from cashew farming adds the role of institutional access. Based on 250 farmer surveys, ten focus groups and five key-informant interviews in Jaman North, Baffour-Ata et al. (2025) identify mulching, mixed farming and drought-resistant varieties among prominent climate-smart practices. Farmers report barriers involving credit, equipment and government support. Read together, the studies distinguish capacity to act, confidence in agricultural returns and access to support. They also suggest why higher income alone need not translate into greater engagement with agricultural improvement.

Applied to mining areas, the proposed mechanism is that competition for farm labour and weaker agricultural returns make farming-related activities harder to accommodate or less attractive. The labour and environmental pressures reviewed by Ofosu et al. (2020), combined with the evidence on risk and institutional constraints, motivate this expectation. The survey’s participation item captures a broad history of engagement, rather than a specified investment or practice. The hypothesis therefore extends the literature to this outcome: Greater mapped mining exposure is associated with a lower probability of reporting previous participation in a sustainable farming project. This direction is expected where agricultural pressures outweigh possible financial support from mining and project opportunities are comparable. Project availability will remain a separate explanation for differences in participation.

## 3. Data and analytical approach

The study will link a survey of 411 cashew growers in nine communities in Bono and Bono East to satellite-derived mining exposure. The November 2025 field study recruited farmers through extension officers’ lists and combined a farm-management game with a questionnaire (Jäckel et al., n.d.). The two principal outcomes will be the four ordered categories of cashew’s share of household income and the binary response to “Have you participated in any sustainable farming project in the past?” This item specifies neither a participation date nor a particular project type. Appendix A records the wording and coding. An exploratory analysis will examine how general environmental concern varies with exposure, without a directional hypothesis.

The geospatial analysis will begin with cloud-masked Sentinel-2 observations from January 2025, combined into a regional image in Google Earth Engine. Six bands capturing visible light and information about vegetation and moisture will be aligned on a common 10-m grid. Prithvi-EO-2.0-300M will provide an initial image model trained to recognise general patterns in Earth-observation data (Szwarcman et al., 2026). Training on SmallMinesDS, a labelled dataset from southwestern Ghana, will teach the model to distinguish mining from other land cover (Ofori-Ampofo et al., 2025). Local adaptation will then address differences in vegetation, soil and image conditions between the source region and Bono and Bono East.

Manual labelling in QGIS will supply the local examples. Boundaries will be drawn around visible combinations of excavations, settling ponds and irregular cleared ground, checked against the original imagery, and converted into labels for individual pixels. The dataset will contain 65 image patches of 128 × 128 pixels: 35 containing labelled mining and 30 without it. Including non-mining examples will help distinguish mining from other exposed surfaces. Most of the model’s previously learned features will remain fixed; its later layers and mapping component will be adjusted to these local examples. Fifty-two patches will support training and thirteen will support model selection. This makes manual interpretation central to both adapting the model and checking what its mapped classes represent.

The thirteen model-selection patches will not serve as an independent test. A further assessment is planned using reference areas separated geographically from the training examples; their availability, selection and annotation will be specified before assessment. The intended design will include mining sites and non-mining terrain, reporting missed mining, false detections and spatial overlap with reference labels. The regional map will initially retain model scores of at least 0.90 and remove connected groups smaller than ten pixels. Alternative cut-offs will assess sensitivity to mapping decisions. The score is a classification rule rather than a calibrated probability. The resulting measure will describe mapped small-scale mining land cover; legal status will not be assigned without verified licensing information.

The main exposure measure will be hectares of mapped mining within 5 km of each interview location. This is a starting definition of the local surroundings, rather than an established radius of environmental damage. Mapped area within 20 km and distances to the nearest footprint, including footprints of at least 0.5 ha, will provide alternative definitions. Interview coordinates generally locate villages, so exposure will describe the interview environment rather than individual farm plots. Circular buffers capture proximity but not the direction of water flow highlighted by Vashold et al. (2026). Location quality and valid image coverage will be checked before linkage, and individual coordinates will remain confidential.

The analysis will first describe missing observations and exposure variation within and between communities. The following linear specification will provide a preliminary analytical starting point:

Yᵢ = α + βEᵢ + Xᵢ′γ + δd(i) + εᵢ.

Yᵢ will denote the income-category code or participation indicator, Eᵢ mining exposure, and Xᵢ age, gender, education, number of cashew plots, land ownership and farming experience. District effects δd(i) will account for broad location differences; estimates without them will show the importance of that adjustment. This common specification provides a transparent comparison across outcomes. For participation, it is a linear probability model, with β measuring the change in probability per unit of exposure. For income, β measures a shift in category codes, not percentage points of income. An ordered-logit model will assess sensitivity to treating the income categories as equally spaced and report predicted category probabilities; a binary logit will provide a corresponding participation check. This preliminary plan will be extended through robustness checks, including alternative exposure buffers and specifications that omit landholding controls which may themselves be related to mining.

Standard errors will be clustered by community, with a small-sample correction and a t reference distribution using eight degrees of freedom. Nine communities still provide limited independent information, so leave-one-community-out estimates will show whether individual locations drive the associations. A further sensitivity check will treat education categorically. The environmental-concern score will be examined separately using the linear specification.

Internal validity will be limited by household sorting, project placement and the timing of measurement. A January 2025 map and undated participation histories cannot establish whether mining preceded engagement in a project. The participation association will consequently reflect both household engagement and access to projects; mapping error adds uncertainty to exposure. These features require interpretation as correlations, with mechanisms discussed through the literature. External validity will be bounded by recruitment from farmer lists in nine communities. The sample covers interviewed cashew growers and may not represent unregistered households, people who have left farming or other agricultural regions.

## 4. Planned extension

The proposal focuses on the Bono and Bono East survey and its geospatial analysis. The broader research will also examine a separate dataset and map mining in an additional region. Harmonised outcome definitions and locally checked labels will support comparison of the relationships across settings.

## References

Aragón, F. M., & Rud, J. P. (2016). Polluting industries and agricultural productivity: Evidence from mining in Ghana. The Economic Journal, 126(597), 1980–2011. https://doi.org/10.1111/ecoj.12244

Baffour-Ata, F., Guodaar, L., Atiah, W. A., & Larbi, R. N. M. (2025). Adoption of climate-smart agriculture among smallholder cashew farmers in Jaman North, Ghana: Interventions, determinants, and barriers. World Development Sustainability, 7, Article 100256. https://doi.org/10.1016/j.wds.2025.100256

Barrett, C. B., Reardon, T., & Webb, P. (2001). Nonfarm income diversification and household livelihood strategies in rural Africa: Concepts, dynamics, and policy implications. Food Policy, 26(4), 315–331. https://doi.org/10.1016/S0306-9192(01)00014-8

Ghana Audit Service. (2021). Performance audit report of the Auditor-General on regulating reclamation activities at small-scale mining sites. https://audit.gov.gh/files/audit_reports/Performance_Audit_Report_of_the_Auditor-General_on_Regulating_Reclamation_Activities_at_Small-Scale_Mining_Sites.pdf

Ghana Chamber of Mines. (2025). Annual report 2024. https://ghanachamberofmines.org/storage/2025/06/Annual-Report-2024-performance.pdf

Goldstein, M., & Udry, C. (2008). The profits of power: Land rights and agricultural investment in Ghana. Journal of Political Economy, 116(6), 981–1022. https://doi.org/10.1086/595561

Hashmiu, I., Agbenyega, O., & Dawoe, E. (2022). Determinants of crop choice decisions under risk: A case study on the revival of cocoa farming in the forest-savannah transition zone of Ghana. Land Use Policy, 114, Article 105958. https://doi.org/10.1016/j.landusepol.2021.105958

Hilson, G. (2016). Farming, small-scale mining and rural livelihoods in Sub-Saharan Africa: A critical overview. The Extractive Industries and Society, 3(2), 547–563. https://doi.org/10.1016/j.exis.2016.02.003

Hilson, G., & Garforth, C. (2012). “Agricultural poverty” and the expansion of artisanal mining in Sub-Saharan Africa: Experiences from Southwest Mali and Southeast Ghana. Population Research and Policy Review, 31(3), 435–464. https://doi.org/10.1007/s11113-012-9229-6

Jäckel, F., Canessa, C., Obour, P. B., & Venus, T. E. (n.d.). Designing carbon payments for smallholders: Insights from a lab-in-the-field experiment [Unpublished manuscript supplied by the author].

Karlan, D., Osei, R., Osei-Akoto, I., & Udry, C. (2014). Agricultural decisions after relaxing credit and risk constraints. The Quarterly Journal of Economics, 129(2), 597–652. https://doi.org/10.1093/qje/qju002

Ofori-Ampofo, S., Zappacosta, A., Kuzu, R. S., Schauer, P., Willberg, M., & Zhu, X. X. (2025). SmallMinesDS: A multimodal dataset for mapping artisanal and small-scale gold mines. IEEE Geoscience and Remote Sensing Letters, 22, 1–5. https://doi.org/10.1109/LGRS.2025.3566356

Ofosu, G., Dittmann, A., Sarpong, D., & Botchie, D. (2020). Socio-economic and environmental implications of artisanal and small-scale mining (ASM) on agriculture and livelihoods. Environmental Science & Policy, 106, 210–220. https://doi.org/10.1016/j.envsci.2020.02.005

Szwarcman, D., Roy, S., Fraccaro, P., Gíslason, Þ. E., Blumenstiel, B., Ghosal, R., de Oliveira, P. H., de Sousa Almeida, J. L., Sedona, R., Kang, Y., Chakraborty, S., Wang, S., Gomes, C., Kumar, A., Gaur, V., Truong, M., Godwin, D., Khallaghi, S., Lee, H., … Moreno, J. B. (2026). Prithvi-EO-2.0: A versatile multitemporal foundation model for Earth observation applications. IEEE Transactions on Geoscience and Remote Sensing, 64, 1–20. https://doi.org/10.1109/TGRS.2025.3642610

Vashold, L., Pirich, G., Heinze, M., & Kuschnig, N. (2026). Downstream impacts of mines on agriculture in Africa. Journal of Development Economics, 179, Article 103671. https://doi.org/10.1016/j.jdeveco.2025.103671

## Appendix A. Variables and measurement

Question wording and codes are taken from the survey and choices sheets of the supplied questionnaire. The table distinguishes the outcomes, supplementary items and spatial measures used to interpret the proposed analysis.

| Variable | Wording and analytical treatment |
| --- | --- |
| Cashew-income dependence | perc_cashew_income: “What percentage of your household income comes from cashew?” Codes: 1 = <25%; 2 = 26–50%; 3 = 51–75%; 4 = >75%. Treat as ordered categories; the labels leave exactly 25% undefined, so the recorded codes will be preserved. No explicit recall period. Source: survey row 334; choices rows 97–100. |
| Previous project participation | sust_participation: “Have you participated in any sustainable farming project in the past?” 1 = Yes; 0 = No. This measures participation history, with no fixed recall window or participation date. Source: survey row 415. |
| Environmental concern | worry_env: “On a scale from 1 to 10, how much do you believe environmental problems (e.g., climate change, soil degradation, water pollution) are a serious concern?” Anchors: 1 = Not a concern at all; 10 = Extremely serious concern. General environmental concern will be analysed as a secondary outcome. Values outside 1–10 will be treated as invalid pending verification. Source: survey row 418. |
| Separate practice and finance items | agroforestry records association of cashew with other tree species (Yes/No; survey row 384). credit_access asks whether the respondent currently receives money from credit sources; credit_type includes loans, grants and other funds (survey rows 343–344). These items will be distinguished from project participation and from a direct measure of investment. |
| Adjustment variables | Age, gender, education, number of cashew plots, land ownership and farming experience. Coding and transformations will be documented against the questionnaire. Models omitting landholding controls and treating education categorically will assess sensitivity. |
| Interview location and mining exposure | int_GPS: “Geographics of the interview”, automatically recorded (usually in villages). galamsey_area_5km_ha and galamsey_area_20km_ha measure mapped hectares within 5 and 20 km. dist_to_galamsey_km and dist_to_galamsey_min50px_km measure nearest-footprint distance, the latter restricting footprints to at least 50 pixels (0.5 ha). Measures refer to the interview environment; individual farm plots are not located by these coordinates. |

## Eidesstattliche Erklärung

Ich versichere hiermit wahrheitsgemäß, die Arbeit selbstständig verfasst und keine anderen als die angegebenen Quellen und Hilfsmittel benutzt, die wörtlich oder inhaltlich übernommenen Stellen als solche kenntlich gemacht und die Satzung der Universität Passau zur Sicherung guter wissenschaftlicher Praxis in der jeweils gültigen Fassung beachtet zu haben. Die Arbeit ist weder von mir noch von einer anderen Person an der Universität Passau oder an einer anderen Hochschule zur Erlangung eines akademischen Grades bereits eingereicht worden. Außerdem erkläre ich, dass ich der Universität ein einfaches Nutzungsrecht zum Zwecke der Überprüfung mittels einer Plagiatssoftware in anonymisierter Form einräume.

Passau, den 29.11.2026 ____________________

Mathias Haberger

Ich versichere hiermit wahrheitsgemäß, dass

☐ die Arbeit ohne Zuhilfenahme von ChatGPT oder anderen generativen KI-Werkzeugen erstellt wurde, oder

☐ ich in der nachfolgenden Tabelle vollständig dokumentiert habe, wie solche Systeme bei der Entwicklung der Arbeit verwendet wurden.

Passau, den 29.11.2026 ____________________

Mathias Haberger

## Dokumentation der KI-Nutzung

Die folgende Übersicht dokumentiert die Unterstützung bei der Erstellung dieses Research Proposals. Die Erklärung auf der vorangehenden Seite ist nicht unterschrieben; die abschließende Prüfung und Bestätigung liegt beim Autor.

| Bereich | Werkzeug | Aufgaben | Umgang mit dem Output |
| --- | --- | --- | --- |
| Literatur und Hypothesen | OpenAI Codex | Zusammenfassungen von Literatur | Identifikation potenziell relevanter Quellen in Literaturverzeichnissen verwendeter Quellen |
| Text und Methodik | OpenAI Codex | Sprachliche Überarbeitung |  |
| Formatierung | OpenAI Codex | Erstellung von Word- und LaTeX-Dateien, Übernahme der Vorlage und Prüfung der Darstellung. | Quelldateien lokal gespeichert, PDF geprüft und in Overleaf übertragen. |
