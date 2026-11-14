# Source audit and correction log

Audit date: 14 November 2026. The active source register is [literature.csv](literature.csv). It corrects and replaces the supplied detailed CSV for work in this repository. The original Drive files and Google Sheet have not been modified.

## Provenance and coverage

The starting collection contains 47 PDF files and 47 rows in the detailed CSV. Two pairs refer to duplicate works: the Waaley et al. environmental-health review and SmallMinesDS. The clean register therefore contains **45 original works**, plus **15 new sources**, for **60 canonical records**. Original files remain traceable through [drive_file_map.csv](provenance/drive_file_map.csv).

Original text exports are retained in `provenance/literature_database_detailed.original.csv` and `provenance/literature_inventory.original.csv`. These are **unverified historical inputs**, not alternative authoritative bibliographies. The [row-by-row ledger](provenance/source_corrections.csv) connects every original row to the corrected record, including its old metadata and evidence note.

PDF title pages and DOI metadata were compared. Where Crossref requests were rate-limited, retries or the supplied title page were used; a successful DOI lookup alone was not treated as proof unless the work's title matched. Publication years use journal issue years where clear; online/issue differences are stated. Unknown dates, venues and DOIs remain unknown rather than being invented.

## Material bibliographic corrections

| ID | Problem in the old detailed CSV | Corrected treatment |
|---|---|---|
| D01 | UNEP report labeled 2018 and “A+ (Global Policy Benchmark)” | Title retains 2018; report citation year is 2019; institutional report, journal rating not applicable |
| D03 | Attributed to Owiredu et al.; journal “One Health / BMC Public Health” | Tomude, Jewitt, Asaaga and Smallman-Raynor; *Discover Public Health*, 2026 |
| D04 | Author string “Waale Mensah et al.” conflates names; two copies | Waaley, Mensah and coauthors; one canonical record; online date 29 December 2025; issue-year nuance flagged |
| D06 | Incorrect author attribution | Christian Kofi Sarpong and Romanus Dokgubong Dinye, 2025 |
| D08 | Wrong year/venue | Mercedes Asamani, *Resources Policy*, 2026; ABDC B verified |
| D09 | Attributed to Bempah et al. | Aaron Tettey Tetteh and coauthors, *Heliyon*, 2025 |
| D10 | Online/issue-year ambiguity | Use issue year 2024; note online 2023 |
| D11 | Incorrect author/year | Josephine Obodai and coauthors; *Remote Sensing Applications: Society and Environment*, 2019 |
| D12 | Wrong journal | Kusimi (2008), *GeoJournal*; malformed extracted DOI corrected to `10.1007/s10708-008-9172-6` |
| D13 | Duplicate SmallMinesDS copies | One canonical work, two Drive identifiers retained in the file map |
| D17 | Wrong journal assignment | Nursamsi et al. (2024), *Science of the Total Environment* |
| D19 | Imagery year treated as publication year | Published 2018; “2017” remains part of the title |
| D20 | Wrong edition/year treatment and journal-style rating | Canty, fifth edition, 2025; CRC Press book; no journal grade |
| D22 | Online and print year conflated | Gumma and Pavelic, issue year 2013; online 2012 |
| D24 | Inexact title weakens matching | Restore cocoa-farming/livelihood title and full author metadata |
| D32 | Presentation treated as a research publication with unsupported date/rating | UNODC institutional slides; date unverified; journal rating not applicable |
| D35 | Supplied manuscript assigned an unverified publication identity | Preserve the dated May 2016 manuscript; final journal version not verified |

The ledger records all 47 rows, including entries whose bibliographic core was already correct. Do not interpret 47 audited rows as 47 independently demonstrated author/title errors.

## Substantive relevance corrections

**D29 Fatima–Zeeshan is a power-plant siting study, not farmer-participation evidence.** It is removed from hypothesis support and retained in the archive. Other energy, terrorism, crime and urban-hazard GIS papers are likewise documented without using their subject-matter conclusions to explain Ghanaian households.

**Mapping evidence is not economic identification.** Mining footprint studies support location, landscape change and measurement context. They do not establish that mining causes cashew dependence, distrust, discounting or participation changes.

**Geology is not actual mining exposure.** D09/D21 describe geological prospectivity. Neither supplies a ready-made exogenous instrument, and D09 also qualifies any blanket claim that Bono has never been mapped.

**Water potential is not irrigation behavior.** D22/D23/D28 cannot establish the sampled farmers' water sources or relative cashew resistance to contamination. Those propositions require direct evidence.

**Existing local cashew studies constrain novelty.** E13/E14 were added partly to challenge the gap claim, not only to reinforce the preferred narrative.

## Ranking and impact-factor corrections

The old column mixes A/B grades, Q1/Q2 quartiles, institutional prestige and estimated impact factors without a consistent verifiable system. Those fields are not carried forward. The corrected CSV stores ABDC version/source and selected VHB area/source explicitly. No new impact-factor estimates are supplied. See [JOURNAL_RANKINGS.md](JOURNAL_RANKINGS.md).

Reports, books, theses and manuscripts are not assigned a journal grade. A journal without an ABDC match is not automatically weak; many specialist scientific journals sit outside the list's main scope.

## Open bibliographic and evidence checks

- D04: final issue-year formatting should be checked before the final bibliography; the PDF and online record support 2025.
- D32: date not verified from the supplied presentation text.
- D35: final publication/version not verified; current entry accurately describes the supplied manuscript.
- D31: no DOI verified; title-page metadata retained.
- E11: author institutional metadata resolves Dittmann's given name; the manuscript's cover citation has an inconsistent initial. Check the final publisher record before typesetting.
- E06/E12: detailed content review remains pending. Verified bibliographic existence does not equal a verified empirical/theoretical claim.
- D04/D42: questionable headline statistics in their abstracts are not repeated as proposal facts; primary support must be checked if they become relevant.

These remaining uncertainties are visible in the corrected register and notes. The audit does not certify every result in every publication, and a later full-text review may lead to further exclusions or corrections.
