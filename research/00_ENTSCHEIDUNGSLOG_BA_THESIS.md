# Bachelorarbeit · Entscheidungslog und Projektübersicht

**Arbeitstitel:** *A Geospatial Assessment of Artisanal and Small-Scale Gold Mining Exposure and Its Associations with Smallholder Farmers in Ghana*  
**Stand:** 30. Dezember 2026 · Universität Passau (Bioeconomy Economics / Zulassungsarbeit Geographie) · Mathias Haberger

---

## Wo liegt was?

| Bereich | Google Drive | Lokales Repo (`BA_Thesis_SmallMinesDS`) |
|---|---|---|
| **Hauptordner Bachelorarbeit** | [05_BA_Thesis](https://drive.google.com/drive/folders/1MzcNy6fwFvWB6N10yFukX6DB7TA4qeX9) | `research/00_ENTSCHEIDUNGSLOG_BA_THESIS.md` |
| **To-Do-Liste & Roadmap (Sheet)** | [01_BA_Thesis_ToDo_und_Roadmap](https://docs.google.com/spreadsheets/d/1S_McrpNsF7FuKQEhnGT7bsAL8GC9kJ017ogZWy0wyM8/edit) | — *(aktiv gepflegt im Drive)* |
| **Mikrodaten (beide Studien)** | `02_Microdata/` *(nach Studie & Jahr getrennt)* | `00_Mathias_contribution/01_Microdata/` *(git-ignored)* |
| **Finale Model-Checkpoints** | [04_Model_Checkpoints](https://drive.google.com/drive/folders/1EjWowZOuFPE63QAL_pBQU3JiTkUeEMG1) | `models/` *(aktiv; alte Colab-Checkpoints unter `models/legacy/`)* |
| **Research Proposal (abgeschlossen)** | [03_Research Proposal](https://drive.google.com/drive/folders/15xUbQYrW21ojS5nRbVi6KonkdonBs8WP) · [05_Closure_and_Approval_2026-12-30](https://drive.google.com/drive/folders/17gUhS8KeS8Twd9XVBNPQ1puSsXkboRs_) | `research/research_proposal/` *(Index: `README.md`)* |
| **Literaturbibliothek** | [03_Research Proposal / literature](https://drive.google.com/drive/folders/1FK-5a3qyTV9y12WGmrmrwtNyjuJdMVIv) · [Literatur-Sheet](https://docs.google.com/spreadsheets/d/1u15vqGnyO2IEfGE6WojkpyIru3guk6-0v4xKVOLHvAM/edit) | `research/literature.csv`, `00_Mathias_contribution/literature/` *(untracked)* |
| **Remote-Sensing-Doku (Bono)** | `03_Research Proposal/METHODOLOGY.md` & `RESULTS.md` | `00_Mathias_contribution/METHODOLOGY.md` & `RESULTS.md` |

---

## Entscheidungen und Belege

Alle Uhrzeiten in Europe/Berlin (MEZ, UTC+01:00). Dieses Log startet mit dem Abschluss des Research Proposals (30.12.2026) und dokumentiert alle inhaltlichen, methodischen und organisatorischen Entscheidungen der eigentlichen Auswertungs- und Schreibphase. Frühere Proposal-Entscheidungen bleiben im [Proposal-Entscheidungslog](https://docs.google.com/document/d/1fu01n6Cs3hxPih4-oNnOTMBvuRaJu6Bb/edit) dokumentiert.

| Datum | Entscheidung und Begründung | Quelle / Beleg |
|---|---|---|
| **16.12.2026** | **Research Proposal & Thema genehmigt.** Dr. Terese Venus und Franziska Jäckel bestätigen Thema und Proposal; geplante Meilensteine umfassen eine Zwischenpräsentation (Mid-Writing) und eine Abschlusspräsentation. Die Arbeit wird als Bachelorarbeit (Bioeconomy Economics) und zugleich als Zulassungsarbeit in der Geographie (Lehramt) genutzt — daher bleibt die Geodaten-/Fernerkundungskomponente ein zentraler Schwerpunkt. | E-Mail-Verlauf (`05_Closure_and_Approval_2026-12-30`) · Gespräch mit Terese & Franzi |
| **Dez. 2026** *(Call mit Terese & Franzi)* | **Fokus auf *eine* zentrale Forschungsfrage statt zwei Hypothesen.** Anstelle der beiden getrennten Hypothesen (H1/H2) aus dem Proposal wird *eine* konsistente, tragfähige Forschungsfrage aus beiden Datensätzen (Cashew + zweiter Datensatz), den abgedeckten Regionen und der Literatur abgeleitet und untersucht. | Ergebnis Besprechungstermin mit Terese & Franzi |
| **Dez. 2026** *(Call mit Terese & Franzi)* | **Räumliche Analyse auf Community-Ebene statt Individualebene.** Aufgrund der GPS-Datenlimitation (Koordinaten oft auf Dorf-/Interviewort-Ebene statt Parzellenebene) wird die räumliche Verknüpfung und Analyse auf **Community-Ebene** angestrebt. Als einer der ersten Schritte wird eine Diagnose-Karte erstellt (1 Punkt pro Interview-Koordinate, unterschiedliche Symbole je Datensatz, unterschiedliche Farben je Community). | Ergebnis Besprechungstermin mit Terese & Franzi |
| **Dez. 2026** *(Call mit Terese & Franzi)* | **Regionale Sektorverteilung in Ghana vertiefen.** Stärkere räumliche und inhaltliche Einordnung von Gold Belt, Cocoa Regions, Cashew Regions (und ggf. Tropical Fruit), gestützt durch eine einschlägige Übersichtskarte. | Ergebnis Besprechungstermin mit Terese & Franzi |
| **Dez. 2026** *(Call mit Terese & Franzi)* | **Ausschluss legaler / großmaßstäblicher Goldminen (LSM).** Es muss methodisch und datenseitig sichergestellt werden, dass legale/industrielle Goldminen sauber ausgeschlossen sind und tatsächlich ASGM/Galamsey gemessen wird. | Ergebnis Besprechungstermin mit Terese & Franzi |
| **Dez. 2026** *(Call mit Terese & Franzi)* | **Kontrolle auf externe Schocks.** Systematische Prüfung, ob im Untersuchungszeitraum relevante externe Schocks (z. B. Preis-, Klima-, Makro- oder Politikschocks) aufgetreten sind, die als Kontrollen oder in der Diskussion berücksichtigt werden müssen. | Ergebnis Besprechungstermin mit Terese & Franzi |
| **Dez. 2026** *(Call mit Terese & Franzi)* | **Systematisches Visualisierungs- und Kartenkonzept.** Gezielte Erstellung von Karten, Grafiken und Diagrammen für das eigene Datenverständnis, für Zwischenpräsentationen/Updates an Franzi & Terese sowie für Hauptteil und Anhang der Arbeit. | Ergebnis Besprechungstermin mit Terese & Franzi |
| **18.–30.12.2026** | **Expertenaustausch mit Hedvig Lagercrantz (HU Berlin) im Januar 2027.** Vermittelt durch Terese Venus; angefragter Termin: 21.01.2027, 09:30 Uhr. Ihr aktuelles Paper (*Lagercrantz, Asante & Mithöfer, 2027*, *The Extractive Industries and Society* 29, 102073) wird in die Literaturbasis und Gesprächsvorbereitung integriert. | E-Mail-Verlauf (`05_Closure_and_Approval_2026-12-30`) · Paper in `literature/03_Hypothesen_SocioEconomics_Agri/` |
| **30.12.2026** | **Datenschutz & Repo-Hygiene.** Personenbezogene Unterlagen (Zulassungsantrag, Gmail-Threads) werden ausschließlich im Google Drive (`05_Closure_and_Approval_2026-12-30`) gesichert und nicht ins Git-Repository aufgenommen. Veraltete Colab-Checkpoints (`epoch=14`, `epoch=16`) werden lokal unter `models/legacy/` archiviert und nicht ins Drive geladen; im Drive (`04_Model_Checkpoints`) liegen die beiden finalen/verwendeten Checkpoints (`prithvi-v2-300-bono-ep13-iou0.7155.ckpt` und `last.ckpt`). | Nutzerentscheidung · [04_Model_Checkpoints](https://drive.google.com/drive/folders/1EjWowZOuFPE63QAL_pBQU3JiTkUeEMG1) |
| **30.12.2026** | **Abschluss Research Proposal & Start Hauptphase.** Neuer Arbeitsordner `05_BA_Thesis` im Google Drive angelegt, Entscheidungslog etabliert und chronologische To-Do-Liste mit Status & Deliverables als Google Sheet (`01_BA_Thesis_ToDo_und_Roadmap`) aufgesetzt. | [05_BA_Thesis](https://drive.google.com/drive/folders/1MzcNy6fwFvWB6N10yFukX6DB7TA4qeX9) · [To-Do Sheet](https://docs.google.com/spreadsheets/d/1S_McrpNsF7FuKQEhnGT7bsAL8GC9kJ017ogZWy0wyM8/edit) |
