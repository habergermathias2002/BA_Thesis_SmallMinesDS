# Proposal V3

29. November 2026. Überarbeitung nach dem neuen Feedback aus dem Chat.

- `../PROPOSAL_V3.md`: verbindlicher Inhalt einschließlich APA-Literaturverzeichnis und offener Messtabelle.
- `PROPOSAL_V3.docx`: normale Word-Fassung.
- `PROPOSAL_V3_Overleaf.zip`: importierbares LaTeX-Projekt auf Basis des neu gelieferten Templates.
- `overleaf/`: Quellen desselben Projekts; Hauptdatei `thesis.tex`.
- `build_proposal_v3.py`: reproduzierbare Erstellung beider Formate aus dem Markdown und dem Quellenregister `../../02_working_materials/SOURCES_V3.json`.
- `verification.json`: Umfang, Abgleiche und Dateiprüfsummen nach der Endkontrolle.

## Inhaltliche Änderungen

Vier Hauptabschnitte ohne Unterkapitel: Kontext und Forschungsfrage; Literatur und Hypothesen; Daten und Vorgehen; geplante Erweiterung. Wiederholte Ziel- und Beitragsabschnitte entfallen. Die Literatur wird über Befunde, konkurrierende Mechanismen und deren Übertragbarkeit diskutiert. H1 und H2 bleiben bedingte negative Erwartungen; bekannte explorative Ergebnisse werden nicht zur Umkehr der Hypothesen verwendet und nicht als Ergebnisse im Proposal berichtet.

Die Geodatenarbeit erhält deutlich mehr Raum: Sentinel-2-Aufbereitung, manuelles Labeln in QGIS, Training auf SmallMinesDS, lokale Anpassung von Prithvi, bisherige Aufteilung in Trainings-/Validierungsdaten, regionale Anwendung und räumliche Verknüpfung. Modellleistung wird nicht als unabhängig validiert ausgegeben. Durchgeführte Schritte stehen in der Vergangenheit, weitere Prüfungen und neue Spezifikationen als Planung.

Die eigene Studie ist durchgehend korrelativ. Der zusätzliche Datensatz und eine weitere Region stehen nur im kurzen Schlussabschnitt; ihre Identität ist noch nicht bekannt. Multiple Tests und Romano-Wolf sind separat in `../../02_working_materials/ANALYSIS_BACKLOG.md` festgehalten. Die Fragebogenangaben bleiben auf Nutzerwunsch offen und in beiden Ausgabeformaten gelb markiert.

## Template und Quellen

Original: `../../../03_overleaf/2026-11-29_original/26_BA_Haberger_Original.zip` relativ zu `overleaf/`, bzw. `../../03_overleaf/2026-11-29_original/26_BA_Haberger_Original.zip` relativ zu diesem Ordner. Die Klassen-Datei und das Logo sind unverändert übernommen. Die Beispielinhalte und Beispielquellen werden nicht in das neue Proposal kopiert.

Die Vorlage behält Schrift, Ränder und eineinhalbfachen Zeilenabstand. Für das kurze Proposal werden laufende Abschnitte statt Kapitel mit Seitenwechseln und ein kompakter Titel statt einer Abschlussarbeits-Titelseite verwendet. Keine vorbefüllte eidesstattliche Erklärung. Die ursprüngliche Vorlage bleibt vollständig archiviert.

Die APA-Einträge werden für Word und LaTeX aus demselben Register erzeugt. `references_apa.tex` enthält die druckfertige Bibliografie; `references.bib` ergänzt maschinenlesbare Metadaten. Die Druckfassung verwendet bewusst die geprüften APA-Einträge, damit die beiden Formate inhaltlich übereinstimmen. Für spätere größere Literaturänderungen kann die Bibliografie auf biblatex-apa umgestellt werden.

V1 und V2 bleiben unverändert. Haushaltsdaten, Modelltraining und Regressionsdateien wurden nicht verändert. Diese Version ist zunächst lokal im Repository abgelegt; die vorhandene Google-Docs-V2 wurde nicht überschrieben.
