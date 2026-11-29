# Fragebogen und Datenabgleich für Proposal V4

**Aktualisierung nach Nutzerklärung, 29. November 2026:** Fallzahldifferenz/Ausschlüsse und Qualitätsflags werden auf ausdrücklichen Wunsch nicht im Proposal thematisiert. Der Nutzer bestätigt keine nachträglichen Änderungen am Fragebogen. Die ursprünglichen technischen Beobachtungen unten bleiben als interner Prüfverlauf erhalten; Punkte 1 und 2 sind keine offenen Rückfragen für die Proposal-Fertigstellung. Damit wird keine neue Datenbereinigung oder Auflösung der historischen Fallzahldifferenz behauptet.

Die Prüfung dient der Messdefinition und Stichprobenplanung. Keine Hypothesentests oder neuen Regressionsschätzungen. Die vier Downloads wurden ausschließlich gelesen; Individualdaten und Koordinaten wurden nicht ins Repository kopiert. Prüfsummen, aggregierte Prüfergebnisse und Fragebogen-Zellbezüge stehen in der gleichnamigen JSON-Datei.

## Welche Dateien vorliegen

| Datei | Inhalt |
|---|---|
| CarbonStudy_GAMEandQUESTIONNAIRE25.xlsx | Fragebogen als XLSForm mit survey, choices und settings; dazu Hilfsblätter |
| Data_CarbonFarming_MATHIAS.xlsx | 411 Datensätze, 290 Variablen; eindeutige Datensatzschlüssel |
| Data_CarbonFarming_Linked.xlsx | Dieselben 411 Datensätze, 294 Variablen; vier zusätzliche Bergbauexpositionen |
| Data_CarbonFarming_Linked.csv | Inhaltlich dieselbe verknüpfte Tabelle in einem anderen Dateiformat |

Alle 290 gemeinsamen Variablen stimmen zwischen Original und verknüpfter Excel-Datei überein. Auch verknüpfte Excel- und CSV-Datei stimmen überein: Datumsformate normalisiert; numerische Werte mit Toleranz 1e-12 verglichen; gleiche Reihenfolge der Schlüssel. Diese Dateien enthalten keinen zusätzlichen regionalen Datensatz.

## Korrekturen gegenüber früheren Fassungen

- `perc_cashew_income` ist ein geordneter Kategoriencode: 1 `<25%`, 2 `26–50%`, 3 `51–75%`, 4 `>75%`. Keine direkt gemessenen Prozentpunkte, kein Nachweis von Bergbaueinkommen. Die originale Beschriftung erfasst genau 25% nicht ausdrücklich; Codes unverändert lassen.
- `sust_participation` fragt nach **früherer Projektteilnahme**, nicht aktueller Anwendung nachhaltiger Praktiken. Der Fragebogen enthält dafür eigene Variablen. Die vorhandenen Regressionsbefunde zu `sust_participation` dürfen nicht als Befunde zur Agroforstwirtschaft ausgegeben werden. Die pauschale Umdeutung in V2/V3 war falsch.
- `agroforestry` fragt die Kombination von Cashew mit anderen Baumarten ab, ja/nein. Diese Variable ist kein Outcome der bestehenden Regressionen und ersetzt H2 nicht. Der zunächst im Chat vorgeschlagene Austausch wurde nach Nutzerkorrektur verworfen. Ob Bäume neu gepflanzt oder vorhandene Bäume erhalten wurden, ist daraus nicht erkennbar.
- `credit_access` fragt nach **aktuell erhaltenem Geld** aus Kreditquellen. Die Mehrfachauswahl enthält auch Zuschüsse, Entwicklungsfonds und Mobile Money. Die Variable misst weder allgemeine Kreditverfügbarkeit noch eindeutig reine Kreditaufnahme oder Investition.
- `worry_env` ist laut gelieferter Vorlage eine allgemeine Umweltbesorgnis-Skala 1–10. Die Variable ist nicht bergbauspezifisch. Ein beobachteter Nullwert liegt außerhalb dieser Skala; fünf Antworten fehlen.
- `int_GPS` bezeichnet **Interviewkoordinaten**. Mathias stellte am 29. November klar: Interviews fanden unterschiedlich statt, in der Regel nicht direkt auf Farmen, sondern in Dörfern. Daher Exposition des lokalen Interviewumfelds; keine georeferenzierten Cashew-Parzellen behaupten.
- Die gelieferten Expositionen sind Flächen in **Hektar** innerhalb 5/20 km und Distanzen in **Kilometern**. Ein validierter Anteil an tatsächlich kartierter Pufferfläche steht nicht in diesen Dateien. V4 verwendet deshalb zunächst das vorhandene 5-km-Hektarmaß.

## Abgleich mit der bereits durchgeführten Auswertung

Die Ergebnistabellen unter `00_Mathias_contribution/reports/06_Econometric_Analysis/` bis `09_Econometric_Analysis_area20km/` verwenden `perc_cashew_income`, `worry_env` und `sust_participation`. Die vollständigen Koeffiziententabellen belegen die Kontrollen `age`, `gender`, `education`, `num_plots`, `owns_land` und `farm_exp`, jeweils mit/ohne Distrikt-FE. Die Methodik dokumentiert OLS, für das binäre Outcome ein lineares Wahrscheinlichkeitsmodell, und Community-geclusterte Standardfehler. V4 behält diese Zielgrößen und diesen Ausgangspunkt bei. Ordered Logit/Logit und kategoriale Bildung sind als noch nicht geschätzte Sensitivitätsprüfungen getrennt benannt. Die in der Methodik genannten Analyseskripte unter `01_Microdata/20260724_Analysis/` sind in diesem Checkout nicht vorhanden; die Konstruktion von `owns_land` und `farm_exp` lässt sich deshalb nicht allein aus dem Variablennamen verbindlich rekonstruieren.

Die vorhandenen Ergebnis-N von 410/405/409 sind modellbezogene Fallzahlen, kein Nachweis, welcher Fall im Feldmanuskript als nicht geeignet ausgeschlossen wurde. Keine vorhandenen Resultate oder Skripte wurden verändert.

## Was noch vor weiteren Schätzungen zu prüfen ist

1. **Formversionen:** Die Vorlage nennt `2603161519`, die Daten sechs Versionen `2511082309`, `2511100711`, `2511101417`, `2511121124`, `2511131937`, `2511131950`. Wortlaut und Codes sind aus der gelieferten Vorlage belegbar; die Identität mit jeder tatsächlich verwendeten Feldversion ist damit noch nicht bewiesen. Formblätter enthalten zudem mögliche Routingfehler, etwa `sust_experience` mit Bedingung `'yes'` bei numerischen Ja/Nein-Codes. Die Analyse nutzt die tatsächlich vorhandenen Antworten und prüft Versionsunterschiede.
2. **Stichprobe:** 411 exportierte Datensätze versus 410 geeignete Teilnehmende im Manuskript. Der Ausschluss ist in den gelieferten Dateien nicht eindeutig identifiziert. Drei Interviews beginnen bereits am 9. November; nicht ohne Bestätigung als Pilotdaten ausschließen. Ein Community-Label fehlt. `cashew_farm` ist bei 84 Fällen leer, ohne explizites Nein; Leerwerte nicht pauschal als Nichteignung behandeln. Elf Fälle tragen ein Datenqualitätsflag; kein automatischer Ausschluss ohne dessen Bedeutung zu prüfen.
3. **Räumliche Qualität:** Fünf aufgezeichnete Genauigkeitswerte überschreiten 100 m, davon vier 1 km; Maximum 2,2 km. Das kann bei 5-km-Puffern relevant sein. Genauigkeitsfeld, Wohnortlabels und auffällige Koordinatenabstände gemeinsam prüfen; Messgenauigkeit sagt nicht, wie weit der Interviewort von der Farm entfernt ist. Keine sensiblen Koordinaten werden hier veröffentlicht.
4. **Modellumfang:** Neun nichtleere Community-Kategorien. Vorläufige Vollständigkeit bedeutet kein finales N: 411 gültige Einkommenscodes, 410 gültige Antworten zur früheren Projektteilnahme; mit bekanntem Community-Label höchstens 410 bzw. 409 vor weiteren Prüfungen. Ob sinnvolle Expositionsvariation innerhalb der Bezirke besteht, muss geprüft werden. Distrikt-FE dürfen keine vorwiegend durch Interviewortwahl oder GPS-Fehler entstandene Variation als farmbezogenen Zusammenhang ausgeben.
5. **Weitere Region:** Nicht Bestandteil der Downloads; bleibt eine geplante Erweiterung. Multiple Hypothesentests/Romano-Wolf stehen weiterhin im separaten Analyse-Backlog und nicht im Proposal.

Die Rohdaten wurden weder bereinigt noch überschrieben. Abgrenzung der finalen Stichprobe und eine fachlich bestätigte Mess-/Spezifikationsentscheidung folgen vor der nächsten Schätzung.
