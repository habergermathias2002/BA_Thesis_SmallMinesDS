# Aufgaben für die spätere Analyse

Stand: 29. November 2026. Diese Notizen gehören ausdrücklich **nicht zum Proposal-Fließtext**. Es wurden keine neuen Modelle geschätzt.

## Multiple Hypothesentests

- Romano-Wolf-adjustierte p-Werte für die spätere Hypothesenprüfung vorsehen. Das Verfahren ist noch nicht implementiert oder auf die Daten angewandt.
- Vor weiteren Schätzungen festhalten, welche Haupttests eine Testfamilie bilden: H1 und H2, gegebenenfalls mehrere einzeln abgefragte Praktiken. Sekundäre Outcomes und alternative Expositionsmaße ausdrücklich einordnen.
- Die Resampling-Methode muss die räumliche Abhängigkeit und nur neun Gemeinden berücksichtigen. Ein gewöhnlicher Bootstrap über einzelne Haushalte wäre keine ausreichende Lösung. Eignung für die gewählten nichtlinearen Modelle und die wenigen Cluster fachlich prüfen.
- Unadjustierte und adjustierte p-Werte, Schätzer, Unsicherheitsintervalle, Stichprobenumfang und vollständige Testfamilie gemeinsam berichten. Die Korrektur macht eine korrelative Analyse nicht kausal und löst keine Messfehler.
- Bereits vorhandene explorative Analysen offenlegen. Nachträgliche Festlegungen dürfen nicht als prospektive Präregistrierung erscheinen; keine Auswahl von Puffer/Schwellenwert anhand des günstigsten p-Werts.

## Messung und Geodaten

- Fragebogen wurde für V4 mit den vier Downloads abgeglichen; siehe DATA_MEASUREMENT_AUDIT_2026-11-29.md. Keine nachträglichen Fragebogenänderungen laut Nutzerbestätigung. Fallzahldifferenz/Ausschlüsse und Qualitätsflags werden auf Nutzerwunsch im Proposal nicht thematisiert; die ursprünglichen Beobachtungen bleiben im internen Datenabgleich dokumentiert. Räumliche Qualität bleibt eine technische Prüfung. GPS bezeichnet überwiegend Intervieworte in Dörfern. sust_participation misst frühere Projektteilnahme; agroforestry ersetzt dieses bestehende Outcome nicht.
- Bildzeitpunkt Januar 2025 gegen die tatsächlichen Referenzzeiträume der Erhebung im November 2025 prüfen.
- Räumlich getrennte Referenzflächen für die weitere Kartenprüfung vorsehen. Der bisher zur Modellauswahl genutzte 13-Patch-Validierungssatz ist kein unabhängiger regionaler Test.
- Sensitivität gegenüber Karten-Schwellenwert, Mindestfläche und Puffergröße dokumentieren. Den Modellscore nicht als kalibrierte Trefferwahrscheinlichkeit interpretieren.
- Bestehende OLS-/LPM-Spezifikationen mit Hektarexposition beibehalten und von noch nicht geschätzten Ordered-Logit-/Logit-Sensitivitätsanalysen unterscheiden. Bildungskategorien und Konstruktion der vorhandenen owns_land-/farm_exp-Kontrollen prüfen. V4 nutzt weiter Hektar, keinen unbelegten Flächenanteil.

## Zusätzlicher Datensatz und Region

Datensatz, Region, Koordinatenverfügbarkeit, Erhebungszeitpunkt und Vergleichbarkeit der Outcomes noch festlegen. Eigene lokale Kartenvalidierung und mögliche Harmonisierung prüfen; keine Übertragbarkeit vorwegnehmen.
