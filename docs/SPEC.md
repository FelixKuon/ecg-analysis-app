# ecg-breathing-app — Spezifikation (Entwurf v0.1, 2026-10-05)

Status: ursprünglicher Entwurf (2026-10-05), seitdem umgesetzt und erweitert; aktueller Stand in Abschnitt 11. Offene Entscheidungen stehen in Abschnitt 9 und sind mit **[?]** markiert.

## 1. Ziel

Eigenständige macOS-Desktop-App (`.app`) für Anwender ohne Python-Kenntnisse.
Eine CardioSecur-Aufnahme laden, verarbeiten,
Atem-/RSA-Analyse und HRV ansehen, Rohdaten exportieren.

Eigenes Repo, nutzt die Bibliothek **`vcgsuite`** (PyPI, gepinnt) als Grundlage.
Die Bibliothek wird nicht verändert. Neue Logik (Spektrogramm-/Ridge-Hilfen,
Schmalband-Amplitude, Atemprotokoll) liegt im App-Projekt.

**Nicht im Umfang (v1):** VCG-Loop-Features, Aktivierungskarten/Mesh, Batch,
PDF-Bericht, Formate außer CardioSecur.

## 2. Technik

| Baustein | Wahl |
|---|---|
| GUI | PySide6 (Qt) |
| Plots | Plotly, eingebettet über QtWebEngine; PNG-Export über kaleido |
| Bibliothek | `vcgsuite` (gepinnt; `numpy<2.1`, `pandas<3`) |
| Verpackung | PyInstaller → `.app` (macOS) |
| Sprache | Deutsch; **alle UI-Texte über eine Übersetzungstabelle** (i18n-fähig, Englisch später) |

Schichten (damit die Logik ohne GUI testbar und später per Skript/Batch nutzbar ist):

```
ecg_breathing_app/
  core/      reine Logik, kein Qt (Laden, Pipeline-Schritte, EDR, Spektren, HRV, Presets)
  plots/     Funktionen Daten -> plotly.Figure, kein Qt
  gui/       Qt-Fenster, Tabs, Widgets, Hintergrund-Worker
  i18n/      de.json (en.json später)
  themes/    Farbschemata
tests/
docs/
```

## 3. Datenfluss

1. **Laden** — Format an der Kopfzeile erkannt: `R;M;L` → EASI, `V1;…;aVF` → 12-Kanal.
   Abtastrate (Default 250 Hz), Zeitfenster Start/Dauer.
2. **EKG-Filter** — Netzbrummen abziehen (an/aus, 50/60 Hz), FIR-Hochpass, FIR-Tiefpass
   (Grenzfrequenz und Taps einstellbar).
3. **Transformation** — EASI: fest (W·T). 12-Kanal: Auswahl IDT / KORS / QLSV / PLSV.
4. **Beats** — R-Peak-Detektion, R-Turn, Beat-Annotation, Beat-Rotation
   (liefert `Rpeak_r`, `Rpeak_ca`, RR).
   **Artefaktkorrektur (optional, sichtbar):** adaptive Mahalanobis-Korrektur (siehe 3a).
5. **EDR** — Kanalwahl, Filter auf dem EDR-Signal, CWT/Spektrogramm, Ridge; Ridge-Suche standardmäßig im
   Atemband nach Herzfrequenz (HF/16 bis HF/2,5, weich gewichtet, abschaltbar; README „Atemband nach der Herzfrequenz“).
   Atemfrequenz des Fensters aus der Kombination (CCA aus RR, Amplitude und – mit Herzvektor – Rotation), aus einem
   einzelnen Signal (Ridge) oder von Hand; der andere Schätzer bestätigt, eine Prüfung gegen die Herzfrequenz warnt.
6. **HRV** — Kennwerte, PSD, Poincaré, Parametertabelle für ein einstellbares Analysefenster.

Rechnen im **Hintergrund-Thread** mit Fortschrittsanzeige. Jeder Schritt ist
gecacht: ändert sich nur ein EDR-Filter, läuft nicht die ganze Pipeline neu.

### 3a. Artefaktkorrektur

Quelle: `adaptive_mahalanobis_correction` aus `MA_PythonCode/ExecutableFolder/BeyondSingleLeadEDR.ipynb`
(Zelle 27; Lipponen-&-Tarvainen-2019-Logik, aber auf einer Mahalanobis-Distanz über mehrere
Beat-Features statt nur auf RR). **Nicht in der Bibliothek (auch nicht in vcgsuite)** → wird ins
App-Projekt (`core/artifacts.py`) übernommen und mit Tests abgesichert.
- Ablauf: Mahalanobis-Distanz der Feature-Matrix je Beat → dD (Differenz) und mD (Abweichung
  vom lokalen Median) mit adaptiven Schwellen `Th = a · IQD` → Artefakt, wenn |dD/Th1|>1 oder |mD/Th2|>1
  → lineare Interpolation über Artefakte in allen Feature-Spalten.
- Parameter im GUI: Fenster dRR (91), Fenster mRR (11), Faktor a (5.2), Feature-Auswahl; an/aus.
- Im GUI: erkannte Artefakte im Tachogramm **markiert**, Anzahl angezeigt, Vergleich roh/korrigiert.
- Manuell (Rueckmeldung 2026-12): Klick markiert/gibt frei; die Eingriffe bleiben bei gleichen Schlaegen erhalten.
  **An Markierungen anpassen:** Rastersuche ueber die Regelparameter des aktiven Verfahrens, Bewertung Treffer −
  Verstoesse − ½·entfallene − ¼·zusaetzliche; Vorschlag mit Treffern und neu erkannten Schlaegen, erst „Uebernehmen“
  aendert die Einstellungen (`core/artifact_tune.py`, README).
- Gespeicherte Markierungen (Rueckmeldung 2026-12, „fuer einen Algorithmus, der alle Ausreisser erkennt“): je Aufnahme
  JSON mit Klicks, Schlagtabelle, Einstellungen; Zuordnung ueber SHA-256 und Zeit, Sammel-CSV ueber alle Aufnahmen
  (`core/labels.py`). Lokal im Datenordner des Benutzers, nie im Repository.
- Korrektur (Rueckmeldung 2026-12, „nach dem Entfernen einer Ektopie bleiben Ausschlaege“): Erwartung nur aus
  gueltigen Schlaegen (Spline bzw. Atemmodell), kompensatorische Pause bzw. vorzeitiger Schlag als Ausgleich
  mitkorrigiert, Gesamtzeit der Gruppe erhalten (`core/artifacts.plan_correction`, README).
- Hinweis: Im Quelltext ist die Distanz mit Mittel/Kovarianz über die **ganze** Aufnahme gerechnet
  (nicht robust; Kovarianzmatrix muss invertierbar sein) — zu prüfen, ob ein robuster Schätzer
  (MinCovDet, wie im V26-Notebook) besser ist, und was bei kurzen Aufnahmen passiert.
- **Befund beim Test (2026-10-05):** Auf einer Testaufnahme (Atmung 6-16/min) markiert die Erkennung
  11 von 15 Beats in den ersten 100 s - dort sind lange RR (bis 1.2 s) echte RSA-Maxima bei
  langsamer Atmung. Die Erkennung ist darum standardmaessig **aus**; sinnvoller waere ggf. eine
  Schwelle, die die erwartete Atemrate beruecksichtigt (offen).
- Eine echte Pause/Seufzer (wie bei ~180 s in dieser Testaufnahme) kann als Artefakt gelten; deshalb
  Korrektur **standardmäßig aus** bzw. nur Markierung, Interpolation per Schalter.

## 4. Tabs

Kopfzeile immer sichtbar: Datei öffnen, Dateiname/Format/Dauer/Beatanzahl, Preset-Auswahl.
Einstellungen links in einklappbarem Panel, Plot rechts.

Bereichsnamen nach dem heutigen Stand (Seitenleiste statt Tabs, dazu Herzvektor und VCG-Kennzahlen: Abschnitt 11).

| Bereich | Inhalt | vorhandene Basis |
|---|---|---|
| **Signal und 3D** | annotiertes Signal, P/QRS/T farbig markiert, Zeitfenster/Schlag wählbar | `viz.vcg_annotated` |
| **R-Zacken** | Kontrolle der Detektion (Fehler erkennen) | `viz.r_peaks` |
| **Atmung (EDR/RSA)** | Hauptplot (siehe 5) | `viz.hrv_dashboard` + neu |
| **HRV** | Tabelle (Zeit/Frequenz/nichtlinear), PSD, Poincaré, ANS-Balance | `viz.hrv_dashboard`, `hrv.helpers` |
| **Export** | Rohdaten (CSV), Plots (PNG/HTML), Einstellungen (JSON) | neu |

## 5. EDR-/RSA-Tab (Hauptplot)

Optik aus dem bekannten Dashboard (Referenz: `build_edr_dashboard`):
CWT-Scalogramm (Farbskala `Jet`, Perzentil-Clipping), Ridge grün, LF/HF-Marker,
Tachogramm + EDR mit Analysefenster-Hervorhebung, PSD, Poincaré.

Einstellbar:
- **EDR-Kanal** per Dropdown: `Rpeak_ca`, `Rpeak_r`, `RR_derived`.
- **EDR-Filter**: Typ (Hochpass/Bandpass), Grenzfrequenz(en), Ordnung. Voreinstellung je Kanal.
- **Analysefenster**: Start (Slider) und Breite.
- **Soll-Atemrate (optional)**: Eingabe als Treppe (z. B. 6…16, Schritt 2, Stufendauer)
  oder als Tabelle beliebiger (Zeit, Rate)-Segmente für variable Zyklen; wird als
  Linien/Band im Scalogramm und im Raten-Plot eingeblendet. Import/Export als CSV.
- **Schmalband-Amplitude** (Methode aus dem Atemprojekt) zusätzlich zur Spitze-Spitze-RSA-Amplitude.
- **Kubios-Overlay**: optional CSV (`time_s`, `resp_bpm`) importieren und einzeichnen.
- **Farbschema**: wählbar (Abschnitt 7).

## 6. HRV-Tab

Kennwerte für das Analysefenster: Mean RR/HR, SDNN, RMSSD, pNN50, SD1/SD2, Baevsky-SI,
LF/HF-Leistung, LF/HF, RSA-Amplitude, Atemfrequenz; PSD, Poincaré, ANS-Balance-Grafik.
Alles als CSV exportierbar (eine Zeile pro Fenster/Aufnahme).

## 7. Farbschemata

Zentrale Theme-Definition (Farben für Plot-Hintergrund, Scalogramm-Skala, Kanalfarben,
P/QRS/T-Farben, Ridge, UI). Mindestens: *Standard (hell)*, *Dunkel*,
*Farbenblind-tauglich* (Skala ohne Rot/Grün-Abhängigkeit, z. B. Viridis/Cividis),
*Druck/Schwarzweiß*. Eigene Schemata als JSON-Datei ladbar.

## 8. Presets

Ein Preset = alle Einstellungen (EKG-Filter, Transformation, EDR-Kanal und -Filter,
Fensterbreite, Soll-Atemprotokoll, Theme) als JSON. Im GUI speichern/laden.
Dasselbe JSON liefert später die Parameter für Batch-Verarbeitung über die Bibliothek.
Jeder Export schreibt die verwendeten Einstellungen mit (Reproduzierbarkeit).

## 9. Offene Punkte

- **ENTSCHIEDEN: RR_derived-Hochpass.** 0.15 Hz bleibt wählbar (Kubios-nah), **Standard ist 0.05 Hz**.
  Warnhinweis im GUI, wenn die Soll-Atemrate (oder die erkannte) unter der Grenzfrequenz liegt:
  ein Hochpass bei 0.15 Hz entfernt RSA bei Atemraten unter 9/min.
- **[?] RSA-Amplitude.** Die Spitze-Spitze/Bandpass-Variante (±0.025 Hz) braucht rund
  40 s Einschwingzeit; bei Fenstern von 30–60 s ist sie unzuverlässig. Vorschlag: Schmalband-
  Amplitude als Standard, die alte als „klassisch" dazu.
- **[?] Textbausteine.** Im Dashboard steht „RSA direkt proportional zur Vagusaktivität".
  Das ist mit unseren Daten nicht belegt (mechanisch/vagal nicht trennbar). Vorschlag:
  neutral formulieren („atemfrequente RR-Modulation").
- **[?] PNS/SNS-Grafik.** Heißt „Kubios-Style"; die Normwerte (`PNS_REF`/`SNS_REF`)
  sind „Kubios-orientiert", also nicht die Kubios-Werte. Vorschlag: „ANS-Balance
  (orientiert an Kubios)" und Normquelle im Hilfetext nennen; Verwendung klären.
- **[?] Ansicht der Fenster.** Weitere Möglichkeiten neben Start/Dauer (siehe Antwort im Chat).

## 10. Später (Backlog)

- Weitere Formate (WFDB, EDF, …) über austauschbare Lade-Module.
- Batch-Verarbeitung mit Presets, Sammel-CSV.
- Ein-Klick-Bericht (PDF) — bewusst zurückgestellt (Studien mit vielen Dateien brauchen Rohdaten).
- Englische Oberfläche.
- VCG-Loop-Features und Aktivierungskarten.
- ~~Windows-Build.~~ umgesetzt (GitHub Actions, siehe Abschnitt 11).
- Direkte Atemreferenz (Gurt/Impedanz) als zusätzlicher Kanal.

## 11. Stand 2026-11 (Ergänzungen gegenüber dem Entwurf)

- **Oberfläche:** Seitenleiste statt Tabs (Signal prüfen: Signal und 3D, R-Zacken; Analyse: Atmung, HRV, Herzvektor,
  VCG-Kennzahlen; Ausgabe: Export), Kennwert-Kacheln des Analysefensters, Einstellungen rechts einklappbar. Designsystem:
  `docs/DESIGN.md`. Farbschemata zusätzlich „Klassisch“ (bisheriges Aussehen); „Standard“ nutzt ein einfarbiges Scalogramm
  (`Blues`) statt Jet (Abweichung von Abschnitt 5, zur Entscheidung offen).
- **VCG-Kennzahlen** (Bereich VCG-Kennzahlen) und **3D-Vektorschleife** sind umgesetzt (im Entwurf noch „nicht im Umfang“).
- **Herzvektor-Ansichten** aus einer Präsentation: Ableitung als Projektion der Herzschleife; R-Vektor über
  das Analysefenster (Zeitraffer, Einheitskugel, komplexer Zeiger θ/φ, RR/|R|/Heartmovement).
- **Plattformen:** macOS `.app` und Windows-Programmordner per `packaging/build.py`; CI in `.github/workflows/`.
- **Bedienung:** Datei per Drag & Drop, „Zuletzt geöffnet“; Fenstergröße, Farbschema und Bereich werden gemerkt.
- **Einkanal-EKG (Stand 2026-12):** Format `1ch` (z. B. Unicorn `Time,ECG`, Zeit in ms) mit EDR aus RR (RSA) und
  QRS-Amplitude, Kopplungsanalyse RR ↔ Amplitude; ohne Herzvektor-Bereiche (Hinweis). Anlass: EDR aus
  Einkanal-Aufnahmen bei Belastung (HF um 120/min). R-Zacken dort wählbar: Visibility Graph (FastNVG/FastWHVG, optionales GPLv3-Paket) oder QRS-Hüllkurve; EASI und
  12 Kanäle immer `vcgsuite`. Details im README, Abschnitt „Einkanal-EKG“.

