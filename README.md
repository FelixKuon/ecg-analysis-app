# ecg-breathing-app

Desktop-App (macOS `.app`, Windows-Build per GitHub Actions; PySide6 + Plotly) zur EKG/EDR/RSA-Analyse getakteter Atmung.
Grundlage ist die Bibliothek [`vcgsuite`](https://pypi.org/project/vcgsuite/) (gepinnt).
Spezifikation: [`docs/SPEC.md`](docs/SPEC.md).

**Stand:** `core/` (Laden, Pipeline mit Stufen-Cache, Artefakte, Settings/Presets, EDR/RSA, HRV, Atemprotokoll)
ist implementiert und getestet, ebenso `plots/`, `themes/` und `gui/`, dazu die Herzvektor-Ansichten aus einer Praesentation
und das neue Design (`docs/DESIGN.md`). macOS-`.app` und Windows-Ordner per PyInstaller (siehe „App bauen“).

## Starten

```bash
.venv/bin/pip install -e ".[gui]"
.venv/bin/python -m ecg_breathing_app                  # oder: ecg-breathing-app [datei.txt]
```

Ablauf: Datei oeffnen (oder aufs Fenster ziehen; „Datei -> Zuletzt geoeffnet“) -> Pipeline laeuft im Hintergrund -> Bereiche in der
Seitenleiste: Signal und 3D, R-Zacken (erst pruefen), dann Atmung (EDR/RSA), HRV, Herzvektor, VCG-Kennzahlen, Export.
Laden, EKG-Filter und Artefakte wirken nach „Neu berechnen“; EDR-Einstellungen, Analysefenster,
Protokoll, Kubios-Overlay und Theme wirken sofort. GUI-Rauchtests laufen offscreen (`QT_QPA_PLATFORM`).

## Herzvektor-Ansichten

Zwei Ansichten aus einer Praesentation (Folien 4 und 5), live aus der geladenen Aufnahme gerechnet:

- **Signal -> 3D-Ansicht „Projektion einer Ableitung“:** ein Schlag (R − 300 ms ... R + 550 ms) als 3D-Schleife, P/QRS/T farbig,
  Achse der gewaehlten Ableitung; darunter die Ableitung ueber der Zeit. *Abspielen*: ein Punkt laeuft ueber die Schleife, das Lot
  faellt auf die Achse, unten laeuft die Ableitung synchron. EASI: Richtung von `V_IS`/`V_ES`/`V_AS` per Kleinste Quadrate ueber den
  Schlag (exakt, R² = 1, gleich der inversen EASI-Matrix). 12-Kanal: Zeilen von `pinv` der eingestellten Transformationsmatrix, die
  gemessene Ableitung grau dahinter.
- **Herzvektor:** Zeitraffer der Schleifen (4x), R-Vektor auf der Einheitskugel (Kamera im Kugelmittelpunkt, Wiedergabe 6x), komplexer
  Zeiger θ/φ ueber der Zeit (Kamera dreht von „entlang der Zeit“ in die Seitenansicht). Rechts RR, |R| und Heartmovement je Schlag mit
  Cursor; daneben die Definition. Datenbasis ist das **Analysefenster**.

Berechnung `core/heartvector.py`, Figuren `plots/heartvector.py`, Animation als JavaScript `plots/anim.py` (Steuerung aus Qt ueber
`window.ecgAnim`), Bedienung `gui/heartvector.py`. Waehrend der Wiedergabe laesst sich die 3D-Ansicht frei drehen.

## Einkanal-EKG (z. B. Unicorn)

Ausser EASI und 12 Kanaelen liest die App ein einzelnes EKG, etwa den Unicorn-Export `Time,ECG` (Zeit in ms). Erkannt wird eine
Spalte `ECG`/`EKG` oder genau eine Signalspalte neben einer Zeitspalte (`Time`, `t`, `Zeit`, auch mit Einheit wie `Time [s]`).
Die Abtastrate kommt aus der Zeitspalte (Einheit aus dem Namen, sonst ms bei Schritten > 0,5); ohne Zeitspalte gilt die
eingestellte Rate. Luecken in der Zeitachse werden abgelehnt. Format in den Einstellungen: „automatisch“ oder „Einkanal (CSV)“.

- **Verarbeitung** (`core/single_lead.py`): FIR-Hoch-/Tiefpass wie beim VCG-Weg (ohne ZapLine, das mehrere Kanaele braucht).
- **R-Zacken** (Einstellungen -> Laden -> „R-Zacken (Einkanal)“, wirkt nach „Neu berechnen“): Standard ist der
  Visibility-Graph-Detektor FastNVG aus [vg-beat-detectors](https://github.com/JonasEmrich/vg-beat-detectors), waehlbar sind
  auch FastWHVG und die eigene QRS-Energiehuelle (Schwelle 30 % des gleitenden 98. Perzentils). Alle setzen den Schlag auf
  die ueberwiegende Polaritaet (beim Unicorn-Export oft die negative S-Zacke). EASI und 12 Kanaele nutzen immer `vcgsuite` am
  Herzvektor; die Einstellung aendert dort nichts. `info.json` im Export nennt den verwendeten Detektor (`beat_detector`).
- **Lizenz:** `vg-beat-detectors` steht unter **GPLv3** und ist optional (`pip install -e ".[vg]"`, in `[dev]` enthalten).
  Ohne das Paket ist die Huelle Standard und die VG-Eintraege sind gesperrt. In den App-Builds ist es ausgeschlossen
  (`packaging/ecg_breathing_app.spec`), bis entschieden ist, ob die App unter GPLv3 weitergegeben werden soll.
- **EDR-Kanaele:** `RR_derived` (RSA) und `QRS_amp` (QRS-Amplitude Spitze-Spitze, mechanische Atemmodulation). `Rpeak_r` und
  `Rpeak_ca` gibt es nicht; die Auswahl „Atemfrequenz aus“ passt sich beim Laden an (Kombination aus RR + Amplitude).
- **Kopplung RR <-> Amplitude** (`core.edr.rr_amplitude_coupling`, alle Formate): Kohaerenz um das Analysefenster
  (mindestens 120 s). Der Atmungsbereich zeigt die gemeinsame Frequenz und warnt, wenn die staerkste RR-Schwingung woanders
  liegt (vermutlich keine Atmung) oder der Ridge des gewaehlten Kanals deutlich von der gemeinsamen Frequenz abweicht.
- **Ohne Herzvektor:** Herzvektor, VCG-Kennzahlen und 3D-Ansicht zeigen einen Hinweis bzw. sind ausgeblendet; Signal und
  R-Zacken zeigen das EKG, Export ohne VCG-Dateien (`info.json` enthaelt die Kopplung).

## Atemband nach der Herzfrequenz

Ausgangspunkt (Rueckmeldung 2026-12): Alle Parameter sollten einfliessen; eine Herzfrequenz ueber 100/min und
Atemfrequenzen um 6/min passen nicht zusammen. Der Atmungsbereich sucht die Atemfrequenz deshalb standardmaessig nur dort, wo sie zur
Herzfrequenz passt (Schalter **Suchbereich nach Herzfrequenz**, `EdrSettings.hr_adaptive`):

- **Band:** HF/16 bis HF/2,5, also 2,5 bis 16 Schlaege je Atemzug (`prq_min`, `prq_max`). HF 120/min → 7,5–48/min,
  HF 70/min → 4,4–28/min. Unten: bei hoher HF ist die staerkste langsame Schwingung die Blutdruckwelle (~6/min), nicht die
  Atmung. Oben: eine Schlagreihe kann hoechstens HF/2 abbilden (Nyquist), mit Abstand HF/2,5.
- **Zeitvariabel und weich:** HF(t) = 60 / gleitender Median der RR (60 s). Die Leistung im Scalogramm wird je Zeitpunkt
  mit |H(f)|⁴ eines Butterworth-Bandpasses **2. Ordnung** gewichtet (wie ein vorwaerts-rueckwaerts angewandter Filter);
  der Ridge sucht im gewichteten Bild, das angezeigte Scalogramm bleibt ungewichtet (die gedaempfte Blutdruckwelle
  bleibt sichtbar, die Bandgrenzen sind gepunktet eingezeichnet). Reicht das Band ueber 0,5 Hz (ab HF ~75/min), wird
  das Scalogramm bis HF/2,5 erweitert (hoechstens 1 Hz). Die Kopplung RR ↔ Amplitude nutzt dasselbe Gewicht.
- **Steilere Flanken sind schlechter** (Frage aus der Rueckmeldung): Ordnung 4 bzw. 8 machen aus dem
  Plausibilitaetsgewicht ein Verbot. Im Grenzfall HF 115 bei 6/min (knapp unter dem Band) findet Ordnung 2 die Atmung in
  allen Fenstern, Ordnung 4 in 40 %, Ordnung 8 in 2 %; ueber alle Szenarien 91 / 82 / 77 % (Tabelle unten).
- **Protokoll ausserhalb des Bands:** Liegen Soll-Atemraten ausserhalb, erscheint eine Warnung (sie werden gedaempft).

**Fusion RR + Amplitude, CCA** (`tools/edr_vergleich.py`, Simulation auf Schlagebene `tests/synth.synth_beats`, 9
Szenarien x 6 Durchlaeufe, 60-s-Fenster; Anteil der Fenster mit Fehler ≤ 2/min):

| Verfahren | Belastung HF120 | HF120 Amp. verrauscht | HF90 Amp. schwach | HF110, 36/min | Grenzfall HF115, 6/min | Mittel |
|---|---|---|---|---|---|---|
| Amplitude, festes Band (bisher) | 12 | 2 | 26 | 0 | 100 | 51 |
| **Amplitude, Band nach HF (jetzt)** | 100 | 50 | 71 | 100 | 100 | **91** |
| Amplitude, Band nach HF, Ordnung 4 / 8 | 100 / 100 | 50 / 45 | 50 / 52 | 100 / 100 | 40 / 2 | 82 / 77 |
| RR, festes Band / Band nach HF | 0 / 10 | 0 / 10 | 71 / 100 | 0 / 0 | 100 / 100 | 52 / 58 |
| Fusion: Spektren Amp. × (RR + 1), Band nach HF | 100 | 98 | 98 | 98 | 100 | **99** |
| CCA [RR, Amp.] ↔ Sinus, ohne Band | 50 | 0 | 98 | 0 | 100 | 68 |
| **Kombination: CCA [RR, Amp.] ↔ Sinus, Band nach HF (jetzt)** | 100 | 95 | 100 | 100 | 100 | **99,5** |
| **Kombination mit Rotation: CCA [RR, Amp., Rot.] (EASI/12 Kanaele)** | 100 | 98 | 100 | 100 | 100 | **99,6** |
| Kopplung (Kohaerenz, Band nach HF) | 100 | 90 | 81 | 100 | 74 | 94 |

- Der grosse Schritt ist das **Band nach HF** (51 → 91 %). Ohne Band faellt auch CCA auf die Blutdruckwelle herein: sie
  steckt in RR und (etwas) in der Amplitude, ist also ebenfalls eine gemeinsame Komponente.
- **Fusion mit Band** hilft, wenn die Amplitude allein zu schwach oder verrauscht ist (50 → 98 %, 71 → 98–100 %).
  CCA (kanonische Korrelation der Signale mit [sin, cos] je Kandidatenfrequenz, Wert ρ1²·(ρ2² + 0,3²)) und das
  Spektrenprodukt sind gleichauf; beide liefern einen Wert je Fenster, nicht zeitaufgeloest wie der Ridge. Eine CCA mit
  Zeitversatz (fusioniertes Signal) und die Fusion im Wavelet-Bild brachten keinen Gewinn. Die CCA ist als
  **Kombination** in der App (naechster Abschnitt), das Spektrenprodukt nur im Vergleichsskript. In der Simulation hat
  jede Aufnahme zusaetzlich eine Rotation mittlerer Guete (schwaecher und verrauschter als die Amplitude).
- **Einkanal-Aufnahme bei Belastung** (lokal, HF 118–126/min, 35 Fenster): Amplitude festes Band Median 20/min (Mittelfeld 18–23,
  Spruenge 2,4/min), mit Band 23,4/min (22,5–24,1, Spruenge 0,7), Fusion 23,9, CCA mit Band 23,8, Kopplung 24,0;
  RR und CCA ohne Band 6,8/min (Blutdruckwelle). Auf dieser Aufnahme bringt die Fusion gegenueber dem Band nichts mehr.
- Nachrechnen: `.venv/bin/python tools/edr_vergleich.py [--seeds 6]`, echte Aufnahme mit `--file pfad` bzw.
  `ECG_APP_REAL_FILE=… --real` (Ausgabe nur auf der Konsole).

### Atemfrequenz: Kombination, ein Signal oder von Hand

Im Atmungsbereich steht eine Auswahl **Atemfrequenz aus** (`EdrSettings.rate_source` und `channel`, `core/fusion.py`).
Rueckmeldung 2026-12: zwei Auswahlen (EDR-Kanal und Quelle der Atemfrequenz) waren verwirrend.

- **Kombination (CCA)**, Voreinstellung: alle EDR-Signale der Aufnahme gemeinsam, bei EASI/12 Kanaelen RR + Amplitude
  (`Rpeak_r`) + Rotation (`Rpeak_ca`), beim Einkanal-EKG RR + QRS-Amplitude (`fusion.cca_channels`). Kanonische
  Korrelation mit [sin, cos] je Kandidatenfrequenz, Wert ρ1²·(ρ2² + 0,3²), gewichtet mit dem Suchbereich nach HF.
  Springt θ des Herzvektors im Fenster bei ±180°, bleibt die Rotation draussen (sie schwingt dann mit der doppelten
  Atemfrequenz; Hinweis). Das Scalogramm zeigt dabei die Amplitude, ihr Ridge bestaetigt.
- **Nur Amplitude / Rotation / RR (Ridge)**: Ridge im Scalogramm dieses Signals (frueher „EDR-Kanal“); die Kombination
  bestaetigt.
- **Von Hand**: feste Atemfrequenz in 1/min (z. B. aus dem Protokoll).
- **Bestaetigung:** der jeweils andere Schaetzer. Liegen beide hoechstens 2/min auseinander (`AGREE_BPM`), gilt die
  Atemfrequenz als **bestaetigt**; sonst ein Hinweis mit beiden Werten. Verwendet wird immer der gewaehlte Schaetzer
  (kein Mittelwert); ist die Kombination im Fenster nicht moeglich (< 20 s, kein Amplitudenkanal), der Ridge.
- **Pruefung gegen die Herzfrequenz** (`fusion.hr_fits`): laeuft immer, auch ohne Suchbereich nach HF und bei „Von
  Hand“. Liegt die Atemfrequenz ausserhalb von 2,5 bis 16 Schlaegen je Atemzug, erscheinen ein Hinweis und an der Kachel
  „· passt nicht zur HF“. Der **Suchbereich nach Herzfrequenz** bleibt als eigener Haken (Standard an), weil er die Suche
  lenkt und nicht nur prueft: ohne ihn trifft die Kombination in der Simulation 68 % statt 99,5 % der Fenster, auf der
  Belastungs-Aufnahme 7,0/min (Blutdruckwelle) statt 23,8/min.
- **Rotation als drittes Signal** (Simulation, Test `test_rotation_in_combination_does_not_hurt`): mit dem frueheren
  Wert ρ1·(ρ2 + 0,3) machte sie die CCA schlechter (98,5 → 94,5 % bei guter, 90 % bei verrauschter Rotation; Grenzfall
  HF 115 bei 6/min 95 → 24–48 %): mehr Signale heben die Zufallskorrelationen im Rauschen, und dort daempft der
  Suchbereich die echte Atmung. Quadriert (erklaerte Varianz, wie die Leistung beim Ridge) bleibt das Grundrauschen
  niedrig: 100 / 99 / 99,5 % (Rotation gut / verrauscht / ohne Atemsignal), RR + Amplitude allein 99 %; auch eine
  unerkannt gefaltete Rotation 98,5 %.
- Die Atemfrequenz gilt fuer die Kachel (Herkunft „· bestaetigt“, „· Kombination“, „· Ridge“, „· von Hand“ oder
  „· passt nicht zur HF“; im Tooltip beide Werte und die Schlaege je Atemzug), die RSA-Amplitude, das Atemband im
  HRV-Spektrum, die Herzvektor-Ansicht und den Export (`info.json` → `resp_rate` mit `cca_channels`,
  `beats_per_breath`, `fits_heart_rate`; `hrv_by_stage.csv` je Stufe mit Quelle, Ridge, Kombination, Bestaetigung und
  `resp_fits_heart_rate`). Im Scalogramm: Kombination als gestrichelte Strecke ueber dem Fenster, die verwendete
  Frequenz als Linie mit Herkunft. Formeln per Rechtsklick („Atemfrequenz“ mit der Pruefung, „Atemfrequenz
  (Kombination, CCA)“).
- **Zahlen** (Simulation wie oben, mit Rotation): Ridge (Amplitude) und Kombination einig in 91 % der Fenster, dann lag
  der Ridge immer richtig (±2/min); uneinig (36 von 402) hatte die Kombination in 97 % recht, der Ridge in 8 %.
  Kombination 99,5 % (±2/min) bzw. 98,9 % (±1/min), mit Rotation 99,6 / 98,8 %; der Ridge allein 91 / 88 %.
  Belastungs-Aufnahme (Einkanal, ohne Rotation): Kombination Median 23,8/min (23,0–25,1), einig in 74 % der Fenster.
- Eine CCA dieser Art (RR, QRS-Amplitude und Rotation gegen Sinus-Referenzen, wie bei der SSVEP-Erkennung) ist uns aus
  der Literatur nicht bekannt; die Bestaetigung zweier unabhaengiger Schaetzer ist bewusst einfach gehalten.
- **Auch ohne App:** dieselben Verfahren stehen seit vcgsuite 0.4.0 als `vcgsuite.hrv.respiration` bereit
  (`estimate_resp_rate`). Die ausfuehrliche Begruendung mit Belegen und verworfenen Alternativen steht dort in
  `docs/atemfrequenz.md`. `tests/test_vcgsuite_respiration.py` vergleicht App und Bibliothek.

## Zeitfenster per Maus

In den Zeitplots (Atmung: EDR/RSA-Dashboard und -Vergleich; R-Zacken; Signal und 3D) ist der horizontale Auswahlmodus
aktiv: Bereich mit gedrueckter Maustaste aufziehen. **Atmung (EDR/RSA)** und **R-Zacken**: setzt das Analysefenster (gilt
auch fuer HRV und Herzvektor; Auswahl < 10 s wird abgelehnt, auf ganze Sekunden gerundet; das Fenster ist in allen
Zeitplots grau-blau schattiert). **Signal und 3D**: zoomt nur den Anzeigebereich. Technik: Plotly `plotly_selected`
-> QWebChannel (`qwebchannel.js` liegt neben den Plots, `qrc:` ist aus `file:`-Seiten nicht erreichbar) ->
`PlotView.time_selected`. `meta.time_axes` der Figur nennt die Zeitachsen; PSD und Poincare sind nicht auswaehlbar.

## Artefakte von Hand korrigieren und die Erkennung anpassen

Im Bereich **R-Zacken** schaltet ein Klick auf einen Schlag (EKG oder Tachogramm) ihn um: markieren bzw. freigeben.
Manuelle Eingriffe gelten weiter, solange die Schlaege dieselben sind -- auch nach geaenderten Artefakt-Parametern; bei
anderen Schlaegen (Filter, Detektor) entfallen sie bis zum naechsten Oeffnen. Im Export: Spalten `artifact_auto`,
`artifact_manual` (+1 markiert, -1 freigegeben), `artifact`.

**Markierungen werden gespeichert** (Datei -> Manuelle Markierungen, `core/labels.py`): nach jedem Klick eine JSON-Datei
je Aufnahme, erkannt am SHA-256 des Inhalts (Umbenennen oder Verschieben schadet nicht). Beim erneuten Oeffnen kommen die
Klicks zurueck, zugeordnet ueber die Zeit (naechster Schlag innerhalb 50 ms). Die Datei enthaelt neben den Klicks die
ganze Schlagtabelle (Zeit, RR roh/verwendet, Erwartung, Amplituden roh, automatische und endgueltige Markierung, Art,
Ausgleichsschlag) sowie Einstellungen und Erkennungsparameter -- Beispiele, um spaeter eine Erkennung zu entwerfen oder
zu pruefen, ohne die Aufnahmen neu zu analysieren. „Alle als Tabelle exportieren“ fasst alle Dateien zu einer CSV
zusammen (eine Zeile je Schlag, Spalten `recording`, `sha256`, ...). Ordner: macOS `~/Library/Application Support/
ecg-breathing-app/markierungen`, Windows `%LOCALAPPDATA%\ecg-breathing-app\markierungen`, Linux `~/.local/share/...`
(umlenkbar mit `ECG_APP_LABEL_DIR`). Die Dateien sind personenbezogen: sie bleiben auf dem Rechner und kommen nie ins
Repository. Abschaltbar im selben Menue (dann weder speichern noch wiederherstellen).

**Korrektur** (Einstellungen -> Artefakte -> „Ueber Artefakte interpolieren“, `core/artifacts.plan_correction`):
- *Erwartung nur aus gueltigen Schlaegen.* Kubischer Spline durch sie; bei schneller Atmung (wenige Schlaege je
  Atemzug) das Atemmodell (Zyklusmittel ohne Artefakte + Median der Nachbarzyklen bei gleicher Phase), dazwischen
  gewichtet. Frueher lag das Artefakt selbst im Zyklusmittel: bei ~120/min und 24/min (5 Schlaege je Atemzug) blieb
  der korrigierte Schlag 30-100 ms zu hoch. Synthetisch jetzt 5-33 ms mittlerer Fehler statt 17-90 ms.
- *Ausgleichsschlag mitkorrigieren.* Ein vorzeitiger Schlag macht ein kurzes RR und danach eine kompensatorische
  Pause. Wer nur einen der beiden markiert, behielt die andere Spitze (synthetisch +125-158 ms). Gleicht der Nachbar
  die Abweichung gegenlaeufig aus (mindestens 30 ms, 40 % der Abweichung und das Dreifache des lokalen
  Vorhersagefehlers), wird er mitkorrigiert: beide RR so verteilt, dass die Gesamtzeit bleibt (= Schlag an die
  erwartete Stelle). Im Tachogramm als □ „mitkorrigiert“, im Export `artifact_partner`, bei „aus HRV ausschliessen“
  mit ausgeschlossen; die Maske (`artifact`) bleibt, wie markiert. Fehlender oder zusaetzlicher Schlag und
  Einzelausreisser: Ersatz durch die Erwartung (Zeit geht dabei nicht auf -- Schlaege werden nicht eingefuegt oder
  entfernt).
- Synthetisch (HF 60-120, 6-24/min, 12-30 % vorzeitig): bei langsamer Atmung alle Ausgleichsschlaege gefunden, bei
  schneller gut die Haelfte (es fehlen schwach vorzeitige; deren Pause ist klein), Fehlgriffe bei Einzelausreissern
  0-4 %. Belastungs-Aufnahme (2295 Schlaege): Rest nach der Korrektur meist innerhalb +-20 ms des lokalen Medians (vorher bis
  +106 ms), das Paar 252/676 ms bei 1016 s wird zu 461/467 ms. Was bleibt, sind auffaellige, aber nicht markierte
  Nachbarn -- ein Klick darauf genuegt.

**An Markierungen anpassen** (Knopf neben „Manuelle Markierungen zuruecksetzen“) sucht Regelparameter, die die Klicks
als Beispiele nehmen: markierte Schlaege soll die Automatik erkennen, freigegebene nicht, damit aehnliche, noch nicht
markierte Ektopien mitgefunden werden (`core/artifact_tune.py`). Raster des aktiven Verfahrens -- Atemphasen-Vergleich:
Toleranz 1,5-6 Streuungen, Mindesttoleranz 20-150 ms, Phasenfenster 0,5-2 Schlaege, 2-4 Vergleichszyklen, max.
Serienlaenge 1-5 (4320 Einstellungen, ~2 s bei 2300 Schlaegen); Mahalanobis: Faktor a, Fenster dRR/mRR. Bewertung:
Treffer - Verstoesse - 0,5 x nicht mehr markierte - 0,25 x zusaetzliche (ein Treffer darf hoechstens vier zusaetzliche
kosten), bei Gleichstand die kleinste Aenderung. Der Vorschlag nennt die geaenderten Parameter, Treffer vorher/nachher
und die Zeitpunkte der zusaetzlich erkannten Schlaege; erst „Uebernehmen“ setzt die Werte (auch in der
Einstellungsleiste) und rechnet neu. Grenzen: RR min/max, der erste Schlag und die Merkmale bleiben unveraendert; das
alte Verfahren markiert eher die Nachbarn einer Ektopie (dRR) und laesst sich deshalb schlechter anlernen.

## App bauen (macOS und Windows)

Ein Build-Skript fuer beide Plattformen: `packaging/build.py` (PyInstaller mit `packaging/ecg_breathing_app.spec`, danach ZIP).
Gebaut wird immer fuer das System und die Architektur des Build-Rechners.

**macOS**

```bash
.venv/bin/pip install -e ".[gui,build]"
./packaging/build_macos.sh          # -> dist/ECG Breathing App.app und dist/ECG-Breathing-App-macOS-<arch>.zip
```

Ergebnis: ~685 MB als `.app`, ~257 MB als ZIP (Qt-WebEngine allein ~290 MB; Zahlen vom letzten lokalen Bau mit PySide6 6.11).
Nur auf macOS repariert das Skript danach das WebEngine-Framework (`fix_webengine_framework.py`) und signiert ad-hoc neu.

**Windows** (PowerShell, Python 3.10 von python.org)

```powershell
py -3.10 -m venv .venv
.venv\Scripts\pip install -e ".[gui,build]"
.\packaging\build_windows.ps1     # -> dist\ECG Breathing App\ECG Breathing App.exe und dist\ECG-Breathing-App-Windows-x64.zip
```

Weitergeben: die ZIP; entpacken und `ECG Breathing App.exe` starten (der ganze Ordner wird gebraucht). Nicht signiert: Windows
SmartScreen warnt beim ersten Start („Weitere Informationen“ -> „Trotzdem ausfuehren“).

**Selbsttest** des fertigen Programms (ohne Python-Umgebung), auf beiden Plattformen:

```bash
python packaging/build.py --no-build --smoke aufnahme.txt      # startet das gebaute Programm mit --smoke, prueft smoke.json
```

oder direkt:

```bash
env -i HOME="$HOME" PATH=/usr/bin:/bin "dist/ECG Breathing App.app/Contents/MacOS/ECG Breathing App" \
    aufnahme.txt --smoke /tmp/smoke      # schreibt smoke.json, window.png, dashboard.html, export/
```

Mit `--shots` zusaetzlich Bildschirmfotos aller Bereiche nach `shots/` (auch im Entwicklungsmodus:
`python -m ecg_breathing_app aufnahme.txt --smoke out --shots`; `--theme dunkel` waehlt das Farbschema beim Start).

**GitHub Actions** (`.github/workflows/`):

| Workflow | wann | was |
|---|---|---|
| `tests.yml` | Push auf `main`, Pull Requests, Knopfdruck | `pytest` auf Ubuntu (offscreen, mit GUI-Rauchtests) |
| `build-windows.yml` | Push auf `main`, PRs mit Aenderungen an `packaging/`/`pyproject.toml`/dem Workflow, Knopfdruck, Tag `v*` | Windows-Build, Selbsttest mit synthetischer Aufnahme, ZIP als Artefakt (30 Tage); bei Tag zusaetzlich am Release |
| `build-macos.yml` | Knopfdruck (*Actions -> Build macOS -> Run workflow*), Tag `v*` | `.app` als ZIP fuer Apple-Chip (macos-15) und Intel (macos-15-intel); bei Tag zusaetzlich am Release; Knopfdruck mit Eingabe `tag` (z.B. `v0.1.0`) baut diesen Tag nachtraeglich und haengt die ZIP an sein Release; macOS-Minuten zaehlen im privaten Repo zehnfach |

**Version veroeffentlichen (Download fuer andere).** Ein Tag `v*` auf einem Commit, der diese Workflows enthaelt (normal:
`main`), baut beide Plattformen und haengt die ZIPs an ein GitHub-Release; Beschreibung des Releases ist
[`docs/INSTALLATION.md`](docs/INSTALLATION.md) (Anleitung fuer Nutzer, auch Gatekeeper). Vorher am besten `version` in
`pyproject.toml` anheben.

```bash
git tag v0.1.0
```

```bash
git push origin v0.1.0
```

Danach unter *Releases* (rechts auf der Repo-Seite) nach ~30 min beide ZIPs; herunterladen kann sie jeder, ohne
GitHub-Konto.

**Weitergeben / Gatekeeper.** Das macOS-Bundle ist nur *ad-hoc* signiert (kein Apple-Entwicklerzertifikat), `spctl`
lehnt es ab. Auf einem anderen Mac blockiert macOS nach Download/Mail den ersten Start: ab macOS 15 *Systemeinstellungen
-> Datenschutz & Sicherheit -> „Dennoch oeffnen“*, bis macOS 14 Rechtsklick auf die App -> „Oeffnen“ -> bestaetigen,
oder immer `xattr -dr com.apple.quarantine "ECG Breathing App.app"` (Schritt fuer Schritt in `docs/INSTALLATION.md`).
Ohne Meldung geht es nur mit Developer-ID-Signatur und Notarisierung (99 USD/Jahr).

**Grenzen:** je ZIP nur die Architektur des Build-Rechners (macOS: `arm64` fuer Apple-Chip, `intel` fuer Intel-Macs; Windows: x64),
mindestens macOS 14 (PySide6 6.12, numpy und scipy kommen als macosx_14_0-Wheels), keine automatische Update-Funktion, keine Code-Signatur unter Windows.

## Entwicklung

```bash
/Library/Frameworks/Python.framework/Versions/3.10/bin/python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/python -m pytest
```

Regressionstest mit einer echten Aufnahme (nicht im Repo, personenbezogen). Ohne Sollwerte prueft er nur Plausibilitaet;
mit `ECG_APP_REAL_BEATS` und `ECG_APP_REAL_HR` (Schlaege, mittlere HF in 1/min, aus einem frueheren Lauf) vergleicht er:

```bash
ECG_APP_REAL_FILE=/pfad/zur/aufnahme.txt .venv/bin/python -m pytest tests/test_pipeline.py -k real
```

## Design

Oberflaeche nach `docs/DESIGN.md` („als wuerde Apple eine HRV-App bauen“): Seitenleiste statt Tabs (Signal pruefen vor der Analyse),
Kennwert-Kacheln des Analysefensters zuerst, Einstellungen rechts einklappbar, Systemschrift (SF Pro / Segoe UI Variable),
matte Steuerelemente mit runden Ecken, eine Akzentfarbe. Tokens und Qt-Stylesheet in `themes/ui.py`, angewendet in `gui/style.py`;
die Oberflaeche wird dunkel, wenn das Farbschema „Dunkel“ (oder ein eigenes dunkles) gewaehlt ist. Das bisherige Plot-Aussehen
(Jet-Scalogramm, alte Farben) bleibt als Farbschema „Klassisch“.

- **Plot-Titel nur im Export**, Steuerleisten ueber den Plots einklappbar (eingeklappt mit Kurzfassung).
- **HRV-Bereich** wie Atmung: Leistungsspektrum breit neben Poincare, darunter Zeit-, Frequenz- und nichtlineare Kennwerte
  in kompakten Tabellen, daneben als vierte Spalte die ANS-Balance mit PNS ueber SNS (Index im Teilplot-Titel,
  einklappbar). Der Export zeigt PNS und SNS nebeneinander.
- **Werte kopieren:** Rechtsklick auf einen Kennwert (Tabelle, Kachel, VCG-Kennzahlen) -> „Wert kopieren“ oder „Mit
  Bezeichnung kopieren“. ⌘C (Strg+C) auf gewaehlten Werten kopiert nur den Wert; im Untermenue „⌘C kopiert …“
  einstellbar: Wert und Einheit, Bezeichnung mit Wert und Einheit oder Tabellenzeile (Tabulatoren, drei Spalten), dazu
  Dezimalkomma (Voreinstellung nach der Systemsprache, damit eine deutsche Tabellenkalkulation „22,4“ als Zahl liest).
  Kopiert wird der angezeigte (gerundete) Wert; mehrere gewaehlte Zeilen zeilenweise (`gui/copying.py`).
- **Formel anzeigen:** Rechts- oder Doppelklick auf einen Kennwert (Tabelle, Kachel), Rechtsklick auf einen Plot (Spektrum,
  Poincare, ANS, Atmung). Das Fenster zeigt Formel und Berechnungsweg mit den Parametern des aktuellen Fensters (N, Paare,
  Atemband f_Atem +- 0,03 Hz, Welch-Segment, EDR-Kanal und -Filter, z-Werte). Texte in `i18n/de.json` (`formula.*`),
  eingesetzt in `gui/formulas.py`; sie folgen `core/hrv.py` und `core/edr.py` -- wer dort rechnet, aendert auch die Formel.

## Aufbau

```
src/ecg_breathing_app/
  core/       Logik ohne Qt: settings, loading, pipeline, artifacts (+ artifact_tune, labels), edr, hrv, protocol, comparison
  core/heartvector.py  Ableitung als Projektion, R-Vektor (θ, φ, Heartmovement, |R|, RR) je Schlag
  plots/      Daten + Theme -> plotly.Figure: signal, edr (Vergleich, Dashboard), hrv, vcg3d, heartvector, export;
              thin (Ausduennen), page (Plotseite der Oberflaeche)
              anim.py: JavaScript der Animationen (post_script)
  gui/        Qt: state (Zustand+Threads), settings_panel, window_bar, tabs, heartvector, main_window, plotview,
              formulas (Formel per Rechtsklick), copying (Werte kopieren), tune (Vorschlag „An Markierungen anpassen“)
  i18n/       Texte (de.json; weitere Sprache = weitere JSON)
  themes/     Farbschemata: standard, klassisch, dunkel, farbenblind, druck + eigene JSON; ui.py: Design-Tokens + QSS
```

## Ohne Oberflaeche: Kommandozeile und MCP-Server

`ecg-analysis` rechnet dasselbe wie die App, ohne Qt (`src/ecg_breathing_app/headless/`):

```bash
ecg-analysis report aufnahmen/*.txt --vcg --jobs 4 > ergebnisse.jsonl
```

```bash
ecg-analysis timeline aufnahme.txt --window-s 60 --step-s 30 > verlauf.csv
```

**MCP-Server** (KI-Assistenten wie Claude fragen Kennwerte ab): `pip install -e ".[mcp]"`, dann z. B. fuer Claude Code

```bash
claude mcp add ecg-analysis -- /pfad/zur/.venv/bin/ecg-analysis mcp --data /pfad/zu/aufnahmen
```

Werkzeuge: `list_recordings`, `recording_overview`, `breathing_rate`, `hrv_metrics`, `timeline`, `vcg_metrics`,
`compare_to_protocol`; mit `--out ordner` auch `export_tables`. Die letzten vier Aufnahmen bleiben im Speicher.

**Datenschutz:** Der Server laeuft lokal, seine Antworten gehen aber an das Sprachmodell, also in der Regel in die Cloud. Er liest
nur den freigegebenen Ordner, gibt nur Kennwerte zurueck (nie das Signal oder die Schlagliste) und nennt Aufnahmen `aufnahme-01`
usw.; die Zuordnung steht nur lokal auf stderr. Kennwerte bleiben Gesundheitsdaten: bei Studien- oder Patientendaten vorher
klaeren, ob das erlaubt ist.

## Laufzeit

30 min EASI (2104 Schlaege), ein Durchlauf ueber Laden, Schlaege, VCG-Tabelle, Atmung und Kanalvergleich (Linux, 4 Kerne):

| Stand | Schlaege | VCG-Tabelle | gesamt |
|---|---|---|---|
| App 0.1.0, vcgsuite 0.4.0 | 44,8 s | 52,7 s | 100 s |
| diese App, vcgsuite 0.4.0 | 46,7 s | 46,2 s | 96 s |
| diese App, vcgsuite-Branch `tempo` (0.5.0) | 0,7 s | 10,2 s | 12,8 s |
| dazu Rust-Kern `vcgcore` | 0,4 s | 0,6 s | 3,0 s |

Neues Analysefenster: rund 400 ms -> 25 ms (EDR und Scalogramm bleiben gespeichert, `session.edr_and_scalogram`). Die Zahlen sind
gleich: umgeschriebene Schleifen bis auf Rundung (1e-13), Rust-Kern gegen Python 1e-11 (relativ zum groessten Wert der Spalte).

## Lange Aufnahmen (24-Stunden-EKG)

Ab 2 h Dauer rechnet die App EASI- und 12-Kanal-Aufnahmen blockweise (`core/long_recording.py`, braucht vcgsuite ab 0.5.0): Im Speicher bleiben die
Tabellen je Schlag, Signalausschnitte fuer die Plots werden bei Bedarf gerechnet (hoechstens 60 min auf einmal). Echtes 24-h-EASI-EKG
(Long-Term ST Database s30801, 23,8 h, 95 231 Schlaege; Linux, 4 Kerne, mit Rust-Kern): 79 s bis zu allen Tabellen, danach neues
Analysefenster 0,2 s (das erste 5 s), Sprung an eine andere Stelle im Signal 1 s, Export 26 s; hoechstens 2,4 GB. Dieselben Schlaege, Marken und
Kennzahlen wie am Stueck; nur ZapLine und das Auffuellen fehlender Grundlinien am Blockrand haengen vom Block ab. SampEn entfaellt ueber
20 000 Schlaegen, der Kanalvergleich rechnet in groesseren Schritten.

## Bekannte Fallen

- **Staerkste RR-Schwingung ist nicht immer Atmung.** Bei hoher Herzfrequenz ist die RSA schwach; dann praegen
  Blutdruckwellen (~0,1 Hz, Mayer-Wellen) die RR-Abstaende. Einkanal-Aufnahme bei Belastung (~120/min): RR-Gipfel bei
  6/min, RR und QRS-Amplitude aber gemeinsam bei 22-26/min (in allen 60-s-Fenstern gekoppelt). Der RR-Kanal allein meldete
  6,5/min. Deshalb die Kopplungsanalyse und der Hinweis im Atmungsbereich. Der Ridge der QRS-Amplitude sprang bei so einem
  verrauschten Signal (Median 21/min, Mittelfeld 16-24/min); seit dem Atemband nach HF (Abschnitt oben) liegt er bei
  23,4/min (22,5-24,1). Der RR-Kanal bleibt bei hoher HF ungeeignet: das Band schiebt ihn von der Blutdruckwelle weg
  (~17/min), trifft die Atmung aber nicht, weil RR sie kaum enthaelt.
- **R-Zacken bei hoher Herzfrequenz.** `vcgsuite.detect_r_peaks` setzt die Schwelle auf das 95. Perzentil der Huellkurve. Bei
  ~120/min nimmt das QRS so viel Zeit ein, dass viele Schlaege darunter bleiben (Einkanal-Aufnahme: 44 % RR-Ausreisser). Der
  Einkanal-Weg nutzt deshalb 30 % des 98. Perzentils (0,8 % Ausreisser). Ob EASI-Aufnahmen bei so hoher Herzfrequenz
  dasselbe Problem haben, ist ungeprueft.
- **Visibility Graph und Polaritaet.** FastNVG/FastWHVG suchen nur nach oben gerichtete Spitzen. Bei negativem QRS
  (synthetisch) fanden beide ohne Vorzeichenwechsel 0 % der Schlaege an der richtigen Stelle. Die App dreht das Signal
  deshalb vorher auf die ueberwiegende Polaritaet, wie bei der Huelle. Belastungs-Aufnahme (19 min, ~120/min): FastNVG 2295
  Schlaege mit 1,4 % RR-Ausreissern, Huelle 2302 mit 0,8 %, FastWHVG 2293. 2291 Schlaege finden beide; uneins sind sie an
  rund 20 Stellen, jeder findet ein paar Schlaege, die der andere uebersieht. Besser ist der VG-Detektor dort also nicht,
  aber gleichwertig.
- **Artefakterkennung und langsame Atmung (Verfahren gewechselt).** Das alte Verfahren (Mahalanobis, weiter
  waehlbar) markiert bei 6-8/min echte RSA-Maxima: auf der Aufnahme mit 6-16/min 11 von 15 Treffern in den ersten
  100 s. Ein Punktmodell (Sinus + Oberwellen) hilft nicht -- dort springt der RR in einem Schlag um ~500 ms und die
  Sprungposition schwankt um einen Schlag gegen die Atemphase (13 Fehlalarme, laut Test sogar mehr als vorher).
  Standard ist jetzt der **Atemphasen-Vergleich**: ein Schlag ist nur Artefakt, wenn er ausserhalb der Spanne liegt,
  die die Nachbarzyklen bei gleicher Atemphase (+-1,5 Schlaege) zeigen; Atemfrequenz aus dem EDR (`Rpeak_r`). Auf der
  Aufnahme: 4 Treffer (erster Schlag, Seufzer bei 181 s, ein Schlag bei 388 s), in den ersten 100 s nichts Echtes.
  Grenze: ein Artefakt genau auf der Sprungphase einer starken RSA ist von RSA nicht zu unterscheiden. Serien
  > `max_run` (3) Schlaege gelten als Physiologie. Korrektur im Bereich R-Zacken per Klick auf einen Schlag
  (markieren/freigeben); manuelle Eingriffe bleiben, solange die Schlaege dieselben sind, und werden je Aufnahme
  gespeichert. „An Markierungen anpassen“ stellt die Parameter auf die Klicks ein (Abschnitt „Artefakte von Hand
  korrigieren“).
- **VCG-Kennzahlen.** `theta_QT_deg` ist der raeumliche QRS-T-Winkel aus den Flaechenvektoren (kein
  SVD-Vorzeichenproblem). `theta_P_QRS`/`theta_P_T` nutzen SVD-Achsen (Vorzeichen beliebig) und `QTc_Bazett` erzeugt bei
  Atmung Scheinmodulation: im Bereich VCG-Kennzahlen mit Warnzeichen und Tooltip markiert. Amplituden sind unkalibrierte CardioSecur-
  Einheiten (a.u.).
- **Zwei Signale seit vcgsuite 0.2.0 (Stand 2026-12-09).** `load_and_process` liefert ein **Annotationssignal** (`X/Y/Z`,
  Hochpass fest 1,5 Hz / 201 Taps: R-Zacken, Wellengrenzen, EDR/Atmung, HRV -- unveraendert gegenueber 0.1.0) und ein
  **Geometriesignal** (`Xg/Yg/Zg`, Hochpass aus den Einstellungen, Standard 0,5 Hz mit 4-s-Kern). Alle VCG-Kennzahlen, die
  Grundlinie D, die 3D-Schleife und die globalen Wellengrenzen rechnen auf dem Geometriesignal (`core/vcg.geometry_frame`
  bzw. `geo_xyz`). Begruendung der Bibliothek: Winkel, Flaechen und Grundlinien gehoeren auf 0,5 Hz, die Annotation bleibt
  bei 1,5 Hz, weil der T-Beginn bei 0,5 Hz an LUDB nicht nichtunterlegen war. Die Hochpass-Einstellung der App wirkt deshalb
  nur noch auf die Geometrie (Einkanal: fest 1,5 Hz, es gibt keine Geometrie). Empfehlung der Bibliothek: fuer die QT-Zeit
  die globale Grenze T3 (`QT_t3`; `t_T_off` liegt an LUDB im Mittel ~100 ms zu spaet), fuer den QRS-T-Winkel `theta_QT_D`
  (in der App `theta_QT_bc`). Presets im
  alten Schema 1 mit dem alten Standard 1,5 Hz / 201 werden beim Laden auf 0,5 Hz / automatisch umgestellt, andere Werte
  bleiben (`core/settings._migrate_v1`).
- **Grundlinie D (seit vcgsuite 0.2.0, ersetzt die TP-Grundlinie).** Alle grundlinienbezogenen Groessen (Spitzenvektoren,
  `theta_QT_peak`, `theta_P_*_peak`, `theta_QT_bc`, `VG_norm`, `*_peak_amp`, `VM_st*`, `VD_*`, 3D-Pfeile) beziehen sich auf
  `vcgsuite.features.loop.baseline.baseline_d`: Mittel des flachsten 35-ms-Fensters (kleinste 3D-Weglaenge) zwischen
  vorigem `T_off` + 30 ms und 60 ms vor der P-Spitze (Art 2), Rueckfall 40-75 ms nach dem vorigen `T_off` (Art 1). Grund: an
  LUDB lag die alte TP-Grundlinie (40...5 ms vor `P_on`) zu 79 % in der P-Welle, weil `P_on` der Bibliothek im Median 53 ms zu
  spaet liegt; D ist zu 92 % frei davon. Fehlt D (kein `T_off` davor, kein ruhiges Stueck vor dem QRS), gilt wie bisher der
  Median der Nachbarschlaege (+-30 s, mindestens 3), sonst **kein Wert**. Export: `baseline_src` (0 eigene, 1 aufgefuellt,
  leer keine), `baseline_kind` (2 flachstes Fenster, 1 Rueckfall). Mit eigenem D-Fenster ist `theta_QT_bc` identisch mit
  `theta_QT_D` der Bibliothek (Test). Synthetisch (10 min): 700 von 701 Schlaegen mit eigenem D, 98 % Art 2.
  *Vorgeschichte:* Die TP-Grundlinie (2026-10-06) hatte die noch fruehere Grundlinie 20 ms vor `Q_on` abgeloest (P-Auslauf
  im Fenster, Winkel 16-25 statt 38-52 Grad; eigene Auswertung an einem Atemdatensatz). Zahlen aus dem
  Atemdatensatz in diesem Abschnitt beziehen sich auf die TP-Grundlinie und sind mit D neu zu pruefen.
- **Neue VCG-Kennzahlen aus vcgsuite 0.2.0** (Bereich VCG-Kennzahlen, Definition per Mouseover):
  - QRS: `VM_init40_mag`/`VM_term40_mag` (Auslenkung in den ersten/letzten 40 ms), `VD_qpk_az`/`VD_qpk_el` (Richtung des
    QRS-Spitzenvektors). T: `VD_tpk_az`/`VD_tpk_el`, `VM_st0_mag`/`VM_st80_mag` (ST-Vektor am J-Punkt und J+80 ms).
    Winkel: `VM_dihedral` (QRS- gegen T-Schleifenebene, <= 90 Grad).
  - Azimut `atan2(Y, X)` springt bei +-180 Grad: als eingeschraenkt markiert (⚠).
  - Intervalle aus den **globalen Wellengrenzen** (`add_global_boundaries`, rotationsinvariant, auf dem Geometriesignal):
    `QRS_dur_q3`, `QT_t3`, `PQ_m3`, `P_dur_m3`, dazu `VD_qrs_dur_sp_ms` (Raumgeschwindigkeit > 15 % des Maximums). An
    LUDB gewaehlt; Uebertrag auf EASI nicht geprueft. Q3 hat bei ~2,5 % der Schlaege keinen Wert, M3 ist in vcgsuite
    nur eine Option.
  - Der Export (VCG-Tabelle) enthaelt zusaetzlich `theta_QT_D`, die Zeitpunkte `t_*_q3/t3/m3` und alle `VM_*`/`VD_*`-Spalten
    (~200).
  - Laufzeit: bis vcgsuite 0.3.0 suchten Annotation und Merkmale je Schlag ueber das ganze Signal (quadratisch in der
    Dauer); die App rechnete die Merkmale deshalb in Bloecken. Seit vcgsuite 0.4.0 ist die Laufzeit linear (Zahlen
    bitgleich), die App rechnet am Stueck und die Exportspalten sind genau die Bibliothekswerte (Test). Bekannt und in
    vcgsuite dokumentiert: Fenster genau auf einer halben Abtastung (250 Hz: 10/30/50 ms in `VM_init30_mag`,
    `VD_term10/30/50_*`, `VD_term_speed_ratio`) rundet vcgsuite `round(ms / dt)` mit `dt = median(diff(Time))`; ob 7
    oder 8 Abtastwerte, entscheidet dort das Gleitkommarauschen der Zeitachse. Angezeigte Kennzahlen betrifft das nicht.
- **HRV nur aus RR-Intervallen.** Alle HRV-Kennwerte (Zeit, Frequenz, Poincare, ANS) kommen ausschliesslich aus `RR_interval`
  (nach Artefaktbehandlung). EDR-Kanaele und -Filter bestimmen nur die Atemfrequenz (Atemband-Leistung); per Test abgesichert.
- **QRS-/T-Vektoren: mittlerer Vektor vs. Spitzenvektor.** `theta_QT_deg` (Bibliothek, Grundlage des Atemprojekts, bleibt
  unveraendert) ist der Winkel zwischen den *mittleren* Vektoren ∫(X,Y,Z)dt ueber QRS bzw. T, gerechnet ab dem Hochpass-Nullpunkt:
  Gewichtung = Amplitude x Zeit bei gleichmaessiger Abtastung -- Punkte nahe dem Ursprung zaehlen kaum (auf einer Aufnahme: 13 % der
  QRS-Punkte haben < 10 % der Maximalamplitude, tragen aber nur 7 % des Integrals), die Punktdichte entlang der Schleife spielt keine
  Rolle. Literatur: Spitzen- und mittlerer QRS-T-Winkel sind etabliert, aehnlich aber nicht austauschbar (komplementaer); Normalwerte des
  mittleren Winkels 35-51 Grad (echte Frank-Ableitungen), 66-81 (Dower-Rekonstruktion), 44-65 (Kors). Im Atemdatensatz weicht der mittlere
  Vektor im Median ~11-13 Grad vom Spitzenvektor ab (Kruemmung der QRS-Schleife, `QRS_mean_peak_dev`). 3D-Plot: Pfeile fuer P, QRS und T
  (gleich lang, nur Richtung) mit den Winkeln P-QRS, QRS-T, P-T; Vektortyp waehlbar (Spitzen, mittlere ab Grundlinie, mittlere ohne
  Grundlinie, Spitzen + mittlere), Standard = Spitzenvektoren. Ohne Grundlinie werden nur die Vektoren "ohne Grundlinie" gezeichnet,
  die Schleife bleibt sichtbar. Die SVD-Groessen (Achsen, Rundheit, Planaritaet) der Bibliothek gewichten jeden Punkt gleich.
- **3D-Vektorschleife** braucht WebGL (die 1D-Plots nicht); ohne WebGL zeigt die App einen Hinweis statt einer leeren
  Flaeche.
- **Heartmovement (`Rpeak_ca`) bei R-Vektor nahe −X.** `θ = atan2(Y, X)` springt dort mit der Atmung zwischen +180 und
  −180 Grad; `|φ + iθ|` ist fuer beide gleich, das Heartmovement faltet sich und schwingt mit der **doppelten** Atemfrequenz
  (synthetisch: 12,1/min statt 6,0/min; RR und `Rpeak_r` richtig). Die Bibliotheksgroesse bleibt unveraendert. Die App
  erkennt den Sprung (`core.heartvector.theta_wraps`: > 180 Grad zwischen zwei Schlaegen), zeigt im Herzvektor-Bereich und
  bei „Nur Rotation“ (`Rpeak_ca`) einen Hinweis, laesst die Rotation in der Kombination weg und nutzt im komplexen
  Zeiger ein stetig fortgesetztes θ (Anzeige und Faerbung).
  Testfall: `tests/synth.py:write_easi_rot(..., r_target=(-0.97, 0, -0.24))`.
- `vcgsuite.utils.parse_subject_id` liefert fuer fremde Dateinamen falsche IDs - die App
  verwendet deshalb den Dateinamen.
- Zu kurze Zeitfenster (< 5 s) brechen im Filter (`filtfilt` padlen) - werden vorab abgefangen.
- **`vcgsuite.hrv.helpers.compute_rsa_hf_power`** kommentiert „ln(ms^2)", rechnet aber auf RR in
  Sekunden (Ergebnis ln(s^2)). Die App nutzt sie nicht; vor einer Verwendung Einheit pruefen.
- **EDR-Ridge nur im Atemband.** Die Bibliothek sucht den CWT-Ridge ueber 0.01-0.5 Hz; auf Rauschen
  landet er dann im LF-Drift. `EdrSettings.ridge_fmin/ridge_fmax` (Standard 0.05-0.5 Hz) begrenzen das; mit dem Atemband
  nach HF (Standard) kommt das weiche HF-Gewicht dazu, und das Band reicht bei hoher HF ueber 0,5 Hz hinaus. Der
  Vergleichstest mit der Bibliothek (`tests/test_edr.py`) schaltet es deshalb ab.
- **Filter vs. Atemrate.** Hochpass 0.15 Hz auf `RR_derived` daempft 6/min um ~10 dB.
  `check_filter_vs_rates` liefert dafuer die Warnung fuers GUI.
- **HRV-Baender bei Atemsweep.** Standardbaender (LF 0.04-0.15, HF 0.15-0.40 Hz) passen nicht zu
  Atmung von 6-16/min: bei 6/min liegt die RSA im LF-Band, in Uebergangsfenstern streut sie ueber die
  Bandgrenze. `window_hrv(..., f_resp=...)` liefert deshalb zusaetzlich die Leistung im Band um die
  tatsaechliche Atemfrequenz; LF/HF dann nicht als Balance lesen (Hinweis steht im Ergebnis).
- **Fensterlaenge und Frequenzmasse:** Berechnet wird HF ab 30 s, LF ab 60 s, VLF ab 3 min (darunter loest das Fenster das
  Band nicht auf). Unter der Task-Force-Empfehlung (HF 1 min, LF 2 min, VLF 5 min) steht im Ergebnis „eingeschraenkt
  belastbar“. Im 60-s-Standardfenster gibt es HF voll, LF eingeschraenkt, kein VLF; Gesamtleistung dann LF + HF.
- **Stress-Index** ist die log-skalierte Bibliotheksvariante, nicht der Kubios-SI.
- **Protokoll-Onset aus den Daten ist unscharf und zirkulaer.** `estimate_onset` nutzt die gemessene
  Ridge, um den Beginn des Soll-Protokolls zu finden. Auf der Aufnahme mit 6-16/min ergibt das 11 s,
  plausibel zwischen 4 und 19 s. Der Median-Fehler waere ueber 5-20 s flach (daher der begrenzte
  Mittelwert). Fuer die Aussage „folgt die Atmung dem Soll?" ist ein Onset aus dem Protokoll-Log oder
  einem unabhaengigen Signal vorzuziehen.
- Protokoll-CSV: `from_csv(pfad)` (Datei) und `from_csv_text(text)`; Spalten siehe `core/protocol.py`.
  Dezimalkomma wird bei `;`-getrennten Dateien akzeptiert.
- **PNG-Export:** Plotly 7 braucht `kaleido>=1` und damit installiertes Google Chrome. Auf dem
  Zielrechner der `.app` nicht voraussetzen -> dort ueber Qt-WebEngine exportieren (GUI-Phase).
  HTML-Export (`plots.export.to_html`) ist eigenstaendig und funktioniert offline.
- **Ridge am Rand.** Zwei Regeln gegen Scheinbefunde: CWT-Ridge wird in den ersten/letzten
  `ridge_edge_s` (20 s) verworfen (Randeffekt), und im gleitenden Spektrum zaehlt ein Maximum am
  Rand des Suchbands (0.07 Hz) nicht als Atemfrequenz. Restliche RR-Punkte bei ~5/min nach dem
  Verschwinden der RSA sind Drift im Atemband; die Schmalband-Amplitude (Panel d) zeigt dort den Rauschboden.
- **Theme-Dateien:** JSON mit optionalem `"base"`, unbekannte Felder und ungueltige Farben werden
  abgelehnt (`ThemeError`).
- **GUI: Plotly-Seiten scrollen nicht** (`overflow:hidden`, Mausrad zoomt), damit Zoomen/Verschieben im Plot nicht von
  Scrollbalken gestoert wird.
- **GUI: Plots fuellen die Flaeche.** `PlotView` schreibt die Seite als Datei (setHtml ist auf 2 MB
  begrenzt) und laesst die Hoehe offen; bei kleinen Fenstern wird das Dashboard eng.
- **GUI: eine Seite je Plot** (`plots/page.py`, `gui/plotview.py`). Die Seite wird einmal geladen, danach kommen Figuren per
  `runJavaScript` (`ecgPlot.show`). `loading` endet mit der Rueckmeldung `drawn` der Seite, nicht mit `loadFinished`; bei schnellen
  Folgen zaehlt nur die letzte Figur; ohne Antwort (20 s) oder nach einem Fehler wird einmal neu geladen. Neue Figuren beginnen
  ohne Zoom und mit ihrer eigenen Kamera, wie beim frueheren Neuladen.
- **`Plotly.react` nur bei gleichem Aufbau.** Bei anderen Achsen bleiben alte Hintergrundflaechen ueber den Kurven stehen, bei
  geaenderten 3D-Beschriftungen stimmt die Schriftgroesse nicht (plotly.js 4.1, per Bildvergleich gefunden). Die Seite baut dann neu auf
  (`shape` in `plots/page.py`) und gibt den alten WebGL-Kontext frei (eine Seite hat nur etwa 16).
- **Ausduennen** (`plots/thin.py`). Neue Zeitplots mit `add_line`/`add_points`/`add_heat` statt `fig.add_trace` anlegen: die Figur
  enthaelt nur Bildschirmaufloesung, beim Hineinzoomen holt `PlotView` die vollen Daten des Ausschnitts nach (Hinweis unten rechts,
  solange Schlaege fehlen). `fig.data` ist deshalb keine Quelle fuer Zahlen; ein HTML-Export langer Aufnahmen enthaelt die Uebersicht
  ohne Nachladen. Heatmaps brauchen ein gleichmaessiges Raster (sonst zeichnet Plotly Zelle fuer Zelle), und Ereignisse belegen
  mindestens zwei Spalten, weil Browser beim Verkleinern Spalten weglassen.
- **GUI: PNG-Export** versucht zuerst kaleido (scharf, braucht Chrome) und faellt sonst auf ein
  Bildschirmfoto des sichtbaren Plots zurueck.
- **HRV mit einzelnem Ausreisser.** Ein einzelner langer RR (Seufzer) im Fenster blaeht SDNN/RMSSD/SD1/SD2
  und das Poincare-Diagramm auf. Abhilfe: Artefakte erkennen + „aus HRV ausschliessen“ (Standard aus).
- **Noch nicht in der GUI:** englische Oberflaeche (nur `de.json`).
- **Design (Qt-Stylesheet).** Grundstil ist `Fusion` auf allen Plattformen (einheitlich und vollstaendig per QSS gestaltbar); native
  macOS-Steuerelemente entfallen dadurch. QSS kennt keine Uebergaenge und keine Schatten: Hover wechselt sofort, Fokus = Rand in
  Akzentfarbe. Pfeil der Auswahlfelder und Haekchen sind kleine SVGs in einem Temp-Ordner (QSS braucht Dateipfade).
- **Bereiche zeichnen nur, wenn sichtbar** (`gui/base.LazyTab`). Aenderungen (Fenster, Theme, Artefakte) werden vorgemerkt und beim
  Einblenden gezeichnet; sichtbare Bereiche zeichnen entprellt (120 ms) einmal je Aenderung. Vorher zeichneten alle Bereiche bei jedem
  Fensterwechsel neu (30-min-Aufnahme: 1-2 s Blockade). Folge: Ein nie eingeblendeter Bereich hat keinen Plot -- der Export frischt
  deshalb vor dem Speichern auf (`ensure_fresh`) und wartet auf Hintergrundarbeit (`busy`, Herzvektor) bzw. das Laden der Seite.
- **Einstellungen der App** (letzter Ordner, zuletzt geoeffnete Dateien, Fenster, Farbschema, Bereich, Einstellungsleiste) liegen als
  INI-Datei im Benutzerordner (`QSettings` IniFormat, `gui.main_window.app_settings`); GUI-Tests lenken den Ort per `QSettings.setPath`
  in einen Temp-Ordner um und leeren ihn je Test. Ein Preset ueberschreibt das gemerkte Farbschema.
- **App-Symbol** `src/ecg_breathing_app/assets/icon.png` wird von `packaging/make_icon.py` erzeugt („Atemfaecher“: QRS-Schleifen, die mit der Atmung kippen, P und T am
  juengsten Schlag; `--hintergrund nacht|hell|blau|graphit`, `--pt farbig|ton`);
  PyInstaller wandelt es mit Pillow in `.icns`/`.ico`.
- **Windows: Konsolen-Kodierung.** `vcgsuite` druckt Fortschritt mit Sonderzeichen („→“, „✅“). Ist stdout umgeleitet (Pipe, Datei,
  CI), nutzt Windows cp1252, und `print` bricht die Verarbeitung mit `UnicodeEncodeError` ab („Verarbeitung fehlgeschlagen: 'charmap'
  codec ...“) -- gefunden im Selbsttest des Windows-Builds. `core.console.safe_console()` (beim App-Start aufgerufen) ersetzt nicht
  darstellbare Zeichen statt abzubrechen; Skripte, die `core` unter Windows nutzen, sollten es ebenfalls aufrufen.
- **Windows.** Code ist plattformneutral (pathlib, keine festen Pfadtrenner; Schrift ueber `gui/style.system_font`), macOS-Spezifisches
  (`fix_webengine_framework.py`, `codesign`, `ditto`, `.app`-Bundle) laeuft nur auf macOS. Der Windows-Build und sein Selbsttest laufen
  in GitHub Actions (offscreen); Aussehen und Bedienung unter Windows sind nicht von Hand geprueft.
- **PyInstaller + PySide6 6.11:** Das Wheel legt `Helpers/` und `Resources/` des WebEngine-Frameworks oben ab,
  PyInstaller verschiebt sie nach `Versions/Resources` -> `QtWebEngineProcess` wird nicht gefunden (SIGABRT beim
  Start). `fix_webengine_framework.py` behebt das, danach muss neu signiert werden. Vor einem Versionssprung
  von PySide6/PyInstaller den Selbsttest laufen lassen.
- Fehlende dynamische Imports im Bundle (`array_api_compat.numpy.fft` aus `pyriemann`) -> im `.spec`
  ueber `collect_submodules` fuer `array_api_compat`, `pyriemann`, `meegkit` abgedeckt.
- **Herzvektor: Einheiten und Formeln.** θ = atan2(Y, X), φ = arccos(Z / r) am naechsten Abtastwert zu `t_R_peak+`, Heartmovement =
  |φ + iθ| -- dieselbe Formel wie `vcgsuite.compute_beat_rotation`, per Test identisch mit `Rpeak_ca` (Bogenmass; angezeigt in Grad) und
  |R| mit `Rpeak_r` (a.u.). θ springt bei ±180° (R-Vektor nahe −X); Heartmovement nutzt wie die Bibliothek den ungefalteten Wert, der
  Zeiger zeigt dann einen Sprung. RR, |R| und Heartmovement im Panel sind **roh** (vor Artefaktkorrektur), RR = Abstand zur vorigen
  erkannten R-Zacke. Gipfel/Taeler im komplexen Zeiger (`find_peaks`, Prominenz >= 1 SD) dienen nur der Einfaerbung; Mindestabstand
  60 % eines Atemzugs aus der EDR-Atemfrequenz des Fensters, ohne Atemfrequenz 6 Schlaege wie in der Praesentation (passt zu 6/min,
  bei schneller Atmung zu grob).
- **Herzvektor: Animation.** Die Wiedergabe laeuft als JavaScript in der Plotseite (`setInterval`, nicht `requestAnimationFrame`, das in
  verdeckten Fenstern pausiert); jeder Schritt uebernimmt die aktuelle Kamera (frei drehbar). Neu berechnen (Fenster, Theme, Ansicht)
  laedt die Seite neu und stoppt die Wiedergabe. **HTML-Export** (`plots.export.to_html`) nimmt das Skript mit (`post_script`); ohne die
  App erscheinen eigene Knoepfe in der Seite. PNG-Export zeigt nur das aktuelle Bild.
- **Herzvektor: Kugelansicht.** Die Kamera „aus dem Kugelmittelpunkt“ ist in normierten Szenenkoordinaten gesetzt (wie in der
  Praesentation, `aspectmode="data"`). Bei sehr kleiner Auslenkung (< 1°) wirkt die Kugelkappe flach; die Ringe passen sich an
  (hoechstens 10 Ringe bis zur groessten Abweichung).
- **Projektion 12-Kanal.** Die Projektion ist die Rekonstruktion der Ableitung aus dem VCG (Dipolnaeherung ueber `pinv`); sie weicht
  von der gemessenen Ableitung ab (grau dahinter). Bei EASI sind Projektion und gemessene Ableitung identisch.
- **Synthetische Testdaten mit Herzdrehung.** `tests/synth.py:write_easi_rot` erzeugt eine EASI-Datei, deren Herzschleife mit 0,1 Hz um
  ±8° kippt (ueber die inverse EASI-Matrix der Bibliothek); die einfachen Testdateien haben fast kollineare Kanaele (flache Schleife).
- **Mausauswahl und WebGL.** `Scattergl`-Plots bleiben ohne WebGL (Remote-Desktop, VM, `--disable-gpu`) leer und
  lassen sich nicht auswaehlen. 2D-Plots sind deshalb immer SVG; lange Bereiche duennt `plots/thin.py` aus.
  Mausauswahl ist per echter Mausbewegung (QTest) getestet.

## Lizenz

MIT, siehe [`LICENSE`](LICENSE). Das optionale Paket `vg-beat-detectors` (Extra `vg`, R-Zacken fuer Einkanal-EKG) steht unter GPLv3
und ist nicht in den fertigen App-Builds enthalten.
