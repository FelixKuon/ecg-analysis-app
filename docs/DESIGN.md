# Designsystem (Oberfläche und Plots)

Leitbild: „als würde Apple eine HRV-App bauen“. Weiß als Grundfläche, viel Weißraum, ruhige Systemschrift, matte Flächen ohne
Verlauf, abgerundete Ecken, eine Akzentfarbe, klare Hierarchie; die wichtigsten Kennwerte zuerst.

Umsetzung: Tokens und Stylesheet in `src/ecg_breathing_app/themes/ui.py` (ohne Qt), angewendet in `gui/style.py`;
Plotfarben im Theme `standard` (`themes/__init__.py`). Hell/dunkel folgt dem gewählten Plot-Theme (`tokens_for`).

## Herkunft

Erzeugt mit dem Skill [ui-ux-pro-max](https://github.com/nextlevelbuilder/ui-ux-pro-max-skill) (MIT), Skript
`src/ui-ux-pro-max/scripts/search.py`, außerhalb des Repos ausgeführt:

```bash
python3 search.py "health analytics desktop app minimal light clinical" --design-system --variance 2 --motion 2 --density 6
python3 search.py "medical data dashboard analytics" --design-system --variance 2 --density 7
python3 search.py "healthcare medical clinical" --domain color
python3 search.py "<Thema>" --domain ux      # Navigation, Zielgröße, Kontrast, Fokus
python3 search.py "time series trend multiple" --domain chart
```

| Ergebnis des Skills | übernommen? |
|---|---|
| Stil **Minimalism & Swiss Style** (clean, spacious, functional, white space, high contrast, sans-serif, grid-based; „Best for: dashboards, professional tools“, hell und dunkel) | **ja**, Grundlage |
| Farbpaletten (Lavendel/Grün bzw. Navy/Bernstein, Cyan „Healthcare“) | **nein** – widerspricht „Weiß als Primärfarbe, Apple-artig“; stattdessen Apple-nahe Neutraltöne + ein Blau (eigene Wahl, nicht aus der Datenbank) |
| Schriften Lora/Raleway (Google Fonts) | **nein** – Vorgabe ist die Systemschrift (SF Pro / Segoe UI Variable), keine Webfonts |
| Muster „Hero + Testimonials“, „Enterprise Gateway“ | **nein** – Landingpage-Muster, keine Desktop-App |
| UX: Kontrast ≥ 4,5:1, sichtbarer Fokus, Tab-Reihenfolge = visuelle Reihenfolge, Zielgröße ≥ 24 px (Desktop) | **ja** |
| Diagramm „Trend over time“: Linien, mehrere Serien mit unterschiedlicher Farbe **und** Linienart, nicht nur Farbe | **ja** (Theme `druck`: Linienmuster) |
| Anti-Patterns: grelle Neonfarben, zu viel Bewegung, Emoji als Symbole | **ja**, vermieden |

Plotfarben zusätzlich mit dem dataviz-Validator geprüft (Farbfehlsicht ΔE ≥ 8, Normalsicht ΔE ≥ 15, Kontrast auf Weiß).

## Tokens (hell / dunkel)

| Rolle | hell | dunkel | Verwendung |
|---|---|---|---|
| window | `#ffffff` | Plotfläche des Themes (`#0f0f11`) | Inhaltsfläche |
| sidebar | `#f5f5f7` | `#17171a` | Seitenleiste, Einstellungsleiste |
| card | `#f5f5f7` | `#1c1c1f` | Kennwert-Kacheln, Definition |
| raised | `#ffffff` | `#232327` | Buttons, Felder, Gruppen |
| text | `#1d1d1f` (16,8:1) | `#f5f5f7` | Haupttext |
| text_secondary | `#6e6e73` (5,1:1) | `#a1a1a6` | Untertitel, Hinweise, Einheiten |
| separator / border | `#e5e5ea` / `#d2d2d7` | `#2a2a2e` / `#3a3a3f` | Haarlinien / Ränder von Steuerelementen |
| accent | `#0071e3` (4,7:1) | `#0a84ff` | Fokus, Auswahl, Schieberegler |
| accent_fill + on_accent | `#0071e3` + weiß (4,7:1) | `#0a6fd6` + weiß (4,9:1) | Hauptbutton („Datei öffnen“, „Neu berechnen“, „Abspielen“) |
| warning / success / error | `#a05a00` / `#1b7f3b` / `#c4001a` | `#ffb340` / `#30d158` / `#ff6961` | Statustext, nie allein Farbe |

Form: Steuerelemente 8 px Radius, Karten 12 px, Gruppen 10 px; 1-px-Haarlinien statt Schatten; Abstände 8/12/16/24 px.

## Typografie

Systemschrift: macOS `QFontDatabase.systemFont` (SF Pro), Windows „Segoe UI Variable Text“ → „Segoe UI“, Linux Qt-Standard.
Plots und Meldungsseiten: `-apple-system, BlinkMacSystemFont, "SF Pro Text", "Segoe UI Variable Text", "Segoe UI", system-ui, …`.
Hierarchie: Seitentitel 26 px fett, Kennwert 24 px halbfett, Text 13 px, Beschriftungen 12 px sekundär.

## Aufbau

- **Seitenleiste** statt Tabs, gegliedert nach Aufgabe: *Signal prüfen* (Signal und 3D, R-Zacken) vor *Analyse* (Atmung, HRV,
  Herzvektor, VCG-Kennzahlen) vor *Ausgabe* (Export) -- erst prüfen, dann auswerten (Rückmeldung 2026-12). Start auf dem
  ersten Eintrag, danach auf dem zuletzt geöffneten Bereich.
- **Kopfzeile:** Seitentitel, darunter Datei · Format · Dauer · Schläge; rechts Farbschema, Einstellungen (ein/aus), „Datei öffnen“.
- **Kennwerte zuerst:** Kacheln für Herzfrequenz, Atemfrequenz, RSA-Amplitude, RMSSD, SDNN, Schläge – immer des aktuellen
  Analysefensters, nur berechnete Werte („–“, wenn nicht berechenbar).
- **Analysefenster** als eigene Zeile unter den Kacheln (gilt für alle Analyseseiten).
- **Einstellungen** rechts als einklappbare Leiste (Zustand wird gemerkt); „Neu berechnen“ als Hauptbutton.
- **Segmented Controls** für gleichrangige Ansichten (Herzvektor: Zeitraffer | Kugel | Zeiger).
- **Steuerleisten über Plots einklappbar** (`widgets.Collapsible`, Knopf „▾ Titel“, Zustand je Bereich gemerkt); eingeklappt
  steht daneben eine Kurzfassung (z. B. Kanal · Filter · Ansicht). Ergebnisse und Warnungen bleiben immer sichtbar.
- **HRV wie Atmung:** Spektrum breit (3:2) neben Poincaré, darunter drei kompakte Tabellen (Zeit, Frequenz, Nichtlinear;
  ohne Kopfzeile und Scrollen), ANS-Balance als vierte Spalte mit PNS über SNS (gemeinsame z-Achse, Index im
  Teilplot-Titel), so breit wie eine Tabelle und einklappbar. Der Export behält PNS und SNS nebeneinander.
- **Formeln per Rechtsklick** (Doppelklick in Tabellen): nicht modales Fenster mit Formel, Berechnungsweg und den Werten
  des Fensters (`gui/formulas.py`).
- **Werte kopieren** (`gui/copying.py`): Rechtsklick auf einen Wert beginnt mit „Wert kopieren: 22.4“ und „Mit
  Bezeichnung kopieren: RMSSD: 22.4 ms“ (Vorschau im Menü), danach „⌘C kopiert …“ (Format als Auswahl mit Beispiel,
  Dezimalkomma), dann die Formeln. ⌘C auf gewählten Zeilen bzw. einer angeklickten Kachel (Fokusrahmen in Akzentfarbe)
  kopiert im eingestellten Format, Voreinstellung nur der Wert. Statuszeile bestätigt („Kopiert: …“).
- **Vorschlag statt Automatik:** „An Markierungen anpassen“ (R-Zacken) zeigt erst einen Vorschlag (geänderte Parameter,
  Treffer vorher → nachher, zusätzlich erkannte Schläge mit Zeit); „Übernehmen“ ist der Hauptbutton, „Verwerfen“ daneben.
- **Plot-Titel nur im Export:** In der Oberfläche keine Titelzeile (Fenster, N, Kanal stehen in Kacheln und Leisten);
  HTML/PNG-Export mit vollem Titel. Was sichtbar bleiben muss (Winkel, Methode, Hinweise), legt die Figur in
  `layout.meta["gui_title"]` (`gui/plotview.py`).

## Plots (Theme `standard`)

| Rolle | Farbe | Prüfung |
|---|---|---|
| RR / `RR_derived` | `#2a78d6` blau | Kanäle als Satz: CVD ΔE 8,4, Normalsicht 27, Kontrast ≥ 3:1 |
| \|R\| / `Rpeak_r` | `#199e70` grün | (wie in unseren Abbildungen: RR blau, R-Amplitude grün, Heartmovement orange) |
| Heartmovement / `Rpeak_ca` | `#eb6834` orange | |
| P / QRS / T | `#eb6834` / `#2a78d6` / `#199e70` | alle Paare (3D-Schleife zeigt alle drei): CVD ΔE 8,4, Normalsicht 21,6 |
| PQ / ST | `#a1a1a6` / `#7c7c80` | Strecken, neutral; bunte Kandidaten neben Blau fielen durch (Normalsicht < 15) |
| Serien (VCG-Zeitverlauf) | Referenzpalette des dataviz-Skills, feste Reihenfolge | angrenzende Paare bestanden; 3 helle Töne < 3:1 → Achsentitel benennen die Serie |
| Scalogramm | `Blues` (eine Farbe, hell → dunkel), Ridge orange | sequenziell statt Regenbogen |
| Analysefenster | Akzentblau 7 % Fläche, gepunktete Kante | |
| Gitter | `#ececf0` Haarlinie | zurückhaltend |

Das bisherige Aussehen (Jet-Scalogramm, alte Kanalfarben, Arial) bleibt als Theme **„Klassisch“** wählbar. `dunkel`,
`farbenblind`, `druck` behalten ihre Plotfarben; sie bekommen die Systemschrift, und bei `dunkel` wird die ganze Oberfläche dunkel.

## Grenzen (Qt-Stylesheet)

- Keine Übergangsanimationen (QSS kann keine `transition`); Hover/Pressed wechseln sofort.
- Kein Fokus-*Ring* außerhalb des Elements (kein `box-shadow`); Fokus = Rand in Akzentfarbe.
- Grundstil `Fusion` auf allen Plattformen (einheitlich, vollständig gestaltbar); native macOS-Steuerelemente entfallen dadurch.
- Aussehen auf macOS/Windows nicht in der Cloud geprüft (dort Linux, Offscreen-Rendering, DejaVu-Schrift).
