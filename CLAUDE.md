# CLAUDE.md

Desktop-App `ecg-breathing-app`. Spezifikation in `docs/SPEC.md` **zuerst lesen**, Designsystem in `docs/DESIGN.md`, Fallen im README („Bekannte Fallen“).

- Eigenstaendiges Projekt; nutzt `vcgsuite[viz,zapline]==0.4.0` (PyPI; VCG auf dem Geometriesignal `Xg/Yg/Zg`, Grundlinie D,
  Laufzeit linear), die Bibliothek wird hier nicht veraendert.
  Eigene Logik gehoert nach `src/ecg_breathing_app/core/`.
- Schichten strikt: `core`, `plots`, `themes` und `headless` importieren **kein** Qt. Nur `gui` darf PySide6.
- **Signal nie direkt aus `res.df_analysis`** lesen (bei langen Aufnahmen `None`), sondern `res.signal_between(t0, t1)`, `res.signal_columns`,
  `res.signal_span`; Wellenabschnitte mit `core.loading.sample_range`.
- `headless/` (Kommandozeile, MCP-Server): kein Qt, rechnet nur ueber `core`; Antworten nie mit Dateinamen, Pfaden oder Rohsignal
  (Tests in `tests/test_headless.py`), nichts auf stdout drucken.
- Alle Oberflaechentexte ueber `i18n.tr("schluessel")`, nie Klartext im GUI-Code.
- Venv: `.venv` (Python 3.10). Tests: `.venv/bin/python -m pytest` (GUI-Tests offscreen, `QT_QPA_PLATFORM=offscreen`).
- Keine Messdaten ins Repo (personenbezogen). Tests nutzen `tests/synth.py`;
  echte Dateien nur lokal ueber `ECG_APP_REAL_FILE`.
- Commits direkt auf `main`, deutsch, ASCII-Umschrift (ae/oe/ue).

## Konventionen im Code (Stand 2026-11)

- **Bereiche (gui):** erben von `gui/base.LazyTab`. Zustandssignale an `request_refresh` haengen, nicht an `refresh`
  (unsichtbare Bereiche zeichnen nicht, sondern beim Einblenden). `refresh()` beginnt mit `self._dirty = False`.
  Schwere Rechenarbeit im Thread-Pool ueber `state.run_job(kind, fn, on_done, on_fail)`.
- **Design:** keine Farben im GUI-Code. Rollen per `objectName` (`primary`, `secondary`, `warning`, `card`, ...); Tokens und
  Stylesheet in `themes/ui.py` (hell/dunkel folgt dem Plot-Theme). Steuerleisten mit `widgets.FlowLayout` (brechen um).
- **Plot-Farben** nur aus dem `Theme`. Neue Kategoriefarben mit dem dataviz-Validator pruefen (siehe `docs/DESIGN.md`).
- **Animationen:** Daten in `layout.meta["anim"]`, JavaScript in `plots/anim.py` (`setInterval`, Kamera mitnehmen),
  Steuerung aus Qt ueber `window.ecgAnim` (`PlotView.run_js`). HTML-Export nimmt das Skript mit.
- **Kennwerte:** Tabellen und Kacheln mit Werten bekommen Kopieren (`gui/copying`: `CopyShortcut` fuer ⌘C,
  `add_copy_actions` bzw. `formula_menu(..., copy_rows=...)` im Rechtsklick); kopiert wird der angezeigte Text.
- **Gespeicherte Markierungen:** `core/labels` schreibt in den lokalen Datenordner (`gui.state.label_dir`), Tests lenken
  ihn per `ECG_APP_LABEL_DIR` um (autouse-Fixture in `tests/conftest.py`). Nie ins Repo.
- **Windows:** `core.console.safe_console()` (vcgsuite druckt Sonderzeichen; cp1252-stdout darf nicht abbrechen).
  Pfade nur mit `pathlib`.

## Pruefen und bauen

- Bildschirmfotos aller Bereiche: `.venv/bin/python -m ecg_breathing_app datei.txt --smoke out --shots [--theme dunkel]`.
- Synthetische Aufnahme mit Herzdrehung: `python -c "import sys; sys.path.insert(0,'tests'); from synth import
  write_easi_rot; write_easi_rot('synth.txt', duration=180)"` (`*.txt` ist per .gitignore ausgeschlossen).
- Atemfrequenz-Verfahren vergleichen (Atemband nach HF, Flanken, Fusion/CCA, Rotation): `.venv/bin/python tools/edr_vergleich.py`
  (Simulation; echte Aufnahme mit `--file`, Ausgabe nur auf der Konsole).
- App bauen: `./packaging/build_macos.sh` bzw. `python packaging/build.py --smoke datei.txt [--shots]` (Selbsttest des
  fertigen Programms). CI: `.github/workflows/` (Tests Ubuntu, Windows-Build, macOS-Build nur auf Knopfdruck).
- Version fuer andere veroeffentlichen: Tag `v*` -> beide Builds haengen ihre ZIP an ein GitHub-Release, Text aus
  `docs/INSTALLATION.md` (Nutzeranleitung). Tags nur nach Absprache pushen.
