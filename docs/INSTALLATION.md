## ECG Breathing App installieren

Die App läuft vollständig lokal: Aufnahmen und Ergebnisse verlassen den Rechner nicht.

### Mac

**Voraussetzungen:** macOS 14 (Sonoma) oder neuer. Welche Datei passt, steht unter Apfel-Menü → „Über diesen Mac“:

- „Chip: Apple M…“ → `ECG-Breathing-App-macOS-arm64.zip`
- „Prozessor: … Intel …“ → `ECG-Breathing-App-macOS-intel.zip` (Intel-Macs ab etwa 2018, die macOS 14 bekommen haben;
  auf älteren Intel-Macs läuft die App nicht)

1. Unten unter **Assets** die passende Datei herunterladen (rund 260 MB).
2. Die ZIP-Datei doppelklicken. Es entsteht **ECG Breathing App**. Diese in den Ordner **Programme** ziehen.
3. **Erster Start** (nur einmal nötig): Die App ist nicht über das kostenpflichtige Apple-Entwicklerprogramm signiert,
   deshalb blockiert macOS den ersten Start.
   - Die App doppelklicken. Bei der Meldung „… kann nicht geöffnet werden“ auf **Fertig** klicken (nicht „In den
     Papierkorb legen“).
   - **Systemeinstellungen → Datenschutz & Sicherheit**, nach unten scrollen. Bei „ECG Breathing App wurde blockiert …“
     auf **Dennoch öffnen** klicken, mit Passwort oder Touch ID bestätigen, dann **Öffnen**.
   - Bis macOS 14 geht es auch kürzer: Rechtsklick (ctrl-Klick) auf die App → **Öffnen** → **Öffnen**.

   Danach startet die App ganz normal per Doppelklick.

   Falls stattdessen „… ist beschädigt“ erscheint oder kein „Dennoch öffnen“ angeboten wird, einmal im Terminal
   (Programme → Dienstprogramme → Terminal) ausführen:

   ```bash
   xattr -dr com.apple.quarantine "/Applications/ECG Breathing App.app"
   ```

**Update:** neue Version herunterladen und die alte App im Ordner Programme ersetzen. Einstellungen und gespeicherte
Markierungen bleiben erhalten.

**Entfernen:** die App in den Papierkorb legen. Einstellungen liegen in `~/.config/ecg-breathing-app`, gespeicherte
Markierungen in `~/Library/Application Support/ecg-breathing-app`, der Zwischenspeicher in
`~/Library/Caches/ecg-breathing-app`.

### Windows

1. `ECG-Breathing-App-Windows-x64.zip` herunterladen und entpacken (der ganze Ordner wird gebraucht).
2. Im Ordner `ECG Breathing App.exe` starten. Beim ersten Start warnt SmartScreen: **Weitere Informationen** →
   **Trotzdem ausführen**.

### Bedienung in Kürze

Aufnahme öffnen (Menü „Datei“ oder Datei aufs Fenster ziehen): EASI- oder 12-Kanal-Aufnahme (`.txt`) oder Einkanal-EKG
(`.csv`/`.txt`, Zeit und EKG). Die Auswertung läuft im Hintergrund, danach in der Seitenleiste: Signal und 3D,
R-Zacken, Atmung (EDR/RSA), HRV, Herzvektor, VCG-Kennzahlen, Export. Rechtsklick auf Werte zeigt die Formel.

### Änderungen

Die Versionsnummer steht unten in der Seitenleiste.

- **0.2.0** (Grundlage `vcgsuite` 0.5.0). **Die Werte ändern sich gegenüber 0.1.0, Ergebnisse beider Versionen nicht mischen:**
  - **Fehler behoben:** In der Umrechnung auf den Herzvektor waren einzelne Vorzeichen falsch (EASI und 12 Kanäle). Betroffen
    sind alle Winkel, Richtungen, Flächen und Amplituden des Herzvektors.
  - **Netzbrummen** wird mit einem neuen Verfahren entfernt, das den QRS nicht mehr verformt, jetzt auch beim Einkanal-EKG.
    Außerhalb Europas gegebenenfalls die Netzfrequenz auf 60 Hz stellen. Alte gespeicherte Einstellungen lassen sich weiter laden.
  - **Viel schneller:** 30 Minuten sind in wenigen Sekunden ausgewertet, die Diagramme erscheinen 2- bis 4-mal so schnell.
  - **24-Stunden-EKGs** lassen sich auswerten, ohne den Arbeitsspeicher zu füllen.
- **0.1.0** (erste veröffentlichte Version, Grundlage `vcgsuite` 0.4.0):
  - **Schneller bei langen Aufnahmen:** eine 30-Minuten-Aufnahme ist in gut anderthalb Minuten ausgewertet (vorher
    knapp drei). Die Werte sind dieselben.
  - **Atemfrequenz:** der Suchbereich richtet sich nach der Herzfrequenz. Die Atemfrequenz wird geprüft, ob sie zur
    HF passt (2,5–16 Schläge je Atemzug), sonst erscheint ein Hinweis. Auswahl „Atemfrequenz aus“: Kombination,
    ein Signal oder von Hand.
  - **VCG-Kennzahlen** rechnen jetzt auf einem eigenen Geometriesignal (Hochpass 0,5 Hz statt 1,5 Hz). Bezug ist die
    neue **Grundlinie D**: das ruhigste Stück zwischen T-Ende und P-Welle statt der Strecke vor P-Beginn. Winkel und
    Amplituden ab Grundlinie weichen deshalb von früheren Testversionen ab. R-Zacken, Atemfrequenz und HRV sind
    unverändert.
  - **Neue Kennzahlen:** Anfangs- und Endauslenkung des QRS, Richtung der QRS- und T-Spitzenvektoren, ST-Vektor,
    Winkel der Schleifenebenen und Intervalle aus globalen, drehungsunabhängigen Wellengrenzen (QRS-Dauer, QT, PQ,
    P-Dauer). Definitionen per Mauszeiger über dem Namen.
