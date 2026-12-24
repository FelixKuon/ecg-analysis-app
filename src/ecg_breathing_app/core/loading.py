"""Dateiformat erkennen und Dateiinfo lesen (ohne die ganze Datei zu verarbeiten).

Formate:

* ``easi``: CardioSecur EASI, Spalten ``R;M;L``.
* ``12ch``: CardioSecur 12 Kanaele (mindestens die acht unabhaengigen Ableitungen).
* ``1ch``: ein EKG-Kanal, z. B. Unicorn-Export ``Time,ECG`` (Zeit in ms). Erkannt an einer Spalte ``ECG``/``EKG``
  oder an genau einer Signalspalte, optional mit Zeitspalte. Die Abtastrate kommt aus der Zeitspalte (ms oder s);
  ohne Zeitspalte gilt die eingestellte Abtastrate.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from vcgsuite.config import LEAD_ORDER

EASI_COLUMNS = ("R", "M", "L")
ECG_NAMES = ("ecg", "ekg")                       # Signalspalte im Einkanal-Format (Gross/Klein egal)
TIME_NAMES = ("time", "t", "zeit", "timestamp")  # Zeitspalte, auch mit Einheit, z. B. "Time [ms]", "time_ms"
FS_RANGE = (50.0, 2000.0)                        # plausible EKG-Abtastraten [Hz]
GAP_TOLERANCE = 0.5                              # Abweichung eines Zeitschritts vom Median (Anteil), ab der er Luecke ist


def sample_range(t: np.ndarray, a: float, b: float) -> tuple:
    """Bereich ``[i, j)`` der Abtastpunkte mit ``a <= t <= b``. Marken liegen oft genau auf einem Abtastpunkt; 1 µs Toleranz, damit nicht der
    Rundungsfehler der Zeit entscheidet, ob er dazugehoert."""
    return int(np.searchsorted(t, a - 1e-6)), int(np.searchsorted(t, b + 1e-6, side="right"))


class RecordingError(Exception):
    """Datei nicht lesbar / nicht unterstuetztes Format. Meldung ist fuer Anwender gedacht."""


@dataclass(frozen=True)
class FileInfo:
    path: Path
    mode: str            # "easi" | "12ch" | "1ch"
    columns: tuple
    sep: str
    n_samples: int
    fs: float
    signal_col: str = ""     # nur 1ch: Spalte mit dem EKG
    time_col: str = ""       # nur 1ch: Zeitspalte ("" = keine)

    @property
    def duration_s(self) -> float:
        return self.n_samples / self.fs


def _sniff_sep(header: str) -> str:
    if ";" in header:
        return ";"
    if "," in header:
        return ","
    if "\t" in header:
        return "\t"
    raise RecordingError(
        "Kopfzeile nicht lesbar: weder ';' noch ',' als Trennzeichen gefunden "
        f"(Kopfzeile: {header[:60]!r})."
    )


def _base(name: str) -> str:
    """Spaltenname ohne Einheit/Klammern, klein: "Time [ms]" -> "time", "time_ms" -> "time"."""
    s = re.sub(r"[\[(].*?[\])]", "", name).strip().lower()
    return re.split(r"[\s_]+", s)[0] if s else s


def time_unit_scale(name: str, dt: float) -> float:
    """Faktor Zeitspalte -> Sekunden: Einheit aus dem Namen (ms/s), sonst aus dem Zeitschritt (EKG unter 2 Hz gibt es
    nicht: ein Schritt > 0,5 ist also in ms)."""
    n = name.lower()
    if re.search(r"(^|[\s_\[(])ms($|[\s_\])])", n):
        return 1e-3
    if re.search(r"(^|[\s_\[(])s($|[\s_\])])", n):
        return 1.0
    return 1e-3 if dt > 0.5 else 1.0


def single_lead_columns(columns) -> tuple:
    """(Signalspalte, Zeitspalte | "") fuer das Einkanal-Format, sonst ("", "").

    Einkanal ist eine Spalte namens ECG/EKG (weitere Spalten werden ignoriert) oder genau eine Signalspalte neben genau
    einer Zeitspalte. Eine beliebige einzelne Spalte gilt nicht als EKG (z. B. EASI mit falschem Trennzeichen).
    """
    cols = list(columns)
    times = [c for c in cols if _base(c) in TIME_NAMES]
    ecg = [c for c in cols if _base(c) in ECG_NAMES]
    if len(ecg) == 1:
        return ecg[0], (times[0] if times else "")
    rest = [c for c in cols if c not in times]
    if len(times) == 1 and len(rest) == 1:
        return rest[0], times[0]
    return "", ""


def detect_format(columns) -> str:
    cols = {c.strip() for c in columns}
    if set(EASI_COLUMNS) <= cols:
        return "easi"
    if set(LEAD_ORDER) <= cols:
        return "12ch"
    if single_lead_columns(columns)[0]:
        return "1ch"
    raise RecordingError(
        "Unbekanntes Format. Erwartet EASI (Spalten R;M;L), 12-Kanal "
        f"(mindestens {', '.join(LEAD_ORDER)}) oder einen EKG-Kanal (Spalte ECG/EKG, optional mit Zeitspalte). "
        f"Gefunden: {', '.join(sorted(cols)) or '(keine)'}."
    )


def _fs_from_time(path: Path, sep: str, columns: tuple, time_col: str, n_head: int = 2000) -> float:
    """Abtastrate aus dem Median der ersten Zeitschritte; Luecken und unplausible Raten sind ein Fehler."""
    import pandas as pd
    t = pd.read_csv(path, sep=sep, usecols=[time_col], nrows=n_head, encoding="utf-8-sig")[time_col].to_numpy(float)
    t = t[np.isfinite(t)]
    if len(t) < 3:
        raise RecordingError(f"Zeitspalte {time_col!r} enthaelt zu wenige Werte.")
    dt = np.diff(t)
    step = float(np.median(dt))
    if step <= 0:
        raise RecordingError(f"Zeitspalte {time_col!r} steigt nicht an.")
    if np.any(np.abs(dt - step) > GAP_TOLERANCE * step):
        i = int(np.argmax(np.abs(dt - step) > GAP_TOLERANCE * step))
        raise RecordingError(f"Die Zeitspalte {time_col!r} ist ungleichmaessig (Luecke oder Sprung nach Wert {t[i]:g}); "
                             "das wird nicht unterstuetzt.")
    fs = 1.0 / (step * time_unit_scale(time_col, step))
    if not FS_RANGE[0] <= fs <= FS_RANGE[1]:
        raise RecordingError(f"Abtastrate aus der Zeitspalte unplausibel ({fs:.1f} Hz). Einheit der Zeitspalte pruefen "
                             "(ms oder s).")
    return float(round(fs)) if abs(fs - round(fs)) < 0.01 else fs


def inspect_file(path, fs: int = 250) -> FileInfo:
    """Kopfzeile lesen, Format erkennen, Samples zaehlen (Einkanal: Abtastrate aus der Zeitspalte)."""
    p = Path(path)
    if not p.is_file():
        raise RecordingError(f"Datei nicht gefunden: {p}")
    try:
        with p.open("r", encoding="utf-8-sig") as fh:
            header = fh.readline().strip()
            if not header:
                raise RecordingError("Datei ist leer.")
            # eine einzelne Spalte ohne Trennzeichen nur, wenn sie ECG/EKG heisst
            sep = "," if _base(header) in ECG_NAMES and not any(s in header for s in ";,\t") else _sniff_sep(header)
            columns = tuple(c.strip() for c in header.split(sep))
            n = sum(map(bool, map(str.strip, fh)))               # nicht leere Zeilen
    except UnicodeDecodeError as e:
        raise RecordingError(f"Datei ist keine Textdatei ({e.reason}).") from e
    mode = detect_format(columns)
    if n < 2:
        raise RecordingError("Datei enthaelt keine Messwerte.")
    if mode != "1ch":
        return FileInfo(path=p, mode=mode, columns=columns, sep=sep, n_samples=n, fs=fs)
    sig, tcol = single_lead_columns(columns)
    fs_file = _fs_from_time(p, sep, columns, tcol) if tcol else float(fs)
    return FileInfo(path=p, mode=mode, columns=columns, sep=sep, n_samples=n, fs=fs_file, signal_col=sig, time_col=tcol)
