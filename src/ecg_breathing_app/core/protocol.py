"""Soll-Atemprotokoll: Treppe, Rampen, variable Zyklen, Pausen.

Ein Protokoll besteht aus Segmenten ``[t_start, t_end)`` mit konstanter Rate oder linearer Rampe
(Raten in Atemzuegen/min, Zeiten in Sekunden ab Aufnahmebeginn). Luecken zwischen Segmenten
bedeuten „kein Soll" (freie Atmung/Pause); dort ist die Rate NaN.

Zykluszeiten: statt einer Rate darf ein Segment Ein-/Ausatemdauer (und Haltezeiten) tragen;
die Rate ist dann ``60 / Zyklusdauer``. Die *Phasenlage* innerhalb eines Zyklus wird (noch) nicht
modelliert -- das Atemprojekt zeigte, dass die Ein-/Ausatem-Asymmetrie in den EDR-Kanaelen nicht
messbar ankommt.

CSV-Spalten (Kopfzeile, ``;`` oder ``,``):
  Zeit:  ``t_start_s``, ``t_end_s``   oder   ``duration_s`` (Segmente werden aneinandergereiht,
         Start ab ``onset_s``)
  Rate:  ``rate_bpm``   oder   ``rate_start_bpm`` + ``rate_end_bpm``   oder
         ``inhale_s`` + ``exhale_s`` (+ ``hold_in_s``, ``hold_out_s``)
  optional: ``label``. Leere Rate = kein Soll.
"""

from __future__ import annotations

import csv
import io
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from .settings import ProtocolSettings

RATE_MIN, RATE_MAX = 1.0, 60.0


class ProtocolError(Exception):
    """Ungueltiges Protokoll. Meldung ist fuer Anwender gedacht."""


@dataclass(frozen=True)
class Segment:
    t_start: float
    t_end: float
    rate_start: Optional[float]            # /min; None = kein Soll
    rate_end: Optional[float] = None       # None -> gleich rate_start (konstant)
    label: str = ""

    @property
    def r_end(self) -> Optional[float]:
        return self.rate_start if self.rate_end is None else self.rate_end

    def validate(self) -> None:
        if not self.t_end > self.t_start >= 0:
            raise ProtocolError(f"Segment {self.label or self.t_start}: Ende muss nach dem Start liegen (Start >= 0).")
        rs, re = self.rate_start, self.r_end
        if (rs is None) != (re is None):
            raise ProtocolError(f"Segment {self.label or self.t_start}: Start- und Endrate muessen beide gesetzt sein oder beide fehlen.")
        for r in (rs, re):
            if r is not None and not RATE_MIN <= r <= RATE_MAX:
                raise ProtocolError(f"Segment {self.label or self.t_start}: Rate {r:g}/min ausserhalb {RATE_MIN:g}-{RATE_MAX:g}.")


def cycle_rate(inhale_s: float, exhale_s: float, hold_in_s: float = 0.0, hold_out_s: float = 0.0) -> float:
    total = inhale_s + exhale_s + hold_in_s + hold_out_s
    if inhale_s <= 0 or exhale_s <= 0 or hold_in_s < 0 or hold_out_s < 0 or total <= 0:
        raise ProtocolError("Zykluszeiten: Ein-/Ausatmung muessen > 0, Haltezeiten >= 0 sein.")
    return 60.0 / total


class Protocol:
    def __init__(self, segments: Sequence[Segment]):
        segs = sorted(segments, key=lambda s: s.t_start)
        if not segs:
            raise ProtocolError("Protokoll ist leer.")
        for s in segs:
            s.validate()
        for a, b in zip(segs, segs[1:]):
            if b.t_start < a.t_end - 1e-9:
                raise ProtocolError(f"Segmente ueberlappen: {a.t_start:g}-{a.t_end:g} s und {b.t_start:g}-{b.t_end:g} s.")
        self.segments = list(segs)

    # ── Konstruktoren ─────────────────────────────────────────────────────
    @classmethod
    def staircase(cls, rate_start: float = 6.0, rate_stop: float = 16.0, rate_step: float = 2.0,
                  step_s: float = 60.0, onset_s: float = 0.0) -> "Protocol":
        if rate_step <= 0 or step_s <= 0 or rate_stop < rate_start:
            raise ProtocolError("Treppe: Schritt und Stufendauer muessen > 0 sein, Stopp >= Start.")
        rates = np.arange(rate_start, rate_stop + 1e-9, rate_step)
        return cls([Segment(onset_s + i * step_s, onset_s + (i + 1) * step_s, float(r), label=f"{r:g}/min")
                    for i, r in enumerate(rates)])

    @classmethod
    def from_settings(cls, ps: ProtocolSettings) -> Optional["Protocol"]:
        if ps.kind == "none":
            return None
        if ps.kind == "staircase":
            return cls.staircase(ps.rate_start, ps.rate_stop, ps.rate_step, ps.step_s, ps.onset_s)
        return cls([Segment(**d) for d in ps.segments]).shifted(ps.onset_s) if ps.onset_s else \
            cls([Segment(**d) for d in ps.segments])

    def to_settings(self) -> ProtocolSettings:
        return ProtocolSettings(kind="segments", segments=[asdict(s) for s in self.segments])

    @classmethod
    def from_csv(cls, path, onset_s: float = 0.0) -> "Protocol":
        p = Path(path)
        if not p.is_file():
            raise ProtocolError(f"Protokolldatei nicht gefunden: {p}")
        try:
            text = p.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError as e:
            raise ProtocolError(f"Protokolldatei ist keine Textdatei ({e.reason}).") from e
        return cls.from_csv_text(text, onset_s)

    @classmethod
    def from_csv_text(cls, text: str, onset_s: float = 0.0) -> "Protocol":
        if not text.strip():
            raise ProtocolError("Protokolldatei ist leer.")
        head = text.splitlines()[0]
        sep = ";" if ";" in head else ","
        rows = list(csv.DictReader(io.StringIO(text), delimiter=sep))
        if not rows:
            raise ProtocolError("Protokolldatei enthaelt keine Zeilen.")
        cols = {c.strip() for c in rows[0]}
        chain = "duration_s" in cols
        if not chain and not {"t_start_s", "t_end_s"} <= cols:
            raise ProtocolError("Spalten fehlen: entweder duration_s oder t_start_s + t_end_s.")
        has_rate = "rate_bpm" in cols or {"rate_start_bpm", "rate_end_bpm"} <= cols or {"inhale_s", "exhale_s"} <= cols
        if not has_rate:
            raise ProtocolError("Spalten fehlen: rate_bpm, rate_start_bpm+rate_end_bpm oder inhale_s+exhale_s.")

        line = 0

        def num(row, key):
            v = (row.get(key) or "").strip()
            if sep == ";":
                v = v.replace(",", ".")                     # Dezimalkomma (Excel de)
            if v == "":
                return None
            try:
                return float(v)
            except ValueError:
                raise ProtocolError(f"Zeile {line}: '{v}' in Spalte {key} ist keine Zahl.") from None

        segs, t = [], float(onset_s)
        for line, row in enumerate(rows, start=2):
            row = {k.strip(): v for k, v in row.items()}
            if chain:
                d = num(row, "duration_s")
                if d is None or d <= 0:
                    raise ProtocolError(f"Zeile {line}: duration_s muss > 0 sein.")
                t0, t1 = t, t + d
                t = t1
            else:
                t0, t1 = num(row, "t_start_s"), num(row, "t_end_s")
                if t0 is None or t1 is None:
                    raise ProtocolError(f"Zeile {line}: Start/Ende fehlt.")
                t0, t1 = t0 + onset_s, t1 + onset_s
            if num(row, "inhale_s") is not None and num(row, "exhale_s") is not None:
                r = cycle_rate(num(row, "inhale_s"), num(row, "exhale_s"),
                               num(row, "hold_in_s") or 0.0, num(row, "hold_out_s") or 0.0)
                rs = re = r
            elif "rate_bpm" in row:
                rs = re = num(row, "rate_bpm")
            else:
                rs, re = num(row, "rate_start_bpm"), num(row, "rate_end_bpm")
            segs.append(Segment(t0, t1, rs, re, (row.get("label") or "").strip()))
        return cls(segs)

    # ── Abfragen ──────────────────────────────────────────────────────────
    @property
    def t_start(self) -> float:
        return self.segments[0].t_start

    @property
    def t_end(self) -> float:
        return self.segments[-1].t_end

    def rate_bpm(self, t) -> np.ndarray:
        """Soll-Rate [/min] bei t (Segmente halb offen ``[start, end)``); NaN ohne Soll."""
        tt = np.atleast_1d(np.asarray(t, float))
        out = np.full(tt.shape, np.nan)
        for s in self.segments:
            if s.rate_start is None:
                continue
            m = (tt >= s.t_start) & (tt < s.t_end)
            out[m] = s.rate_start + (s.r_end - s.rate_start) * (tt[m] - s.t_start) / (s.t_end - s.t_start)
        return out

    def rate_hz(self, t) -> np.ndarray:
        return self.rate_bpm(t) / 60.0

    def rates_hz(self) -> list:
        """Alle vorkommenden Soll-Raten [Hz] (Segmentenden) -- Eingabe fuer ``check_filter_vs_rates``."""
        r = {x for s in self.segments for x in (s.rate_start, s.r_end) if x is not None}
        return sorted(x / 60.0 for x in r)

    def stages(self) -> list:
        """[(index, label, t_start, t_end, mittlere Rate oder None)] zum Springen im GUI."""
        out = []
        for i, s in enumerate(self.segments):
            mean = None if s.rate_start is None else (s.rate_start + s.r_end) / 2
            out.append((i, s.label or (f"{mean:g}/min" if mean is not None else "frei"), s.t_start, s.t_end, mean))
        return out

    def stage_window(self, index: int, trim_s: float = 10.0) -> tuple:
        """Analysefenster einer Stufe ohne Uebergang (je ``trim_s`` an Anfang und Ende)."""
        s = self.segments[index]
        if s.t_end - s.t_start <= 2 * trim_s:
            return s.t_start, s.t_end
        return s.t_start + trim_s, s.t_end - trim_s

    def polyline(self):
        """(t, bpm) zum Zeichnen; NaN trennt Segmente und Luecken."""
        t, r = [], []
        for s in self.segments:
            if s.rate_start is None:
                continue
            t += [s.t_start, s.t_end, np.nan]
            r += [s.rate_start, s.r_end, np.nan]
        return np.array(t), np.array(r)

    def shifted(self, dt: float) -> "Protocol":
        if min(s.t_start for s in self.segments) + dt < 0:
            raise ProtocolError("Verschiebung wuerde das Protokoll vor den Aufnahmebeginn legen.")
        return Protocol([Segment(s.t_start + dt, s.t_end + dt, s.rate_start, s.rate_end, s.label)
                         for s in self.segments])

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame({"t_start_s": [s.t_start for s in self.segments],
                             "t_end_s": [s.t_end for s in self.segments],
                             "rate_start_bpm": [s.rate_start for s in self.segments],
                             "rate_end_bpm": [s.r_end for s in self.segments],
                             "label": [s.label for s in self.segments]})

    def to_csv(self, path) -> None:
        self.to_dataframe().to_csv(path, sep=";", index=False)


# ── Soll-Ist-Vergleich ────────────────────────────────────────────────────

def compare_to_ridge(protocol: Protocol, t: np.ndarray, ridge_hz: np.ndarray,
                     transition_s: float = 10.0, tol_bpm: float = 1.0) -> tuple:
    """Gemessene Atemrate (Ridge) gegen das Soll je Segment.

    Punkte in den ersten ``transition_s`` nach Segmentbeginn werden ignoriert (Fenster-/Filterverzug,
    Probanden brauchen Zeit zum Umstellen). Rueckgabe ``(DataFrame je Segment, median_abs_error_bpm)``.
    ``compliant`` heisst: |Median der Abweichung| <= ``tol_bpm``.
    """
    t = np.asarray(t, float)
    meas = np.asarray(ridge_hz, float) * 60.0
    target = protocol.rate_bpm(t)
    rows, all_err = [], []
    for i, s in enumerate(protocol.segments):
        if s.rate_start is None:
            continue
        m = (t >= s.t_start + transition_s) & (t < s.t_end) & np.isfinite(meas) & np.isfinite(target)
        err = meas[m] - target[m]
        all_err.append(np.abs(err))
        rows.append({"segment": i, "label": s.label, "t_start_s": s.t_start, "t_end_s": s.t_end,
                     "soll_bpm": float(np.mean(target[m])) if m.any() else (s.rate_start + s.r_end) / 2,
                     "ist_bpm": float(np.median(meas[m])) if m.any() else np.nan,
                     "abweichung_bpm": float(np.median(err)) if m.any() else np.nan,
                     "n_punkte": int(m.sum()),
                     "compliant": bool(m.any() and abs(np.median(err)) <= tol_bpm)})
    cat = np.concatenate(all_err) if all_err else np.array([])
    return pd.DataFrame(rows), (float(np.median(cat)) if cat.size else float("nan"))


@dataclass(frozen=True)
class OnsetEstimate:
    shift_s: float
    error_bpm: float           # mittlerer, auf ``clip_bpm`` begrenzter Betragsfehler am Optimum
    range_s: tuple             # alle Verschiebungen mit Fehler <= 1.15 x Optimum (grobe Unschaerfe)


def estimate_onset(protocol: Protocol, t: np.ndarray, ridge_hz: np.ndarray,
                   search_s: tuple = (-30.0, 90.0), step_s: float = 1.0, min_points: int = 20,
                   clip_bpm: float = 3.0) -> Optional[OnsetEstimate]:
    """Verschiebung des Protokolls, die die gemessene Ridge am besten trifft.

    Zielgroesse: Mittel des auf ``clip_bpm`` begrenzten Betragsfehlers [/min]. Der *Median* taugt
    nicht: Er wird von den Plateaus bestimmt und ist ueber ~15 s Verschiebung flach (Aufnahme mit
    6-16/min: 0.28 bei 5-20 s); der begrenzte Mittelwert hat dagegen ein Minimum, weil die
    Uebergaenge zaehlen. ``None``, wenn nirgends genug Punkte uebrig bleiben.

    Achtung: Der Onset stammt hier aus den *Daten* (der Ridge) -- fuer die Aussage, ob die Atmung dem
    Soll folgt, ist das zirkulaer. Besser: Onset aus Protokoll-Log oder unabhaengigem Signal.
    Der zurueckgegebene Bereich zeigt, wie scharf der Onset bestimmt ist.
    """
    t = np.asarray(t, float)
    meas = np.asarray(ridge_hz, float) * 60.0
    shifts, errs = [], []
    for dt in np.arange(search_s[0], search_s[1] + 1e-9, step_s):
        if protocol.t_start + dt < 0:
            continue
        target = protocol.rate_bpm(t - dt)
        m = np.isfinite(target) & np.isfinite(meas)
        if m.sum() < min_points:
            continue
        shifts.append(float(dt))
        errs.append(float(np.minimum(np.abs(meas[m] - target[m]), clip_bpm).mean()))
    if not shifts:
        return None
    shifts, errs = np.array(shifts), np.array(errs)
    k = int(errs.argmin())
    near = shifts[errs <= 1.15 * errs[k]]
    return OnsetEstimate(shift_s=float(shifts[k]), error_bpm=float(errs[k]),
                         range_s=(float(near.min()), float(near.max())))
