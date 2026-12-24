"""Einkanal-EKG (z. B. Unicorn, ``Time,ECG``): Laden, Filtern, R-Zacken, Beat-Tabellen -- ohne Qt.

Ohne drei Ableitungen gibt es keinen Herzvektor: keine Wellengrenzen, kein ``Rpeak_r``/``Rpeak_ca``, keine
VCG-Kennzahlen. Es bleiben zwei EDR-Wege:

* ``RR_derived``: RR-Abstaende (RSA), wie bei EASI.
* ``QRS_amp``: QRS-Amplitude Spitze-Spitze (+-60 ms um den Schlag) im gefilterten Kanal (mechanische Atemmodulation:
  Herzlage, Thoraximpedanz). Spitze-Spitze haengt nicht von der Elektrodenrichtung ab; an einer Unicorn-Aufnahme lag
  der Ridge damit 56 % der Zeit im Atemband der Kohaerenzanalyse (positive R-Spitze 60 %, negative Spitze nur 19 %).

Die Tabellen haben dieselben Spalten wie der VCG-Weg, soweit vorhanden (``df_rr``: Time, RR_interval [s],
RR_derived [s], QRS_amp), damit Artefakte, EDR, HRV und Export unveraendert laufen.

**R-Zacken** (Einstellung ``beats.detector_1ch``):

* ``nvg``/``whvg`` (Standard ``nvg``, ohne Paket ``envelope``): Visibility-Graph-Detektoren FastNVG/FastWHVG aus
  ``vg-beat-detectors`` (Emrich et al., EUSIPCO 2023; Paket GPLv3, optionales Extra ``vg``). Sie suchen nach oben gerichtete Spitzen und
  versagen bei negativen R-Zacken (synthetisch: 0 % Treffer); sie bekommen das Signal deshalb in der Richtung der
  betragsmaessig groesseren QRS-Spitze (``dominant_polarity``, wie die Huelle -- gleicher Bezugspunkt). Die Richtung
  nach der regelmaessigeren RR-Folge zu waehlen trennt nicht: in falscher Richtung findet der Detektor die S-Welle,
  ebenso regelmaessig. Fehlt das Paket, gilt die Huelle (Hinweis in ``df_rr.attrs``).
* ``envelope``: QRS-Energiehuelle, siehe unten.

An einer Unicorn-Aufnahme (19 min, ~120/min) lagen FastNVG und Huelle nah beieinander: 2295 bzw. 2302 Schlaege,
RR-Ausreisser (> 20 % vom gleitenden Median) 1,4 bzw. 0,8 %; jede fand einige Schlaege, die die andere verpasste.
Synthetisch (70-150/min, beide Polaritaeten) finden alle drei jeden Schlag.

**Huelle.** QRS-Energiehuelle (Bandpass 5-25 Hz, quadrierte Ableitung, 80 ms geglaettet), Schwelle 30 % des
gleitenden 98. Perzentils (10 s). Die ``vcgsuite``-Erkennung setzt die Schwelle auf das Perzentil selbst (95.); bei
hoher Herzfrequenz nimmt das QRS einen grossen Zeitanteil ein, und dann bleibt ein Teil der Schlaege unter der
Schwelle (Unicorn-Aufnahme mit ~120/min: 44 % RR-Ausreisser). Der Schlagzeitpunkt ist das Extremum des gefilterten
Kanals in der ueberwiegenden Polaritaet (+-60 ms), fuer die ganze Aufnahme gleich -- bei zweiphasigen QRS springt er
sonst zwischen positiver und negativer Spitze, und die RR-Folge zittert.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.signal import butter, find_peaks, sosfiltfilt

from .loading import FileInfo, RecordingError
from .settings import ANNOTATION_HP_HZ, ANNOTATION_HP_TAPS

QRS_BAND = (5.0, 25.0)        # Hz
ENV_SMOOTH_S = 0.08           # Glaettung der Energiehuelle
REF_WINDOW_S = 10.0           # gleitendes Bezugsfenster der Schwelle
REF_PERCENTILE = 98.0
THRESH_FRAC = 0.30            # Schwelle = Anteil des Bezugs
MIN_RR_S = 0.30               # bis 200/min
SEARCH_S = 0.06               # Suche der R-Spitze um den Huellen-Gipfel
SIGNAL_COL = "ECG"            # Spaltenname in df_analysis


@dataclass
class SingleLeadBeats:
    r_index: np.ndarray       # Abtastindex je Schlag
    polarity: int             # +1: Bezug positive Spitze, -1: negative
    method: str = "envelope"  # tatsaechlich verwendeter Detektor
    note: str = ""            # Hinweis fuer Anwender (z. B. Rueckfall auf die Huelle)


def load_signal(info: FileInfo, start_sec: float, duration, filt) -> pd.DataFrame:
    """Kanal lesen, Zeitfenster schneiden, FIR Hoch-/Tiefpass wie der Annotationszweig von vcgsuite
    (``fir_bandpass`` mit festem Hochpass 1,5 Hz / 201 Taps, ``ANNOTATION_HP``; Tiefpass aus den Einstellungen).
    Der einstellbare Hochpass gilt nur fuer das Geometriesignal des Herzvektors, das es hier nicht gibt.

    Davor wird wie beim Herzvektor das Netzbrummen abgezogen (``remove_mains`` rechnet je Kanal), falls eingeschaltet.
    ``Time`` beginnt wie bei ``vcgsuite`` im Fenster bei 0.
    """
    from vcgsuite.preprocessing import fir_bandpass, remove_mains
    cols = [c for c in (info.time_col, info.signal_col) if c]
    try:
        raw = pd.read_csv(info.path, sep=info.sep, usecols=cols, encoding="utf-8-sig")[info.signal_col]
    except (ValueError, KeyError) as e:
        raise RecordingError(f"Verarbeitung fehlgeschlagen: {e}") from e
    x = pd.to_numeric(raw, errors="coerce").to_numpy(float)
    bad = ~np.isfinite(x)
    if bad.mean() > 0.05:
        raise RecordingError(f"Spalte {info.signal_col!r}: {100 * bad.mean():.0f} % keine Zahlen.")
    if bad.any():                                     # einzelne fehlende Werte linear fuellen
        i = np.arange(len(x))
        x[bad] = np.interp(i[bad], i[~bad], x[~bad])
    fs = float(info.fs)
    a = int(round(start_sec * fs))
    b = len(x) if duration is None else min(len(x), a + int(round(duration * fs)))
    x = x[a:b]
    if len(x) < 3 * max(ANNOTATION_HP_TAPS, filt.lp_taps):
        raise RecordingError("Zeitfenster zu kurz fuer den EKG-Filter.")
    nyq = fs / 2
    if not 0 < ANNOTATION_HP_HZ < filt.lp_cutoff < nyq:
        raise RecordingError(f"EKG-Filter passt nicht zur Abtastrate {fs:g} Hz (Tiefpass muss unter {nyq:g} Hz liegen).")
    if filt.remove_hum:
        x = remove_mains([x], fs=fs, fline=filt.fline)[0]
    y = fir_bandpass([x], fs=fs, hp_cutoff=ANNOTATION_HP_HZ, hp_taps=ANNOTATION_HP_TAPS,
                     lp_cutoff=filt.lp_cutoff, lp_taps=filt.lp_taps)[0]
    df = pd.DataFrame({"Time": np.arange(len(y)) / fs, SIGNAL_COL: y})
    df.attrs.update(fs=fs, mode="1ch", proband_id=info.path.stem, subject_id=info.path.stem)
    return df


def qrs_envelope(x: np.ndarray, fs: float) -> np.ndarray:
    bp = sosfiltfilt(butter(3, QRS_BAND, "bandpass", fs=fs, output="sos"), x)
    w = max(1, int(ENV_SMOOTH_S * fs))
    return np.convolve(np.gradient(bp) ** 2, np.ones(w) / w, mode="same")


def _envelope_peaks(x: np.ndarray, fs: float) -> np.ndarray:
    """Gipfel der QRS-Energiehuelle ueber der Schwelle (30 % des gleitenden 98. Perzentils)."""
    env = qrs_envelope(x, fs)
    win = max(3, int(REF_WINDOW_S * fs))
    ref = (pd.Series(env).rolling(win, center=True, min_periods=win // 2)
           .quantile(REF_PERCENTILE / 100.0).bfill().ffill().to_numpy())
    height = THRESH_FRAC * ref
    peaks, _ = find_peaks(env, distance=max(1, int(MIN_RR_S * fs)), height=height, prominence=0.5 * height)
    return peaks


def dominant_polarity(x: np.ndarray, fs: float, peaks=None) -> int:
    """+1/-1: Richtung der betragsmaessig groesseren QRS-Spitze (Median ueber alle Schlaege). Fester Bezugspunkt fuer
    jeden Detektor -- ein Wechsel des Detektors verschiebt die Schlagzeiten dann nicht."""
    peaks = _envelope_peaks(x, fs) if peaks is None else peaks
    if len(peaks) == 0:
        return 1
    h = max(1, int(SEARCH_S * fs))
    segs = [x[max(0, p - h):p + h] for p in peaks]
    return 1 if np.median([s.max() for s in segs]) >= np.median([-s.min() for s in segs]) else -1


def detect_beats(x: np.ndarray, fs: float, method: str = "envelope") -> SingleLeadBeats:
    """R-Zacken eines Kanals mit dem gewaehlten Detektor (siehe Moduldoku). ``x`` ist das gefilterte EKG."""
    if method in ("nvg", "whvg"):
        try:
            return _detect_vg(x, fs, method)
        except ImportError:
            b = _detect_envelope(x, fs)
            b.note = "R-Zacken: Visibility Graph nicht verfuegbar (Paket vg-beat-detectors fehlt), QRS-Huellkurve verwendet."
            return b
    if method != "envelope":
        raise ValueError(f"Unbekannter Detektor: {method!r}")
    return _detect_envelope(x, fs)


def _detect_vg(x: np.ndarray, fs: float, method: str) -> SingleLeadBeats:
    from vg_beat_detectors import FastNVG, FastWHVG       # GPLv3, optional (Extra "vg")
    det = (FastNVG if method == "nvg" else FastWHVG)(sampling_frequency=int(round(fs)))   # Paket braucht int
    pol = dominant_polarity(x, fs)                       # VG sucht nach oben gerichtete Spitzen
    return SingleLeadBeats(np.unique(np.asarray(det.find_peaks(pol * x), int)), pol, method=method)


def _detect_envelope(x: np.ndarray, fs: float) -> SingleLeadBeats:
    peaks = _envelope_peaks(x, fs)
    if len(peaks) == 0:
        return SingleLeadBeats(np.array([], int), 1)
    polarity = dominant_polarity(x, fs, peaks)
    h = max(1, int(SEARCH_S * fs))
    segs = [x[max(0, p - h):p + h] for p in peaks]
    r = np.array([max(0, p - h) + int(np.argmax(polarity * s)) for p, s in zip(peaks, segs)], int)
    r = np.unique(r)
    if len(r) > 1:                                    # zwei Huellen-Gipfel auf derselben Spitze: den staerkeren behalten
        keep = [0]
        for i in range(1, len(r)):
            if (r[i] - r[keep[-1]]) / fs < MIN_RR_S:
                if polarity * x[r[i]] > polarity * x[r[keep[-1]]]:
                    keep[-1] = i
            else:
                keep.append(i)
        r = r[keep]
    return SingleLeadBeats(r, polarity)


def beat_tables(df: pd.DataFrame, method: str = "envelope") -> tuple:
    """(df_annotations, df_r, df_rr) aus dem gefilterten Kanal. ``df_rr`` wie ``vcgsuite.build_rr_dataframe``:
    RR in s, der erste Schlag bekommt das RR des zweiten (dort ist es undefiniert). Detektor, Polaritaet und ein
    etwaiger Hinweis stehen in ``df_rr.attrs``."""
    fs = float(df.attrs["fs"])
    t = df["Time"].to_numpy(float)
    x = df[SIGNAL_COL].to_numpy(float)
    beats = detect_beats(x, fs, method)
    if len(beats.r_index) < 10:
        raise RecordingError(f"Nur {len(beats.r_index)} Herzschlaege erkannt - Signalqualitaet oder Filter pruefen.")
    tr = t[beats.r_index]
    h = max(1, int(SEARCH_S * fs))
    amp = np.array([np.ptp(x[max(0, j - h):j + h + 1]) for j in beats.r_index])      # QRS Spitze-Spitze
    rr_ms = np.r_[np.nan, np.diff(tr) * 1000.0]
    ids = np.arange(len(tr))
    ann = pd.DataFrame({"beat_id": ids, "t_R_peak+": tr})
    df_r = pd.DataFrame({"beat_id": ids, "t_R_peak+": tr, "QRS_amp": amp, "RR_ms": rr_ms})
    rr_s = pd.Series(rr_ms).bfill().to_numpy() / 1000.0
    df_rr = pd.DataFrame({"Time": tr, "RR_interval": rr_s, "RR_derived": rr_s, "QRS_amp": amp})
    df_rr.attrs.update(polarity=beats.polarity, detector=beats.method, detector_note=beats.note)
    return ann, df_r, df_rr
