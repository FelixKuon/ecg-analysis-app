"""Atemfrequenz aus mehreren EDR-Signalen gemeinsam (CCA), Bestaetigung und Pruefung gegen die Herzfrequenz.

**Kombination (CCA).** Je Kandidatenfrequenz f (``CCA_STEP_BPM``-Raster im Suchbereich) die kanonische Korrelation
zwischen X = [RR(t), Amplitude(t), Rotation(t)] (soweit vorhanden: EASI/12 Kanaele alle drei, Einkanal RR und
QRS-Amplitude; ``cca_channels``) und Y = [sin 2πft, cos 2πft] im Analysefenster (Reihen kubisch auf 4 Hz, Hochpass
0,03 Hz, trendbereinigt, z-normiert). ρ1 >= ρ2: ρ1 sagt, wie gut eine Mischung der Signale bei f schwingt (Phase
beliebig), ρ2, ob auch eine zweite, unabhaengige Mischung dort schwingt -- also mehr als ein Signal. Wert
ρ1² · (ρ2² + ``CCA_RHO2_FLOOR``²) (erklaerte Varianz, wie die Leistung beim Ridge): ein Signal darf tragen, die anderen
verstaerken, wo sie mitschwingen, ohne dass ein Gipfel in einem Signal allein (Blutdruckwelle im RR) gewinnt. Quadriert,
damit ein drittes Signal das Grundrauschen nicht anhebt (Simulation mit Rotation: ρ1·(ρ2 + 0,3) 94,5 %, quadriert
100 %). Gewichtet mit dem Suchbereich nach Herzfrequenz (``edr.hr_weight``), wie der Ridge. Springt θ des Herzvektors im
Fenster bei ±180°, schwingt die Rotation mit der doppelten Atemfrequenz und bleibt draussen. Idee wie die
SSVEP-Erkennung mit Sinus-Referenzen (Lin et al. 2006); fuer EDR aus RR, QRS-Amplitude und Rotation ist uns keine
Vorlage bekannt.

**Quelle** (``choose_rate``, ``EdrSettings.rate_source``): ``cca`` = Kombination (Standard), ``ridge`` = Ridge eines
einzelnen Signals (``EdrSettings.channel``), ``manual`` = feste Atemfrequenz. Der jeweils andere Schaetzer bestaetigt:
Ridge (ein Signal, zeitaufgeloest, Wavelet) und CCA sind unabhaengig gerechnet; liegen sie hoechstens ``AGREE_BPM``
auseinander, gilt die Atemfrequenz als bestaetigt. Simulation (``tools/edr_vergleich.py``): einig in rund 90 % der
Fenster, dann lag der Ridge immer richtig (±2/min); uneinig hatte meist die CCA recht.

**Pruefung** (``hr_fits``): passt die verwendete Atemfrequenz zur Herzfrequenz (HF/``prq_max`` bis HF/``prq_min``,
2,5 bis 16 Schlaege je Atemzug)? Laeuft immer, auch ohne Suchbereich nach HF und bei fester Atemfrequenz.

**Kopie in vcgsuite:** dieselben Verfahren (mit den HF-Teilen aus ``edr``) stehen als ``vcgsuite.hrv.respiration``
in der Bibliothek, Begruendung dort in ``docs/atemfrequenz.md``. Aenderungen an Rechenweg oder Konstanten in beiden
Repos nachziehen; ``tests/test_vcgsuite_respiration.py`` vergleicht beide.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from scipy.signal import butter, detrend, sosfiltfilt

from .edr import hr_weight
from .settings import EdrSettings, amplitude_channel

CCA_FS = 4.0                 # Hz, Raster der Reihen
CCA_HP_HZ = 0.03             # Hochpass vor der CCA (Drift)
CCA_LEAD_S = 40.0            # Vorlauf fuer den Hochpass (Einschwingen ausserhalb des Fensters)
CCA_STEP_BPM = 0.25          # Raster der Kandidatenfrequenzen [1/min]
CCA_RHO2_FLOOR = 0.3         # Wert = rho1^2 * (rho2^2 + FLOOR^2)
CCA_MIN_S = 20.0             # kuerzestes Fenster
CCA_MIN_BEATS = 15
RR_JUMP = 0.2                # RR-Spruenge (> 20 % vom gleitenden Median) auslassen, wie edr.rr_amplitude_coupling
AGREE_BPM = 2.0              # Ridge und CCA gelten als einig, wenn hoechstens so weit auseinander [1/min]


@dataclass
class CcaEstimate:
    rpm: float                   # Atemfrequenz [1/min] mit dem hoechsten Wert
    rho1: float                  # kanonische Korrelationen dort
    rho2: float
    grid: np.ndarray             # Kandidaten [1/min]
    score: np.ndarray            # Wert je Kandidat (mit Gewicht), auf 1 normiert
    channels: tuple              # Signale der Kombination (RR, Amplitude, ggf. Rotation)
    window: tuple
    hr_bpm: Optional[float]


@dataclass
class RateChoice:
    """Atemfrequenz des Fensters und woher sie kommt."""
    source: str                  # Einstellung: cca (Kombination) | ridge (ein Signal) | manual
    used: Optional[str]          # verwendet: cca | ridge | manual | None (cca ohne CCA im Fenster: ridge als Ersatz)
    rpm: Optional[float]
    ridge_rpm: Optional[float]
    cca: Optional[CcaEstimate]
    agree: Optional[bool]        # Ridge und CCA einig (None: nicht beide vorhanden)
    hr_bpm: Optional[float] = None   # Herzfrequenz im Fenster
    hr_ok: Optional[bool] = None     # Atemfrequenz passt zur Herzfrequenz (hr_fits); None ohne beide Werte

    @property
    def beats_per_breath(self) -> Optional[float]:
        return None if self.rpm is None or self.hr_bpm is None or self.rpm <= 0 else self.hr_bpm / self.rpm

    @property
    def cca_rpm(self) -> Optional[float]:
        return None if self.cca is None else self.cca.rpm

    @property
    def f_resp(self) -> Optional[float]:
        return None if self.rpm is None else self.rpm / 60.0


def _cancorr(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Kanonische Korrelationen von ``X`` [Zeit x Signal] mit jedem ``Y`` des Stapels [Frequenz x Zeit x 2]."""
    qx, _ = np.linalg.qr(X - X.mean(0))
    qy, _ = np.linalg.qr(Y - Y.mean(axis=-2, keepdims=True))
    return np.linalg.svd(qx.T @ qy, compute_uv=False)


def _z(x: np.ndarray) -> np.ndarray:
    x = detrend(x)
    return (x - x.mean()) / (x.std() + 1e-12)


def cca_channels(columns, rotation: bool = True) -> tuple:
    """Signale der Kombination, soweit vorhanden: RR, Amplitude (``Rpeak_r``, Einkanal ``QRS_amp``) und bei EASI/12
    Kanaelen die Rotation ``Rpeak_ca`` (``rotation=False``, wenn θ im Fenster bei ±180° springt: dann schwingt sie mit der
    doppelten Atemfrequenz). Leer, wenn RR oder ein Amplitudenkanal fehlt."""
    cols = set(columns)
    amp = amplitude_channel(cols)
    if "RR_interval" not in cols or amp is None:
        return ()
    return ("RR_interval", amp) + (("Rpeak_ca",) if rotation and "Rpeak_ca" in cols else ())


def fusion_series(df_rr: pd.DataFrame, window: tuple, channels, fs: float = CCA_FS):
    """(t, Matrix [Zeit x Signal]) gleichmaessig im Fenster, hochpassgefiltert; None, wenn zu wenig da ist.
    ``channels`` beginnt mit ``RR_interval`` (RR-Spruenge werden ausgelassen)."""
    t0, t1 = window
    channels = list(channels)
    ok = np.ones(len(df_rr), bool)
    for c in channels:
        ok &= np.isfinite(df_rr[c].to_numpy(float))
    d = df_rr[ok]
    rr_b = d["RR_interval"].to_numpy(float)
    med = pd.Series(rr_b).rolling(11, center=True, min_periods=3).median().to_numpy()
    d = d[np.abs(rr_b - med) <= RR_JUMP * med]
    tb = d["Time"].to_numpy(float)
    keep = np.r_[True, np.diff(tb) > 0]
    d, tb = d[keep], tb[keep]
    if len(tb) < 4 or ((tb >= t0) & (tb <= t1)).sum() < CCA_MIN_BEATS:
        return None
    a, b = max(tb[0], t0 - CCA_LEAD_S), min(tb[-1], t1 + CCA_LEAD_S)
    t = np.arange(a, b, 1.0 / fs)
    if len(t) < 16:
        return None
    X = np.column_stack([interp1d(tb, d[c].to_numpy(float), kind="cubic")(t) for c in channels])
    sos = butter(2, CCA_HP_HZ / (fs / 2), btype="high", output="sos")
    if len(t) > 3 * (2 * len(sos) + 1):
        X = sosfiltfilt(sos, X, axis=0)
    m = (t >= t0) & (t <= t1)
    return t[m], X[m]


def cca_grid(es: EdrSettings, hr_bpm: Optional[float], fs: float = CCA_FS) -> np.ndarray:
    """Kandidatenfrequenzen [1/min]: wie der Ridge (ridge_fmin..ridge_fmax), mit Suchbereich nach HF bis HF/prq_min."""
    lo, hi = es.ridge_fmin * 60, es.ridge_fmax * 60
    if es.hr_adaptive and hr_bpm is not None and np.isfinite(hr_bpm):
        hi = max(hi, min(0.95 * fs / 2 * 60, hr_bpm / es.prq_min))
    return np.arange(lo, hi + 1e-9, CCA_STEP_BPM)


def cca_rate(df_rr: pd.DataFrame, window: tuple, es: EdrSettings, hr_bpm: Optional[float] = None,
             channels=None, rotation: bool = True) -> Optional[CcaEstimate]:
    """Atemfrequenz im Fenster aus RR, Amplitude und (wenn vorhanden) Rotation gemeinsam (CCA gegen Sinus-Referenzen,
    siehe Moduldoku). ``channels`` von Hand, sonst ``cca_channels``. None ohne RR und Amplitude oder bei zu kurzem
    Fenster."""
    chans = tuple(channels) if channels is not None else cca_channels(df_rr.columns, rotation)
    t0, t1 = window
    if len(chans) < 2 or chans[0] != "RR_interval" or not set(chans) <= set(df_rr.columns) or t1 - t0 < CCA_MIN_S:
        return None
    s = fusion_series(df_rr, window, chans)
    if s is None:
        return None
    t, M = s
    X = np.column_stack([_z(M[:, j]) for j in range(M.shape[1])])
    grid = cca_grid(es, hr_bpm)
    w = 2 * np.pi * np.outer(grid / 60.0, t)
    rho = _cancorr(X, np.stack([np.sin(w), np.cos(w)], axis=-1))[:, :2]
    score = rho[:, 0] ** 2 * (rho[:, 1] ** 2 + CCA_RHO2_FLOOR ** 2)      # erklaerte Varianz, wie Leistung beim Ridge
    if es.hr_adaptive and hr_bpm is not None and np.isfinite(hr_bpm):
        score = score * hr_weight(grid / 60.0, np.array([hr_bpm]), es)[:, 0]
    if not np.isfinite(score).any() or np.nanmax(score) <= 0:
        return None
    k = int(np.nanargmax(score))
    return CcaEstimate(rpm=float(grid[k]), rho1=float(rho[k, 0]), rho2=float(rho[k, 1]), grid=grid,
                       score=score / score[k], channels=chans, window=(t0, t1), hr_bpm=hr_bpm)


def hr_fits(rpm: Optional[float], hr_bpm: Optional[float], es: EdrSettings) -> Optional[bool]:
    """Passt die Atemfrequenz zur Herzfrequenz: HF/prq_max <= rpm <= HF/prq_min (2,5 bis 16 Schlaege je Atemzug)?
    None, wenn einer der Werte fehlt."""
    if rpm is None or hr_bpm is None or not np.isfinite(hr_bpm) or rpm <= 0:
        return None
    return bool(hr_bpm / es.prq_max - 1e-9 <= rpm <= hr_bpm / es.prq_min + 1e-9)


def choose_rate(source: str, ridge_rpm: Optional[float], cca: Optional[CcaEstimate],
                manual_rpm: Optional[float] = None, hr_bpm: Optional[float] = None,
                es: Optional[EdrSettings] = None) -> RateChoice:
    """Atemfrequenz nach Quelle: ``cca`` (Kombination; ohne CCA im Fenster -- zu kurz, kein Amplitudenkanal -- der
    Ridge), ``ridge`` (ein Signal), ``manual`` (``manual_rpm``). ``agree``: Ridge und CCA hoechstens ``AGREE_BPM``
    auseinander (Bestaetigung durch den anderen Schaetzer). Mit ``hr_bpm`` und ``es`` die Pruefung ``hr_fits``."""
    cca_rpm = None if cca is None else cca.rpm
    agree = None if ridge_rpm is None or cca_rpm is None else abs(ridge_rpm - cca_rpm) <= AGREE_BPM
    if source == "manual":
        used, rpm = ("manual", float(manual_rpm)) if manual_rpm else (None, None)
    elif source == "ridge":
        used, rpm = ("ridge", ridge_rpm) if ridge_rpm is not None else (None, None)
    elif cca_rpm is not None:
        used, rpm = "cca", cca_rpm
    elif ridge_rpm is not None:
        used, rpm = "ridge", ridge_rpm
    else:
        used, rpm = None, None
    ok = hr_fits(rpm, hr_bpm, es) if es is not None else None
    return RateChoice(source=source, used=used, rpm=rpm, ridge_rpm=ridge_rpm, cca=cca, agree=agree, hr_bpm=hr_bpm,
                      hr_ok=ok)
