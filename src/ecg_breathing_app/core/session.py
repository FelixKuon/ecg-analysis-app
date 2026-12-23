"""Abgeleitete Groessen fuer ein Analysefenster (EDR, Scalogramm, Fensterwerte, HRV) -- ohne Qt.

Die GUI ruft nur diese Funktionen auf; so bleibt alles testbar und spaeter per Skript nutzbar.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, replace
from typing import Optional

import numpy as np

from .edr import (Coupling, EdrError, EdrSignal, Scalogram, WindowSummary, build_edr, check_band_vs_rates,
                  check_filter_vs_rates, compute_scalogram, hr_band_hz, ridge_rate, rr_amplitude_coupling,
                  window_summary)
from .fusion import RateChoice, cca_rate, choose_rate
from .heartvector import window_theta_wraps
from .hrv import HrvError, HrvResult, window_hrv
from .pipeline import AnalysisResult
from .protocol import Protocol
from .settings import EdrSettings


@dataclass
class Derived:
    window: tuple
    edr: EdrSignal
    scalo: Scalogram
    summary: WindowSummary
    hrv: Optional[HrvResult]
    hrv_error: str = ""
    warnings: list = field(default_factory=list)
    theta_wrap: bool = False           # θ des R-Vektors springt im Fenster bei ±180°: Rpeak_ca zeigt doppelte Atemfrequenz
    coupling: Optional[Coupling] = None  # RR <-> Amplitude: gekoppelte Frequenz, ist die staerkste RR-Schwingung Atmung?
    rate: Optional[RateChoice] = None  # Atemfrequenz: Ridge, CCA, Bestaetigung, Quelle (summary.f_resp = rate.f_resp)

    def band_bpm(self) -> Optional[tuple]:
        """(HF, untere, obere Grenze des HF-angepassten Atembands) in 1/min im Fenster; None ohne Anpassung."""
        if self.scalo.band is None:
            return None
        hr = window_hr(self.edr, *self.window)
        if hr is None:
            return None
        lo, hi = hr_band_hz(hr, self.edr.settings)
        return hr, float(lo * 60), float(hi * 60)


def clamp_window(res: AnalysisResult, t0: float, t1: float, min_len: float = 10.0) -> tuple:
    """Fenster auf die Aufnahme begrenzen; zu kurze Fenster werden abgelehnt."""
    lo, hi = float(res.df_rr["Time"].iloc[0]), float(res.df_rr["Time"].iloc[-1])
    t0, t1 = max(t0, lo), min(t1, hi)
    if t1 - t0 < min_len:
        raise EdrError(f"Analysefenster zu kurz ({max(t1 - t0, 0):.0f} s, mindestens {min_len:.0f} s; "
                       f"Aufnahme {lo:.0f}-{hi:.0f} s).")
    return t0, t1


def default_window(res: AnalysisResult, es: EdrSettings) -> tuple:
    lo, hi = float(res.df_rr["Time"].iloc[0]), float(res.df_rr["Time"].iloc[-1])
    return lo, min(lo + es.window_s, hi)


def window_hr(edr: EdrSignal, t0: float, t1: float) -> Optional[float]:
    """Mittlere Herzfrequenz [1/min] im Fenster (aus der HF-Spur des EDR), None ohne Spur."""
    if edr.hr is None:
        return None
    m = (edr.t >= t0) & (edr.t <= t1) & np.isfinite(edr.hr)
    return float(np.median(edr.hr[m])) if m.any() else None


def rate_for_window(df_rr, edr: EdrSignal, scalo: Scalogram, window: tuple, rotation: bool = True) -> RateChoice:
    """Atemfrequenz eines Fensters nach ``edr.settings.rate_source``: Ridge-Median und CCA (RR, Amplitude, Rotation;
    ``rotation=False``, wenn θ im Fenster bei ±180° springt), daraus die gewaehlte (core/fusion.choose_rate) samt
    Bestaetigung und Pruefung gegen die Herzfrequenz."""
    es = edr.settings
    t0, t1 = window
    hr = window_hr(edr, t0, t1)
    f_ridge = ridge_rate(scalo, t0, t1)
    cca = cca_rate(df_rr, (t0, t1), es, hr, rotation=rotation)
    return choose_rate(es.rate_source, None if f_ridge is None else f_ridge * 60, cca, es.manual_rpm, hr, es)


def edr_and_scalogram(res: AnalysisResult, es: EdrSettings) -> tuple:
    """(EDR-Signal, Scalogramm) der ganzen Aufnahme. Beide haengen nicht vom Analysefenster ab und bleiben am Ergebnis
    gespeichert, bis sich EDR-Einstellungen oder Schlagdaten (Artefaktkorrektur) aendern: Fenster verschieben rechnet sie
    nicht neu."""
    cols = [c for c in dict.fromkeys(("Time", "RR_interval", es.channel)) if c in res.df_rr.columns]
    key = (json.dumps(asdict(es), sort_keys=True, default=str), hash(res.df_rr[cols].to_numpy(float).tobytes()))
    hit = getattr(res, "_edr_cache", None)
    if hit is None or hit[0] != key:
        edr = build_edr(res.df_rr, replace(es))               # Kopie: spaetere Aenderungen an ``es`` treffen den Cache nicht
        hit = (key, edr, compute_scalogram(edr))
        res._edr_cache = hit
    return hit[1], hit[2]


def compute_derived(res: AnalysisResult, es: EdrSettings, window: tuple,
                    protocol: Optional[Protocol] = None) -> Derived:
    t0, t1 = clamp_window(res, *window)
    edr, scalo = edr_and_scalogram(res, es)
    wrap = window_theta_wraps(res, (t0, t1))
    rate = rate_for_window(res.df_rr, edr, scalo, (t0, t1), rotation=not wrap)
    summary = window_summary(res.df_rr, scalo, t0, t1, f_resp=rate.f_resp, from_ridge=False)
    art = res.settings.artifacts
    exclude = res.artifacts.excluded if (res.artifacts is not None and art.enabled and art.exclude_from_hrv) else None
    hrv, hrv_error = None, ""
    try:
        hrv = window_hrv(res.df_rr, t0, t1, exclude=exclude, f_resp=summary.f_resp)
    except HrvError as e:
        hrv_error = str(e)
    rates = protocol.rates_hz() if protocol is not None else ([summary.f_resp] if summary.f_resp else [])
    warnings = check_filter_vs_rates(es, rates)
    hr = window_hr(edr, t0, t1)
    if protocol is not None:                 # gefundene Rate liegt ohnehin im Band, nur Protokollraten pruefen
        warnings += check_band_vs_rates(es, hr, rates)
    return Derived(window=(t0, t1), edr=edr, scalo=scalo, summary=summary, hrv=hrv, hrv_error=hrv_error,
                   warnings=warnings, theta_wrap=wrap,
                   coupling=rr_amplitude_coupling(res.df_rr, (t0, t1), hr_bpm=hr, es=es), rate=rate)
