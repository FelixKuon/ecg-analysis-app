"""Kanalvergleich RSA (RR) gegen EDR-Kanaele: gleitende Spektren, Ridges, Schmalband-Amplitude.

Das ist die Rechnung hinter dem Vergleichsplot („Warum weicht die EDR von der spektralen RSA ab?"):
je Kanal ein gleitendes Spektrum (Fenster ``win_s``, linear detrendet, Hann), je Kanal die
Atemfrequenz aus dem Spektrumsruecken, und die RR-Amplitude *genau bei der EDR-Atemfrequenz*
(unabhaengig vom RR-eigenen Spektrum, daher nicht zirkulaer). Filter wirken hier nicht: die
Beat-Reihen gehen roh (nur Detrend je Fenster) ein, wie im Notebook ``cardiosecur_edr_vs_rsa``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from .edr import (EdrError, Narrowband, beat_series_uniform, narrowband_amplitude, sliding_spectrum,
                  smooth_rate, spectrum_ridge)
from .settings import AMPLITUDE_CHANNELS, amplitude_channel, available_channels

MAX_COLUMNS = 7200         # Spektren je Kanal; bis 2 h bleibt es bei einem je Sekunde


@dataclass
class ChannelSpectrum:
    channel: str
    f: np.ndarray
    t: np.ndarray
    P: np.ndarray              # (n_f, n_t)
    ridge: np.ndarray          # Hz, NaN wo verworfen


@dataclass
class Comparison:
    win_s: float
    channels: dict             # Kanalname -> ChannelSpectrum
    ref_channel: str
    f_resp: Callable[[float], float]
    narrowband_rr: Narrowband  # RR-Amplitude [ms] bei f_resp(t)
    narrowband_ref: Narrowband # Amplitude des Referenzkanals (Einheit des Kanals)


def compute_comparison(df_rr: pd.DataFrame, win_s: float = 60.0, step_s: float = 1.0,
                       f_lo: float = 0.07, f_hi: float = 0.45, min_snr: float = 6.0,
                       ref_channel: str | None = None, nb_win_s: float = 45.0,
                       smooth_s: float = 15.0, nb_step: int = 2) -> Comparison:
    """``ref_channel``: mechanischer EDR-Kanal fuer die Atemfrequenz; None = der vorhandene (``Rpeak_r``, beim
    Einkanal ``QRS_amp``). Verglichen werden alle vorhandenen EDR-Kanaele."""
    ref_channel = ref_channel or amplitude_channel(df_rr.columns)
    if ref_channel not in AMPLITUDE_CHANNELS:
        raise EdrError("Referenzkanal fuer die Atemfrequenz muss ein mechanischer EDR-Kanal sein "
                       "(Rpeak_r bzw. beim Einkanal QRS_amp) -- RR als Referenz waere zirkulaer.")
    if ref_channel not in df_rr.columns:
        raise EdrError(f"Kanal {ref_channel!r} fehlt in den Beat-Daten.")
    span = float(df_rr["Time"].iloc[-1] - df_rr["Time"].iloc[0])
    step_s = max(step_s, float(np.ceil(span / MAX_COLUMNS)))      # lange Aufnahmen: groebere Schritte (24 h: 12 s)
    channels = {}
    for ch in available_channels(df_rr.columns):
        t, y = beat_series_uniform(df_rr, ch)
        f, tc, P = sliding_spectrum(t, y, win_s=win_s, step_s=step_s)
        channels[ch] = ChannelSpectrum(ch, f, tc, P, spectrum_ridge(f, P, f_lo, f_hi, min_snr))
    ref = channels[ref_channel]
    f_resp = smooth_rate(ref.t, ref.ridge, smooth_s)          # EdrError, wenn Ridge leer
    centers = ref.t[::nb_step]
    tb = df_rr["Time"].to_numpy(float)
    nb_rr = narrowband_amplitude(tb, df_rr["RR_interval"].to_numpy(float), f_resp, centers,
                                 win_s=nb_win_s, scale=1000.0)
    nb_ref = narrowband_amplitude(tb, df_rr[ref_channel].to_numpy(float), f_resp, centers, win_s=nb_win_s)
    return Comparison(win_s=win_s, channels=channels, ref_channel=ref_channel, f_resp=f_resp,
                      narrowband_rr=nb_rr, narrowband_ref=nb_ref)
