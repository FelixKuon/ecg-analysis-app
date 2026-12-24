"""EDR/RSA-Analyse: Kanal -> Filter -> Wavelet/Spektrogramm -> Ridge -> Schmalband-Amplitude.

Ersetzt fuer die App ``vcgsuite.hrv.analysis.extract_edr_signal`` (feste Filter je Kanal, eine
einzige dominante Frequenz) durch einstellbare Filter und zeitaufgeloeste Atemfrequenz.

**Atemband nach der Herzfrequenz** (``EdrSettings.hr_adaptive``, Rueckmeldung 2026-12: HF > 100 und Atmung um 6/min
passen nicht zusammen): Die Atemfrequenz wird je Zeitpunkt nur dort gesucht, wo sie zur Herzfrequenz passt, zwischen
HF/``prq_max`` und HF/``prq_min`` (2,5 bis 16 Schlaege je Atemzug). Untergrenze: Bei hoher HF ist die staerkste
langsame Schwingung die Blutdruckwelle (~0,1 Hz), nicht die Atmung. Obergrenze: Eine Schlagreihe kann hoechstens HF/2
abbilden (Nyquist), mit Abstand HF/2,5. Umgesetzt als zeitvariabler Filter im Wavelet-Bild: Leistung je Spalte mal
Betragsquadrat eines Butterworth-Bandpasses 2. Ordnung (vorwaerts-rueckwaerts) mit den Grenzen bei der HF dieser Spalte
(gleitender Median, 60 s). Weiche Flanken sind Absicht: In der Simulation (tools/edr_vergleich.py) traf Ordnung 2 in
91 % der Fenster, Ordnung 4 bzw. 8 nur in 82 % bzw. 77 % -- steile Flanken machen aus dem Plausibilitaetsgewicht ein
Verbot und verlieren Grenzfaelle (HF 115 bei 6/min: 100 / 40 / 2 %).

Zeiten in Sekunden, Frequenzen in Hz (Umrechnung in 1/min macht die Darstellung).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

import numpy as np
import pandas as pd
import pywt
from scipy.interpolate import interp1d
from scipy.ndimage import median_filter
from scipy.signal import butter, get_window, savgol_filter, sosfiltfilt, sosfreqz

from .settings import EDR_CHANNELS, EdrSettings

WAVELET = "cmor2.5-1.5"        # wie vcgsuite._compute_cwt (Vergleichstest in tests/test_edr.py)
ADAPT_ORDER = 2                # Butterworth-Ordnung des HF-angepassten Atembands (weiche Flanken, siehe Moduldoku)
POWER_FLOAT64_MAX = 10_000_000 # Werte im Scalogramm, ab denen es einfach genau gespeichert wird (etwa 4 h)
RIDGE_CHUNK = 20_000           # Zeitpunkte je Schritt der Ridge-Suche (Speicher)
HR_TRACK_S = 60.0              # Herzfrequenz fuer das Atemband: gleitender Median der RR in diesem Fenster
CWT_FMAX_CAP = 1.0             # Hz: bis hierhin wird der Wavelet-Bereich bei hoher HF erweitert (HF/2,5)


class EdrError(Exception):
    """Fehler mit Anwendermeldung (zu wenige Beats, unbekannter Kanal, ...)."""


@dataclass
class EdrSignal:
    channel: str
    t: np.ndarray              # gleichmaessiges Raster [s]
    signal: np.ndarray         # gefiltertes EDR-Signal
    raw: np.ndarray            # ungefiltert, resampled
    fs: float
    settings: EdrSettings
    warnings: list = field(default_factory=list)
    hr: Optional[np.ndarray] = None   # Herzfrequenz [1/min] auf dem Raster ``t`` (gleitender Median), fuers Atemband


@dataclass
class Scalogram:
    t: np.ndarray
    freqs: np.ndarray
    power: np.ndarray          # (n_freqs, n_t), ungewichtet (auch mit HF-angepasstem Atemband)
    ridge: np.ndarray          # Hz, NaN wo Ridge verworfen
    band: Optional[tuple] = None   # (untere, obere Grenze) des HF-angepassten Atembands [Hz] je Zeitpunkt


# ── Filter ────────────────────────────────────────────────────────────────

def _sos(es: EdrSettings):
    nyq = es.fs_interp / 2
    if es.filter_type == "hp":
        return butter(es.order, es.f_low / nyq, btype="high", output="sos")
    if es.filter_type == "bp":
        return butter(es.order, [es.f_low / nyq, es.f_high / nyq], btype="band", output="sos")
    return None


def filter_gain_db(es: EdrSettings, f_hz) -> np.ndarray:
    """Verstaerkung des *Vorwaerts-Rueckwaerts*-Filters (``sosfiltfilt``, also |H|^2) in dB."""
    f = np.atleast_1d(np.asarray(f_hz, dtype=float))
    sos = _sos(es)
    if sos is None:
        return np.zeros_like(f)
    _, h = sosfreqz(sos, worN=f, fs=es.fs_interp)
    return 20 * np.log10(np.maximum(np.abs(h) ** 2, 1e-12))


def check_filter_vs_rates(es: EdrSettings, rates_hz: Sequence[float], max_loss_db: float = 3.0) -> list:
    """Warnungen, wenn der EDR-Filter erwartete/erkannte Atemraten um > ``max_loss_db`` daempft.

    Typischer Fall: Hochpass 0.15 Hz auf RR_derived bei Atmung < 9/min.
    """
    rates = np.array([r for r in rates_hz if r is not None and np.isfinite(r) and r > 0], dtype=float)
    if es.filter_type == "none" or rates.size == 0:
        return []
    gains = filter_gain_db(es, rates)
    bad = rates[gains < -max_loss_db]
    if bad.size == 0:
        return []
    lo, hi = bad.min() * 60, bad.max() * 60
    where = f"bei {lo:.1f}/min" if round(lo, 1) == round(hi, 1) else f"ab {lo:.1f} bis {hi:.1f}/min"
    return [
        f"Der EDR-Filter ({es.filter_type.upper()} {es.f_low:g} Hz, Ordnung {es.order}) daempft "
        f"Atemraten {where} um mehr als {max_loss_db:g} dB (staerkste Daempfung {gains.min():.1f} dB)."
    ]


# ── Atemband nach der Herzfrequenz ────────────────────────────────────────

def _window_medians(x: np.ndarray, lo: np.ndarray, hi: np.ndarray, min_n: int, chunk: int = 4096) -> np.ndarray:
    """``np.median(x[lo:hi])`` je Fenster (alle gemeinsam sortiert); NaN bei weniger als ``min_n`` Werten."""
    out = np.full(len(lo), np.nan)
    rows = np.flatnonzero(hi - lo >= min_n)
    for a in range(0, len(rows), chunk):
        k = rows[a:a + chunk]
        n = hi[k] - lo[k]
        pos = np.arange(n.max())
        w = np.where(pos < n[:, None], x[np.minimum(lo[k][:, None] + pos, len(x) - 1)], np.inf)
        w.sort(axis=1)
        r = np.arange(len(k))
        out[k] = 0.5 * (w[r, (n - 1) // 2] + w[r, n // 2])
    return out


def heart_rate_track(df_rr: pd.DataFrame, t: np.ndarray, win_s: float = HR_TRACK_S) -> Optional[np.ndarray]:
    """Herzfrequenz [1/min] auf dem Raster ``t``: 60 / Median der RR im gleitenden Fenster ``win_s`` (robust gegen
    einzelne Artefakte). None ohne RR."""
    if "RR_interval" not in df_rr.columns or not len(t):
        return None
    tb = df_rr["Time"].to_numpy(float)
    rr = df_rr["RR_interval"].to_numpy(float)
    ok = np.isfinite(tb) & np.isfinite(rr) & (rr > 0)
    tb, rr = tb[ok], rr[ok]
    if len(tb) < 5:
        return None
    grid = np.arange(t[0], t[-1] + 1.0, 1.0)
    lo = np.searchsorted(tb, grid - win_s / 2)
    hi = np.searchsorted(tb, grid + win_s / 2)
    med = _window_medians(rr, lo, hi, min_n=3)
    good = np.isfinite(med)
    if not good.any():
        return None
    hr = 60.0 / np.interp(grid, grid[good], med[good])
    return np.interp(t, grid, hr)


def hr_band_hz(hr_bpm, es: EdrSettings):
    """Atemband [Hz] zur Herzfrequenz: (HF/prq_max, HF/prq_min)."""
    hr = np.asarray(hr_bpm, float)
    return hr / es.prq_max / 60.0, hr / es.prq_min / 60.0


def hr_weight(freqs: np.ndarray, hr_bpm: np.ndarray, es: EdrSettings) -> np.ndarray:
    """Gewicht je (Frequenz, Zeitpunkt): |H(f)|^4 eines Butterworth-Bandpasses ``ADAPT_ORDER`` mit den Grenzen
    ``hr_band_hz`` -- wie ein vorwaerts-rueckwaerts angewandter Filter auf die Leistung. HF auf 0,5/min gerundet."""
    nyq = es.fs_interp / 2
    keys = np.round(np.asarray(hr_bpm, float) * 2) / 2
    W = np.empty((len(freqs), len(keys)))
    for key in np.unique(keys):
        lo, hi = hr_band_hz(key, es)
        hi = min(hi, 0.95 * nyq)
        lo = min(lo, 0.5 * hi)
        sos = butter(ADAPT_ORDER, [lo / nyq, hi / nyq], btype="band", output="sos")
        _, h = sosfreqz(sos, worN=freqs, fs=es.fs_interp)
        W[:, keys == key] = (np.abs(h) ** 4)[:, None]
    return W


def check_band_vs_rates(es: EdrSettings, hr_bpm: Optional[float], rates_hz: Sequence[float]) -> list:
    """Warnung, wenn erwartete Atemraten (Protokoll) ausserhalb des HF-angepassten Atembands liegen."""
    if not es.hr_adaptive or hr_bpm is None or not np.isfinite(hr_bpm):
        return []
    lo, hi = hr_band_hz(hr_bpm, es)
    out = [r for r in rates_hz if r is not None and np.isfinite(r) and r > 0 and not lo <= r <= hi]
    if not out:
        return []
    rates = ", ".join(f"{r * 60:.0f}" for r in sorted(set(out)))
    return [f"Atemband an die Herzfrequenz angepasst (HF {hr_bpm:.0f}/min: {lo * 60:.1f}-{hi * 60:.1f}/min); "
            f"erwartete Atemraten {rates}/min liegen ausserhalb und werden gedaempft."]


# ── EDR-Signal ────────────────────────────────────────────────────────────

def build_edr(df_rr: pd.DataFrame, es: EdrSettings) -> EdrSignal:
    """Beat-Zeitreihe des Kanals -> gleichmaessiges Raster -> Filter."""
    if es.channel not in EDR_CHANNELS:
        raise EdrError(f"Unbekannter EDR-Kanal: {es.channel!r}")
    if es.channel not in df_rr.columns:
        raise EdrError(f"Kanal {es.channel!r} fehlt in den Beat-Daten.")
    t_raw = df_rr["Time"].to_numpy(dtype=float)
    y_raw = df_rr[es.channel].to_numpy(dtype=float)
    ok = np.isfinite(t_raw) & np.isfinite(y_raw)
    t_raw, y_raw = t_raw[ok], y_raw[ok]
    keep = np.concatenate([[True], np.diff(t_raw) > 0])           # doppelte/rueckwaerts laufende Zeiten raus
    t_raw, y_raw = t_raw[keep], y_raw[keep]
    if len(t_raw) < 15:
        raise EdrError(f"Zu wenige Beats fuer ein EDR-Signal ({len(t_raw)}, mindestens 15).")

    t = np.arange(t_raw[0], t_raw[-1], 1.0 / es.fs_interp)
    raw = interp1d(t_raw, y_raw, kind="cubic")(t)
    sos = _sos(es)
    warnings = []
    if sos is None:
        sig = raw - raw.mean()
    else:
        if len(raw) <= 3 * (2 * len(sos) + 1) * 2:
            raise EdrError("Aufnahme zu kurz fuer diesen EDR-Filter.")
        sig = sosfiltfilt(sos, raw)
    return EdrSignal(channel=es.channel, t=t, signal=sig, raw=raw, fs=es.fs_interp,
                     settings=es, warnings=warnings, hr=heart_rate_track(df_rr, t))


# ── Wavelet + Ridge ───────────────────────────────────────────────────────

def compute_scalogram(edr: EdrSignal) -> Scalogram:
    """Morlet-CWT (wie vcgsuite) + Ridge = Argmax je Zeitpunkt, mit Savitzky-Golay geglaettet.

    Mit ``hr_adaptive`` (und bekannter Herzfrequenz) sucht der Ridge in der mit dem HF-angepassten Atemband gewichteten
    Leistung (``hr_weight``; ``Scalogram.power`` bleibt ungewichtet, damit das Bild auch die gedaempfte Blutdruckwelle
    zeigt); reicht das Band ueber ``cwt_fmax`` hinaus (hohe HF, schnelle Atmung), wird der
    Wavelet-Bereich bis HF/prq_min erweitert (hoechstens ``CWT_FMAX_CAP``)."""
    es = edr.settings
    adaptive = es.hr_adaptive and edr.hr is not None and np.isfinite(edr.hr).any()
    fmax, rmax = es.cwt_fmax, es.ridge_fmax
    if adaptive:
        need = float(np.nanmax(hr_band_hz(edr.hr, es)[1]))
        if need > fmax:                           # erst ab HF ~75/min (HF/2,5 > 0,5 Hz)
            fmax = max(fmax, min(CWT_FMAX_CAP, 0.95 * edr.fs / 2, need * 1.1))
            rmax = max(rmax, min(fmax, need))
    freqs = np.linspace(es.cwt_fmin, fmax, es.cwt_nscales)
    scales = pywt.central_frequency(WAVELET) * edr.fs / freqs
    x = edr.signal - edr.signal.mean()
    # lange Aufnahmen: Skala fuer Skala und einfach genau (24 h: 0,2 statt mehrerer GB)
    big = len(freqs) * len(x) > POWER_FLOAT64_MAX
    power = np.empty((len(freqs), len(x)), np.float32 if big else float)
    for i in range(0, len(freqs), 8):             # "fft" ist gleich bis auf Rundung (1e-14), aber mehrfach schneller
        coeffs, _ = pywt.cwt(x, scales[i:i + 8], WAVELET, sampling_period=1.0 / edr.fs, method="fft")
        power[i:i + 8] = np.abs(coeffs) ** 2
    hr_band = hr_band_hz(edr.hr, es) if adaptive else None
    band = (freqs >= es.ridge_fmin) & (freqs <= rmax)
    ridge, snr = np.empty(len(x)), np.empty(len(x))
    for a in range(0, len(x), RIDGE_CHUNK):       # Bild bleibt ungewichtet, nur der Ridge sieht das Atemband
        part = slice(a, a + RIDGE_CHUNK)
        pb = power[band, part]
        if adaptive:
            pb = pb * hr_weight(freqs[band], edr.hr[part], es)
        ridge[part] = freqs[band][pb.argmax(axis=0)]
        snr[part] = pb.max(axis=0) / np.maximum(np.median(pb, axis=0), 1e-30)
    wl = min(51, len(ridge) - (1 - len(ridge) % 2))
    if wl >= 5:
        ridge = savgol_filter(ridge, window_length=wl, polyorder=1)
    if es.ridge_min_snr > 0:                      # Ridge verwerfen, wo sich keine Spitze abhebt
        ridge = np.where(snr < es.ridge_min_snr, np.nan, ridge)
    edge = int(es.ridge_edge_s * edr.fs)
    if edge > 0:                                  # CWT-Randeffekt: Anfang/Ende sind nicht belastbar
        ridge = ridge.copy()
        ridge[:edge] = np.nan
        ridge[-edge:] = np.nan
    return Scalogram(t=edr.t, freqs=freqs, power=power, ridge=ridge, band=hr_band)


# ── Gleitendes Spektrum (Kubios-aehnlich) ─────────────────────────────────

def beat_series_uniform(df_rr: pd.DataFrame, col: str, fs: float = 4.0, margin: float = 1.0):
    """Beat-Reihe ``col`` kubisch auf ein gleichmaessiges Raster (ohne Filter)."""
    t_b = df_rr["Time"].to_numpy(dtype=float)
    y = df_rr[col].to_numpy(dtype=float)
    t = np.arange(t_b[0] + margin, t_b[-1] - margin, 1.0 / fs)
    return t, interp1d(t_b, y, kind="cubic")(t)


def _detrend_rows(Y: np.ndarray) -> np.ndarray:
    """Ausgleichsgerade je Zeile abziehen (gleichmaessiges Raster), wie ``scipy.signal.detrend(type="linear")``."""
    x = np.arange(Y.shape[1]) - (Y.shape[1] - 1) / 2
    Y = Y - Y.mean(axis=1, keepdims=True)
    return Y - (Y @ x)[:, None] / (x @ x) * x


def sliding_spectrum(t: np.ndarray, y: np.ndarray, win_s: float = 60.0, step_s: float = 1.0,
                     nfft: int = 2048):
    """Leistungsspektren im gleitenden Hann-Fenster (linear detrendet). -> (f, t_center, P[f, t])."""
    fs = 1.0 / float(np.median(np.diff(t)))
    n = int(win_s * fs)
    if len(y) <= n:
        raise EdrError(f"Aufnahme ({len(y) / fs:.0f} s) kuerzer als das Spektrumsfenster ({win_s:.0f} s).")
    w = get_window("hann", n)
    f = np.fft.rfftfreq(nfft, 1 / fs)
    starts = np.arange(0, len(y) - n, max(1, int(step_s * fs)))
    wins = np.lib.stride_tricks.sliding_window_view(y, n)[starts]
    P = np.empty((len(f), len(starts)))
    for a in range(0, len(starts), 512):          # blockweise: Speicher bei langen Aufnahmen
        spec = np.fft.rfft(_detrend_rows(wins[a:a + 512]) * w, nfft, axis=1)
        P[:, a:a + 512] = (spec.real ** 2 + spec.imag ** 2).T
    return f, t[starts] + win_s / 2, P


def spectrum_ridge(f: np.ndarray, P: np.ndarray, f_lo: float = 0.07, f_hi: float = 0.45,
                   min_snr: float = 6.0) -> np.ndarray:
    """Atemfrequenz je Spalte; NaN, wenn die Spitze < ``min_snr`` x Median des Bands ist oder am Bandrand liegt."""
    band = (f >= f_lo) & (f <= f_hi)
    Pb = P[band]
    k = Pb.argmax(0)
    ridge = f[band][k].astype(float)
    snr = Pb.max(0) / np.maximum(np.median(Pb, 0), 1e-30)
    ridge[snr < min_snr] = np.nan
    ridge[(k == 0) | (k == Pb.shape[0] - 1)] = np.nan   # Maximum am Bandrand = Spitze liegt ausserhalb
    return ridge


def smooth_rate(t: np.ndarray, ridge: np.ndarray, size_s: float = 15.0) -> Callable[[float], float]:
    """Ridge -> glatte Funktion f_Atem(t) (Luecken interpoliert, Medianfilter)."""
    r = pd.Series(ridge).interpolate(limit_direction="both").to_numpy()
    if not np.isfinite(r).any():
        raise EdrError("Keine Atemfrequenz erkennbar (Ridge leer).")
    step = float(np.median(np.diff(t)))
    r = median_filter(r, size=max(1, int(size_s / step)) | 1, mode="nearest")
    return interp1d(t, r, bounds_error=False, fill_value=(r[0], r[-1]))


# ── Schmalband-Amplitude ──────────────────────────────────────────────────

@dataclass
class Narrowband:
    t: np.ndarray
    amp: np.ndarray            # Halbamplitude in Einheiten der Reihe x scale
    noise: np.ndarray          # Median der Amplituden bei Nachbarfrequenzen
    snr: np.ndarray            # amp / noise (~1 = nichts ueber dem Rauschboden)


_NOISE_OFFSETS = np.array([-0.06, -0.05, -0.04, -0.03, 0.03, 0.04, 0.05, 0.06])


def narrowband_amplitude(t_beats: np.ndarray, x: np.ndarray, f_of_t: Callable[[float], float],
                         centers: np.ndarray, win_s: float = 45.0, scale: float = 1.0,
                         min_beats: int = 12) -> Narrowband:
    """Komplexer Modulationskoeffizient bei f_Atem(t) direkt auf den Beat-Zeiten.

    ``z = (2/N) * sum x_i exp(-2 pi i f (t_i - t_k))`` je Fenster (linear detrendet). Keine
    Interpolation, kein Bandpass-Einschwingen; Methode des Atemprojekts. Zu wenige Beats -> NaN.
    """
    t_beats = np.asarray(t_beats, float); x = np.asarray(x, float)
    amp, noise = [], []
    centers = np.asarray(centers, float)
    for tk, fk in zip(centers, np.broadcast_to(np.asarray(f_of_t(centers), float), centers.shape)):   # f_of_t darf konstant sein
        m = np.abs(t_beats - tk) <= win_s / 2
        if m.sum() < min_beats:
            amp.append(np.nan); noise.append(np.nan); continue
        ti, xi = t_beats[m] - tk, x[m]
        tc = ti - ti.mean()
        xi = xi - xi.mean()
        xi = xi - (tc @ xi) / (tc @ tc) * tc                      # linear detrendet
        f = np.append(fk, (fk + _NOISE_OFFSETS)[fk + _NOISE_OFFSETS > 0.04])
        z = np.abs(np.exp(-2j * np.pi * np.outer(f, ti)) @ xi) * (2.0 / len(ti)) * scale
        amp.append(z[0])
        noise.append(np.median(z[1:]))
    amp, noise = np.array(amp), np.array(noise)
    with np.errstate(divide="ignore", invalid="ignore"):
        snr = amp / noise
    return Narrowband(t=np.asarray(centers, float), amp=amp, noise=noise, snr=snr)


# ── Fensterwerte ──────────────────────────────────────────────────────────

@dataclass
class WindowSummary:
    t0: float
    t1: float
    n_beats: int
    f_resp: Optional[float]            # Hz: Median des Ridge im Fenster, bzw. die gewaehlte Quelle (core/fusion)
    rpm: Optional[float]
    rsa_narrowband_ms: Optional[float]
    rsa_snr: Optional[float]
    notes: list = field(default_factory=list)


def ridge_rate(scalo: Scalogram, t0: float, t1: float) -> Optional[float]:
    """Median des Ridge im Fenster [Hz], None ohne gueltigen Ridge."""
    m = (scalo.t >= t0) & (scalo.t <= t1)
    r = scalo.ridge[m]
    return float(np.nanmedian(r)) if m.any() and np.isfinite(r).any() else None


def window_summary(df_rr: pd.DataFrame, scalo: Scalogram, t0: float, t1: float,
                   f_resp: Optional[float] = None, from_ridge: bool = True) -> WindowSummary:
    """Atemfrequenz und Schmalband-RSA-Amplitude [ms] im Analysefenster [t0, t1]. Atemfrequenz aus dem Ridge, mit
    ``from_ridge=False`` die uebergebene ``f_resp`` [Hz] (andere Quelle, core/fusion; None = keine)."""
    w = df_rr[(df_rr["Time"] >= t0) & (df_rr["Time"] <= t1)]
    notes = []
    if from_ridge:
        f_resp = ridge_rate(scalo, t0, t1)
    amp = snr = None
    if len(w) < 15:
        notes.append(f"Nur {len(w)} Beats im Fenster (mindestens 15).")
    elif f_resp is None:
        notes.append("Keine Atemfrequenz im Fenster erkennbar.")
    else:
        nb = narrowband_amplitude(w["Time"].to_numpy(), w["RR_interval"].to_numpy(),
                                  lambda _t: f_resp, [(t0 + t1) / 2], win_s=t1 - t0, scale=1000.0)
        amp, snr = float(nb.amp[0]), float(nb.snr[0])
        if snr < 2:
            notes.append(f"RSA-Amplitude liegt am Rauschboden (SNR {snr:.1f}).")
    return WindowSummary(t0=t0, t1=t1, n_beats=len(w), f_resp=f_resp,
                         rpm=None if f_resp is None else f_resp * 60,
                         rsa_narrowband_ms=amp, rsa_snr=snr, notes=notes)


# ── Kopplung RR <-> Amplitude (ist die RR-Schwingung Atmung?) ──────────────

COUPLING_MIN_S = 120.0        # ausgewerteter Bereich: Analysefenster, mindestens so lang (zentriert)
COUPLING_SEG_S = 30.0         # Welch-Segment, 50 % Ueberlappung -> Aufloesung 2/min
COUPLING_BAND = (3.0, 30.0)   # /min
COUPLING_MIN_COH = 0.5        # Kohaerenz, ab der RR und Amplitude als gekoppelt gelten
COUPLING_MIN_DIFF = 3.0       # /min: so weit muss die staerkste RR-Schwingung von der gekoppelten abweichen


@dataclass
class Coupling:
    """Atmung moduliert RR (RSA) und die Amplitude (mechanisch) gemeinsam; Blutdruckwellen (~0,1 Hz, Mayer-Wellen)
    vor allem das RR. Bei hoher Herzfrequenz ist die RSA schwach, dann kann die staerkste RR-Schwingung keine Atmung
    sein (Unicorn-Aufnahme, ~120/min: RR-Gipfel 6,5/min ohne Kopplung, gekoppelt 24/min mit Kohaerenz 0,83)."""
    amp_channel: str
    t0: float
    t1: float
    rr_peak_bpm: float            # staerkste RR-Schwingung im Band
    coh_at_rr_peak: float         # Kohaerenz RR <-> Amplitude dort
    coupled_bpm: Optional[float]  # Frequenz mit hoechster (Amplitudenleistung x Kohaerenz), wenn gekoppelt
    coupled_coh: float

    @property
    def rr_not_resp(self) -> bool:
        """Die staerkste RR-Schwingung liegt deutlich neben der Frequenz, bei der RR und Amplitude am staerksten gemeinsam
        schwingen: vermutlich keine Atmung. (Nicht: "bei der RR-Spitze ungekoppelt" -- Blutdruckwellen veraendern auch
        das Schlagvolumen und damit die Amplitude etwas; an der Unicorn-Aufnahme war die Kohaerenz dort in 39 % der
        60-s-Fenster >= 0,5, die Amplitude schwang aber jeweils viel staerker bei 22-26/min.)"""
        return self.coupled_bpm is not None and abs(self.coupled_bpm - self.rr_peak_bpm) > COUPLING_MIN_DIFF


def rr_amplitude_coupling(df_rr: pd.DataFrame, window: tuple, amp_channel: Optional[str] = None,
                          fs: float = 4.0, hr_bpm: Optional[float] = None,
                          es: Optional[EdrSettings] = None) -> Optional[Coupling]:
    """Kohaerenz zwischen RR und mechanischem EDR-Kanal um das Analysefenster. None, wenn kein Amplitudenkanal da
    ist oder die Aufnahme zu kurz ist. Mit ``hr_bpm`` und ``es.hr_adaptive`` wird die gekoppelte Frequenz zusaetzlich
    mit dem HF-angepassten Atemband gewichtet (wie der Ridge); die staerkste RR-Schwingung bleibt ungewichtet."""
    from scipy.signal import csd, welch
    from .settings import amplitude_channel
    ch = amp_channel or amplitude_channel(df_rr.columns)
    if ch is None or ch not in df_rr.columns:
        return None
    d = df_rr[np.isfinite(df_rr["RR_interval"]) & np.isfinite(df_rr[ch])]
    # RR-Spruenge (verpasste/doppelte Schlaege, > 20 % vom gleitenden Median) verteilen Leistung ueber alle Frequenzen
    # und druecken die Kohaerenz; hier unabhaengig von der (optionalen) Artefaktkorrektur auslassen
    rr_b = d["RR_interval"].to_numpy(float)
    med = pd.Series(rr_b).rolling(11, center=True, min_periods=3).median().to_numpy()
    d = d[np.abs(rr_b - med) <= 0.2 * med]
    if len(d) < 15:
        return None
    lo, hi = float(d["Time"].iloc[0]) + 1.0, float(d["Time"].iloc[-1]) - 1.0
    length = min(max(float(window[1] - window[0]), COUPLING_MIN_S), hi - lo)
    if length < 2 * COUPLING_SEG_S:
        return None
    c = 0.5 * (window[0] + window[1])
    t0 = min(max(lo, c - length / 2), hi - length)
    t1 = t0 + length
    t, rr = beat_series_uniform(d, "RR_interval", fs=fs)
    _, amp = beat_series_uniform(d, ch, fs=fs)
    m = (t >= t0) & (t <= t1)
    nps = int(COUPLING_SEG_S * fs)
    f, pxx = welch(rr[m], fs=fs, nperseg=nps, detrend="linear")
    _, pyy = welch(amp[m], fs=fs, nperseg=nps, detrend="linear")
    _, pxy = csd(rr[m], amp[m], fs=fs, nperseg=nps, detrend="linear")
    coh = np.abs(pxy) ** 2 / np.maximum(pxx * pyy, 1e-30)
    adaptive = es is not None and es.hr_adaptive and hr_bpm is not None and np.isfinite(hr_bpm)
    hi = COUPLING_BAND[1]
    if adaptive:                                  # schnelle Atmung bei hoher HF (bis HF/2,5) nicht abschneiden
        hi = max(hi, min(0.95 * fs / 2 * 60, hr_bpm / es.prq_min))
    band = (f * 60 >= COUPLING_BAND[0]) & (f * 60 <= hi)
    fb, cb = f[band] * 60, coh[band]
    i = int(np.argmax(pxx[band]))
    w = hr_weight(f[band], np.array([hr_bpm]), es)[:, 0] if adaptive else 1.0
    k = int(np.argmax(pyy[band] * cb * w))
    return Coupling(amp_channel=ch, t0=t0, t1=t1, rr_peak_bpm=float(fb[i]), coh_at_rr_peak=float(cb[i]),
                    coupled_bpm=float(fb[k]) if cb[k] >= COUPLING_MIN_COH else None, coupled_coh=float(cb[k]))
