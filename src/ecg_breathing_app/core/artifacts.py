"""Artefakterkennung/-korrektur fuer die RR-Reihe.

Zwei Verfahren (``ArtifactSettings.method``):

``resp_model`` (Standard) -- Atemphasen-Vergleich: ein Schlag ist ein Artefakt, wenn sein RR (relativ zum Mittel
    ueber einen Atemzyklus) ausserhalb der Spanne liegt, die die Nachbarzyklen bei aehnlicher *Atemphase* zeigen
    (±``width_beats`` Schlaege), plus Toleranz ``max(min_dev_ms, k_sigma·Streuung)``. Die Atemfrequenz kommt aus dem
    EDR (``Rpeak_r``), nicht aus dem RR; die Phase folgt Frequenzrampen. Die Spanne statt eines Punktmodells ist
    wichtig: bei langsamer Atmung springt der RR in einem Schlag um ~500 ms, die Sprungposition schwankt um einen
    Schlag gegen die Atemphase -- jedes Punktmodell (auch Sinus + Oberwellen) markiert dann die echten RSA-Spitzen.
    Regeln: physiologische Grenzen, erster Schlag (RR nicht definiert), RR ≈ 2x bzw. < 0.6x der Erwartung
    (fehlender/zusaetzlicher Schlag); Serien laenger als ``max_run`` Schlaege gelten als Physiologie.

Korrektur (beide Verfahren, ``plan_correction``): Erwartung je Schlag nur aus *gueltigen* Schlaegen -- kubischer Spline
    durch sie, bei schneller Atmung (wenige Schlaege je Atemzug) das Atemmodell (Zyklusmittel ohne Artefakte + Median
    der Nachbarzyklen bei gleicher Phase). Gleicht ein Nachbarschlag die Abweichung aus (vorzeitiger Schlag ->
    kurzes RR, danach kompensatorische Pause), wird er mitkorrigiert (``partner``) und die RR der Gruppe werden so
    verteilt, dass die Gesamtzeit bleibt (= die Schlagzeit wird an die erwartete Stelle verschoben). Sonst (fehlender
    oder zusaetzlicher Schlag, einzelner Ausreisser) wird das RR durch die Erwartung ersetzt.

``mahalanobis`` (alt) -- Lipponen-&-Tarvainen-Logik auf einer Mahalanobis-Distanz ueber mehrere Beat-Features
    (Zelle 27 aus BeyondSingleLeadEDR.ipynb). Markiert bei langsamer Atmung echte RSA-Maxima (siehe README).

Adaptive Artefakterkennung/-korrektur auf Basis der Mahalanobis-Distanz (altes Verfahren):

Herkunft: ``adaptive_mahalanobis_correction`` aus
``MA_PythonCode/ExecutableFolder/BeyondSingleLeadEDR.ipynb`` (Zelle 27); Logik analog zu
Lipponen & Tarvainen 2019 (dRR/mRR), aber auf einer Mahalanobis-Distanz ueber mehrere
Beat-Features statt nur auf RR.

Gegenueber dem Original: vektorisiert (gleitende Fenster ueber pandas, Ergebnis identisch;
siehe tests/test_artifacts.py), singulaere Kovarianz wird ueber die Pseudoinverse
aufgefangen, nicht-endliche Beats gelten als Artefakt, Erkennung und Korrektur sind getrennt.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline

PARTNER_MIN_S = 0.03       # Ausgleichsschlag: weicht mindestens so weit (und >= 40 % der Serienabweichung) gegenlaeufig ab
PARTNER_SIGMA = 3.0        # ... und mindestens so viele Vorhersagefehler (lokal) der Erwartung
PARTNER_MATCH = 0.6        # Rest |Serie + Ausgleich| hoechstens dieser Anteil der Serienabweichung
TIME_TOL = 0.15            # Gruppe darf zeiterhaltend verteilt werden, wenn ihre Summe so nah an der Erwartung liegt
SPLINE_MAX_RUN = 4         # laengere Luecken: kein Spline (schwingt ueber), Atemmodell bzw. linear


@dataclass
class ArtifactResult:
    df: pd.DataFrame          # korrigiert (correct=True) oder unveraendert
    mask: np.ndarray          # bool je Beat
    distances: np.ndarray
    dD_norm: np.ndarray
    mD_norm: np.ndarray
    th1: np.ndarray
    th2: np.ndarray
    n_features_used: int
    warning: str = ""
    # Atemmodell / manuelle Eingriffe (alt: leer)
    kind: Optional[np.ndarray] = None          # 0 ok, 1 Ausreisser, 2 fehlender, 3 zusaetzlicher Schlag, 4 Grenzwert, 5 erster Schlag
    pred: Optional[np.ndarray] = None          # Modellvorhersage je Schlag [s]
    auto_mask: Optional[np.ndarray] = None     # nur automatisch (``mask`` = mit manuellen Eingriffen)
    manual_add: set = field(default_factory=set)
    manual_remove: set = field(default_factory=set)
    method: str = "mahalanobis"
    f_resp_known: bool = True
    params: Optional[object] = None            # ``ArtifactSettings`` dieser Erkennung (Kopie; fuer „An Markierungen anpassen“)
    # Korrektur (plan_correction): Atemmodell-Anteil der Erwartung und mitkorrigierte Ausgleichsschlaege
    exp_dev: Optional[np.ndarray] = None       # Median der Nachbarzyklen bei gleicher Phase relativ zum Zyklusmittel [s]
    exp_half: Optional[np.ndarray] = None      # halber Atemzyklus je Schlag [s]
    partner: Optional[np.ndarray] = None       # bool: nicht markiert, aber als Ausgleich mitkorrigiert
    expected: Optional[np.ndarray] = None      # Erwartung je Schlag aus den gueltigen Schlaegen [s]

    def __post_init__(self):
        if self.auto_mask is None:
            self.auto_mask = self.mask.copy()
        if self.partner is None:
            self.partner = np.zeros(len(self.mask), bool)

    @property
    def n_artifacts(self) -> int:
        return int(self.mask.sum())

    @property
    def excluded(self) -> np.ndarray:
        """Markierte und mitkorrigierte Schlaege (fuer „aus HRV ausschliessen“)."""
        return self.mask | self.partner


def _local_iqd(x: np.ndarray, w: int) -> np.ndarray:
    half = w // 2
    r = pd.Series(x).rolling(2 * half + 1, center=True, min_periods=1)
    return (r.quantile(0.75) - r.quantile(0.25)).to_numpy()


def _local_median_diff(x: np.ndarray, w: int) -> np.ndarray:
    half = w // 2
    med = pd.Series(x).rolling(2 * half + 1, center=True, min_periods=1).median().to_numpy()
    return x - med


def mahalanobis_distances(X: np.ndarray) -> tuple[np.ndarray, str]:
    """Mahalanobis-Distanz je Zeile zu Mittelwert/Kovarianz der Matrix X (n x p)."""
    diff = X - X.mean(axis=0)
    cov = np.atleast_2d(np.cov(X, rowvar=False))
    warning = ""
    if np.linalg.matrix_rank(cov) < cov.shape[0]:
        warning = "Kovarianzmatrix singulaer (korrelierte/konstante Features) - Pseudoinverse verwendet."
    inv = np.linalg.pinv(cov)
    d2 = np.einsum("ij,jk,ik->i", diff, inv, diff)
    return np.sqrt(np.clip(d2, 0, None)), warning


def _maha_prepare(df: pd.DataFrame, feature_cols, time_col: str = "Time"):
    """Mahalanobis-Distanz je Beat (unabhaengig von Fenstern und Faktor a)
    -> (distances, dist_filled, finite, n_features_used, warning)."""
    feature_cols = list(feature_cols)
    missing = [c for c in [time_col, *feature_cols] if c not in df.columns]
    if missing:
        raise ValueError(f"Spalten fehlen: {missing}")
    n = len(df)
    if n < 10:
        raise ValueError(f"Zu wenige Beats fuer die Artefakterkennung ({n}).")
    X_all = df[feature_cols].to_numpy(dtype=float)
    finite = np.isfinite(X_all).all(axis=1)
    # konstante Features tragen nichts bei und machen die Kovarianz singulaer
    keep = X_all[finite].std(axis=0) > 1e-12
    if keep.sum() == 0:
        raise ValueError("Alle gewaehlten Features sind konstant.")
    d_fin, warning = mahalanobis_distances(X_all[finite][:, keep])
    distances = np.full(n, np.nan)
    distances[finite] = d_fin
    # nicht-endliche Beats: Distanz durch Nachbarn ersetzen, damit dD/mD definiert bleiben
    dist_filled = pd.Series(distances).interpolate(limit_direction="both").to_numpy()
    return distances, dist_filled, finite, int(keep.sum()), warning


def detect_and_correct(df: pd.DataFrame, feature_cols, time_col: str = "Time",
                       window_drr: int = 91, window_mrr: int = 11, a: float = 5.2,
                       correct: bool = True) -> ArtifactResult:
    """Artefakte je Beat erkennen; bei ``correct=True`` linear ueber sie interpolieren.

    Raises
    ------
    ValueError  bei fehlenden Spalten oder zu wenigen Beats.
    """
    feature_cols = list(feature_cols)
    t = df[time_col].to_numpy(dtype=float) if time_col in df.columns else None
    distances, dist_filled, finite, n_used, warning = _maha_prepare(df, feature_cols, time_col)

    dD = np.diff(dist_filled, prepend=dist_filled[0])
    th1 = a * _local_iqd(dD, window_drr) + 1e-6
    dD_norm = dD / th1
    mD = _local_median_diff(dist_filled, window_mrr)
    th2 = a * _local_iqd(mD, window_mrr) + 1e-6
    mD_norm = mD / th2

    mask = (np.abs(dD_norm) > 1) | (np.abs(mD_norm) > 1) | ~finite

    out = df.copy()
    good = ~mask
    if correct and mask.any():
        if good.sum() < 2:
            warning = (warning + " " if warning else "") + "Zu wenige saubere Beats zur Interpolation - nichts korrigiert."
        else:
            for col in feature_cols:
                z = out[col].to_numpy(dtype=float)
                z[mask] = np.interp(t[mask], t[good], z[good])
                out[col] = z
            if "RR_interval" in feature_cols and "RR_derived" in out.columns:
                out["RR_derived"] = out["RR_interval"]

    return ArtifactResult(df=out, mask=mask, distances=distances, dD_norm=dD_norm,
                          mD_norm=mD_norm, th1=th1, th2=th2,
                          n_features_used=n_used, warning=warning)


# ══════════════════════════════════════════════════════════════════════════
#  Atemmodell
# ══════════════════════════════════════════════════════════════════════════

KIND_NAMES = {0: "ok", 1: "outlier", 2: "missed", 3: "extra", 4: "limits", 5: "start"}


def estimate_resp_frequency(df_rr: pd.DataFrame):
    """Atemfrequenz f(t) [Hz] aus dem mechanischen EDR-Kanal (``Rpeak_r``, beim Einkanal ``QRS_amp``; unabhaengig vom
    RR). -> (callable | None, Hinweis)."""
    from .edr import EdrError, beat_series_uniform, sliding_spectrum, smooth_rate, spectrum_ridge
    from .settings import amplitude_channel
    ch = amplitude_channel(df_rr.columns)
    if ch is None:
        return None, "Atemfrequenz nicht bestimmbar (kein Amplitudenkanal) - nur lokaler Trend"
    t, y = beat_series_uniform(df_rr, ch)
    dur = float(t[-1] - t[0])
    try:
        win = min(60.0, 0.7 * dur)
        if win < 20:
            raise EdrError("kurz")
        f, tc, P = sliding_spectrum(t, y, win_s=win)
        ridge = spectrum_ridge(f, P, 0.07, 0.45, min_snr=6.0)
        if np.isfinite(ridge).mean() < 0.3:                  # kaum Fenster mit erkennbarer Atmung -> kein Atemsignal
            raise EdrError("kein Atemsignal")
        return smooth_rate(tc, ridge, 15.0), ""
    except EdrError:
        pass
    # Rueckfall: eine feste Atemfrequenz aus dem Spektrum der ganzen Aufnahme
    if dur >= 15:
        yy = y - np.polyval(np.polyfit(t, y, 1), t)
        w = np.hanning(len(yy))
        P = np.abs(np.fft.rfft(yy * w, 4096)) ** 2
        fr = np.fft.rfftfreq(4096, float(np.median(np.diff(t))))
        band = (fr >= 0.07) & (fr <= 0.45)
        if band.any() and P[band].max() >= 15.0 * np.median(P[band]):      # Rauschen erreicht ~8x, Atmung >> 15x
            f0 = float(fr[band][P[band].argmax()])
            return (lambda tt, f0=f0: np.full_like(np.asarray(tt, float), f0)), "feste Atemfrequenz (Aufnahme zu kurz fuer zeitaufgeloeste)"
    return None, "Atemfrequenz nicht bestimmbar - nur lokaler Trend"


def _phase(t_beats: np.ndarray, f_fn) -> np.ndarray:
    grid = np.arange(t_beats[0] - 1.0, t_beats[-1] + 1.0, 0.05)
    phi = 2 * np.pi * np.cumsum(np.asarray(f_fn(grid), float)) * 0.05
    return np.interp(t_beats, grid, phi)


def _runs_longer_than(mask: np.ndarray, max_run: int) -> np.ndarray:
    """Maske der Beats, die in Serien aufeinanderfolgender markierter Beats > ``max_run`` liegen."""
    m = np.asarray(mask, bool)
    long_ = np.zeros(len(m), bool)
    if not m.any():
        return long_
    edges = np.diff(np.r_[0, m.astype(np.int8), 0])
    for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        if b - a > max_run:
            long_[a:b] = True
    return long_


@dataclass
class _RespPrep:
    """Was der Atemphasen-Vergleich unabhaengig von den Regelparametern braucht (einmal je Aufnahme)."""
    t: np.ndarray
    rr: np.ndarray
    finite: np.ndarray
    note: str
    has_resp: bool
    f: np.ndarray = None          # Atemfrequenz je Schlag [Hz]
    m: np.ndarray = None          # Zyklusmittel des RR
    d: np.ndarray = None          # Abweichung vom Zyklusmittel (ohne Atemsignal: RR selbst)
    cyc: np.ndarray = None        # Atemzyklus je Schlag
    psi: np.ndarray = None        # Atemphase je Schlag
    by_cycle: dict = None


def _resp_prepare(df_rr: pd.DataFrame) -> _RespPrep:
    n = len(df_rr)
    if n < 20:
        raise ValueError(f"Zu wenige Beats fuer die Artefakterkennung ({n}).")
    t = df_rr["Time"].to_numpy(float)
    rr = df_rr["RR_interval"].to_numpy(float)
    finite = np.isfinite(rr) & np.isfinite(t)
    f_fn, note = estimate_resp_frequency(df_rr)
    if f_fn is None:
        return _RespPrep(t=t, rr=rr, finite=finite, note=note, has_resp=False, d=rr)
    f = np.asarray(f_fn(t), float)
    phi = _phase(t, f_fn)
    cyc = np.floor(phi / (2 * np.pi)).astype(int)
    psi = np.mod(phi, 2 * np.pi)
    # Zyklusmittel (entfernt die RSA, laesst langsame Aenderungen) und Abweichung davon
    m = np.empty(n)
    for i in range(n):
        half = 0.5 / max(f[i], 0.05)
        a, b = np.searchsorted(t, t[i] - half), np.searchsorted(t, t[i] + half, side="right")
        m[i] = np.nanmean(rr[a:b])
    by_cycle: dict = {}
    for i, c in enumerate(cyc):
        by_cycle.setdefault(int(c), []).append(i)
    by_cycle = {c: np.asarray(ix) for c, ix in by_cycle.items()}
    return _RespPrep(t=t, rr=rr, finite=finite, note=note, has_resp=True, f=f, m=m, d=rr - m, cyc=cyc, psi=psi,
                     by_cycle=by_cycle)


def _resp_span(prep: _RespPrep, width_beats: float, neighbor_cycles: int):
    """Vergleichsspanne je Schlag -> (lo, hi, spread, pred); NaN, wo zu wenige Vergleichswerte vorliegen.

    Mit Atemsignal: Abweichungen ``d`` der Nachbarzyklen (±``neighbor_cycles``) bei aehnlicher Atemphase
    (±``width_beats`` Schlaege). Ohne: lokaler Median der ±8 Nachbarschlaege (lo = hi = Median).
    """
    n = len(prep.t)
    lo, hi, spread, pred = (np.full(n, np.nan) for _ in range(4))
    rr, finite = prep.rr, prep.finite
    if not prep.has_resp:
        for i in range(n):
            if not finite[i]:
                continue
            seg = rr[max(0, i - 8):i + 9]
            seg = np.delete(seg, i - max(0, i - 8))
            seg = seg[np.isfinite(seg)]
            if len(seg) < 6:
                continue
            med = float(np.median(seg))
            lo[i] = hi[i] = pred[i] = med
            spread[i] = 1.4826 * float(np.median(np.abs(seg - med)))
        return lo, hi, spread, pred
    f, m, d, cyc, psi = prep.f, prep.m, prep.d, prep.cyc, prep.psi
    C = neighbor_cycles
    for i in range(n):
        if not finite[i]:
            continue
        w = min(np.pi, width_beats * 2 * np.pi * max(f[i], 0.05) * max(m[i], 0.2))   # Phasenbreite von width_beats Schlaegen
        vals = []
        for dc in range(-C, C + 1):
            if dc == 0:
                continue
            idx = prep.by_cycle.get(int(cyc[i]) + dc)
            if idx is None:
                continue
            near = idx[np.abs(np.angle(np.exp(1j * (psi[idx] - psi[i])))) <= w]
            near = near[finite[near]]
            if len(near):
                vals.append(d[near])
        if not vals:
            continue
        vals = np.concatenate(vals)
        if len(vals) < 3:
            continue
        med = float(np.median(vals))
        lo[i], hi[i] = vals.min(), vals.max()
        spread[i] = 1.4826 * float(np.median(np.abs(vals - med)))
        pred[i] = m[i] + med
    return lo, hi, spread, pred


def _resp_flag(prep: _RespPrep, span, k_sigma: float, min_dev_ms: float) -> np.ndarray:
    """Schlaege ausserhalb der Spanne ± ``max(min_dev_ms, k_sigma·Streuung)``."""
    lo, hi, spread, _ = span
    ok = np.isfinite(lo)
    margin = np.maximum(min_dev_ms / 1000.0, k_sigma * spread[ok])
    d = prep.d[ok]
    flag = np.zeros(len(lo), bool)
    flag[ok] = (d < lo[ok] - margin) | (d > hi[ok] + margin)
    return flag


def _resp_kind(prep: _RespPrep, flag: np.ndarray, pred: np.ndarray, params) -> tuple[np.ndarray, int]:
    """Regeln auf die Rohmarkierung: lange Serien freigeben, Art bestimmen, Grenzwerte, erster Schlag -> (kind, n_long)."""
    flag = flag.copy()
    long_run = _runs_longer_than(flag, params.max_run)
    flag &= ~long_run
    rr = prep.rr
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = rr / np.where(pred > 0, pred, np.nan)
    kind = np.zeros(len(rr), int)
    kind[flag] = 1
    kind[flag & (ratio >= 1.7)] = 2
    kind[flag & (ratio <= 0.6)] = 3
    kind[~prep.finite | (rr * 1000 < params.rr_min_ms) | (rr * 1000 > params.rr_max_ms)] = 4
    kind[0] = 5                                            # erster Schlag: RR hat keinen Vorgaenger (aufgefuellt)
    return kind, int(long_run.sum())


def detect_resp_model(df_rr: pd.DataFrame, params, correct: bool = False) -> ArtifactResult:
    """Artefakte je Schlag per Atemphasen-Vergleich + Regeln; ``params`` = ``ArtifactSettings``."""
    prep = _resp_prepare(df_rr)
    span = _resp_span(prep, params.width_beats, params.neighbor_cycles)
    pred = span[3]
    kind, n_long = _resp_kind(prep, _resp_flag(prep, span, params.k_sigma, params.min_dev_ms), pred, params)
    mask = kind > 0
    parts = []
    if prep.note:
        parts.append(f"Atemphasen-Vergleich: {prep.note}.")
    if n_long:
        parts.append(f"{n_long} Beat(s) in Abweichungsserien > {params.max_run} Schlaege nicht markiert (vermutlich physiologisch).")
    res = ArtifactResult(df=df_rr.copy(), mask=mask, distances=np.array([]), dD_norm=np.array([]), mD_norm=np.array([]),
                         th1=np.array([]), th2=np.array([]), n_features_used=0, warning=" ".join(parts), kind=kind,
                         pred=pred, auto_mask=mask.copy(), method="resp_model", f_resp_known=prep.has_resp)
    if prep.has_resp:
        res.exp_dev = pred - prep.m
        res.exp_half = 0.5 / np.maximum(prep.f, 0.05)
    df = update_correction(res, df_rr, correct)
    if df is not df_rr:
        res.df = df
    return res


def _run_lengths(mask: np.ndarray) -> np.ndarray:
    """Laenge der Serie markierter Schlaege, in der ein Schlag liegt (0 fuer unmarkierte)."""
    out = np.zeros(len(mask), int)
    for a, b in _runs(mask):
        out[a:b] = b - a
    return out


def _runs(mask: np.ndarray) -> list:
    """[(Anfang, Ende)) der Serien markierter Schlaege."""
    m = np.asarray(mask, bool)
    edges = np.diff(np.r_[0, m.astype(np.int8), 0])
    return list(zip(np.flatnonzero(edges == 1).tolist(), np.flatnonzero(edges == -1).tolist()))


def _clean_cycle_mean(t: np.ndarray, rr: np.ndarray, good: np.ndarray, half: np.ndarray) -> np.ndarray:
    """Mittel der gueltigen RR innerhalb ±``half`` um jeden Schlag (NaN ohne gueltige)."""
    cs_v = np.r_[0.0, np.cumsum(np.where(good, rr, 0.0))]
    cs_n = np.r_[0, np.cumsum(good.astype(int))]
    a = np.searchsorted(t, t - half)
    b = np.searchsorted(t, t + half, side="right")
    n = cs_n[b] - cs_n[a]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, (cs_v[b] - cs_v[a]) / np.maximum(n, 1), np.nan)


def expected_rr(t: np.ndarray, rr: np.ndarray, bad: np.ndarray, exp_dev: Optional[np.ndarray] = None,
                exp_half: Optional[np.ndarray] = None) -> np.ndarray:
    """Erwartetes RR je Schlag nur aus den gueltigen Schlaegen (ohne ``bad``) [s].

    Kubischer Spline durch die gueltigen Schlaege; mit Atemmodell (``exp_dev``/``exp_half`` aus dem
    Atemphasen-Vergleich) gewichtet nach Schlaegen je Atemzug: <= 4 nur Modell, >= 12 nur Spline. Synthetisch
    (HF 70-120, Atmung 6-24/min, Luecken 1-3 Schlaege) 5-33 ms mittlerer Fehler; das alte Zyklusmittel mit dem
    Artefakt darin lag bei 17-90 ms.
    """
    t, rr = np.asarray(t, float), np.asarray(rr, float)
    good = ~np.asarray(bad, bool) & np.isfinite(rr) & np.isfinite(t)
    if good.sum() < 2:
        return np.full(len(rr), np.nan)
    lin = np.interp(t, t[good], rr[good])
    run = _run_lengths(~good)
    sp = lin
    if good.sum() >= 4:
        sp = CubicSpline(t[good], rr[good], extrapolate=False)(t)
        sp = np.where(np.isfinite(sp) & (run <= SPLINE_MAX_RUN), sp, lin)
    if exp_dev is None or exp_half is None:
        return sp
    m = _clean_cycle_mean(t, rr, good, np.asarray(exp_half, float))
    model = m + np.asarray(exp_dev, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        w = np.clip((2 * np.asarray(exp_half, float) / m - 4) / 8, 0, 1)        # Schlaege je Atemzug: 4 -> 0, 12 -> 1
    w = np.where(run > SPLINE_MAX_RUN, 0.0, w)
    ok = np.isfinite(model) & np.isfinite(w)
    w, model = np.where(ok, w, 1.0), np.where(ok, model, 0.0)       # ohne Modellwert: nur Spline
    return w * sp + (1 - w) * model


@dataclass
class RRCorrection:
    rr: np.ndarray            # korrigiertes RR [s]
    expected: np.ndarray      # Erwartung je Schlag [s]
    partner: np.ndarray       # bool: mitkorrigierte Ausgleichsschlaege


def _prediction_scale(t: np.ndarray, rr: np.ndarray, mask: np.ndarray, exp_dev, exp_half, w: int = 20) -> np.ndarray:
    """Typischer Fehler der Erwartung je Schlag [s]: jeden zweiten gueltigen Schlag weglassen und vorhersagen,
    robuste Streuung (1.4826 · Median |Fehler|) ueber ±``w`` Schlaege."""
    idx = np.flatnonzero(~mask & np.isfinite(rr))
    err = np.full(len(rr), np.nan)
    for par in (0, 1):
        leave = np.zeros(len(rr), bool)
        leave[idx[par::2]] = True
        e = expected_rr(t, rr, mask | leave, exp_dev, exp_half)
        err[leave] = np.abs(rr[leave] - e[leave])
    med = pd.Series(err).rolling(2 * w + 1, center=True, min_periods=5).median().bfill().ffill().to_numpy()
    return 1.4826 * np.where(np.isfinite(med), med, 0.0)


def plan_correction(t: np.ndarray, rr: np.ndarray, mask: np.ndarray, exp_dev: Optional[np.ndarray] = None,
                    exp_half: Optional[np.ndarray] = None) -> RRCorrection:
    """Korrigiertes RR zur Maske (siehe Moduldoku): Erwartung, Ausgleichsschlaege, zeiterhaltende Verteilung.

    Ausgleichsschlag einer Serie markierter Schlaege ist der Nachbar davor oder danach, der gegenlaeufig abweicht,
    mindestens ``max(PARTNER_MIN_S, 0.4·|Serienabweichung|, PARTNER_SIGMA·Vorhersagefehler)``, und die Abweichung
    der Serie bis auf ``PARTNER_MATCH`` ausgleicht; passen beide, der staerker abweichende. Die Erwartung fuer die
    Pruefung laesst je Seite den Kandidaten weg (sonst liefe der Spline durch ihn). Synthetisch (HF 60-120, Atmung
    6-24/min, Vorzeitigkeit 12-30 %): bei langsamer Atmung alle Ausgleichsschlaege gefunden, bei schneller gut die
    Haelfte (es fehlen die schwach vorzeitigen), bei Einzelausreissern ohne Ausgleich 0-4 % Fehlgriffe.
    """
    t, rr = np.asarray(t, float), np.asarray(rr, float)
    mask = np.asarray(mask, bool)
    n = len(rr)
    finite = np.isfinite(rr)
    runs = _runs(mask)
    partner = np.zeros(n, bool)
    after, before = np.zeros(n, bool), np.zeros(n, bool)
    for a, b in runs:
        if a > 0 and b < n:
            after[b] = True
        if a > 1:
            before[a - 1] = True
    after &= ~mask & finite
    before &= ~mask & finite
    groups = [list(range(a, b)) for a, b in runs]
    if after.any() or before.any():
        e_after = expected_rr(t, rr, mask | after, exp_dev, exp_half)
        e_before = expected_rr(t, rr, mask | before, exp_dev, exp_half)
        sig = _prediction_scale(t, rr, mask, exp_dev, exp_half)
        for g, (a, b) in zip(groups, runs):
            if a == 0:                                       # Serie mit dem ersten Schlag: dessen RR ist nicht definiert
                continue
            best, best_d = None, 0.0
            for k, e in ((b, e_after), (a - 1, e_before)):
                if not (0 < k < n) or not (after[k] or before[k]) or partner[k] or not np.isfinite(e[k]):
                    continue
                r = float(np.nansum(rr[a:b] - e[a:b]))
                dk = rr[k] - e[k]
                if (dk * r < 0 and abs(dk) >= max(PARTNER_MIN_S, 0.4 * abs(r), PARTNER_SIGMA * sig[k])
                        and abs(r + dk) <= PARTNER_MATCH * abs(r) and abs(dk) > best_d):
                    best, best_d = k, abs(dk)
            if best is not None:
                partner[best] = True
                g.append(best)
    E = expected_rr(t, rr, mask | partner, exp_dev, exp_half)
    out = rr.copy()
    for idx in groups:
        idx = np.asarray(sorted(idx))
        e = E[idx]
        if not np.isfinite(e).all():
            out[idx] = np.where(np.isfinite(e), e, rr[idx])
            continue
        dev = rr[idx] - e
        total, total_e = float(np.sum(rr[idx])), float(np.sum(e))
        if (len(idx) >= 2 and finite[idx].all() and (dev > 0).any() and (dev < 0).any()
                and abs(total / total_e - 1) <= TIME_TOL):
            out[idx] = e * total / total_e                   # Schlagzeit verschoben, Gesamtzeit bleibt
        else:
            out[idx] = e
    return RRCorrection(rr=out, expected=E, partner=partner)


def correct_rr(df_raw: pd.DataFrame, mask: np.ndarray, exp_dev: Optional[np.ndarray] = None,
               exp_half: Optional[np.ndarray] = None, plan: Optional[RRCorrection] = None) -> pd.DataFrame:
    """RR an markierten (und mitkorrigierten) Schlaegen nach ``plan_correction`` ersetzen.

    ``Rpeak_r``/``Rpeak_ca`` (Einkanal: ``QRS_amp``) werden nur an markierten Schlaegen linear interpoliert (ein falsch
    erkannter Schlag verfaelscht auch sie; der Ausgleichsschlag ist normal); ``RR_derived`` folgt ``RR_interval``.
    """
    out = df_raw.copy()
    mask = np.asarray(mask, bool)
    good = ~mask
    if good.sum() < 2:
        return out
    t = out["Time"].to_numpy(float)
    if plan is None:
        plan = plan_correction(t, out["RR_interval"].to_numpy(float), mask, exp_dev, exp_half)
    out["RR_interval"] = plan.rr
    for c in ("Rpeak_r", "Rpeak_ca", "QRS_amp"):
        if c in out.columns:
            v = out[c].to_numpy(float)
            out[c] = np.where(mask, np.interp(t, t[good], v[good]), v)
    if "RR_derived" in out.columns:
        out["RR_derived"] = out["RR_interval"]
    return out


def update_correction(art: ArtifactResult, df_raw: pd.DataFrame, correct: bool) -> pd.DataFrame:
    """Ausgleichsschlaege und Erwartung zur aktuellen Maske setzen -> korrigierte Tabelle (ohne ``correct``: ``df_raw``).

    Laeuft nach der Erkennung und nach jedem manuellen Eingriff; die Ausgleichsschlaege gelten auch ohne Korrektur
    (fuer „aus HRV ausschliessen“ und die Anzeige).
    """
    mask = np.asarray(art.mask, bool)
    if (~mask).sum() < 2 or not mask.any():
        art.partner, art.expected = np.zeros(len(mask), bool), None
        return df_raw
    plan = plan_correction(df_raw["Time"].to_numpy(float), df_raw["RR_interval"].to_numpy(float), mask,
                           art.exp_dev, art.exp_half)
    art.partner, art.expected = plan.partner, plan.expected
    return correct_rr(df_raw, mask, plan=plan) if correct else df_raw


def apply_manual(res, add=None, remove=None) -> None:
    """Manuelle Eingriffe (Klick im Tachogramm) auf ein ``AnalysisResult`` anwenden: Maske und ggf. korrigiertes RR.

    ``add``: Schlag-Indizes, die zusaetzlich als Artefakt gelten; ``remove``: Indizes, die trotz automatischer
    Markierung gelten sollen. Setzt ``res.artifacts.mask`` und (bei ``correct``) ``res.df_rr`` neu.
    """
    art = res.artifacts
    if art is None:
        return
    art.manual_add = set(add if add is not None else art.manual_add)
    art.manual_remove = set(remove if remove is not None else art.manual_remove)
    mask = art.auto_mask.copy()
    for i in art.manual_add:
        mask[i] = True
    for i in art.manual_remove:
        mask[i] = False
    art.mask = mask
    s = art.params or res.settings.artifacts
    res.df_rr = update_correction(art, res.df_rr_raw, s.enabled and s.correct)
