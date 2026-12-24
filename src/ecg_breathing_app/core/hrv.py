"""HRV-Kennwerte fuer ein Analysefenster: Zeit-, Frequenz- und nichtlineare Masse, ANS-Balance.

Einheiten im Ergebnis: ms, ms^2, Hz, % (in den Feldnamen kodiert). Die Normwerte der
ANS-Balance stammen aus ``vcgsuite.hrv.helpers`` (Kubios-*orientiert*, nicht die Kubios-Werte).

Grenzen, die das Ergebnis als Hinweise (``notes``) mitliefert:

* **Kurze Fenster.** Empfohlene Mindestdauer (Task Force): VLF 5 min, LF 2 min, HF 1 min. Berechnet wird
  trotzdem ab ``MIN_COMPUTE_S`` (VLF 3 min, LF 1 min, HF 30 s -- darunter loest das Fenster das Band nicht
  auf); unter der Empfehlung steht ein Hinweis „eingeschraenkt belastbar“ im Ergebnis.
* **Langsame Atmung.** Unter 9/min (0.15 Hz) liegt die RSA im LF-Band; LF/HF ist dann keine
  Sympathovagal-Balance. Deshalb optional die Leistung im Band um die *tatsaechliche* Atemfrequenz.
* **Stress-Index** ist die log-skalierte Bibliotheksvariante, nicht der Kubios-SI (dort Wurzel).
* **PSD** nutzt Segmente von hoechstens 120 s (Hann, 50 % Ueberlappung). Die Bibliothek nimmt
  max. 64 s; im 60-s-Fenster waeren das zwei Segmente und LF kaum aufgeloest.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from scipy.signal import welch
from vcgsuite.hrv.helpers import (PNS_REF, PNS_STD, SNS_REF, SNS_STD, compute_baevsky_stress_index,
                                  compute_sd1_sd2)

_trapz = getattr(np, "trapezoid", None) or np.trapz   # np.trapz ist ab numpy 2.0 veraltet
MIN_BEATS = 10
DURATION_TOLERANCE = 0.05     # 60-s-Fenster ueberspannt von Beat zu Beat ~59 s
BANDS_HZ = {"vlf": (0.003, 0.04), "lf": (0.04, 0.15), "hf": (0.15, 0.40)}
RECOMMENDED_S = {"vlf": 300.0, "lf": 120.0, "hf": 60.0}      # Task Force: darunter nur eingeschraenkt belastbar
MIN_COMPUTE_S = {"vlf": 180.0, "lf": 60.0, "hf": 30.0}       # darunter ist das Band nicht aufloesbar
SAMPEN_MIN_BEATS = 50
SAMPEN_MAX_BEATS = 20_000     # Aufwand waechst quadratisch (20 000 Schlaege: einige Sekunden)
DFA_MIN_BEATS = 60
PSD_FS = 4.0                  # Hz: Raster der interpolierten RR-Reihe
PSD_MAX_SEGMENT_S = 120.0     # Welch-Segment hoechstens so lang (Hann, 50 % Ueberlappung)
PSD_NFFT_MIN = 1024
RESP_BW_HZ = 0.03             # Atemband = f_Atem +- RESP_BW_HZ
SAMPEN_M, SAMPEN_R = 2, 0.2   # Vorlagenlaenge, Toleranz in SD
DFA_BOX = (4, 16)             # Kastenlaengen [Schlaege] fuer alpha1


class HrvError(Exception):
    """Zu wenige Beats / unbrauchbares Fenster. Meldung ist fuer Anwender gedacht."""


@dataclass
class HrvResult:
    t0: float
    t1: float
    n_beats: int
    n_excluded: int
    # Zeitbereich
    mean_rr_ms: float
    mean_hr_bpm: float
    sdnn_ms: float
    rmssd_ms: float
    pnn50_pct: float
    stress_index: float
    # Nichtlinear
    sd1_ms: float
    sd2_ms: float
    sd1_sd2: float
    sampen: Optional[float]
    dfa_alpha1: Optional[float]
    # Frequenz
    vlf_ms2: Optional[float]
    lf_ms2: Optional[float]
    hf_ms2: Optional[float]
    total_ms2: Optional[float]
    lf_hf: Optional[float]
    lf_nu: Optional[float]
    hf_nu: Optional[float]
    resp_band_ms2: Optional[float]
    resp_band_hz: Optional[tuple]
    # ANS-Balance (Kubios-orientiert)
    pns_index: float
    sns_index: float
    pns_zs: list
    sns_zs: list
    # Rohdaten fuer Plots
    t_beats: np.ndarray = field(repr=False, default_factory=lambda: np.array([]))
    rr_ms: np.ndarray = field(repr=False, default_factory=lambda: np.array([]))
    valid: np.ndarray = field(repr=False, default_factory=lambda: np.array([], dtype=bool))
    psd_f: np.ndarray = field(repr=False, default_factory=lambda: np.array([]))
    psd: np.ndarray = field(repr=False, default_factory=lambda: np.array([]))   # ms^2/Hz
    notes: list = field(default_factory=list)

    # Reihenfolge und Gruppen fuer Tabelle/CSV
    GROUPS = {
        "time": ["mean_rr_ms", "mean_hr_bpm", "sdnn_ms", "rmssd_ms", "pnn50_pct", "stress_index"],
        "frequency": ["vlf_ms2", "lf_ms2", "hf_ms2", "total_ms2", "lf_hf", "lf_nu", "hf_nu", "resp_band_ms2"],
        "nonlinear": ["sd1_ms", "sd2_ms", "sd1_sd2", "sampen", "dfa_alpha1"],
        "ans": ["pns_index", "sns_index"],
    }

    def to_record(self) -> dict:
        """Flache Zeile fuer CSV (eine Zeile je Fenster)."""
        rec = {"t0_s": self.t0, "t1_s": self.t1, "n_beats": self.n_beats, "n_excluded": self.n_excluded}
        for keys in self.GROUPS.values():
            for k in keys:
                rec[k] = getattr(self, k)
        return rec

    @property
    def n_pairs(self) -> int:
        """Paare aufeinanderfolgender gueltiger Schlaege (Grundlage von RMSSD, pNN50, SD1)."""
        v = np.asarray(self.valid, bool)
        return int((v[1:] & v[:-1]).sum()) if len(v) > 1 else 0

    @property
    def psd_segment_s(self) -> float:
        """Laenge eines Welch-Segments [s] in diesem Fenster."""
        v = np.asarray(self.valid, bool)
        t = self.t_beats[v] if len(v) == len(self.t_beats) else self.t_beats
        return float(min(t[-1] - t[0], PSD_MAX_SEGMENT_S)) if len(t) > 1 else 0.0

    def table_rows(self) -> list:
        """[(gruppe, schluessel, wert)] -- Beschriftung macht die Oberflaeche ueber i18n."""
        return [(g, k, getattr(self, k)) for g, keys in self.GROUPS.items() for k in keys]


# ── Bausteine ─────────────────────────────────────────────────────────────

def sample_entropy(x: np.ndarray, m: int = SAMPEN_M, r_frac: float = SAMPEN_R) -> Optional[float]:
    """SampEn(m, r = r_frac * SD). None bei konstanter Reihe oder keinen Treffern."""
    x = np.asarray(x, float)
    r = r_frac * np.std(x, ddof=1)
    if r <= 0:
        return None

    def count(mm):
        # Vorlagen der Laenge mm; fuer beide Laengen dieselben N-m Vorlagen (Richman & Moorman)
        tpl = np.lib.stride_tricks.sliding_window_view(x, mm)[: len(x) - m]
        hits = 0
        for i in range(0, len(tpl), 256):                         # stueckweise: der Speicher waechst sonst quadratisch
            near = np.abs(tpl[i:i + 256, None, 0] - tpl[None, :, 0]) <= r
            for k in range(1, mm):
                near &= np.abs(tpl[i:i + 256, None, k] - tpl[None, :, k]) <= r
            hits += int(near.sum())
        return (hits - len(tpl)) / 2.0

    b, a = count(m), count(m + 1)
    if a <= 0 or b <= 0:
        return None
    return float(-np.log(a / b))


def dfa_alpha1(x: np.ndarray, n_min: int = DFA_BOX[0], n_max: int = DFA_BOX[1]) -> Optional[float]:
    """Kurzzeit-DFA-Exponent alpha1 (Boxgroessen 4..16 Schlaege, nicht ueberlappend)."""
    y = np.cumsum(np.asarray(x, float) - np.mean(x))
    sizes = np.arange(n_min, n_max + 1)
    F = []
    for n in sizes:
        k = len(y) // n
        if k < 2:
            return None
        seg = y[: k * n].reshape(k, n)
        tt = np.arange(n) - (n - 1) / 2                           # Ausgleichsgerade je Box abziehen
        res = seg - seg.mean(axis=1, keepdims=True)
        res = res - (res @ tt)[:, None] / (tt @ tt) * tt
        F.append(np.sqrt(np.mean(np.square(res))))
    F = np.array(F)
    if (F <= 0).any():
        return None
    return float(np.polyfit(np.log(sizes), np.log(F), 1)[0])


def _psd(t: np.ndarray, rr_s: np.ndarray, fs: float = PSD_FS, max_segment_s: float = PSD_MAX_SEGMENT_S):
    """Welch-PSD des auf gleichmaessiges Raster interpolierten RR [ms^2/Hz]."""
    grid = np.arange(t[0], t[-1], 1.0 / fs)
    if len(grid) < 32:
        return np.array([]), np.array([])
    rr = interp1d(t, rr_s, kind="cubic")(grid)
    rr = (rr - rr.mean()) * 1000.0
    nperseg = min(len(rr), int(max_segment_s * fs))
    f, p = welch(rr, fs=fs, nperseg=nperseg, window="hann", scaling="density", nfft=max(PSD_NFFT_MIN, nperseg))
    return f, p


def _band(f: np.ndarray, p: np.ndarray, lo: float, hi: float) -> float:
    m = (f >= lo) & (f <= hi)
    return float(_trapz(p[m], f[m])) if m.sum() >= 2 else 0.0


# ── Hauptfunktion ─────────────────────────────────────────────────────────

def window_hrv(df_rr: pd.DataFrame, t0: float, t1: float, exclude: Optional[np.ndarray] = None,
               f_resp: Optional[float] = None, resp_bw: float = RESP_BW_HZ) -> HrvResult:
    """HRV im Fenster [t0, t1].

    Parameters
    ----------
    exclude : bool-Array je Zeile von ``df_rr`` (z. B. Artefaktmaske); markierte Beats zaehlen
              nicht in Mittelwert/SDNN, und Differenzen, an denen sie beteiligt sind, entfallen
              (RMSSD, pNN50, SD1/SD2). Die PSD interpoliert ueber die entfernten Beats.
    f_resp  : Atemfrequenz [Hz]; liefert zusaetzlich die Leistung im Band f_resp +- resp_bw.
    """
    if exclude is not None and len(exclude) != len(df_rr):
        raise ValueError("exclude muss so lang sein wie df_rr")
    sel = ((df_rr["Time"] >= t0) & (df_rr["Time"] <= t1)).to_numpy()
    t = df_rr["Time"].to_numpy(float)[sel]
    rr = df_rr["RR_interval"].to_numpy(float)[sel]
    bad = ~np.isfinite(rr) | ~np.isfinite(t)
    if exclude is not None:
        bad |= np.asarray(exclude, bool)[sel]
    valid = ~bad
    n_valid = int(valid.sum())
    if n_valid < MIN_BEATS:
        raise HrvError(f"Zu wenige Beats im Fenster {t0:.0f}-{t1:.0f} s ({n_valid}, mindestens {MIN_BEATS}).")

    notes = []
    dur = float(t[-1] - t[0]) + float(np.nanmean(rr))   # Beats ueberdecken ihre RR-Intervalle
    if bad.sum():
        notes.append(f"{int(bad.sum())} Beat(s) ausgeschlossen.")

    rr_v = rr[valid]
    pair = valid[1:] & valid[:-1]
    d = np.diff(rr)[pair]
    if len(d) < 3:
        raise HrvError("Zu wenige aufeinanderfolgende gueltige Beats.")

    mean_rr = float(np.mean(rr_v))
    sdnn = float(np.std(rr_v, ddof=1))
    rmssd = float(np.sqrt(np.mean(d ** 2)))
    pnn50 = float(100 * np.mean(np.abs(d) > 0.05))
    sd1 = float(np.sqrt(np.var(d, ddof=1) / 2))
    sd2sq = 2 * np.var(rr_v, ddof=1) - np.var(d, ddof=1) / 2
    sd2 = float(np.sqrt(sd2sq)) if sd2sq > 0 else float("nan")
    si = float(compute_baevsky_stress_index(rr_v))

    se = sample_entropy(rr_v) if SAMPEN_MIN_BEATS <= n_valid <= SAMPEN_MAX_BEATS else None
    if n_valid > SAMPEN_MAX_BEATS:
        notes.append(f"SampEn nicht berechnet (über {SAMPEN_MAX_BEATS} Beats).")
    dfa = dfa_alpha1(rr_v) if n_valid >= DFA_MIN_BEATS else None
    if n_valid < SAMPEN_MIN_BEATS:
        notes.append(f"SampEn/DFA nicht berechnet (unter {SAMPEN_MIN_BEATS}/{DFA_MIN_BEATS} Beats).")
    elif n_valid < DFA_MIN_BEATS:
        notes.append(f"DFA nicht berechnet (unter {DFA_MIN_BEATS} Beats).")

    # Frequenzbereich
    f, p = _psd(t[valid], rr_v)
    pw = {k: None for k in BANDS_HZ}
    lf_hf = lf_nu = hf_nu = total = resp_p = None
    resp_band = None
    if len(f):
        for k, (lo, hi) in BANDS_HZ.items():
            if dur >= (1 - DURATION_TOLERANCE) * MIN_COMPUTE_S[k]:
                pw[k] = _band(f, p, lo, hi)
                if dur < (1 - DURATION_TOLERANCE) * RECOMMENDED_S[k]:
                    notes.append(f"{k.upper()} eingeschränkt belastbar: Fenster {dur:.0f} s < empfohlen {RECOMMENDED_S[k]:.0f} s.")
            else:
                notes.append(f"{k.upper()} nicht berechnet: Fenster {dur:.0f} s < {MIN_COMPUTE_S[k]:.0f} s (Band nicht auflösbar).")
        if pw["lf"] is not None and pw["hf"] is not None and pw["hf"] > 0:
            lf_hf = pw["lf"] / pw["hf"]
            lf_nu = 100 * pw["lf"] / (pw["lf"] + pw["hf"])
            hf_nu = 100 - lf_nu
        parts = [v for v in pw.values() if v is not None]
        total = float(sum(parts)) if parts else None
        if parts and pw["vlf"] is None:
            notes.append("Gesamtleistung ohne VLF (LF + HF).")
        if f_resp is not None and f_resp > 0:
            resp_band = (max(0.01, f_resp - resp_bw), f_resp + resp_bw)
            resp_p = _band(f, p, *resp_band)
            if f_resp < BANDS_HZ["lf"][1]:
                notes.append(f"Atemfrequenz {f_resp * 60:.1f}/min liegt im LF-Band: LF/HF ist keine "
                             "Sympathovagal-Balance, Atemband-Leistung verwenden.")
    else:
        notes.append("Fenster zu kurz fuer eine Spektralanalyse.")

    mean_hr = 60.0 / mean_rr
    pns_zs = [(mean_rr - PNS_REF["mean_rr"]) / PNS_STD["mean_rr"],
              (rmssd - PNS_REF["rmssd"]) / PNS_STD["rmssd"],
              (sd1 / mean_rr * 100 - PNS_REF["sd1_pct"]) / PNS_STD["sd1_pct"]]
    sns_zs = [(mean_hr - SNS_REF["mean_hr"]) / SNS_STD["mean_hr"],
              (si - SNS_REF["SI"]) / SNS_STD["SI"],
              (sd2 / mean_rr * 100 - SNS_REF["sd2_pct"]) / SNS_STD["sd2_pct"]]

    return HrvResult(
        t0=t0, t1=t1, n_beats=n_valid, n_excluded=int(bad.sum()),
        mean_rr_ms=mean_rr * 1e3, mean_hr_bpm=mean_hr, sdnn_ms=sdnn * 1e3, rmssd_ms=rmssd * 1e3,
        pnn50_pct=pnn50, stress_index=si,
        sd1_ms=sd1 * 1e3, sd2_ms=sd2 * 1e3, sd1_sd2=sd1 / sd2 if sd2 and np.isfinite(sd2) else float("nan"),
        sampen=se, dfa_alpha1=dfa,
        vlf_ms2=pw["vlf"], lf_ms2=pw["lf"], hf_ms2=pw["hf"], total_ms2=total,
        lf_hf=lf_hf, lf_nu=lf_nu, hf_nu=hf_nu, resp_band_ms2=resp_p, resp_band_hz=resp_band,
        pns_index=float(np.mean(pns_zs)), sns_index=float(np.mean(sns_zs)),
        pns_zs=pns_zs, sns_zs=sns_zs,
        t_beats=t, rr_ms=rr * 1e3, valid=valid, psd_f=f, psd=p, notes=notes,
    )
