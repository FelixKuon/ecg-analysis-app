"""Herzvektor: Ableitung als Projektion (ein Schlag) und Bewegung des R-Vektors mit der Atmung (ohne Qt).

Uebernommen aus einer Praesentation (Folien 4 und 5); die App rechnet die Groessen
live aus der geladenen Aufnahme statt aus vorberechneten Daten.

**Projektion.** Eine Ableitung ist (im Dipolmodell) das Skalarprodukt des Herzvektors mit einem festen Ableitungsvektor
``a``: ``v(t) = a · (X, Y, Z)(t)``. Richtung und Verstaerkung von ``a``:

* EASI (``V_IS``, ``V_ES``, ``V_AS``): Kleinste-Quadrate-Loesung ``v ≈ V a`` ueber den gezeigten Schlag. Weil X/Y/Z linear und
  umkehrbar aus den drei Ableitungen entstehen (``vcgsuite.transform.easi2frank``, gleiche Filter), ist die Loesung exakt
  (R² = 1) und gleich der Zeile der inversen EASI-Matrix; ``fit_r2`` zeigt das an.
* 12-Kanal: Zeilen von ``pinv(M)`` der eingestellten Transformationsmatrix ``M`` (IDT/KORS/QLSV/PLSV, 3 × 8). Die Projektion ist
  dann die Rekonstruktion der Ableitung aus dem VCG, die gemessene (gefilterte) Ableitung wird zum Vergleich mitgegeben.

**Herzvektor und Atmung.** Je Schlag der R-Vektor (X, Y, Z) am naechsten Abtastwert zu ``t_R_peak+`` (wie
``vcgsuite.compute_beat_rotation``): ``θ = atan2(Y, X)``, ``φ = arccos(Z / r)``, Heartmovement = ``|φ + iθ|`` (Bogenmass;
gleich ``Rpeak_ca`` der Pipeline), ``|R|`` = ``Rpeak_r``. RR = Abstand zur vorigen erkannten R-Zacke (roh, ohne
Artefaktkorrektur; der erste Schlag der Aufnahme hat keinen RR).

**θ-Sprung bei ±180°.** Zeigt der R-Vektor nahe −X und laeuft Y mit der Atmung durch 0, springt ``θ`` zwischen +180° und
−180°. Weil ``|φ + iθ|`` fuer ±180° gleich gross ist, faltet sich dann das Heartmovement (= ``Rpeak_ca``) und schwingt mit
der **doppelten** Atemfrequenz; RR und ``|R|`` sind nicht betroffen. ``theta_wraps`` erkennt das (Sprung > 180° zwischen
zwei Schlaegen ist physiologisch unmoeglich). ``hm`` bleibt die Bibliotheksgroesse; nur Anzeige und Faerbung des
komplexen Zeigers nutzen das stetig fortgesetzte ``theta_cont``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from vcgsuite.config import LEAD_ORDER
from vcgsuite.transform import MATRICES

from .loading import sample_range
from .pipeline import AnalysisResult

BEAT_WINDOW_S = (0.30, 0.55)                     # gezeigter Schlag: R − 300 ms ... R + 550 ms
BOUNDS = ("t_P_on", "t_P_off", "t_Q_on", "t_S_off", "t_T_on", "t_T_off")
WAVE_EDGES = {"P": ("t_P_on", "t_P_off"), "QRS": ("t_Q_on", "t_S_off"), "T": ("t_T_on", "t_T_off")}
SEG_CODES = {"P": 1, "QRS": 2, "T": 3}           # 0 = ausserhalb der Wellen
EASI_LEADS = ("V_IS", "V_ES", "V_AS")
PEAK_DISTANCE_DEFAULT = 6                        # Schlaege; wie in der Praesentation (6/min, ~10 Schlaege je Atemzug)


class HeartVectorError(Exception):
    """Ansicht nicht berechenbar (z. B. kein Schlag im Fenster). Meldung ist fuer Anwender gedacht."""


# ── Projektion: ein Schlag ───────────────────────────────────────────────

@dataclass
class LeadAxis:
    name: str
    axis: np.ndarray                 # Einheitsvektor im VCG-Raum (3,)
    gain: float                      # |a|; v = gain · (axis · xyz)
    values: np.ndarray               # Projektion a · xyz(t) ueber den Schlag
    recorded: Optional[np.ndarray]   # gemessene (gefilterte) Ableitung, nur wenn sie von der Projektion abweichen kann (12-Kanal)
    fit_r2: Optional[float] = None   # EASI: Guete der Kleinste-Quadrate-Richtung (1 = exakt)


@dataclass
class BeatLoop:
    beat_id: int
    t_r: float                       # Zeit der R-Zacke [s]
    t_ms: np.ndarray                 # Zeit relativ zur R-Zacke [ms]
    xyz: np.ndarray                  # (n, 3)
    seg: np.ndarray                  # (n,) 0 = keine Welle, 1 = P, 2 = QRS, 3 = T
    leads: dict                      # Name -> LeadAxis, in Anzeige-Reihenfolge
    method: str                      # "easi_lstsq" | "pinv:<Transformation>"
    complete: bool                   # alle Wellengrenzen vorhanden


def seg_codes(t: np.ndarray, row) -> np.ndarray:
    """Wellencode je Abtastwert aus den Grenzen ``t_P_on ... t_T_off`` eines Schlags (fehlende Grenzen -> 0)."""
    c = np.zeros(len(t), dtype=int)
    for wave, (a, b) in WAVE_EDGES.items():
        lo, hi = row.get(a, np.nan), row.get(b, np.nan)
        if np.isfinite(lo) and np.isfinite(hi) and hi > lo:
            c[(t >= lo) & (t <= hi)] = SEG_CODES[wave]
    return c


def _complete(ann: pd.DataFrame) -> np.ndarray:
    cols = [c for c in BOUNDS if c in ann]
    if len(cols) < len(BOUNDS):
        return np.zeros(len(ann), bool)
    return ann[cols].notna().all(axis=1).to_numpy()


def lead_names(res: AnalysisResult) -> list:
    """Waehlbare Ableitungen: EASI ``V_IS/V_ES/V_AS``; 12-Kanal die 8 unabhaengigen Ableitungen der Transformation."""
    cols = set(res.signal_columns)
    if res.info.mode == "easi":
        return [c for c in EASI_LEADS if c in cols]
    return list(LEAD_ORDER)


def transform_name(res: AnalysisResult) -> str:
    return str(res.signal_attrs.get("transform", res.settings.load.transform))


def default_beat(res: AnalysisResult, window: Optional[tuple] = None) -> int:
    """Vollstaendig annotierter Schlag nahe der Fenstermitte (ohne Fenster: Mitte der Aufnahme)."""
    ann = res.df_annotations.sort_values("beat_id").reset_index(drop=True)
    tr = ann["t_R_peak+"].to_numpy(float)
    if not np.isfinite(tr).any():
        raise HeartVectorError("Keine R-Zacken annotiert.")
    if window is None:
        mid = float(np.nanmedian(tr))
    else:
        mid = 0.5 * (float(window[0]) + float(window[1]))
    cost = np.abs(tr - mid) + np.where(_complete(ann), 0.0, 1e6) + np.where(np.isfinite(tr), 0.0, 1e9)
    return int(ann["beat_id"].iloc[int(np.argmin(cost))])


def easi_matrix() -> np.ndarray:
    """3 × 3-Matrix ``M`` mit (X, Y, Z) = M · (V_IS, V_ES, V_AS), aus der Bibliotheksfunktion abgelesen (linear)."""
    from vcgsuite.transform import easi_to_frank_xyz
    eye = np.eye(3)
    return np.vstack(easi_to_frank_xyz(eye[0], eye[1], eye[2]))


def projection_beat(res: AnalysisResult, beat_id: Optional[int] = None, window: Optional[tuple] = None) -> BeatLoop:
    """Ein Schlag (R − 300 ms ... R + 550 ms) als Schleife mit Wellencodes und allen waehlbaren Ableitungen."""
    ann = res.df_annotations
    if beat_id is None:
        beat_id = default_beat(res, window)
    row = ann[ann["beat_id"] == beat_id]
    if row.empty:
        raise HeartVectorError(f"Schlag {beat_id} nicht vorhanden (0..{int(ann['beat_id'].max())}).")
    row = row.iloc[0]
    t_r = float(row["t_R_peak+"])
    if not np.isfinite(t_r):
        raise HeartVectorError(f"Schlag {beat_id} hat keine R-Zacke.")
    d = res.signal_between(t_r - BEAT_WINDOW_S[0], t_r + BEAT_WINDOW_S[1])
    t = d["Time"].to_numpy(float)
    m = (t >= t_r - BEAT_WINDOW_S[0]) & (t <= t_r + BEAT_WINDOW_S[1])
    if m.sum() < 10:
        raise HeartVectorError(f"Schlag {beat_id} liegt am Rand der Aufnahme.")
    V = d.loc[m, ["X", "Y", "Z"]].to_numpy(float)
    leads: dict = {}
    if res.info.mode == "easi":
        method = "easi_lstsq"
        for name in lead_names(res):
            v = d.loc[m, name].to_numpy(float)
            a, *_ = np.linalg.lstsq(V, v, rcond=None)
            ss = float(np.sum((v - v.mean()) ** 2))
            r2 = 1.0 - float(np.sum((v - V @ a) ** 2)) / ss if ss > 0 else float("nan")
            g = float(np.linalg.norm(a))
            leads[name] = LeadAxis(name, a / g if g > 0 else a, g, V @ a, None, r2)
    else:
        tf = transform_name(res)
        method = f"pinv:{tf}"
        L = np.linalg.pinv(MATRICES[tf])                          # 8 × 3: Zeile k = Ableitungsvektor der Ableitung k
        for k, name in enumerate(LEAD_ORDER):
            a = L[k]
            g = float(np.linalg.norm(a))
            rec = d.loc[m, name].to_numpy(float) if name in d else None
            leads[name] = LeadAxis(name, a / g if g > 0 else a, g, V @ a, rec, None)
    tt = t[m]
    complete = bool(all(np.isfinite(row.get(c, np.nan)) for c in BOUNDS))
    return BeatLoop(beat_id=int(beat_id), t_r=t_r, t_ms=(tt - t_r) * 1000.0, xyz=V, seg=seg_codes(tt, row),
                    leads=leads, method=method, complete=complete)


def project_point(p: np.ndarray, axis: np.ndarray) -> np.ndarray:
    """Fusspunkt von ``p`` auf der Geraden durch den Ursprung mit Richtung ``axis`` (Einheitsvektor)."""
    return axis * float(np.dot(p, axis))


# ── Herzvektor ueber das Analysefenster ──────────────────────────────────

def nearest_index(t: np.ndarray, x) -> np.ndarray:
    """Index des naechsten Abtastwerts in ``t`` (aufsteigend) je Wert in ``x``; bei Gleichstand der fruehere, wie
    ``argmin(|t - x|)`` in ``vcgsuite.compute_beat_rotation`` -- aber O(log n) statt O(n) je Wert."""
    x = np.atleast_1d(np.asarray(x, float))
    i = np.clip(np.searchsorted(t, x, side="left"), 1, len(t) - 1)
    left_closer = np.abs(t[i - 1] - x) <= np.abs(t[i] - x)
    return np.where(left_closer, i - 1, i).astype(int)


def r_angles(xyz: np.ndarray) -> tuple:
    """(r, θ, φ, Heartmovement) in Bogenmass fuer Vektoren (n, 3); Formel wie ``vcgsuite.compute_beat_rotation``."""
    xyz = np.atleast_2d(np.asarray(xyz, float))
    r = np.linalg.norm(xyz, axis=1)
    theta = np.arctan2(xyz[:, 1], xyz[:, 0])
    phi = np.arccos(np.clip(xyz[:, 2] / (r + 1e-10), -1, 1))
    return r, theta, phi, np.abs(phi + 1j * theta)


def theta_wraps(theta: np.ndarray) -> bool:
    """True, wenn ``θ`` (rad, zeitlich geordnet) zwischen zwei Schlaegen um mehr als 180° springt, also ±180° kreuzt."""
    th = np.asarray(theta, float)
    th = th[np.isfinite(th)]
    return bool(len(th) > 1 and np.any(np.abs(np.diff(th)) > np.pi))


def theta_continuous(theta: np.ndarray) -> np.ndarray:
    """``θ`` ohne Sprung bei ±180° (``np.unwrap``), um ganze Umdrehungen verschoben, so dass der Median in [−π, π] liegt.
    Ohne Sprung ist das Ergebnis gleich ``theta``."""
    th = np.asarray(theta, float)
    if not theta_wraps(th):
        return th.copy()
    ok = np.isfinite(th)
    out = th.copy()
    out[ok] = np.unwrap(th[ok])
    turns = np.round(float(np.median(out[ok])) / (2 * np.pi))
    out[ok] -= 2 * np.pi * turns
    return out


def window_theta_wraps(res: AnalysisResult, window: tuple) -> bool:
    """Springt ``θ`` des R-Vektors im Analysefenster bei ±180°? (Dann zeigt ``Rpeak_ca`` die doppelte Atemfrequenz.)"""
    ann = getattr(res, "df_annotations", None)
    if ann is None or "t_R_peak+" not in ann:
        return False
    if getattr(res, "long", None) is not None:             # R-Vektoren liegen je Schlag vor, das Signal nicht
        t = ann["t_R_peak+"].to_numpy(float)
        rvec = res.long.r_vec[(t >= float(window[0])) & (t <= float(window[1]))]
        return len(rvec) >= 2 and theta_wraps(r_angles(rvec)[1])
    tr = np.sort(ann["t_R_peak+"].to_numpy(float))
    tr = tr[np.isfinite(tr) & (tr >= float(window[0])) & (tr <= float(window[1]))]
    if len(tr) < 2:
        return False
    d = res.df_analysis
    if not {"X", "Y", "Z"} <= set(d.columns):              # Einkanal: kein Herzvektor, kein θ
        return False
    idx = nearest_index(d["Time"].to_numpy(float), tr)
    rvec = np.column_stack([d[c].to_numpy(float)[idx] for c in ("X", "Y", "Z")])
    return theta_wraps(r_angles(rvec)[1])


@dataclass
class HeartVectorSeries:
    window: tuple                    # (t0, t1) [s]
    beat_id: np.ndarray
    t: np.ndarray                    # R-Zeit [s]
    r_vec: np.ndarray                # (n, 3) R-Vektor
    r_mag: np.ndarray                # |R| (= Rpeak_r), a.u.
    theta: np.ndarray                # rad
    phi: np.ndarray                  # rad
    hm: np.ndarray                   # Heartmovement |φ + iθ|, rad (= Rpeak_ca)
    rr_ms: np.ndarray                # RR zur vorigen erkannten R-Zacke [ms], NaN fuer den ersten Schlag der Aufnahme
    complete: np.ndarray             # bool: alle Wellengrenzen vorhanden
    waves: list                      # je Schlag dict Welle -> (m, 3) (nur vorhandene Wellen)
    loops: list                      # je Schlag (k, 3): P_on ... T_off (bzw. erste ... letzte vorhandene Grenze)
    peaks: np.ndarray = field(default_factory=lambda: np.array([], int))     # Indizes, nur zur Einfaerbung
    valleys: np.ndarray = field(default_factory=lambda: np.array([], int))
    peak_distance: int = PEAK_DISTANCE_DEFAULT
    theta_cont: Optional[np.ndarray] = None    # θ stetig fortgesetzt (Anzeige/Faerbung); ohne Sprung gleich ``theta``
    theta_wrapped: bool = False                # θ springt im Fenster bei ±180° (Heartmovement gefaltet)

    @property
    def n(self) -> int:
        return len(self.t)

    def unit(self) -> np.ndarray:
        return self.r_vec / np.where(self.r_mag > 0, self.r_mag, 1.0)[:, None]

    def mean_direction(self) -> np.ndarray:
        m = self.unit().sum(axis=0)
        n = np.linalg.norm(m)
        if n == 0:
            raise HeartVectorError("Mittlere Richtung des R-Vektors nicht definiert.")
        return m / n

    def max_angle_deg(self) -> float:
        """Groesster Winkel eines R-Vektors zur mittleren Richtung."""
        m = self.mean_direction()
        return float(np.degrees(np.arccos(np.clip(self.unit() @ m, -1, 1))).max())


def peak_distance_for(rr_ms: np.ndarray, f_resp: Optional[float]) -> int:
    """Mindestabstand (Schlaege) fuer die Gipfel/Taeler-Suche: 60 % eines Atemzugs, wenn die Atemfrequenz bekannt ist."""
    rr = rr_ms[np.isfinite(rr_ms)]
    if f_resp is None or not np.isfinite(f_resp) or f_resp <= 0 or not len(rr):
        return PEAK_DISTANCE_DEFAULT
    beats_per_breath = (1.0 / f_resp) / (float(np.median(rr)) / 1000.0)
    return int(max(2, round(0.6 * beats_per_breath)))


def heart_vector_series(res: AnalysisResult, window: tuple, f_resp: Optional[float] = None,
                        loop_step: int = 1) -> HeartVectorSeries:
    """R-Vektor, θ, φ, Heartmovement, |R|, RR und die Wellenschleifen aller Schlaege mit R-Zacke im Fenster.

    Gipfel/Taeler des Heartmovement (``scipy.signal.find_peaks``, Prominenz >= 1 Standardabweichung, Mindestabstand aus
    ``peak_distance_for``) dienen nur der Einfaerbung im komplexen Zeiger. Gesucht wird in ``|φ + iθ_cont|``: ohne Sprung bei
    ±180° ist das ``hm``, mit Sprung das ungefaltete Heartmovement (sonst Gipfel mit doppelter Atemfrequenz).
    """
    t0, t1 = float(window[0]), float(window[1])
    if t1 <= t0:
        raise HeartVectorError("Das Analysefenster ist leer.")
    ann = res.df_annotations.sort_values("beat_id").reset_index(drop=True)
    tr_all = ann["t_R_peak+"].to_numpy(float)
    ok = np.isfinite(tr_all)
    r_sorted = np.sort(tr_all[ok])
    sel = ann[ok & (tr_all >= t0) & (tr_all <= t1)].reset_index(drop=True)
    if len(sel) < 3:
        raise HeartVectorError(f"Zu wenige Schlaege im Analysefenster {t0:.0f}–{t1:.0f} s ({len(sel)}).")
    d = res.signal_between(t0, t1)
    t = d["Time"].to_numpy(float)
    V = d[["X", "Y", "Z"]].to_numpy(float)
    tr = sel["t_R_peak+"].to_numpy(float)
    idx = nearest_index(t, tr)                                         # naechster Abtastwert, wie die Bibliothek
    rvec = V[idx]
    r, theta, phi, hm = r_angles(rvec)
    j = np.searchsorted(r_sorted, tr, side="left")                     # vorige erkannte R-Zacke (auch vor dem Fenster)
    rr = np.where(j > 0, (tr - r_sorted[np.maximum(j - 1, 0)]) * 1000.0, np.nan)
    waves, loops = [], []
    step = max(1, int(loop_step))
    for _, row in sel.iterrows():
        w = {}
        for name, (a, b) in WAVE_EDGES.items():
            lo, hi = row.get(a, np.nan), row.get(b, np.nan)
            if np.isfinite(lo) and np.isfinite(hi) and hi > lo:
                i, j = sample_range(t, lo, hi)
                if j - i >= 2:
                    w[name] = V[i:j][:: (1 if name == "QRS" else step)]
        waves.append(w)
        edges = [row.get(c, np.nan) for c in BOUNDS]
        edges = [e for e in edges if np.isfinite(e)]
        if len(edges) >= 2:
            i, j = sample_range(t, min(edges), max(edges))
            loops.append(V[i:j][::step])
        else:
            loops.append(np.empty((0, 3)))
    dist = peak_distance_for(rr, f_resp)
    wrapped = theta_wraps(theta)
    theta_c = theta_continuous(theta)
    hm_c = np.abs(phi + 1j * theta_c) if wrapped else hm             # nur zur Faerbung
    peaks = valleys = np.array([], int)
    if len(hm_c) >= 3 and np.std(hm_c) > 0:
        peaks, _ = find_peaks(hm_c, distance=dist, prominence=np.std(hm_c))
        valleys, _ = find_peaks(-hm_c, distance=dist, prominence=np.std(hm_c))
    return HeartVectorSeries(window=(t0, t1), beat_id=sel["beat_id"].to_numpy(int), t=tr, r_vec=rvec, r_mag=r,
                             theta=theta, phi=phi, hm=hm, rr_ms=rr, complete=_complete(sel), waves=waves, loops=loops,
                             peaks=np.asarray(peaks, int), valleys=np.asarray(valleys, int), peak_distance=dist,
                             theta_cont=theta_c, theta_wrapped=wrapped)


def rise_fall_segments(series: HeartVectorSeries) -> list:
    """Abschnitte zwischen aufeinanderfolgenden Extrema: [(i0, i1, "rise" | "fall"), ...] (Tal -> Gipfel = rise)."""
    ev = sorted([(int(i), "peak") for i in series.peaks] + [(int(i), "valley") for i in series.valleys])
    out = []
    for (i0, k0), (i1, k1) in zip(ev, ev[1:]):
        if i1 <= i0 or k0 == k1:
            continue
        out.append((i0, i1, "rise" if k0 == "valley" else "fall"))
    return out
