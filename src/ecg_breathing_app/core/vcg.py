"""VCG-Kennzahlen je Schlag und je Analysefenster (ohne Qt).

Grundlage sind die Loop-Features von ``vcgsuite.features.loop`` (P-/QRS-/T-Schleife); ergaenzt um QT_ms, den Betrag des
ventrikulaeren Gradienten (VG = ‖∫QRS + ∫T‖), Spitzen- und mittlere Vektoren ab Grundlinie, globale Wellengrenzen und
ausgewaehlte zeitaufgeloeste Merkmale (``VM_*``, ``VD_*``). Amplituden sind unkalibrierte CardioSecur-Einheiten
(``a.u.``) -- Absolutwerte sind nicht mit mV-Literaturwerten vergleichbar, Verlaeufe schon.

**Seit vcgsuite 0.2.0** (Begruendung dort: CHANGELOG, ``features/loop/baseline.py``, ``docs/global_delineation.md``):

* **Geometriesignal:** Alle Kennzahlen hier rechnen auf ``Xg/Yg/Zg`` (Hochpass 0,5 Hz, Kern 4 s; ``geometry_frame``),
  die Wellengrenzen kommen weiter aus der Annotation auf dem 1,5-Hz-Signal. Laut vcgsuite-README gehoeren Winkel,
  Flaechen und Grundlinien auf 0,5 Hz; die Annotation bleibt bei 1,5 Hz, weil der T-Beginn bei 0,5 Hz an LUDB nicht
  nichtunterlegen war.
* **Grundlinie D** statt TP-Grundlinie: flachstes 35-ms-Fenster zwischen dem T-Ende des vorigen Schlags und der P-Welle
  (Rueckfall: 40..75 ms nach dem vorigen T-Ende). Die alte TP-Grundlinie (40..5 ms vor P_on) lag auf LUDB zu 79 % in der
  P-Welle, weil P_on der Bibliothek im Median 53 ms zu spaet liegt; D ist in 92 % der Faelle frei von der P-Welle. Fehlt
  D (erster Schlag, fehlendes T-Ende), fuellt der Median der Nachbarschlaege (±30 s) auf.
* **Globale Wellengrenzen** (Q3/T3/M3, ``add_global_boundaries``): rotationsinvariant auf dem Geometriesignal, daraus
  ``QRS_dur_q3``, ``QT_t3``, ``PQ_m3``, ``P_dur_m3``. Die Intervalle der Bibliotheks-Annotation bleiben daneben stehen.
* **VM/VD:** eine Auswahl in ``PARAMS`` (Initial-/Terminalvektor, Richtung der Spitzenvektoren, ST-Vektor,
  Dihedralwinkel, QRS-Dauer aus der Geschwindigkeit); alle uebrigen Spalten nur im Export.

**Seit vcgsuite 0.4.0** waechst die Laufzeit von Annotation und Merkmalen linear mit der Aufnahmedauer (vorher
quadratisch, Zahlen bitgleich). Die App rechnet die Bibliotheksmerkmale deshalb am Stueck; die fruehere Rechnung in
Bloecken (``per_beat_chunked``) ist entfallen und mit ihr die Abweichung bei Fenstern auf halben Abtastungen
(``VM_init30_mag``, ``VD_term10/30/50_*``): die Exportspalten sind jetzt genau die Bibliothekswerte.

Hinweise zur Belastbarkeit (siehe ``PARAMS``, ``caution``):
* ``theta_QT_deg`` und die ``*_dipol_norm`` der Bibliothek rechnen ab dem Hochpass-Nullpunkt, nicht ab Grundlinie; im
  Atemdatensatz lag ``theta_QT_deg`` dadurch im Median 35-40° ueber dem Winkel ab Grundlinie (``theta_QT_bc``).
* ``theta_P_QRS``/``theta_P_T`` beruhen auf SVD-Achsen mit beliebigem Vorzeichen -> Winkel kann zwischen Beats
  auf 180° minus Winkel kippen. ``theta_QT_deg`` nutzt dagegen die Flaechenvektoren (kein Vorzeichenproblem).
* Azimut der Spitzenvektoren (``VD_*_az``) springt bei ±180°; Median und IQR sind dann nicht sinnvoll.
* ``QTc_Bazett`` erzeugt beat-weise bei Atmung eine scheinbare RSA-foermige Modulation (QT-Hysterese).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from vcgsuite import _timeaxis
from vcgsuite.annotation import add_global_boundaries
from vcgsuite.features import loop as _loop
from vcgsuite.features.loop import baseline as _bl
from vcgsuite.features.loop import geometry_frame

from .pipeline import AnalysisResult


@dataclass(frozen=True)
class Param:
    key: str
    group: str            # p | qrs | t | angles | intervals
    unit: str
    caution: bool = False


PARAMS = [
    # QRS-Schleife
    # P-Welle
    Param("P_area", "p", "a.u.²"), Param("P_peak_amp", "p", "a.u."),
    # QRS-Schleife
    Param("QRS_area", "qrs", "a.u.²"), Param("QRS_peak_amp", "qrs", "a.u."), Param("QRS_dipol_norm", "qrs", "a.u.·s"), Param("QRS_rho", "qrs", "–"),
    Param("QRS_phi", "qrs", "–"), Param("QRS_asym", "qrs", "–"), Param("QRS_max_speed", "qrs", "a.u./Abtastwert"),
    Param("QRS_mean_speed", "qrs", "a.u./Abtastwert"), Param("G_QRS", "qrs", "–"),
    Param("VM_init40_mag", "qrs", "a.u."), Param("VM_term40_mag", "qrs", "a.u."),
    Param("VD_qpk_az", "qrs", "°", caution=True), Param("VD_qpk_el", "qrs", "°"),
    # T-Schleife
    Param("T_area", "t", "a.u.²"), Param("T_peak_amp", "t", "a.u."), Param("T_dipol_norm", "t", "a.u.·s"), Param("T_rho", "t", "–"), Param("T_phi", "t", "–"),
    Param("T_asym_loop", "t", "–"), Param("T_round", "t", "–"), Param("T_width_ms", "t", "ms"),
    Param("T_rise_ms", "t", "ms"), Param("T_fall_ms", "t", "ms"), Param("T_mean_speed", "t", "a.u./s"), Param("G_APD", "t", "–"),
    Param("VD_tpk_az", "t", "°", caution=True), Param("VD_tpk_el", "t", "°"),
    Param("VM_st0_mag", "t", "a.u."), Param("VM_st80_mag", "t", "a.u."),
    # Winkel
    Param("theta_QT_deg", "angles", "°"), Param("theta_QT_peak", "angles", "°"), Param("theta_QT_bc", "angles", "°"),
    Param("QRS_mean_peak_dev", "angles", "°"), Param("theta_P_QRS_peak", "angles", "°"), Param("theta_P_T_peak", "angles", "°"),
    Param("theta_P_QRS", "angles", "°", caution=True),
    Param("theta_P_T", "angles", "°", caution=True), Param("VG_norm", "angles", "a.u.·s"), Param("VM_dihedral", "angles", "°"),
    # Intervalle
    Param("PQ_ms", "intervals", "ms"), Param("P_dur_ms", "intervals", "ms"), Param("QRS_dur_ms", "intervals", "ms"),
    Param("QT_ms", "intervals", "ms"), Param("QTc_Bazett", "intervals", "ms", caution=True),
    Param("QRS_dur_q3", "intervals", "ms"), Param("QT_t3", "intervals", "ms"), Param("PQ_m3", "intervals", "ms"),
    Param("P_dur_m3", "intervals", "ms"), Param("VD_qrs_dur_sp_ms", "intervals", "ms"),
]
PARAM_BY_KEY = {p.key: p for p in PARAMS}
GROUPS = ("p", "qrs", "t", "angles", "intervals")
DEFAULT_PLOT = ("QRS_area", "T_area", "theta_QT_peak")
# Grundlinie D (vcgsuite 0.2.0, ``features/loop/baseline.py``) je Schlag auf dem Geometriesignal; fehlt sie (erster Schlag,
# fehlendes T-Ende des vorigen Schlags), wird der Median der Nachbarschlaege eingesetzt.
FILL_S = 30.0               # fehlende Grundlinie: Median der Grundlinien der Nachbarschlaege in +-30 s
FILL_MIN = 3                # ... wenn es dort mindestens so viele gibt, sonst kein Wert
GEO_COLS = ("Xg", "Yg", "Zg")
EDGE_S = getattr(_timeaxis, "EDGE_S", 0.0)   # Toleranz von Fenstergrenzen wie in vcgsuite (ab 0.5.0; davor keine)



def geo_xyz(d: pd.DataFrame):
    """(Zeit, n x 3) des Geometriesignals (``Xg/Yg/Zg``, vcgsuite >= 0.2.0); ohne diese Spalten X/Y/Z."""
    cols = list(GEO_COLS) if all(c in d.columns for c in GEO_COLS) else ["X", "Y", "Z"]
    return d["Time"].to_numpy(float), d[cols].to_numpy(float)


def _segments(t: np.ndarray, a: np.ndarray, b: np.ndarray, min_n: int):
    """Abtastbereiche ``[i, j)`` mit ``a <= t <= b`` je Schlag; ``i = j = 0``, wenn eine Grenze fehlt, ``b <= a`` ist oder
    weniger als ``min_n`` Punkte darin liegen."""
    ok = np.isfinite(a) & np.isfinite(b)
    ok &= np.where(ok, b, 0.0) > np.where(ok, a, 0.0)
    i = np.searchsorted(t, np.where(ok, a, t[0]) - EDGE_S)
    j = np.searchsorted(t, np.where(ok, b, t[0]) + EDGE_S, side="right")
    ok &= j - i >= min_n
    return np.where(ok, i, 0), np.where(ok, j, 0)


def _area_vectors(t: np.ndarray, V: np.ndarray, i: np.ndarray, j: np.ndarray, base: np.ndarray) -> np.ndarray:
    """∫(V − Grundlinie) dt (Trapezregel) je Schlag ueber ``[i, j)``; NaN-Zeile fuer leere Bereiche."""
    out = np.full((len(i), 3), np.nan)
    k = np.flatnonzero(j > i)
    if len(k):
        trap = np.vstack([0.5 * (V[1:] + V[:-1]) * np.diff(t)[:, None], np.zeros((1, 3))])
        edges = np.column_stack([i[k], j[k] - 1]).ravel()             # Summen [i, j-1), dazwischen Luecken (verworfen)
        sums = np.add.reduceat(trap, edges, axis=0)[::2]
        out[k] = sums - base[k] * (t[j[k] - 1] - t[i[k]])[:, None]
    return out


def _norm(v: np.ndarray) -> np.ndarray:
    return np.sqrt((v * v).sum(axis=-1))


def _angles(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Winkel [°] zwischen den Zeilen von ``a`` und ``b``; NaN bei fehlendem oder Nullvektor."""
    n = _norm(a) * _norm(b)
    with np.errstate(divide="ignore", invalid="ignore"):
        c = np.where(n > 0, (a * b).sum(axis=1) / n, np.nan)
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def _peak_vectors(V: np.ndarray, i: np.ndarray, j: np.ndarray, base: np.ndarray, chunk: int = 4096) -> np.ndarray:
    """Vektor mit dem groessten Betrag |V − Grundlinie| je Schlag in ``[i, j)`` (der erste bei Gleichstand)."""
    out = np.full((len(i), 3), np.nan)
    rows = np.flatnonzero(j > i)
    for a in range(0, len(rows), chunk):                              # lange Aufnahmen: Speicher begrenzen
        k = rows[a:a + chunk]
        n = j[k] - i[k]
        pos = np.arange(n.max())
        idx = np.minimum(i[k][:, None] + pos, len(V) - 1)
        rel = V[idx] - base[k][:, None, :]
        mag = np.where(pos < n[:, None], _norm(rel), -np.inf)
        out[k] = rel[np.arange(len(k)), mag.argmax(axis=1)]
    return out


def _marks(ann: pd.DataFrame, name: str) -> np.ndarray:
    return ann[name].to_numpy(float) if name in ann else np.full(len(ann), np.nan)


def _bases(res: AnalysisResult) -> tuple:
    """(Grundlinie n x 3, src) je Zeile von ``df_annotations``; NaN ohne Grundlinie."""
    bl = beat_baselines(res).loc[res.df_annotations["beat_id"].to_numpy()]
    return bl[["bx", "by", "bz"]].to_numpy(float), bl["src"].to_numpy()


def _vg_norm(res: AnalysisResult) -> pd.Series:
    """‖∫(QRS − b) + ∫(T − b)‖ je Schlag (Vektorsumme der Flaechenvektoren ab Grundlinie D, Geometriesignal), a.u.·s;
    NaN ohne Grundlinie."""
    ann = res.df_annotations
    t, V = geo_xyz(res.df_analysis)
    base, _ = _bases(res)
    q = _area_vectors(t, V, *_segments(t, _marks(ann, "t_Q_on"), _marks(ann, "t_S_off"), 3), base)
    tt = _area_vectors(t, V, *_segments(t, _marks(ann, "t_T_on"), _marks(ann, "t_T_off"), 3), base)
    return pd.Series(_norm(q + tt), index=ann["beat_id"].to_numpy())


def _baseline_windows(d: pd.DataFrame, t: np.ndarray, V: np.ndarray, q_on: np.ndarray, prev_off: np.ndarray) -> list:
    """Fenster (Start, Ende, Art) der Grundlinie D je Schlag oder None. Ab vcgsuite 0.5 alle Schlaege auf einmal
    (``baseline_d_windows``), davor Schlag fuer Schlag (dieselben Fenster, langsamer)."""
    kin = [c for c in d.columns if c not in ("Time", "X", "Y", "Z", *GEO_COLS)]
    sig = d[["Time", *kin]].assign(X=V[:, 0], Y=V[:, 1], Z=V[:, 2])
    if hasattr(_bl, "baseline_d_windows"):
        return _bl.baseline_d_windows(sig, q_on, prev_off)
    return [_bl.baseline_d_window(sig, a, b) for a, b in zip(q_on, prev_off)]


def beat_baselines(res: AnalysisResult) -> pd.DataFrame:
    """Grundlinie D je Schlag (vcgsuite ``baseline_d`` auf dem Geometriesignal). Spalten ``bx, by, bz``, ``src``
    (0 = eigenes D-Fenster, 1 = aus Nachbarschlaegen aufgefuellt, -1 = keine Grundlinie, Werte NaN) und ``kind``
    (2 = flachstes Fenster, 1 = Rueckfall 40..75 ms nach dem vorigen T-Ende, NaN). Index = ``beat_id``.

    Die Fenster sucht vcgsuite fuer alle Schlaege gemeinsam (``_baseline_windows``). Das Ergebnis wird am Analyseergebnis zwischengespeichert (die 3D-Ansicht fragt bei jedem Zeichnen)."""
    if getattr(res, "long", None) is not None:                   # lange Aufnahme: blockweise schon berechnet
        return res.long.baselines
    ann = res.df_annotations.sort_values("beat_id").reset_index(drop=True)
    key = (id(res.df_analysis), id(res.df_annotations), len(ann))
    hit = getattr(res, "_vcg_baselines", None)
    if hit is not None and hit[0] == key:
        return hit[1]
    d = res.df_analysis
    t, V = geo_xyz(d)
    n = len(ann)
    own, kind = np.full((n, 3), np.nan), np.full(n, np.nan)
    q_on = _marks(ann, "t_Q_on")
    prev_off = np.r_[np.nan, _marks(ann, "t_T_off")[:-1]][:n]
    for i, w in enumerate(_baseline_windows(d, t, V, q_on, prev_off)):
        if w is not None:
            own[i], kind[i] = V[np.searchsorted(t, w[0] - EDGE_S):np.searchsorted(t, w[1] - EDGE_S)].mean(axis=0), w[2]
    tr = ann["t_R_peak+"].to_numpy(float)
    out, src = own.copy(), np.where(np.isfinite(own[:, 0]), 0, -1)
    valid = np.flatnonzero(src == 0)
    for i in np.flatnonzero(src == -1):
        if not np.isfinite(tr[i]) or len(valid) == 0:
            continue
        near = valid[np.abs(tr[valid] - tr[i]) <= FILL_S]
        if len(near) >= FILL_MIN:
            out[i], src[i] = np.median(own[near], axis=0), 1
    df = pd.DataFrame({"bx": out[:, 0], "by": out[:, 1], "bz": out[:, 2], "src": src, "kind": kind},
                      index=ann["beat_id"].to_numpy())
    try:
        res._vcg_baselines = (key, df)
    except AttributeError:
        pass
    return df


def vector_features(res: AnalysisResult) -> pd.DataFrame:
    """Spitzen- und mittlere Vektoren von P, QRS und T auf dem Geometriesignal, bezogen auf die Grundlinie D
    (``beat_baselines``).

    Der Hochpass-Nullpunkt ist *keine* Grundlinie: der Versatz liegt im Atemdatensatz bei ~1/3 der T-Spitze (auf einer
    Aufnahme bei hoher Herzrate bei fast 1x). Ohne gueltige Grundlinie (D fehlt, auch aus Nachbarschlaegen nicht
    auffuellbar) sind alle hier berechneten Werte NaN, und ``baseline_src`` ist NaN.

    * ``*_peak_amp``: groesster Betrag |v − Grundlinie| im Fenster der Welle (a.u.).
    * ``theta_QT_peak``/``theta_P_QRS_peak``/``theta_P_T_peak``: Winkel zwischen den **Spitzenvektoren** (Richtung
      bei maximalem |v − Grundlinie|). Etabliert neben dem mittleren Winkel; unabhaengig von der Fenstergrenze der
      Welle, aber rauschempfindlicher, wenn die Welle klein ist.
    * ``theta_QT_bc``: Winkel zwischen den mittleren Vektoren ∫(v − Grundlinie)dt (wie ``theta_QT_deg``, aber ab
      Grundlinie). Mit eigenem D-Fenster identisch mit ``theta_QT_D`` von vcgsuite.
    * ``QRS_mean_peak_dev``: Winkel zwischen mittlerem und Spitzenvektor des QRS (Kruemmung der Schleife).
    """
    ann = res.df_annotations
    t, V = geo_xyz(res.df_analysis)
    base, src = _bases(res)
    peak, mean = {}, {}
    for name, (on, off) in {"P": ("t_P_on", "t_P_off"), "QRS": ("t_Q_on", "t_S_off"), "T": ("t_T_on", "t_T_off")}.items():
        i, j = _segments(t, _marks(ann, on), _marks(ann, off), 4)
        i, j = np.where(src >= 0, i, 0), np.where(src >= 0, j, 0)      # keine Grundlinie -> keine Werte
        peak[name], mean[name] = _peak_vectors(V, i, j, base), _area_vectors(t, V, i, j, base)
    return pd.DataFrame({
        "beat_id": ann["beat_id"].to_numpy(int), "baseline_src": np.where(src >= 0, src, np.nan).astype(float),
        "P_peak_amp": _norm(peak["P"]), "QRS_peak_amp": _norm(peak["QRS"]), "T_peak_amp": _norm(peak["T"]),
        "theta_QT_peak": _angles(peak["QRS"], peak["T"]), "theta_P_QRS_peak": _angles(peak["P"], peak["QRS"]),
        "theta_P_T_peak": _angles(peak["P"], peak["T"]), "theta_QT_bc": _angles(mean["QRS"], mean["T"]),
        "QRS_mean_peak_dev": _angles(mean["QRS"], peak["QRS"])})


GLOBAL_TIMES = ("t_Q_on_q3", "t_S_off_q3", "t_T_off_t3", "t_P_on_m3", "t_P_peak_m3", "t_P_off_m3")


def global_intervals(ann: pd.DataFrame) -> pd.DataFrame:
    """Intervalle aus den globalen Wellengrenzen (Spalten von ``add_global_boundaries``) in ms, Index wie ``ann``."""
    g = {c: ann[c].to_numpy(float) if c in ann else np.full(len(ann), np.nan) for c in GLOBAL_TIMES}
    return pd.DataFrame({"QRS_dur_q3": (g["t_S_off_q3"] - g["t_Q_on_q3"]) * 1000,
                         "QT_t3": (g["t_T_off_t3"] - g["t_Q_on_q3"]) * 1000,
                         "PQ_m3": (g["t_Q_on_q3"] - g["t_P_on_m3"]) * 1000,
                         "P_dur_m3": (g["t_P_off_m3"] - g["t_P_on_m3"]) * 1000}, index=ann.index)


def _loop_features(geo: pd.DataFrame, ann: pd.DataFrame, dr: pd.DataFrame) -> pd.DataFrame:
    """Alle Schleifenmerkmale von vcgsuite, eine Zeile je Schlag. Ab vcgsuite 0.5 in einem Aufruf (``loop_table``, mit
    installiertem Rust-Kern ``vcgcore`` rund 50-mal schneller, gleiche Werte), davor aus den Einzelfunktionen."""
    if hasattr(_loop, "loop_table"):
        return _loop.loop_table(geo, ann, dr)
    df_p = _loop.compute_p_wave_features(geo, ann, dr)
    vag = _loop.build_vagus_features(geo, ann)
    df_qrs = _loop.compute_qrs_features(geo, ann, vag, df_p, dr)
    df_t = _loop.compute_t_wave_features(geo, ann, dr, df_p, df_vagus=vag)
    full = _loop.merge_loop_features(df_p, df_qrs, df_t, dr).sort_values("beat_id").reset_index(drop=True)
    v = vag.drop_duplicates("beat_id").set_index("beat_id")
    for c in ("QT_ms", "theta_QT_D"):
        full[c] = full["beat_id"].map(v[c]) if c in v else np.nan
    more = [f(geo, ann).drop_duplicates("beat_id").set_index("beat_id")
            for f in (_loop.compute_vcg_morph_features, _loop.compute_vcg_dir_features)]
    return pd.concat([full, *(m.reindex(full["beat_id"].to_numpy()).reset_index(drop=True) for m in more)], axis=1)


def compute_vcg_table(res: AnalysisResult) -> pd.DataFrame:
    """Eine Zeile je Schlag mit ``beat_id``, ``t_R_peak``, allen ``PARAMS``-Spalten (fehlende = NaN) und
    ``baseline_src``; danach fuer den Export ``theta_QT_D``/``baseline_kind``, die globalen Wellengrenzen und alle
    ``VM_*``/``VD_*``-Spalten von vcgsuite.

    Merkmale rechnen auf dem Geometriesignal (``geometry_frame``), die Wellengrenzen kommen aus der Annotation."""
    if getattr(res, "long", None) is not None:                   # lange Aufnahme: blockweise schon berechnet
        return res.long.table
    d, ann, dr = res.df_analysis, res.df_annotations, res.df_r
    full = _loop_features(geometry_frame(d), ann, dr)
    by_id = lambda frame: frame.drop_duplicates("beat_id").set_index("beat_id")
    full["VG_norm"] = full["beat_id"].map(_vg_norm(res))
    vf = vector_features(res).set_index("beat_id")
    for c in vf.columns:
        full[c] = full["beat_id"].map(vf[c])
    if "baseline_src" not in full.columns:
        full["baseline_src"] = np.nan
    full["baseline_kind"] = full["beat_id"].map(beat_baselines(res)["kind"])
    gb = add_global_boundaries(ann, d)                          # Standard: Geometriesignal Xg/Yg/Zg
    gb = pd.concat([gb[["beat_id"]], gb[[c for c in GLOBAL_TIMES if c in gb]], global_intervals(gb)], axis=1)
    parts = [by_id(gb).reindex(full["beat_id"].to_numpy()).reset_index(drop=True)]
    seen = {*full.columns, *parts[0].columns}
    missing = [p.key for p in PARAMS if p.key not in seen]
    parts.append(pd.DataFrame(np.nan, index=full.index, columns=missing))
    full = pd.concat([full, *parts], axis=1)                    # auf einmal anhaengen (sonst ~200 Einzelspalten)
    first = ["beat_id", "t_R_peak", *[p.key for p in PARAMS], "baseline_src"]     # 0 eigene D, 1 aufgefuellt, NaN keine
    rest = ["theta_QT_D", "baseline_kind", *GLOBAL_TIMES]
    rest += [c for c in full.columns if c.startswith(("VM_", "VD_")) and c not in first]
    return full[first + [c for c in dict.fromkeys(rest) if c in full.columns and c not in first]]


def window_summary(table: pd.DataFrame, t0: float, t1: float, exclude: Optional[np.ndarray] = None) -> pd.DataFrame:
    """Median, Q1, Q3 und Anzahl gueltiger Werte je Parameter fuer die Schlaege mit R-Zacke in ``[t0, t1]``."""
    m = ((table["t_R_peak"] >= t0) & (table["t_R_peak"] <= t1)).to_numpy()
    if exclude is not None:
        if len(exclude) != len(table):
            raise ValueError("exclude muss so lang sein wie die VCG-Tabelle")
        m &= ~np.asarray(exclude, bool)
    rows = []
    for p in PARAMS:
        v = table.loc[m, p.key].to_numpy(float)
        v = v[np.isfinite(v)]
        rows.append({"key": p.key, "group": p.group, "unit": p.unit, "caution": p.caution, "n": int(len(v)),
                     "median": float(np.median(v)) if len(v) else np.nan,
                     "q1": float(np.percentile(v, 25)) if len(v) else np.nan,
                     "q3": float(np.percentile(v, 75)) if len(v) else np.nan})
    return pd.DataFrame(rows)
