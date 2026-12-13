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
from vcgsuite.annotation import add_global_boundaries
from vcgsuite.features.loop import compute_vcg_dir_features, compute_vcg_morph_features, geometry_frame
from vcgsuite.features.loop.baseline import baseline_d
from vcgsuite.features.loop.merge import merge_loop_features
from vcgsuite.features.loop.p_wave import compute_p_wave_features
from vcgsuite.features.loop.qrs_complex import compute_qrs_features
from vcgsuite.features.loop.t_wave import build_vagus_features, compute_t_wave_features

from .pipeline import AnalysisResult

_trapz = getattr(np, "trapezoid", None) or np.trapz      # np.trapz ist ab numpy 2.0 veraltet, ab 2.4 entfernt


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
BASELINE_PAD_S = (0.40, 0.10)  # Signalausschnitt je Schlag fuer die Suche: [min(T_off vorher, Q_on - 0,4 s) - 0,1 s, Q_on + 0,1 s]
FILL_S = 30.0               # fehlende Grundlinie: Median der Grundlinien der Nachbarschlaege in +-30 s
FILL_MIN = 3                # ... wenn es dort mindestens so viele gibt, sonst kein Wert
GEO_COLS = ("Xg", "Yg", "Zg")



def geo_xyz(d: pd.DataFrame):
    """(Zeit, n x 3) des Geometriesignals (``Xg/Yg/Zg``, vcgsuite >= 0.2.0); ohne diese Spalten X/Y/Z."""
    cols = list(GEO_COLS) if all(c in d.columns for c in GEO_COLS) else ["X", "Y", "Z"]
    return d["Time"].to_numpy(float), d[cols].to_numpy(float)


def _vg_norm(res: AnalysisResult) -> pd.Series:
    """‖∫(QRS − b) + ∫(T − b)‖ je Schlag (Vektorsumme der Flaechenvektoren ab Grundlinie D, Geometriesignal), a.u.·s;
    NaN ohne Grundlinie."""
    d, ann = res.df_analysis, res.df_annotations
    bl = beat_baselines(res)
    t, xyz = geo_xyz(d)

    def area_vec(a, b, base):
        if not (np.isfinite(a) and np.isfinite(b)) or b <= a:
            return None
        i, j = np.searchsorted(t, a), np.searchsorted(t, b, side="right")
        if j - i < 3:
            return None
        return np.array([_trapz(xyz[i:j, k] - base[k], t[i:j]) for k in range(3)])

    out = []
    for _, r in ann.iterrows():
        b = bl.loc[int(r["beat_id"])]
        if b["src"] < 0:
            out.append(np.nan)
            continue
        base = b[["bx", "by", "bz"]].to_numpy(float)
        q = area_vec(r.get("t_Q_on", np.nan), r.get("t_S_off", np.nan), base)
        tt = area_vec(r.get("t_T_on", np.nan), r.get("t_T_off", np.nan), base)
        out.append(float(np.linalg.norm(q + tt)) if q is not None and tt is not None else np.nan)
    return pd.Series(out, index=ann["beat_id"].to_numpy())


def beat_baselines(res: AnalysisResult) -> pd.DataFrame:
    """Grundlinie D je Schlag (vcgsuite ``baseline_d`` auf dem Geometriesignal). Spalten ``bx, by, bz``, ``src``
    (0 = eigenes D-Fenster, 1 = aus Nachbarschlaegen aufgefuellt, -1 = keine Grundlinie, Werte NaN) und ``kind``
    (2 = flachstes Fenster, 1 = Rueckfall 40..75 ms nach dem vorigen T-Ende, NaN). Index = ``beat_id``.

    Gesucht wird je Schlag nur in einem Ausschnitt um [vorheriges T-Ende, Q_on] (``BASELINE_PAD_S``) -- gleiches
    Ergebnis wie auf dem ganzen Signal (die Suche und ihre Merkmale sind fensterlokal), aber linear statt quadratisch in
    der Aufnahmedauer. Das Ergebnis wird am Analyseergebnis zwischengespeichert (die 3D-Ansicht fragt bei jedem Zeichnen)."""
    ann = res.df_annotations.sort_values("beat_id").reset_index(drop=True)
    key = (id(res.df_analysis), id(res.df_annotations), len(ann))
    hit = getattr(res, "_vcg_baselines", None)
    if hit is not None and hit[0] == key:
        return hit[1]
    d = res.df_analysis
    t, V = geo_xyz(d)
    n = len(ann)
    own, kind = np.full((n, 3), np.nan), np.full(n, np.nan)
    q_on = ann["t_Q_on"].to_numpy(float) if "t_Q_on" in ann else np.full(n, np.nan)
    prev_off = ann["t_T_off"].shift(1).to_numpy(float) if "t_T_off" in ann else np.full(n, np.nan)
    for i in range(n):
        if not (np.isfinite(q_on[i]) and np.isfinite(prev_off[i]) and prev_off[i] < q_on[i]):
            continue
        a = min(prev_off[i], q_on[i] - BASELINE_PAD_S[0]) - BASELINE_PAD_S[1]
        i0, i1 = np.searchsorted(t, a), np.searchsorted(t, q_on[i] + BASELINE_PAD_S[1], side="right")
        if i1 - i0 < 8:
            continue
        sig = pd.DataFrame({"Time": t[i0:i1], "X": V[i0:i1, 0], "Y": V[i0:i1, 1], "Z": V[i0:i1, 2]})
        b, k = baseline_d(sig, float(q_on[i]), float(prev_off[i]), df_kin=d.iloc[i0:i1])
        if b is not None:
            own[i], kind[i] = b, k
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


def _angle(a, b) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return np.nan
    return float(np.degrees(np.arccos(np.clip(np.dot(a, b) / (na * nb), -1, 1))))


VECTOR_COLS = ["baseline_src", "P_peak_amp", "QRS_peak_amp", "T_peak_amp", "theta_QT_peak", "theta_P_QRS_peak",
               "theta_P_T_peak", "theta_QT_bc", "QRS_mean_peak_dev"]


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
    d, ann = res.df_analysis, res.df_annotations
    t, V = geo_xyz(d)
    bl = beat_baselines(res)

    def seg(a, b):
        if not (np.isfinite(a) and np.isfinite(b)) or b <= a:
            return None, None
        i, j = np.searchsorted(t, a), np.searchsorted(t, b, side="right")
        return (V[i:j], t[i:j]) if j - i >= 4 else (None, None)

    rows = []
    for _, r in ann.iterrows():
        rec = {"beat_id": int(r["beat_id"])}
        b_row = bl.loc[rec["beat_id"]]
        rec["baseline_src"] = float(b_row["src"]) if b_row["src"] >= 0 else np.nan
        if b_row["src"] < 0:                                   # keine Grundlinie -> keine grundlinienbezogenen Werte
            rows.append(rec)
            continue
        base = b_row[["bx", "by", "bz"]].to_numpy(float)
        waves = {"P": seg(r.get("t_P_on", np.nan), r.get("t_P_off", np.nan)),
                 "QRS": seg(r.get("t_Q_on", np.nan), r.get("t_S_off", np.nan)),
                 "T": seg(r.get("t_T_on", np.nan), r.get("t_T_off", np.nan))}
        peak, mean = {}, {}
        for name, (s_, ts) in waves.items():
            if s_ is None:
                continue
            rel = s_ - base
            peak[name] = rel[np.argmax(np.linalg.norm(rel, axis=1))]
            mean[name] = np.array([_trapz(rel[:, k], ts) for k in range(3)])
            rec[f"{name}_peak_amp"] = float(np.linalg.norm(peak[name]))
        ang = lambda vec, a, b: _angle(vec[a], vec[b]) if a in vec and b in vec else np.nan
        rec["theta_QT_peak"] = ang(peak, "QRS", "T")
        rec["theta_P_QRS_peak"] = ang(peak, "P", "QRS")
        rec["theta_P_T_peak"] = ang(peak, "P", "T")
        rec["theta_QT_bc"] = ang(mean, "QRS", "T")
        if "QRS" in peak:
            rec["QRS_mean_peak_dev"] = _angle(mean["QRS"], peak["QRS"])
        else:
            rec["QRS_mean_peak_dev"] = np.nan
        rows.append(rec)
    out = pd.DataFrame(rows)
    for c in VECTOR_COLS:                                      # auch ohne jede Grundlinie vollstaendig
        if c not in out.columns:
            out[c] = np.nan
    return out


GLOBAL_TIMES = ("t_Q_on_q3", "t_S_off_q3", "t_T_off_t3", "t_P_on_m3", "t_P_peak_m3", "t_P_off_m3")


def global_intervals(ann: pd.DataFrame) -> pd.DataFrame:
    """Intervalle aus den globalen Wellengrenzen (Spalten von ``add_global_boundaries``) in ms, Index wie ``ann``."""
    g = {c: ann[c].to_numpy(float) if c in ann else np.full(len(ann), np.nan) for c in GLOBAL_TIMES}
    return pd.DataFrame({"QRS_dur_q3": (g["t_S_off_q3"] - g["t_Q_on_q3"]) * 1000,
                         "QT_t3": (g["t_T_off_t3"] - g["t_Q_on_q3"]) * 1000,
                         "PQ_m3": (g["t_Q_on_q3"] - g["t_P_on_m3"]) * 1000,
                         "P_dur_m3": (g["t_P_off_m3"] - g["t_P_on_m3"]) * 1000}, index=ann.index)


def compute_vcg_table(res: AnalysisResult) -> pd.DataFrame:
    """Eine Zeile je Schlag mit ``beat_id``, ``t_R_peak``, allen ``PARAMS``-Spalten (fehlende = NaN) und
    ``baseline_src``; danach fuer den Export ``theta_QT_D``/``baseline_kind``, die globalen Wellengrenzen und alle
    ``VM_*``/``VD_*``-Spalten von vcgsuite.

    Merkmale rechnen auf dem Geometriesignal (``geometry_frame``), die Wellengrenzen kommen aus der Annotation."""
    d, ann, dr = res.df_analysis, res.df_annotations, res.df_r
    geo = geometry_frame(d)
    df_p = compute_p_wave_features(geo, ann, dr)
    vag = build_vagus_features(geo, ann)
    df_qrs = compute_qrs_features(geo, ann, vag, df_p, dr)
    df_t = compute_t_wave_features(geo, ann, dr, df_p, df_vagus=vag)
    full = merge_loop_features(df_p, df_qrs, df_t, dr)
    full = full.sort_values("beat_id").reset_index(drop=True)
    by_id = lambda frame: frame.drop_duplicates("beat_id").set_index("beat_id")
    v = by_id(vag)
    for c in ("QT_ms", "theta_QT_D"):
        full[c] = full["beat_id"].map(v[c]) if c in v else np.nan
    full["VG_norm"] = full["beat_id"].map(_vg_norm(res))
    vf = vector_features(res).set_index("beat_id")
    for c in vf.columns:
        full[c] = full["beat_id"].map(vf[c])
    if "baseline_src" not in full.columns:
        full["baseline_src"] = np.nan
    full["baseline_kind"] = full["beat_id"].map(beat_baselines(res)["kind"])
    gb = add_global_boundaries(ann, d)                          # Standard: Geometriesignal Xg/Yg/Zg
    gb = pd.concat([gb[["beat_id"]], gb[[c for c in GLOBAL_TIMES if c in gb]], global_intervals(gb)], axis=1)
    parts, seen = [], set(full.columns)
    vm, vd = compute_vcg_morph_features(geo, ann), compute_vcg_dir_features(geo, ann)
    for frame in (by_id(gb), by_id(vm), by_id(vd)):
        cols = [c for c in frame.columns if c not in seen]
        seen.update(cols)
        parts.append(frame[cols].reindex(full["beat_id"].to_numpy()).reset_index(drop=True))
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
