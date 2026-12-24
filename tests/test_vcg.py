import importlib.util
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ecg_breathing_app.core.pipeline import Analysis
from ecg_breathing_app.core.settings import Settings
from ecg_breathing_app.core.vcg import EDGE_S, GROUPS, PARAM_BY_KEY, PARAMS, beat_baselines, compute_vcg_table, vector_features, window_summary
from ecg_breathing_app.i18n import _load
from ecg_breathing_app.plots.vcg import assign_slots, vcg_timeseries_figure

_trapz = getattr(np, "trapezoid", None) or np.trapz      # np.trapz ab numpy 2.4 entfernt
from ecg_breathing_app.plots._common import PlotError
from ecg_breathing_app.themes import BUILTIN


@pytest.fixture(scope="module")
def res(easi_file):
    return Analysis(easi_file[0]).run(Settings())


@pytest.fixture(scope="module")
def table(res):
    return compute_vcg_table(res)


def test_param_definitions_consistent():
    assert len({p.key for p in PARAMS}) == len(PARAMS)
    assert {p.group for p in PARAMS} == set(GROUPS)
    assert {p.key for p in PARAMS if p.caution} == {"theta_P_QRS", "theta_P_T", "QTc_Bazett", "VD_qpk_az", "VD_tpk_az"}
    for k in ("theta_QT_deg", "theta_QT_peak", "theta_QT_bc", "QRS_mean_peak_dev", "QRS_peak_amp", "T_peak_amp",
              "P_peak_amp", "theta_P_QRS_peak", "theta_P_T_peak", "VM_init40_mag", "VM_term40_mag", "VD_qpk_az",
              "VD_qpk_el", "VD_tpk_az", "VD_tpk_el", "VM_st0_mag", "VM_st80_mag", "VM_dihedral", "QRS_dur_q3", "QT_t3",
              "PQ_m3", "P_dur_m3", "VD_qrs_dur_sp_ms"):
        assert f"vcg.def.{k}" in _load("de"), k                                  # Definition als Tooltip
    assert all(f"vcg.caution.{p.key}" in _load("de") for p in PARAMS if p.caution)
    missing = [p.key for p in PARAMS if f"vcg.{p.key}" not in _load("de")]
    assert not missing
    assert all(f"vcg.group.{g}" in _load("de") for g in GROUPS)


def test_table_shape_and_columns(res, table):
    assert len(table) == len(res.df_annotations)
    assert list(table.columns[:2]) == ["beat_id", "t_R_peak"] and set(p.key for p in PARAMS) <= set(table.columns)
    assert table["t_R_peak"].is_monotonic_increasing
    for k in ("QRS_area", "T_area", "theta_QT_deg", "QRS_dur_ms", "QT_ms", "VG_norm"):
        assert np.isfinite(table[k]).mean() > 0.8, k


def test_values_plausible_on_synthetic(table):
    assert 60 < table.QRS_dur_ms.median() < 200 and 200 < table.QT_ms.median() < 700
    assert 0 <= table.theta_QT_deg.min() and table.theta_QT_deg.max() <= 180
    assert (table.QRS_rho.dropna().between(0, 1)).all() and (table.QRS_phi.dropna().between(0, 1 / 3 + 1e-9)).all()


def _d_baseline_by_hand(res, i):
    """Grundlinie D direkt aus vcgsuite auf dem ganzen Geometriesignal (die App sucht nur im Ausschnitt um den Schlag)."""
    from vcgsuite.features.loop import geometry_frame
    from vcgsuite.features.loop.baseline import baseline_d
    ann = res.df_annotations.sort_values("beat_id").reset_index(drop=True)
    b, kind = baseline_d(geometry_frame(res.df_analysis), ann.loc[i, "t_Q_on"], ann.loc[i - 1, "t_T_off"],
                         df_kin=res.df_analysis)
    assert b is not None and kind in (1, 2)
    return np.asarray(b, float)


def _geo(res):
    d = res.df_analysis
    return d["Time"].to_numpy(), d[["Xg", "Yg", "Zg"]].to_numpy()


def test_analysis_has_geometry_signal(res):
    """vcgsuite 0.2.0: Geometriesignal Xg/Yg/Zg (Hochpass 0,5 Hz) neben dem Annotationssignal X/Y/Z (1,5 Hz)."""
    d = res.df_analysis
    assert {"Xg", "Yg", "Zg"} <= set(d.columns)
    assert not np.allclose(d["Xg"].to_numpy(), d["X"].to_numpy())


def test_vg_equals_vector_sum_of_area_vectors_from_baseline_d(res, table):
    ann = res.df_annotations.sort_values("beat_id").reset_index(drop=True)
    r = ann.iloc[10]
    t, xyz = _geo(res); b = _d_baseline_by_hand(res, 10)

    def area(a, c):
        i, j = np.searchsorted(t, a - EDGE_S), np.searchsorted(t, c + EDGE_S, side="right")
        return np.array([_trapz(xyz[i:j, k] - b[k], t[i:j]) for k in range(3)])

    expect = np.linalg.norm(area(r["t_Q_on"], r["t_S_off"]) + area(r["t_T_on"], r["t_T_off"]))
    assert table.loc[table.beat_id == r["beat_id"], "VG_norm"].iloc[0] == pytest.approx(expect)


def test_window_summary(table):
    s = window_summary(table, 10, 40)
    assert list(s.key) == [p.key for p in PARAMS] and (s.q1 <= s["median"]).all() and (s["median"] <= s.q3).all()
    m = (table.t_R_peak >= 10) & (table.t_R_peak <= 40)
    assert s.set_index("key").loc["QRS_area", "median"] == pytest.approx(table.loc[m, "QRS_area"].median())
    assert s.set_index("key").loc["QRS_area", "n"] == int(np.isfinite(table.loc[m, "QRS_area"]).sum())
    assert s.set_index("key").loc["theta_P_T", "caution"]


def test_window_summary_exclude_and_empty(table):
    ex = np.zeros(len(table), bool); ex[(table.t_R_peak >= 10) & (table.t_R_peak <= 40)] = True
    assert (window_summary(table, 10, 40, exclude=ex)["n"] == 0).all()
    assert window_summary(table, 1000, 1100)["median"].isna().all()
    with pytest.raises(ValueError):
        window_summary(table, 0, 10, exclude=np.zeros(3, bool))


@pytest.mark.parametrize("theme", list(BUILTIN.values()), ids=lambda t: t.name)
def test_timeseries_figure(table, theme):
    fig = vcg_timeseries_figure(table, ["QRS_area", "T_area", "theta_QT_peak"], theme, window=(10, 40))
    assert fig.layout.dragmode == "select" and len(fig.layout.shapes) == 3
    assert fig.layout.meta["time_axes"] == ["x", "x2", "x3"]
    lines = [t for t in fig.data if t.mode == "lines"]
    assert len(lines) == 3                                              # Verbindungslinie je Parameter, keine Glaettung


def test_timeseries_selected_parameters_always_get_distinct_colors(table):
    th = BUILTIN["standard"]
    keys = ["QRS_area", "T_area", "theta_QT_peak", "theta_QT_deg", "P_area", "QT_ms", "VG_norm", "T_width_ms"]    # 8 = Palette
    fig = vcg_timeseries_figure(table, keys, th)
    cols = [t.line.color for t in fig.data if t.mode == "lines"]
    assert len(cols) == 8 and len(set(cols)) == 8                                  # nie zwei gleiche gleichzeitig (bis Palettenbreite)
    cb = vcg_timeseries_figure(table, ["QRS_area", "T_area"], BUILTIN["farbenblind"])
    assert {t.line.color for t in cb.data if t.mode == "lines"} <= set(BUILTIN["farbenblind"].series)


def test_assign_slots_keeps_existing_and_fills_gaps():
    s = assign_slots(["QRS_area", "T_area", "theta_QT_peak"])
    assert sorted(s.values()) == [0, 1, 2]
    s2 = assign_slots(["QRS_area", "theta_QT_peak", "VG_norm"], s)                  # T_area abgewaehlt, VG_norm neu
    assert s2["QRS_area"] == s["QRS_area"] and s2["theta_QT_peak"] == s["theta_QT_peak"]
    assert s2["VG_norm"] == s["T_area"] and len(set(s2.values())) == 3             # freigewordener Platz wird wiederverwendet
    many = assign_slots([p.key for p in PARAMS])
    assert sorted(many.values()) == list(range(len(PARAMS)))                       # mehr Parameter als Farben: Plaetze laufen weiter


def test_timeseries_connect_is_linear_interpolation_without_smoothing(table):
    t = table.copy(); t.loc[10:12, "QRS_area"] = np.nan                  # Luecke wird linear ueberbrueckt
    fig = vcg_timeseries_figure(t, ["QRS_area"], BUILTIN["standard"], connect=True, points=False)
    line = next(x for x in fig.data if x.mode == "lines")
    good = t.dropna(subset=["QRS_area"])
    assert np.allclose(np.array(line.x), good.t_R_peak) and np.allclose(np.array(line.y), good.QRS_area)   # exakt die Messwerte
    assert not any(x.mode == "markers" for x in fig.data if x.marker.symbol != "x")
    pts = vcg_timeseries_figure(t, ["QRS_area"], BUILTIN["standard"], connect=False, points=True)
    assert [x.mode for x in pts.data] == ["markers"]


def test_timeseries_smoothing_is_optional_overlay(table):
    fig = vcg_timeseries_figure(table, ["QRS_area"], BUILTIN["standard"], smooth=9)
    assert len([x for x in fig.data if x.mode == "lines"]) == 2          # Rohlinie + Glaettung zusaetzlich
    assert len([x for x in vcg_timeseries_figure(table, ["QRS_area"], BUILTIN["standard"], smooth=0).data if x.mode == "lines"]) == 1


def test_timeseries_artifacts_marked_and_errors(table):
    ex = np.zeros(len(table), bool); ex[5] = True
    fig = vcg_timeseries_figure(table, ["QRS_area"], BUILTIN["standard"], exclude=ex)
    assert any(t.marker.symbol == "x" for t in fig.data)
    with pytest.raises(PlotError):
        vcg_timeseries_figure(table, [], BUILTIN["standard"])
    with pytest.raises(PlotError, match="Unbekannte"):
        vcg_timeseries_figure(table, ["foo"], BUILTIN["standard"])


REAL = os.environ.get("ECG_APP_REAL_FILE")


@pytest.mark.skipif(not REAL, reason="ECG_APP_REAL_FILE nicht gesetzt")
def test_real_file_theta_qt_in_plausible_range_and_fast():
    import time
    r = Analysis(Path(REAL)).run(Settings())
    t0 = time.time(); tab = compute_vcg_table(r); dt = time.time() - t0
    assert dt < 30 and len(tab) == 626                                   # vcgsuite 0.2.0: Grundlinie D je Schlag, linear
    th = tab.theta_QT_deg.dropna()
    assert len(th) > 500 and 0 <= th.median() <= 180


def test_timeseries_robust_axis_range_ignores_outliers(table):
    t = table.copy(); t.loc[3, "T_area"] = t["T_area"].median() * 500
    fig = vcg_timeseries_figure(t, ["T_area"], BUILTIN["standard"])
    lo, hi = fig.layout.yaxis.range
    assert hi < t["T_area"].max() / 10 and lo <= t["T_area"].median() <= hi


def _angle(a, b):
    return float(np.degrees(np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1))))


def test_vector_features_match_hand_calculation(res, table):
    ann = res.df_annotations
    t, V = _geo(res)
    r = ann.sort_values("beat_id").reset_index(drop=True).iloc[12]
    sl = lambda a, b: slice(np.searchsorted(t, a - EDGE_S), np.searchsorted(t, b + EDGE_S, side="right"))
    base = _d_baseline_by_hand(res, 12)                                                             # Grundlinie D
    seg = {"P": (r.t_P_on, r.t_P_off), "QRS": (r.t_Q_on, r.t_S_off), "T": (r.t_T_on, r.t_T_off)}
    rel = {k: V[sl(*v)] - base for k, v in seg.items()}
    tt = {k: t[sl(*v)] for k, v in seg.items()}
    pk = {k: x[np.argmax(np.linalg.norm(x, axis=1))] for k, x in rel.items()}
    mean = {k: np.array([_trapz(x[:, c], tt[k]) for c in range(3)]) for k, x in rel.items()}
    row = table[table.beat_id == r.beat_id].iloc[0]
    for k, col in (("P", "P_peak_amp"), ("QRS", "QRS_peak_amp"), ("T", "T_peak_amp")):
        assert row[col] == pytest.approx(np.linalg.norm(pk[k]))
    assert row.theta_QT_peak == pytest.approx(_angle(pk["QRS"], pk["T"]))
    assert row.theta_P_QRS_peak == pytest.approx(_angle(pk["P"], pk["QRS"]))
    assert row.theta_P_T_peak == pytest.approx(_angle(pk["P"], pk["T"]))
    assert row.theta_QT_bc == pytest.approx(_angle(mean["QRS"], mean["T"]))
    assert row.QRS_mean_peak_dev == pytest.approx(_angle(mean["QRS"], pk["QRS"]))


def test_peak_vector_uses_baseline_not_filter_origin(res, table):
    """Der Spitzenvektor bezieht sich auf die Grundlinie: mit Versatz bleibt der Winkel gleich, ohne Bezug wuerde er kippen."""
    import copy
    shifted = copy.copy(res)
    d = res.df_analysis.copy()
    off = np.array([0.3, -0.2, 0.25])                                                        # konstanter Versatz (z. B. Filter-Nullpunkt)
    d[["X", "Y", "Z"]] = d[["X", "Y", "Z"]].to_numpy() + off
    d[["Xg", "Yg", "Zg"]] = d[["Xg", "Yg", "Zg"]].to_numpy() + off
    d.attrs = dict(res.df_analysis.attrs)
    shifted.df_analysis = d
    from ecg_breathing_app.core.vcg import vector_features
    a, b = vector_features(res).set_index("beat_id"), vector_features(shifted).set_index("beat_id")
    ok = a.theta_QT_peak.notna() & b.theta_QT_peak.notna()
    assert np.allclose(a.theta_QT_peak[ok], b.theta_QT_peak[ok], atol=0.5)                  # Versatz hebt sich heraus
    assert np.allclose(a.theta_QT_bc[ok], b.theta_QT_bc[ok], atol=0.5)


def test_theta_qt_deg_unchanged_by_new_features(res, table):
    """theta_QT_deg muss exakt die Bibliotheksdefinition bleiben (seit vcgsuite 0.2.0 auf dem Geometriesignal)."""
    from vcgsuite.features.loop import geometry_frame
    from vcgsuite.features.loop.t_wave import build_vagus_features
    vag = build_vagus_features(geometry_frame(res.df_analysis), res.df_annotations).set_index("beat_id")["theta_QT_deg"]
    assert np.allclose(table.set_index("beat_id")["theta_QT_deg"].to_numpy(), vag.reindex(table.beat_id).to_numpy(), equal_nan=True)


def test_angles_in_range_and_peak_dev_nonnegative(table):
    for k in ("theta_QT_peak", "theta_QT_bc", "QRS_mean_peak_dev", "theta_QT_deg", "theta_P_QRS_peak", "theta_P_T_peak"):
        v = table[k].dropna()
        assert len(v) > 0.8 * len(table) and v.between(0, 180).all(), k
    assert table.QRS_peak_amp.dropna().gt(0).all() and table.P_peak_amp.dropna().gt(0).all()


def test_theta_qt_bc_equals_library_theta_qt_d_with_own_window(table):
    """Mit eigenem D-Fenster ist der Winkel ab Grundlinie identisch mit ``theta_QT_D`` von vcgsuite."""
    own = table[table.baseline_src == 0].dropna(subset=["theta_QT_bc", "theta_QT_D"])
    assert len(own) > 0.8 * len(table)
    assert np.allclose(own.theta_QT_bc, own.theta_QT_D, atol=1e-6)


def test_new_020_parameters_have_values_and_ranges(table):
    for k in ("VM_init40_mag", "VM_term40_mag", "VD_qpk_el", "VD_tpk_el", "VM_st0_mag", "VM_st80_mag", "VM_dihedral",
              "QRS_dur_q3", "QT_t3", "VD_qrs_dur_sp_ms"):
        assert np.isfinite(table[k]).mean() > 0.8, k
    assert table.VM_dihedral.dropna().between(0, 90).all()
    assert table.VD_qpk_az.dropna().between(-180, 180).all() and table.VD_qpk_el.dropna().between(-90, 90).all()
    assert 40 < table.QRS_dur_q3.median() < 200 and 200 < table.QT_t3.median() < 700
    assert {"t_Q_on_q3", "t_T_off_t3", "t_P_on_m3", "baseline_kind"} <= set(table.columns)
    assert set(table.baseline_kind.dropna().unique()) <= {1.0, 2.0}


def test_global_intervals_from_boundaries():
    from ecg_breathing_app.core.vcg import global_intervals
    ann = pd.DataFrame({"t_Q_on_q3": [1.0], "t_S_off_q3": [1.1], "t_T_off_t3": [1.4], "t_P_on_m3": [0.85],
                        "t_P_peak_m3": [0.9], "t_P_off_m3": [0.95]})
    g = global_intervals(ann).iloc[0]
    assert g.QRS_dur_q3 == pytest.approx(100) and g.QT_t3 == pytest.approx(400)
    assert g.PQ_m3 == pytest.approx(150) and g.P_dur_m3 == pytest.approx(100)
    assert global_intervals(pd.DataFrame({"x": [1]})).isna().all().all()            # ohne globale Grenzen: NaN


# ── Grundlinie D: eigene, aufgefuellte, fehlende ──────────────────────────

def _variant(res, mutate):
    import copy
    r2 = copy.copy(res)
    ann = res.df_annotations.sort_values("beat_id").reset_index(drop=True).copy()
    mutate(ann)
    r2.df_annotations = ann
    return r2


def test_beat_baselines_own_matches_hand_and_is_near_zero_on_synthetic(res):
    bl = beat_baselines(res)
    assert len(bl) == len(res.df_annotations) and (bl.src >= 0).mean() > 0.9
    own = bl[bl.src == 0]
    ids = res.df_annotations.sort_values("beat_id").beat_id
    for i in (5, 12, 30):                                       # Ausschnitt um den Schlag = ganzes Signal
        assert np.allclose(own.loc[ids.iloc[i], ["bx", "by", "bz"]].to_numpy(float), _d_baseline_by_hand(res, i))
    assert set(bl.kind.dropna().unique()) <= {1.0, 2.0} and bl.kind.eq(2).mean() > 0.8


def test_missing_baseline_is_filled_from_neighbors_and_marked(res):
    base = beat_baselines(res)
    hole = [20, 21, 22]
    def mutate(a):
        a.loc[[h - 1 for h in hole], "t_T_off"] = np.nan                       # ohne T-Ende davor kein D-Fenster
    bl = beat_baselines(_variant(res, mutate))
    assert (bl.loc[hole, "src"] == 1).all()                                   # aufgefuellt
    nb = base.loc[[k for k in base.index if k not in hole and abs(k - 21) <= 20 and base.loc[k, "src"] == 0], ["bx", "by", "bz"]]
    assert np.isfinite(bl.loc[hole, ["bx", "by", "bz"]].to_numpy()).all()
    assert (bl.loc[hole, "bx"].between(nb.bx.min() - 1e-9, nb.bx.max() + 1e-9)).all()   # Median der Nachbarn liegt in deren Spanne


def test_no_baseline_when_too_few_neighbors_gives_nan_features(res):
    def mutate(a):
        a["t_T_off"] = np.nan                                                   # nirgends ein T-Ende -> nirgends D
    r2 = _variant(res, mutate)
    bl = beat_baselines(r2)
    assert (bl.src == -1).all() and bl.bx.isna().all()
    vf = vector_features(r2)
    assert vf[["theta_QT_peak", "theta_QT_bc", "QRS_peak_amp", "P_peak_amp"]].isna().all().all() and vf.baseline_src.isna().all()


def test_high_heart_rate_simulated_by_overlap_has_no_own_baseline(res):
    def mutate(a):                                       # T-Auslauf des vorigen Schlags reicht bis kurz vor den naechsten QRS
        a["t_T_off"] = a["t_Q_on"].shift(-1) - 0.02
    bl = beat_baselines(_variant(res, mutate))
    assert (bl.src.iloc[1:-2] != 0).all()                # (erster/letzter Schlag haben keinen Vorgaenger bzw. Nachfolger)


def test_table_has_baseline_source_and_keeps_library_columns_without_baseline(res):
    tab = compute_vcg_table(res)
    assert "baseline_src" in tab.columns and set(tab.baseline_src.dropna().unique()) <= {0.0, 1.0}
    assert tab.baseline_src.eq(0).mean() > 0.9


def test_filled_baseline_far_from_neighbors_is_not_invented(res):
    """Nachbarschaft nur +-30 s: ohne genug gueltige Grundlinien in dieser Spanne bleibt der Wert leer."""
    t_r = res.df_annotations.sort_values("beat_id")["t_R_peak+"].to_numpy()
    keep_first = np.flatnonzero(t_r < 15)                                         # nur die ersten ~15 s behalten ihr D
    def mutate(a):
        a.loc[a.index[a.index >= keep_first.max()], "t_T_off"] = np.nan
    bl = beat_baselines(_variant(res, mutate))
    late = bl[(t_r > 15 + 31)]
    assert (late.src == -1).all() and late.bx.isna().all()
    near = bl[(t_r > 15) & (t_r <= 15 + 30)]
    assert (near.src.isin([0, 1])).any()


CORE = importlib.util.find_spec("vcgcore") is not None         # optionaler Rust-Kern von vcgsuite
# Fenster genau auf einer halben Abtastung bei 250 Hz: vcgsuite rundet round(ms / dt) mit dt = median(diff(Time)); bis
# App 0.1.x (Rechnung in Bloecken) konnten diese Spalten vom Bibliotheksaufruf abweichen, seit vcgsuite 0.4.0 nicht mehr.
HALF_SAMPLE_COLS_250 = {"VM_init30_mag": 30, "VD_term10_mag": 10, "VD_term10_ang_qpk": 10, "VD_term30_mag": 30,
                        "VD_term30_ang_qpk": 30, "VD_term50_mag": 50, "VD_term50_ang_qpk": 50, "VD_term_speed_ratio": 30}


def test_table_has_library_features_unchanged(res):
    """Die Tabelle uebernimmt ``VM_*``, ``VD_*`` und ``theta_QT_D`` genau aus dem Bibliotheksaufruf auf der ganzen
    Aufnahme (vcgsuite >= 0.4.0 ist linear, keine Bloecke mehr), auch die Fenster auf halben Abtastungen."""
    import vcgsuite.features.loop as loop
    from vcgsuite.features.loop.t_wave import build_vagus_features

    fs = res.df_analysis.attrs.get("fs", 250)
    assert fs == 250 and all((ms * fs / 1000) % 1 == 0.5 for ms in HALF_SAMPLE_COLS_250.values())
    geo = loop.geometry_frame(res.df_analysis)
    ann = res.df_annotations.sort_values("beat_id").reset_index(drop=True)
    tab = compute_vcg_table(res).set_index("beat_id")
    vag = build_vagus_features(geo, ann).drop_duplicates("beat_id").set_index("beat_id")
    libs = [loop.compute_vcg_morph_features(geo, ann).set_index("beat_id"),
            loop.compute_vcg_dir_features(geo, ann).set_index("beat_id"), vag[["theta_QT_D"]]]
    cols_seen = set()
    for lib in libs:
        cols = [c for c in lib.select_dtypes("number").columns if c.startswith(("VM_", "VD_")) or c == "theta_QT_D"]
        assert cols and set(cols) <= set(tab.columns)
        a, b = tab[cols].to_numpy(float), lib[cols].reindex(tab.index).to_numpy(float)
        if CORE:                                                # Rust-Kern: gleich bis auf Rundung statt bis aufs Bit
            scale = np.nanmax(np.abs(b), axis=0)
            np.testing.assert_allclose(a / scale, b / scale, rtol=0, atol=1e-9)
        else:
            assert np.array_equal(a, b, equal_nan=True)
        cols_seen.update(cols)
    assert set(HALF_SAMPLE_COLS_250) <= cols_seen
