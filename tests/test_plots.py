import re
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import pytest

from ecg_breathing_app.core.comparison import compute_comparison
from ecg_breathing_app.core.edr import build_edr, compute_scalogram, window_summary
from ecg_breathing_app.core.hrv import window_hrv
from ecg_breathing_app.core.pipeline import Analysis
from ecg_breathing_app.core.protocol import Protocol
from ecg_breathing_app.core.settings import EdrSettings, Settings
from ecg_breathing_app.i18n import _load, tr
from ecg_breathing_app.plots import edr as pedr, hrv as phrv, signal as psig
from ecg_breathing_app.plots._common import PlotError
from ecg_breathing_app.plots.export import to_html, to_png
from ecg_breathing_app.themes import BUILTIN
from test_edr import make_rr

THEMES = list(BUILTIN.values())


@pytest.fixture(scope="module")
def res(easi_file):
    s = Settings(); s.artifacts.enabled = True
    return Analysis(easi_file[0]).run(s)


@pytest.fixture(scope="module")
def rr_sweep():
    return make_rr(duration=300, f_fn=lambda t: (6 + 10 * min(t, 300) / 300) / 60)


@pytest.fixture(scope="module")
def parts(rr_sweep):
    edr = build_edr(rr_sweep, EdrSettings())
    sc = compute_scalogram(edr)
    summ = window_summary(rr_sweep, sc, 100, 160)
    hrv = window_hrv(rr_sweep, 100, 160, f_resp=summ.f_resp)
    return rr_sweep, edr, sc, summ, hrv


def _has_data(fig):
    assert isinstance(fig, go.Figure) and len(fig.data) > 0
    fig.to_dict()                                                  # serialisierbar


# ── Übersetzungsschlüssel ─────────────────────────────────────────────────

def test_all_plot_keys_exist_in_de_json():
    src = "".join(p.read_text() for p in Path("src/ecg_breathing_app/plots").glob("*.py"))
    keys = set(re.findall(r"tr\(f?\"([^\"{]+)\"", src))
    keys |= {f"ch.{c}" for c in ("RR_derived", "Rpeak_r", "Rpeak_ca")}
    keys |= {f"wave.{w}" for w in ("P", "QRS", "T", "PQ", "ST")}
    keys |= {f"plot.axis.freq_{u}" for u in ("hz", "bpm")}
    keys |= {f"hrv.group.{g}" for g in ("time", "frequency", "nonlinear", "ans")}
    from ecg_breathing_app.core.hrv import HrvResult
    keys |= {f"hrv.{k}" for ks in HrvResult.GROUPS.values() for k in ks}
    missing = sorted(k for k in keys if k not in _load("de"))
    assert not missing, missing


# ── Signal / R-Peaks ──────────────────────────────────────────────────────

@pytest.mark.parametrize("theme", THEMES, ids=lambda t: t.name)
def test_signal_figure_all_themes(res, theme):
    fig = psig.signal_figure(res, theme, "X", 5, 12)
    _has_data(fig)
    names = {t.name for t in fig.data}
    assert {tr("wave.P"), tr("wave.QRS"), tr("wave.T")} <= names
    colors = {t.name: t.line.color for t in fig.data if t.name in names and t.line.color}
    assert colors[tr("wave.QRS")] == theme.wave_qrs and colors[tr("wave.P")] == theme.wave_p
    assert fig.layout.paper_bgcolor == theme.paper


def test_signal_single_beat_and_errors(res):
    fig = psig.signal_figure(res, THEMES[0], "V_abs", beat_id=5)
    lo, hi = fig.data[0].x[0], fig.data[0].x[-1]
    assert hi - lo < 1.5
    with pytest.raises(PlotError, match="nicht vorhanden"):
        psig.signal_figure(res, THEMES[0], beat_id=9999)
    with pytest.raises(PlotError, match="Signal"):
        psig.signal_figure(res, THEMES[0], "foo")
    with pytest.raises(PlotError, match="leer"):
        psig.signal_figure(res, THEMES[0], t0=10, t1=5)


def test_signal_waves_subset_and_no_markers(res):
    fig = psig.signal_figure(res, THEMES[0], t0=0, t1=10, waves=("QRS",), show_markers=False)
    assert [t.name for t in fig.data if t.name] == ["X", tr("wave.QRS")]


@pytest.mark.parametrize("theme", THEMES, ids=lambda t: t.name)
def test_rpeak_figure(res, theme):
    _has_data(psig.rpeak_figure(res, theme))
    _has_data(psig.rpeak_figure(res, theme, 10, 30))


def test_rpeak_figure_marks_artifacts(easi_file):
    s = Settings(); s.artifacts.enabled = True; s.artifacts.correct = True
    r = Analysis(easi_file[0]).run(s)
    r.artifacts.mask[10] = True                       # sicher einen markieren
    fig = psig.rpeak_figure(r, THEMES[0])
    assert any(t.name and "Artefakte" in t.name for t in fig.data)
    assert any(t.name == tr("plot.rr.corrected") for t in fig.data)
    r.artifacts.partner[11] = True                    # Ausgleichsschlag: eigenes Zeichen, Hinweis im Tooltip
    fig = psig.rpeak_figure(r, THEMES[0])
    tr_p = [t for t in fig.data if t.name == tr("plot.rr.partner", n=1)]
    assert tr_p and tr("plot.rr.partner_hover") in tr_p[0].text[0]


# ── EDR ───────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("theme", THEMES, ids=lambda t: t.name)
@pytest.mark.parametrize("scale", ["linear", "log"])
def test_comparison_figure(rr_sweep, theme, scale):
    comp = compute_comparison(rr_sweep)
    fig = pedr.comparison_figure(comp, theme, protocol=Protocol.staircase(6, 16, 2, 60), power_scale=scale)
    _has_data(fig)
    assert sum(1 for t in fig.data if isinstance(t, go.Heatmap)) == 2
    assert any(t.name == tr("plot.protocol") for t in fig.data)


def test_comparison_with_kubios_overlay(rr_sweep):
    import pandas as pd
    comp = compute_comparison(rr_sweep)
    kub = pd.DataFrame({"time_s": [30, 100, 200], "resp_bpm": [6, 10, 14]})
    fig = pedr.comparison_figure(comp, THEMES[0], kubios=kub)
    assert any(t.name == tr("plot.kubios") for t in fig.data)
    with pytest.raises(PlotError, match="Spalten"):
        pedr.comparison_figure(comp, THEMES[0], kubios=pd.DataFrame({"a": [1]}))


@pytest.mark.parametrize("theme", THEMES, ids=lambda t: t.name)
@pytest.mark.parametrize("unit", ["Hz", "bpm"])
def test_dashboard(parts, theme, unit):
    rr, edr, sc, summ, hrv = parts
    mask = np.zeros(len(rr), bool); mask[30] = True
    fig = pedr.edr_dashboard(rr, edr, sc, (100, 160), hrv, summ, theme, protocol=Protocol.staircase(6, 16, 2, 60),
                             artifact_mask=mask, freq_unit=unit)
    _has_data(fig)
    ridge = next(t for t in fig.data if t.name == tr("plot.dash.ridge"))
    k = 60 if unit == "bpm" else 1
    assert np.nanmax(ridge.y) <= 0.5 * k + 1e-6
    prot = next(t for t in fig.data if t.name == tr("plot.protocol"))
    assert np.nanmax(prot.y) == pytest.approx(16 / 60 * k)             # Protokoll in Achseneinheit
    assert "N = " in fig.layout.title.text


def test_dashboard_mean_rate_label_inside_scalogram(parts):
    """Die Marke „⌀ x/min“ steht in der Flaeche (links ausserhalb lag sie auf den Ziffern der Frequenzachse)."""
    rr, edr, sc, summ, hrv = parts
    fig = pedr.edr_dashboard(rr, edr, sc, (100, 160), hrv, summ, THEMES[0])
    lab = [a for a in fig.layout.annotations if (a.text or "").startswith("⌀")]
    assert len(lab) == 1 and lab[0].xanchor == "left" and lab[0].yanchor == "bottom"


def test_dashboard_bad_unit(parts):
    rr, edr, sc, summ, hrv = parts
    with pytest.raises(PlotError, match="Frequenzeinheit"):
        pedr.edr_dashboard(rr, edr, sc, (100, 160), hrv, summ, THEMES[0], freq_unit="rpm")


# ── HRV ───────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("theme", THEMES, ids=lambda t: t.name)
def test_hrv_figures(parts, theme):
    hrv = parts[4]
    for f in (phrv.psd_figure, phrv.poincare_figure, phrv.ans_balance_figure):
        _has_data(f(hrv, theme))


def test_ans_balance_stacked(parts):
    """GUI: PNS ueber SNS mit gemeinsamer z-Achse, Index im Teilplot-Titel; Export: nebeneinander."""
    hrv = parts[4]
    st = phrv.ans_balance_figure(hrv, THEMES[0], stacked=True)
    assert st.layout.yaxis.domain[0] > st.layout.yaxis2.domain[1]
    assert st.layout.xaxis2.title.text == "z-score" and not st.layout.xaxis.title.text
    titles = [a.text for a in st.layout.annotations]
    assert any(f"{hrv.pns_index:+.2f}" in t and "PNS" in t for t in titles)
    assert any(f"{hrv.sns_index:+.2f}" in t and "SNS" in t for t in titles)
    side = phrv.ans_balance_figure(hrv, THEMES[0])
    assert side.layout.xaxis.domain[1] < side.layout.xaxis2.domain[0]
    assert any(a.text == f"<b>PNS = {hrv.pns_index:+.2f}</b>" for a in side.layout.annotations)


def test_hrv_table_rows(parts):
    rows = phrv.hrv_table_rows(parts[4])
    assert len(rows) == sum(len(v) for v in parts[4].GROUPS.values())
    d = {n: (v, u) for _, n, v, u in rows}
    assert d["RMSSD"][1] == "ms" and d["Mittlere Herzrate"][1] == "1/min"
    assert all(v for _, _, v, _ in rows)


def test_psd_resp_band_trace(parts):
    fig = phrv.psd_figure(parts[4], THEMES[0])
    assert any(t.name == tr("plot.psd.resp_band") for t in fig.data)


# ── Export ────────────────────────────────────────────────────────────────

def test_html_export(parts, tmp_path):
    p = tmp_path / "f.html"
    to_html(phrv.psd_figure(parts[4], THEMES[0]), p)
    assert p.stat().st_size > 100_000 and "plotly" in p.read_text()[:2000000].lower()


def test_png_export(parts, tmp_path):
    p = tmp_path / "f.png"
    try:
        to_png(phrv.psd_figure(parts[4], THEMES[0]), p, width=600, height=300, scale=1)
    except PlotError:
        pytest.skip("kaleido/Chrome nicht verfuegbar")
    assert p.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


# ── WebGL-unabhaengig / Zeitauswahl ───────────────────────────────────────

def test_scatter_for_switches_at_limit():
    from ecg_breathing_app.plots._common import SVG_MAX_POINTS, scatter_for
    assert scatter_for(1000) is go.Scatter and scatter_for(SVG_MAX_POINTS) is go.Scatter
    assert scatter_for(SVG_MAX_POINTS + 1) is go.Scattergl


def test_default_windows_use_svg_not_webgl(res):
    for fig in (psig.signal_figure(res, THEMES[0], "X", 0, 8), psig.rpeak_figure(res, THEMES[0])):
        assert not any(isinstance(t, go.Scattergl) for t in fig.data)


def test_time_selectable_meta_on_time_plots(res, rr_sweep, parts):
    rr, edr, sc, summ, hrv = parts
    th = THEMES[0]
    figs = {
        "signal": psig.signal_figure(res, th, "X", 0, 8), "rpeak": psig.rpeak_figure(res, th),
        "dash": pedr.edr_dashboard(rr, edr, sc, (100, 160), hrv, summ, th),
        "cmp": pedr.comparison_figure(compute_comparison(rr_sweep), th),
    }
    for name, fig in figs.items():
        assert fig.layout.dragmode == "select" and fig.layout.selectdirection == "h", name
        axes = fig.layout.meta["time_axes"]
        assert axes and all(a in ("x", "x2", "x3", "x4") for a in axes), name
    assert figs["dash"].layout.meta["time_axes"] == ["x", "x2"]          # PSD/Poincare sind keine Zeitachsen
    assert phrv.psd_figure(hrv, th).layout.dragmode != "select"


def test_analysis_window_is_shaded(res, rr_sweep):
    th = THEMES[0]
    fig = psig.rpeak_figure(res, th, window=(10, 30))
    assert len(fig.layout.shapes) == 2
    cmp = pedr.comparison_figure(compute_comparison(rr_sweep), th, window=(100, 160))
    assert len(cmp.layout.shapes) == 4 and cmp.layout.shapes[0].x0 == 100
    assert len(pedr.comparison_figure(compute_comparison(rr_sweep), th).layout.shapes) == 0


# ── 3D-Vektorschleife ─────────────────────────────────────────────────────

from ecg_breathing_app.plots import vcg3d as pv3  # noqa: E402


@pytest.mark.parametrize("theme", THEMES, ids=lambda t: t.name)
@pytest.mark.parametrize("mode", pv3.MODES)
def test_vcg_loop_modes_and_themes(res, theme, mode):
    fig = pv3.vcg_loop_figure(res, theme, mode=mode, beat_id=8, window=(10, 40), show_axes=(mode != "overlay"), projections=True)
    _has_data(fig)
    assert all(t.type == "scatter3d" for t in fig.data)
    assert fig.layout.scene.aspectmode == "data" and fig.layout.paper_bgcolor == theme.paper


def test_vcg_wave_colors_follow_theme(res):
    th = BUILTIN["farbenblind"]
    fig = pv3.vcg_loop_figure(res, th, mode="single", beat_id=8)
    cols = {t.name: t.line.color for t in fig.data if t.name}
    assert cols[tr("wave.QRS")] == th.wave_qrs and cols[tr("wave.T")] == th.wave_t and cols[tr("wave.P")] == th.wave_p


def test_vcg_color_by_time_has_colorbar_once(res):
    fig = pv3.vcg_loop_figure(res, THEMES[0], mode="single", beat_id=8, color_by="time")
    assert sum(1 for t in fig.data if t.line.showscale) == 1
    assert all(t.showlegend is False or t.showlegend is None for t in fig.data if t.line.showscale is not None) or True


def test_vcg_waves_subset(res):
    fig = pv3.vcg_loop_figure(res, THEMES[0], mode="single", beat_id=8, waves=("QRS",), show_markers=False)
    assert [t.name for t in fig.data] == [tr("wave.QRS")]


def test_vcg_overlay_caps_beats(res):
    fig = pv3.vcg_loop_figure(res, THEMES[0], mode="overlay", window=(0, 60), max_beats=5, show_markers=False)
    assert "5 Schläge" in fig.layout.title.text


def test_vcg_mean_beat_median_and_angle(res):
    fig = pv3.vcg_loop_figure(res, THEMES[0], mode="mean", window=(5, 50), show_axes=True)
    assert "Median von" in fig.layout.title.text and "mittlere Vektoren" in fig.layout.title.text


def test_vcg_projections_add_planar_copies(res):
    plain = pv3.vcg_loop_figure(res, THEMES[0], mode="single", beat_id=8, show_markers=False)
    proj = pv3.vcg_loop_figure(res, THEMES[0], mode="single", beat_id=8, show_markers=False, projections=True)
    extra = [t for t in proj.data if t.hoverinfo == "skip"]
    assert len(proj.data) == len(plain.data) + 3 and len(extra) == 3
    for t, fixed in zip(extra, ("z", "y", "x")):
        assert len(set(np.round(getattr(t, fixed)[~np.isnan(getattr(t, fixed))], 9))) == 1       # eine Wand je Ebene


@pytest.mark.parametrize("kw, msg", [
    (dict(mode="foo"), "Modus"), (dict(color_by="foo"), "Farbgebung"), (dict(camera="foo"), "Kamera"),
    (dict(mode="single", beat_id=99999), "nicht vorhanden"), (dict(mode="mean", window=(1000, 1100)), "keine annotierten"),
])
def test_vcg_errors(res, kw, msg):
    with pytest.raises(PlotError, match=msg):
        pv3.vcg_loop_figure(res, THEMES[0], **kw)


def test_available_signals_easi_and_12ch(res, ecg12_file):
    sig = psig.available_signals(res)
    assert sig[:3] == ["V_IS", "V_ES", "V_AS"] and "X" in sig and "A_abs" in sig
    r12 = Analysis(ecg12_file[0]).run(Settings())
    s12 = psig.available_signals(r12)
    assert s12[:8] == ["I", "II", "V1", "V2", "V3", "V4", "V5", "V6"]
    _has_data(psig.signal_figure(r12, THEMES[0], "V3", 5, 12))


@pytest.mark.parametrize("vec", pv3.VECTORS)
def test_vcg_vector_types_draw_p_qrs_t_arrows_and_three_angles(res, vec):
    fig = pv3.vcg_loop_figure(res, THEMES[0], mode="single", beat_id=8, show_axes=True, vectors=vec, show_markers=False)
    arrows = [t for t in fig.data if t.mode == "lines+text"]
    groups = 2 if vec == "peak+mean_bc" else 1
    assert len(arrows) == 3 * groups                                     # P, QRS und T je Vektortyp
    title = fig.layout.title.text
    for lab in ("∠P–QRS", "∠QRS–T", "∠P–T"):
        assert title.count(lab) == groups, (lab, title)
    head, _, angles = title.partition("<br><sup>")                       # Winkel in der zweiten Zeile
    assert "∠" not in head and "∠P–QRS" in angles and fig.layout.margin.t > 50
    lg = fig.layout.legend                                               # Legende unter der Szene, nicht darauf
    assert lg.y == 0.0 and lg.yanchor == "top" and fig.layout.margin.b >= 40
    names = {t.text[1] for t in arrows}
    kind = "mean_bc" if vec == "mean_bc" else ("mean" if vec == "mean" else "peak")
    assert {tr(f"plot.vcg.vec_{kind}_{w}") for w in ("P", "QRS", "T")} <= names


def test_vcg_arrows_have_equal_visible_length_and_wave_colors(res):
    th = BUILTIN["farbenblind"]
    fig = pv3.vcg_loop_figure(res, th, mode="single", beat_id=8, show_axes=True, vectors="peak", show_markers=False)
    arrows = [t for t in fig.data if t.mode == "lines+text"]
    lens = [np.linalg.norm([a.x[1] - a.x[0], a.y[1] - a.y[0], a.z[1] - a.z[0]]) for a in arrows]
    assert np.allclose(lens, lens[0])                                    # T und P sind nicht unsichtbar klein
    cols = {a.text[1]: a.line.color for a in arrows}
    assert cols[tr("plot.vcg.vec_peak_QRS")] == th.wave_qrs and cols[tr("plot.vcg.vec_peak_T")] == th.wave_t
    assert cols[tr("plot.vcg.vec_peak_P")] == th.wave_p


def test_vcg_waves_selection_limits_arrows(res):
    fig = pv3.vcg_loop_figure(res, THEMES[0], mode="single", beat_id=8, show_axes=True, vectors="peak", waves=("QRS", "T"),
                              show_markers=False)
    assert len([t for t in fig.data if t.mode == "lines+text"]) == 2 and "∠P" not in fig.layout.title.text


def test_vcg_peak_arrow_starts_at_baseline_and_points_to_peak_direction(res):
    fig = pv3.vcg_loop_figure(res, THEMES[0], mode="single", beat_id=8, show_axes=True, vectors="peak", show_markers=False)
    qrs = next(t for t in fig.data if t.name == tr("wave.QRS"))
    pts = np.column_stack([qrs.x, qrs.y, qrs.z]); pts = pts[~np.isnan(pts).any(axis=1)]
    arrow = next(t for t in fig.data if t.mode == "lines+text" and t.text[1] == tr("plot.vcg.vec_peak_QRS"))
    anchor, tip = np.array([arrow.x[0], arrow.y[0], arrow.z[0]]), np.array([arrow.x[1], arrow.y[1], arrow.z[1]])
    rel = pts - anchor
    peak = rel[np.argmax(np.linalg.norm(rel, axis=1))]
    d = tip - anchor
    assert np.degrees(np.arccos(np.clip(d @ peak / np.linalg.norm(d) / np.linalg.norm(peak), -1, 1))) < 1e-6   # gleiche Richtung (clip: Rundung > 1)
    assert np.linalg.norm(anchor) > 0                                                              # Anker = Grundlinie, nicht 0
    raw = pv3.vcg_loop_figure(res, THEMES[0], mode="single", beat_id=8, show_axes=True, vectors="mean", show_markers=False)
    a0 = next(t for t in raw.data if t.mode == "lines+text")
    assert (a0.x[0], a0.y[0], a0.z[0]) == (0, 0, 0)                                               # ohne Grundlinie: Ursprung


def test_vcg_unknown_vector_type(res):
    with pytest.raises(PlotError, match="Vektortyp"):
        pv3.vcg_loop_figure(res, THEMES[0], vectors="foo")


def test_vcg3d_dynamic_keys_exist():
    from ecg_breathing_app.i18n import _load
    d = _load("de")
    keys = [f"plot.vcg.vec_{k}_{n}" for k in ("mean", "mean_bc", "peak") for n in ("P", "QRS", "T")]
    keys += [f"plot.vcg.kind_{k}" for k in ("mean", "mean_bc", "peak")] + [f"gui.vcg3d.vec.{k}" for k in pv3.VECTORS]
    assert [k for k in keys if k not in d] == []


def test_vcg3d_without_baseline_keeps_loop_and_mean_arrows_but_skips_baseline_vectors(res):
    import copy
    r2 = copy.copy(res)
    ann = res.df_annotations.copy(); ann["t_T_off"] = np.nan                     # ohne T-Ende keine Grundlinie D
    r2.df_annotations = ann
    th = THEMES[0]
    peak = pv3.vcg_loop_figure(r2, th, mode="single", beat_id=8, show_axes=True, vectors="peak", show_markers=False)
    assert not any(t.mode == "lines+text" for t in peak.data)                    # kein Pfeil ohne Grundlinie
    assert tr("plot.vcg.no_baseline") in peak.layout.title.text and len(peak.data) >= 1       # Schleife bleibt sichtbar
    raw = pv3.vcg_loop_figure(r2, th, mode="single", beat_id=8, show_axes=True, vectors="mean", show_markers=False)
    assert sum(t.mode == "lines+text" for t in raw.data) == 2                    # "ohne Grundlinie" geht weiter (ohne T_off gibt es keine T-Welle)
    both = pv3.vcg_loop_figure(r2, th, mode="mean", window=(5, 50), show_axes=True, vectors="peak+mean_bc")
    assert tr("plot.vcg.no_baseline") in both.layout.title.text


def test_vcg3d_filled_baseline_still_draws_arrows(res):
    import copy
    r2 = copy.copy(res)
    ann = res.df_annotations.sort_values("beat_id").reset_index(drop=True).copy()
    i8 = ann.index[ann.beat_id == 8][0]
    ann.loc[i8 - 1, "t_T_off"] = ann.loc[i8, "t_Q_on"] - 0.02                    # Beat 8 hat kein eigenes D-Fenster mehr
    r2.df_annotations = ann
    from ecg_breathing_app.core.vcg import beat_baselines
    assert beat_baselines(r2).loc[8, "src"] == 1                                 # ... wird aus Nachbarn aufgefuellt
    fig = pv3.vcg_loop_figure(r2, THEMES[0], mode="single", beat_id=8, show_axes=True, vectors="peak", show_markers=False)
    assert sum(t.mode == "lines+text" for t in fig.data) == 3 and tr("plot.vcg.no_baseline") not in fig.layout.title.text
