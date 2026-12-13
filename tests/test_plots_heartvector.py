"""plots/heartvector + plots/anim: Figurenaufbau, Animationsdaten, Themes, HTML-Export mit Skript."""

import re
from pathlib import Path

import numpy as np
import pytest

from ecg_breathing_app.core.heartvector import heart_vector_series, projection_beat
from ecg_breathing_app.core.pipeline import Analysis
from ecg_breathing_app.core.settings import Settings
from ecg_breathing_app.i18n import _load, tr
from ecg_breathing_app.plots import anim
from ecg_breathing_app.plots._common import PlotError
from ecg_breathing_app.plots.export import to_html
from ecg_breathing_app.plots.heartvector import POINTER_VIEWS, VIEWS, heartvector_figure, projection_figure
from ecg_breathing_app.themes import BUILTIN


@pytest.fixture(scope="module")
def res(easi_rot_file):
    return Analysis(easi_rot_file[0]).run(Settings())


@pytest.fixture(scope="module")
def series(res):
    return heart_vector_series(res, (5.0, 55.0), f_resp=0.1)


def test_dynamic_plot_keys_exist():
    d = _load("de")
    keys = [f"plot.hv.title.{v}" for v in VIEWS] + [f"plot.hv.pointer.{k}" for k in ("rise", "fall")]
    keys += [f"gui.hv.view.{v}" for v in POINTER_VIEWS]
    src = Path("src/ecg_breathing_app/plots/heartvector.py").read_text()
    keys += re.findall(r"tr\(\"([^\"{]+)\"", src)
    assert [k for k in keys if k not in d] == []


@pytest.mark.parametrize("theme", list(BUILTIN))
def test_projection_figure_structure_and_anim_data(res, theme):
    b = projection_beat(res, window=(20, 40))
    fig = projection_figure(b, BUILTIN[theme], "V_ES")
    a = fig.layout.meta["anim"]
    assert a["kind"] == "projection" and a["playable"] and len(a["t"]) == len(a["v"]) == len(a["x"]) == len(b.t_ms)
    assert a["t"][a["k0"]] == pytest.approx(0.0, abs=4.1)                 # Start an der R-Zacke (Abtastraster 4 ms)
    assert np.isclose(np.linalg.norm(a["axis"]), 1.0, atol=1e-5)
    d3 = [fig.data[i] for i in a["idx"][:3]]
    assert all(t.type == "scatter3d" for t in d3) and fig.data[a["idx"][3]].type == "scatter"
    # Lot faellt senkrecht auf die Achse
    drop = fig.data[a["idx"][0]]
    p, f = np.array([drop.x[0], drop.y[0], drop.z[0]]), np.array([drop.x[1], drop.y[1], drop.z[1]])
    assert abs(np.dot(p - f, a["axis"])) < 1e-3
    assert tr("plot.hv.proj.method_easi", r2="1.0000") in fig.layout.title.text
    assert fig.layout.shapes[0].x0 == pytest.approx(a["t"][a["k0"]], abs=0.06)
    assert anim.script_for(fig) is anim.ANIM_JS and anim.anim_kind(fig) == "projection"


def test_projection_12ch_shows_recorded_lead(ecg12_file):
    r = Analysis(ecg12_file[0]).run(Settings())
    b = projection_beat(r)
    fig = projection_figure(b, BUILTIN["standard"], "V2")
    assert any(t.name == tr("plot.hv.recorded") for t in fig.data)
    assert "pinv(IDT)" in fig.layout.title.text
    with pytest.raises(PlotError):
        projection_figure(b, BUILTIN["standard"], "V_IS")


@pytest.mark.parametrize("view", VIEWS)
@pytest.mark.parametrize("theme", list(BUILTIN))
def test_heartvector_views_build_in_all_themes(series, view, theme):
    fig = heartvector_figure(series, BUILTIN[theme], view)
    a = fig.layout.meta["anim"]
    assert a["kind"] == view and a["cursor"] == 0 and a["readout"] == 0
    assert fig.layout.scene.domain.x[1] < fig.layout.xaxis.domain[0]      # Szene links, Surrogate rechts
    surr = [t for t in fig.data if t.type == "scatter"]
    assert [t.yaxis for t in surr] == ["y", "y2", "y3"]
    assert np.allclose(surr[2].y, np.degrees(series.hm)) and np.allclose(surr[1].y, series.r_mag)
    assert tuple(fig.layout.xaxis.range) == series.window
    for i in a.get("idx", []):
        assert fig.data[i].type == "scatter3d"


def test_lapse_anim_data_has_all_beats_with_waves(series):
    a = heartvector_figure(series, BUILTIN["standard"], "lapse").layout.meta["anim"]
    assert len(a["beats"]) == series.n and a["speed"] == 4.0
    b = a["beats"][3]
    assert {"t", "r", "loop", "P", "QRS", "T"} <= set(b) and len(b["QRS"]) == 3
    assert b["t"] == pytest.approx(series.t[3], abs=1e-3)


def test_sphere_points_are_unit_vectors_and_camera_inside(series):
    fig = heartvector_figure(series, BUILTIN["standard"], "sphere")
    a = fig.layout.meta["anim"]
    U = np.array(a["unit"])
    assert np.allclose(np.linalg.norm(U, axis=1), 1.0, atol=1e-4) and a["speed"] == 6.0
    eye = fig.layout.scene.camera.eye
    m = series.mean_direction()
    assert np.dot([eye.x, eye.y, eye.z], m) < 0                          # Kamera blickt aus der Kugelmitte nach aussen


@pytest.mark.parametrize("pv", POINTER_VIEWS)
def test_pointer_camera_and_colors(series, pv):
    fig = heartvector_figure(series, BUILTIN["farbenblind"], "pointer", pointer_view=pv)
    eye = fig.layout.scene.camera.eye
    assert (eye.z > 2 if pv == "time" else eye.x < -2) and fig.layout.scene.camera.projection.type == "orthographic"
    colors = {t.line.color for t in fig.data if t.type == "scatter3d" and t.mode == "lines"}
    assert BUILTIN["farbenblind"].rise in colors and BUILTIN["farbenblind"].fall in colors
    assert fig.layout.meta["anim"]["playable"] is False


@pytest.mark.parametrize("theme", list(BUILTIN))
def test_projection_lead_axis_differs_from_wave_colors(res, theme):
    """Achse der Ableitung in Textfarbe: ``primary`` gleicht in jedem Farbschema einer Wellenfarbe (P oder QRS)."""
    th = BUILTIN[theme]
    fig = projection_figure(projection_beat(res, window=(20, 40)), th, "V_ES")
    ax, label, drop = fig.data[4], fig.data[5], fig.data[fig.layout.meta["anim"]["idx"][0]]
    assert ax.name == tr("plot.hv.lead_axis", lead="V_ES")
    assert ax.line.color == th.text and th.text not in {th.wave_p, th.wave_qrs, th.wave_t}
    assert label.textfont.color == th.text
    if th.use_dashes:                    # Druck (Grautoene): Achse zusaetzlich am Muster erkennbar, anders als das Lot
        assert ax.line.dash not in ("solid", drop.line.dash)
    else:
        assert ax.line.dash == "solid"


@pytest.mark.parametrize("view", VIEWS)
def test_heartvector_legend_sits_above_plot_area(series, view):
    """Unten lag die Legende auf den Achsentiteln der 3D-Szene und ragte in die Diagramme rechts."""
    fig = heartvector_figure(series, BUILTIN["standard"], view)
    lg = fig.layout.legend
    assert lg.y == 1.0 and lg.yanchor == "bottom" and fig.layout.margin.t >= 90


@pytest.mark.parametrize("pv,hidden,shown", [("time", "zaxis", "xaxis"), ("side", "xaxis", "zaxis")])
def test_pointer_hides_axis_along_line_of_sight(series, pv, hidden, shown):
    fig = heartvector_figure(series, BUILTIN["standard"], "pointer", pointer_view=pv)
    sc = fig.layout.scene
    assert sc[hidden].showticklabels is False and not sc[hidden].title.text
    assert sc[shown].showticklabels is not False and sc[shown].title.text
    titles = fig.layout.meta["anim"]["titles"]                          # fuer das Umblenden beim Drehen (plots/anim.py)
    assert titles == {"x": tr("plot.hv.pointer.theta"), "z": tr("plot.hv.time_s")}
    assert "pointerAxes" in anim.ANIM_JS


def test_pointer_without_jump_has_no_unwrap_note(series):
    fig = heartvector_figure(series, BUILTIN["standard"], "pointer")
    assert not series.theta_wrapped and tr("plot.hv.pointer.unwrapped") not in fig.layout.title.text


def test_pointer_shows_continuous_theta_when_it_jumps(easi_minusx_file):
    s = heart_vector_series(Analysis(easi_minusx_file[0]).run(Settings()), (5.0, 55.0), f_resp=0.1)
    fig = heartvector_figure(s, BUILTIN["standard"], "pointer")
    path = fig.data[0]
    assert s.theta_wrapped and np.allclose(path.x, np.degrees(s.theta_cont)) and np.ptp(path.x) < 40
    lo, hi = fig.layout.scene.xaxis.range
    assert hi - lo < 60                                                   # Achse spannt die Atembewegung, nicht ±180°
    assert tr("plot.hv.pointer.unwrapped") in fig.layout.title.text


def test_unknown_view_raises(series):
    with pytest.raises(PlotError):
        heartvector_figure(series, BUILTIN["standard"], "foo")
    with pytest.raises(PlotError):
        heartvector_figure(series, BUILTIN["standard"], "pointer", pointer_view="foo")


def test_plain_figures_get_no_anim_script():
    import plotly.graph_objects as go
    assert anim.script_for(go.Figure()) is None and anim.anim_kind(None) is None


def test_html_export_contains_anim_script(series, tmp_path):
    fig = heartvector_figure(series, BUILTIN["standard"], "lapse")
    p = tmp_path / "hv.html"
    to_html(fig, p)
    html = p.read_text(encoding="utf-8")
    assert "window.ecgAnim" in html and "setInterval" in html
    assert "requestAnimationFrame" not in anim.ANIM_JS                    # pausiert in verdeckten Fenstern
    assert "{plot_id}" not in html                                       # Platzhalter ersetzt
