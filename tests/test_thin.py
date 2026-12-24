"""Ausduennen auf Bildschirmaufloesung (plots/thin.py) und die Plotseite (plots/page.py) -- ohne Qt."""

import json
import re

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest

from ecg_breathing_app.plots import page, thin
from ecg_breathing_app.plots.vcg import vcg_timeseries_figure
from ecg_breathing_app.themes import STANDARD

DAY = 86_400


def _fig(add, *a, **kw):
    fig = go.Figure()
    add(fig, *a, **kw)
    return fig


# ── Linien ────────────────────────────────────────────────────────────────

def test_line_small_is_untouched():
    x = np.arange(4000.0); y = np.sin(x)
    fig = _fig(thin.add_line, x, y, mode="lines")
    assert np.array_equal(fig.data[0].x, x) and np.array_equal(fig.data[0].y, y) and not thin.sources(fig)


def test_line_keeps_single_sample_events_and_ends():
    x = np.arange(DAY * 4) / 4; y = np.sin(x)
    y[123_457] = 9.0; y[200_001] = -7.0                          # je ein einziger Messwert
    t = _fig(thin.add_line, x, y, mode="lines").data[0]
    assert len(t.x) <= 2 * thin.LINE_BLOCKS + 4
    assert t.y.max() == 9.0 and t.x[t.y.argmax()] == x[123_457] and t.y.min() == -7.0
    assert t.x[0] == x[0] and t.x[-1] == x[-1] and (np.diff(t.x) > 0).all()
    assert np.isin(t.y, y).all()                                 # nur echte Werte


def test_line_keeps_gaps_even_single_nan():
    x = np.arange(100_000.0); y = np.cos(x / 500)
    y[50_000:60_000] = np.nan; y[20_003] = np.nan
    t = _fig(thin.add_line, x, y, mode="lines").data[0]
    nan = t.x[np.isnan(t.y)]
    assert 20_003 in nan and ((nan >= 50_000) & (nan < 60_000)).sum() > 100
    good = t.x[~np.isnan(t.y)]
    assert not ((good >= 50_000) & (good < 60_000)).any()
    i, j = np.searchsorted(t.x, 49_999.0), np.searchsorted(t.x, 60_000.0)
    assert np.isnan(t.y[i + 1:j]).any()                          # Linie ueberbrueckt die Luecke nicht


def test_line_with_nan_in_x_joined_segments():
    x = np.arange(30_000.0); y = np.sin(x / 50)
    x[::10] = np.nan; y[::10] = np.nan                           # Wellensegmente, durch NaN getrennt
    fig = _fig(thin.add_line, x, y, mode="lines")
    new, _ = thin.detail(fig, {"x": [1000, 1100]})
    seen = new[0]["x"][(new[0]["x"] >= 1000) & (new[0]["x"] <= 1100)]
    assert np.array_equal(seen, x[(x >= 1000) & (x <= 1100)])


def test_line_extra_follows_index():
    x = np.arange(50_000.0)
    t = _fig(thin.add_line, x, np.sin(x), extra=lambda i: dict(customdata=x[i] * 2), mode="lines").data[0]
    assert np.array_equal(np.asarray(t.customdata), t.x * 2)


# ── Punkte ────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def beats():
    rng = np.random.default_rng(0)
    t = np.cumsum(rng.uniform(0.7, 1.0, 100_000)); rr = 850 + 30 * rng.standard_normal(len(t))
    rr[777] = 2500.0
    return t, rr


def test_points_are_real_beats_with_outliers_and_same_distribution(beats):
    t, rr = beats
    tr = _fig(thin.add_points, t, rr, extra=lambda i: dict(text=[f"#{k}" for k in i]), meta="beat_click").data[0]
    assert len(tr.x) <= thin.MAX_POINTS + 20 and tr.meta == "beat_click"
    k = np.array([int(s[1:]) for s in tr.text])
    assert np.array_equal(tr.x, t[k]) and np.array_equal(tr.y, rr[k]) and 777 in k      # Klick/Hover treffen den richtigen Schlag
    inner = [np.percentile(v, 50) for v in (tr.y, rr)]
    assert abs(inner[0] - inner[1]) < 3                          # nicht nur der Rand der Wolke


def test_points_zoom_shows_every_beat(beats):
    t, rr = beats
    fig = _fig(thin.add_points, t, rr)
    assert thin.overview_incomplete(fig)
    new, missing = thin.detail(fig, {"x": [30_000, 30_600], "y": [0, 3000]})
    inside = lambda x: x[(x >= 30_000) & (x <= 30_600)]
    assert np.array_equal(inside(new[0]["x"]), inside(t)) and not missing
    assert new[0]["x"][0] == t[0] and new[0]["x"][-1] == t[-1]   # aussen bleibt die Uebersicht (Verschieben, Doppelklick)
    new, missing = thin.detail(fig, {"x": [t[0], t[-1]]})        # wieder alles zu sehen
    assert missing and np.array_equal(new[0]["x"], fig.data[0].x)


def test_points_without_time_do_not_break_search(beats):
    t, rr = beats[0].copy(), beats[1]
    t[::1000] = np.nan
    fig = _fig(thin.add_points, t, rr, extra=lambda i: dict(customdata=i))
    d = fig.data[0]
    assert np.isfinite(d.x).all() and np.array_equal(d.x, t[np.asarray(d.customdata, int)])


def test_cloud_keeps_extent_and_zooms(beats):
    rr = beats[1] - 850
    fig = _fig(thin.add_cloud, rr[:-1], rr[1:])
    d = fig.data[0]
    assert 1500 < len(d.x) <= thin.MAX_POINTS and np.ptp(d.x) > 0.98 * np.ptp(rr)
    new, missing = thin.detail(fig, {"x": [40, 50], "y": [40, 50]})
    m = lambda x, y: int(((x >= 40) & (x <= 50) & (y >= 40) & (y <= 50)).sum())
    assert m(new[0]["x"], new[0]["y"]) == m(rr[:-1], rr[1:]) and not missing


# ── Heatmap ───────────────────────────────────────────────────────────────

def test_heat_keeps_short_event_and_ridge_visible():
    n = DAY * 4
    z = np.full((150, n), 0.1); z[60:63, 200_000:200_020] = 5.0       # 5 s in 24 h
    z[20, :] = 2.0
    t = _fig(thin.add_heat, np.arange(n) / 4, np.linspace(0.01, 0.5, 150), z).data[0]
    assert t.z.shape[1] <= thin.MAX_COLS and t.z.dtype == np.float32 and t.z.max() == 5.0
    cols = np.flatnonzero(t.z[61] == 5.0)
    assert len(cols) >= 2 and abs(t.x[cols].mean() - 50_000) < 2 * np.diff(t.x[:2])[0]        # mind. zwei Spalten: siehe thin.Heat
    assert (t.z[20] == 2.0).all()
    assert np.ptp(np.diff(t.x)) < 1e-6 * np.diff(t.x)[0]              # gleichmaessig: Plotly zeichnet ein Bild


def test_heat_nan_scale_rows_and_zoom():
    z = np.random.default_rng(0).random((400, 9001)); z[:, 100] = np.nan
    x = np.arange(9001.0)
    fig = _fig(thin.add_heat, x, np.arange(400.0), z, scale=lambda p: p * 10)
    t = fig.data[0]
    assert t.z.shape[0] <= thin.MAX_ROWS and np.isfinite(t.z).all() and np.nanmax(z) * 10 == pytest.approx(t.z.max())
    new, missing = thin.detail(fig, {"x": [4000, 4100]})
    assert not missing and np.array_equal(new[0]["x"], x[3900:4201])  # volle Zeitaufloesung mit Rand
    small = np.ones((10, 50))
    assert np.array_equal(_fig(thin.add_heat, np.arange(50.0), np.arange(10.0), small).data[0].z, small)


# ── Figuren ueber 24 h ────────────────────────────────────────────────────

def test_vcg_timeseries_24h_stays_small_and_leaves_table_alone(beats):
    t, rr = beats
    tab = pd.DataFrame({"t_R_peak": t, "qrs_loop_area": rr})
    key = next(iter(__import__("ecg_breathing_app.core.vcg", fromlist=["x"]).PARAM_BY_KEY))
    tab = tab.rename(columns={"qrs_loop_area": key}); before = tab.copy()
    fig = vcg_timeseries_figure(tab, [key], STANDARD, smooth=31)
    assert sum(len(d.x) for d in fig.data) < 13_000 and len(page.show_call(1, fig)) < 1_000_000
    pd.testing.assert_frame_equal(tab, before)
    assert thin.axes(fig) == [["x", "y"]]


# ── Plotseite ─────────────────────────────────────────────────────────────

def _args(call):
    m = re.fullmatch(r"ecgPlot\.show\((\d+),(.*)\);", call, re.S)
    n, rest = int(m.group(1)), m.group(2)
    fig, end = json.JSONDecoder().raw_decode(rest)
    return n, fig, json.loads(rest[end + 1:])


def test_show_call_shortens_title_but_not_the_figure():
    fig = go.Figure(go.Scatter(x=[1, 2], y=[1, 2]), layout=dict(title="A | B<br>C", height=700, margin=dict(t=100)))
    n, d, opt = _args(page.show_call(7, fig))
    assert n == 7 and "text" not in d["layout"].get("title", {}) and d["layout"]["margin"]["t"] == 40
    assert "height" not in d["layout"] and d["layout"]["autosize"] is True and not opt["gl"] and opt["watch"] == [] and opt["note"] == ""
    assert fig.layout.title.text == "A | B<br>C" and fig.layout.height == 700 and fig.layout.margin.t == 100     # Export
    assert _args(page.show_call(7, fig, titled=True))[1]["layout"]["title"]["text"] == "A | B<br>C"


def test_page_text_cannot_break_out_of_script():
    html = page.page_html(1, page.message_call(1, "</script><b>\u2028 {js} {first}", "#fff", "#000"))
    assert html.count("</script>") == 4 and "\u2028" not in html and "{plot_id}" not in html
    fig = go.Figure(go.Scatter(x=[1], y=[1], name="</script>"))
    assert "</script>" not in page.show_call(1, fig)


def test_page_watches_only_thinned_axes_and_notes_missing_beats(beats):
    fig = _fig(thin.add_points, *beats)
    _, _, opt = _args(page.show_call(1, fig))
    assert opt["watch"] == [["x", "y"]] and opt["note"]
    call = page.detail_call(1, *thin.detail(fig, {"x": [100, 200]}))
    assert call.startswith('ecgPlot.detail(1,{"0":{"x":{"dtype":"f8"') and call.endswith(',"");')
