"""GUI-Rauchtests (offscreen). Pruefen Verdrahtung und Fehlerpfade, nicht das Aussehen."""

import os
import re
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QTWEBENGINE_CHROMIUM_FLAGS", "--no-sandbox --disable-gpu")

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from ecg_breathing_app.i18n import _load  # noqa: E402


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    from PySide6.QtCore import QSettings
    # App-Einstellungen (letzter Bereich, Farbschema, ...) nicht im echten Benutzerordner und nicht zwischen Tests teilen
    QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, str(tmp_path_factory.mktemp("qsettings")))
    return QApplication.instance() or QApplication([])


def pump(app, cond, timeout=60):
    t0 = time.time()
    while not cond() and time.time() - t0 < timeout:
        app.processEvents()
        time.sleep(0.02)
    app.processEvents()
    return cond()


@pytest.fixture
def win(app):
    from ecg_breathing_app.gui.main_window import MainWindow, app_settings
    app_settings().clear()                                              # jeder Test startet wie beim ersten Start
    w = MainWindow()
    w.show()
    yield w
    w.state.wait_idle()
    w.close()
    # Fenster wirklich freigeben: sonst bleiben je Test ~10 WebEngine-Seiten (Renderer-Prozesse) bis zum Ende der Suite
    from PySide6.QtCore import QEvent
    w.deleteLater()
    QApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    app.processEvents()


def test_all_gui_keys_exist():
    src = "".join(p.read_text() for p in Path("src/ecg_breathing_app/gui").glob("*.py"))
    keys = set(re.findall(r"tr\(f?\"([^\"{]+)\"", src))
    from ecg_breathing_app.core.settings import DETECTORS_1CH, EDR_CHANNELS, LOAD_MODES
    keys |= {f"ch.{c}" for c in EDR_CHANNELS} | {f"wave.{w}" for w in ("P", "QRS", "T", "PQ", "ST")}
    keys |= {f"gui.mode.{m}" for m in LOAD_MODES if m != "auto"} | {f"gui.detector.{d}" for d in DETECTORS_1CH}
    from ecg_breathing_app.gui.formulas import FORMULA_KEYS, OTHER_KEYS
    keys |= {f"formula.{k}" for k in FORMULA_KEYS if k != "ans"} | {f"formula.{k}.title" for k in OTHER_KEYS}
    keys |= {f"tab.{k}" for k in ("signal", "rpeaks", "edr", "hrv", "vcg", "heartvector", "export")}
    from ecg_breathing_app.plots.heartvector import VIEWS as HV_VIEWS
    keys |= {f"gui.hv.tab.{v}" for v in HV_VIEWS} | {f"gui.hv.desc.{v}" for v in HV_VIEWS}
    from ecg_breathing_app.core.vcg import GROUPS, PARAMS
    keys |= {f"vcg.{p.key}" for p in PARAMS} | {f"vcg.group.{g}" for g in GROUPS} | {f"vcg.caution.{p.key}" for p in PARAMS if p.caution}
    from ecg_breathing_app.plots.vcg3d import VECTORS
    keys |= {f"gui.vcg3d.vec.{k}" for k in VECTORS}
    keys |= {f"theme.{k}" for k in ("standard", "dunkel", "farbenblind", "druck", "file")}
    keys |= {f"gui.export.plot.{k}" for k in ("signal", "rpeaks", "edr", "psd", "poincare", "ans", "vcg3d", "vcg", "heartvector")}
    missing = sorted(k for k in keys if k not in _load("de"))
    assert not missing, missing


def test_load_easi_and_render(app, win, easi_file):
    win.tabs.setCurrentWidget(win.edr_tab)
    win.open_path(str(easi_file[0]))
    assert pump(app, lambda: win.state.derived is not None)
    st = win.state
    assert st.result.info.mode == "easi" and st.derived.hrv is not None
    assert pump(app, lambda: win.edr_tab.view.figure is not None)       # Dashboard gerendert
    assert not win.panel.transform.isEnabled()                          # EASI: keine Transformationswahl
    for tab in (win.signal_tab, win.rpeak_tab):
        tab.refresh()
        assert tab.view.figure is not None
    win.tabs.setCurrentWidget(win.hrv_tab)                             # Bereiche zeichnen erst, wenn sichtbar
    assert pump(app, lambda: win.hrv_tab.v_psd.figure is not None)
    assert sum(t.rowCount() for t in win.hrv_tab.tables.values()) > 15


def test_12ch_enables_transform_and_uses_it(app, win, ecg12_file):
    win.panel.transform.setCurrentIndex(win.panel.transform.findData("KORS"))
    win.open_path(str(ecg12_file[0]))
    assert pump(app, lambda: win.state.derived is not None)
    assert win.panel.transform.isEnabled()
    assert win.state.result.df_analysis.attrs["transform"] == "KORS"


def _pick(e, data):
    """Eintrag in „Atemfrequenz aus“ waehlen wie mit der Maus (cca, Kanal oder manual)."""
    from ecg_breathing_app.gui.widgets import set_combo
    set_combo(e.signal, data)
    assert e.signal.currentData() == data
    e._signal_picked(0)


def test_edr_channel_switch_applies_defaults(app, win, easi_file):
    win.open_path(str(easi_file[0]))
    assert pump(app, lambda: win.state.derived is not None)
    e = win.edr_tab
    _pick(e, "RR_derived")
    assert win.state.settings.edr.channel == "RR_derived" and win.state.settings.edr.f_low == 0.05
    assert win.state.settings.edr.rate_source == "ridge"
    assert pump(app, lambda: win.state.derived is not None and win.state.derived.edr.channel == "RR_derived")


def test_edr_hr_adaptive_toggle(app, win, easi_file):
    """Schalter „Suchbereich nach Herzfrequenz“: Voreinstellung an (Bandgrenzen im Scalogramm, Hinweis mit HF und Band),
    aus -> feste Suche ohne Band; Einstellungssatz setzt den Schalter zurueck."""
    win.open_path(str(easi_file[0]))
    assert pump(app, lambda: win.state.derived is not None)
    e = win.edr_tab
    win.tabs.setCurrentWidget(e)
    assert e.hr_adaptive.isChecked() and win.state.settings.edr.hr_adaptive
    assert pump(app, lambda: e.view.figure is not None)
    band_name = tr_("plot.dash.band")
    assert any(tr.name == band_name for tr in e.view.figure.data)
    assert tr_("gui.edr.band_info").split(" {")[0] in e.info.text()
    assert tr_("gui.edr.hr_adaptive_short") in e._summary()
    from ecg_breathing_app.gui.formulas import params
    assert "HF(t)/16" in params(win.state)["band"]                         # Formeltext „Atemfrequenz“ nennt das Band
    e.hr_adaptive.setChecked(False)
    assert pump(app, lambda: win.state.derived is not None and not win.state.derived.edr.settings.hr_adaptive)
    assert win.state.derived.scalo.band is None and win.state.derived.band_bpm() is None
    e.refresh()
    assert pump(app, lambda: e.view.figure is not None and not any(tr.name == band_name for tr in e.view.figure.data))
    assert tr_("gui.edr.band_info").split(" {")[0] not in e.info.text() and params(win.state)["band"] == ""
    from ecg_breathing_app.core.settings import Settings
    win._set_edr_widgets(Settings())
    assert e.hr_adaptive.isChecked()


def test_edr_rate_combination_single_and_manual(app, win, easi_file):
    """„Atemfrequenz aus“: eine Auswahl. Kombination (Standard; EASI: RR + Amplitude + Rotation), vom Ridge der Amplitude
    bestaetigt (Kachel „· bestaetigt“, CCA-Strecke im Scalogramm); ein Signal allein; von Hand (Kachel zeigt den Wert);
    unplausibel zur Herzfrequenz -> Hinweis und Kachel; Einstellungssatz setzt zurueck."""
    win.open_path(str(easi_file[0]))
    assert pump(app, lambda: win.state.derived is not None)
    e, st, tile = win.edr_tab, win.state, win.kpis.tiles["resp"]
    win.tabs.setCurrentWidget(e)
    items = [e.signal.itemData(i) for i in range(e.signal.count())]
    assert items == ["cca", "Rpeak_r", "Rpeak_ca", "RR_derived", "manual"]
    assert e.signal.itemText(0) == tr_("gui.edr.signal.cca", chans="RR + Amplitude + Rotation")
    assert e.signal.currentData() == "cca" and not e.manual_rpm.isEnabled()
    assert pump(app, lambda: e.view.figure is not None and st.derived.rate is not None)
    r = st.derived.rate
    assert r.used == "cca" and r.agree and r.cca.channels == ("RR_interval", "Rpeak_r", "Rpeak_ca")
    assert tile.badge.text() == tr_("gui.kpi.resp.badge.confirmed")
    assert tr_("gui.edr.rate.info.cca_ok").split(" {")[0] in e.info.text()
    assert any(t.name == tr_("plot.dash.cca") for t in e.view.figure.data)
    assert tile.copy_row()[2] == tr_("gui.kpi.unit.per_min")                  # Kopieren ohne Zusatz
    assert st.settings.edr.channel == "Rpeak_r" and tr_("gui.edr.scalo_short", ch="Amplitude") in e._summary()
    _pick(e, "Rpeak_ca")                                                      # ein Signal allein
    assert pump(app, lambda: st.derived is not None and st.derived.edr.channel == "Rpeak_ca")
    assert st.settings.edr.rate_source == "ridge" and st.derived.rate.used == "ridge"
    _pick(e, "cca")                                                           # zurueck: Scalogramm wieder Amplitude
    assert st.settings.edr.channel == "Rpeak_r" and st.settings.edr.rate_source == "cca"
    _pick(e, "manual")
    assert e.manual_rpm.isEnabled()
    e.manual_rpm.setValue(11.5)
    assert pump(app, lambda: st.derived is not None and st.derived.rate is not None and st.derived.rate.used == "manual"
                and st.derived.summary.rpm == 11.5)
    assert pump(app, lambda: tile.value.text() == "11.5" and tile.badge.text() == tr_("gui.kpi.resp.badge.manual"))
    assert st.settings.edr.rate_source == "manual" and st.settings.edr.manual_rpm == 11.5
    assert "11.5" in e._summary()
    from ecg_breathing_app.gui.formulas import formula_html
    assert "11.5" in formula_html("resp_rate", st) and formula_html("resp_cca", st)
    assert tr_("formula.resp_check.ok") in formula_html("resp_rate", st)
    e.manual_rpm.setValue(2.0)                                                # HF ~60-70: > 16 Schlaege je Atemzug
    slow = tr_("gui.edr.rate.hr_slow").split(" {")[0]
    assert pump(app, lambda: st.derived is not None and st.derived.rate.hr_ok is False and slow in e.warn.text())
    assert pump(app, lambda: tile.badge.text() == tr_("gui.kpi.resp.badge.hr"))
    assert tr_("formula.resp_check.bad") in formula_html("resp_rate", st)
    from ecg_breathing_app.core.settings import Settings
    win._set_edr_widgets(Settings())
    assert e.signal.currentData() == "cca" and not e.manual_rpm.isEnabled()


def test_rate_texts_cover_every_case(app, win, easi_file):
    """Jede Kombination aus Quelle, verwendetem Schaetzer und Bestaetigung hat einen Text (keine fehlenden Schluessel)."""
    from ecg_breathing_app.core.fusion import choose_rate
    from ecg_breathing_app.gui.tabs import rate_texts
    _loaded(app, win, easi_file)
    d = win.state.derived
    cca = d.rate.cca
    for source in ("cca", "ridge", "manual"):
        for ridge in (None, cca.rpm, cca.rpm + 10):
            for c in (None, cca):
                d.rate = choose_rate(source, ridge, c, 3.0, d.rate.hr_bpm, d.edr.settings)
                info, notes = rate_texts(d)
                assert "gui.edr" not in info + "".join(notes) and "{" not in info + "".join(notes), (source, ridge, c)


def test_hp015_shows_warning_with_protocol(app, win, easi_file):
    win.open_path(str(easi_file[0]))
    assert pump(app, lambda: win.state.derived is not None)
    e = win.edr_tab
    _pick(e, "RR_derived")
    e.f_low.setValue(0.15); e._edr_changed()
    from ecg_breathing_app.gui.widgets import set_combo
    set_combo(win.panel.p_kind, "staircase")
    assert pump(app, lambda: win.state.derived is not None and win.state.derived.warnings)
    e.refresh()
    assert "dämpft" in e.warn.text() or "daempft" in e.warn.text()


def test_compare_view_computes(app, win, easi_file):
    win.tabs.setCurrentWidget(win.edr_tab)
    win.open_path(str(easi_file[0]))
    assert pump(app, lambda: win.state.derived is not None)
    from ecg_breathing_app.gui.widgets import set_combo
    win.state.settings.edr.window_s = 20          # Testaufnahme ist 58 s lang; 60-s-Spektrum waere zu lang
    set_combo(win.edr_tab.mode, "compare"); win.edr_tab.refresh()
    assert pump(app, lambda: win.state.comparison is not None)
    assert pump(app, lambda: win.edr_tab.view.figure is not None)


def test_compare_view_too_short_shows_message(app, win, easi_file):
    win.open_path(str(easi_file[0]))
    assert pump(app, lambda: win.state.derived is not None)
    errs = []
    win.state.derived_error.connect(errs.append)
    from ecg_breathing_app.gui.widgets import set_combo
    set_combo(win.edr_tab.mode, "compare"); win.edr_tab.refresh()
    assert pump(app, lambda: bool(errs))
    assert "kuerzer" in errs[0] and win.state.comparison is None


def test_bad_file_shows_error_not_crash(app, win, tmp_path):
    msgs = []
    win.state.error.disconnect()
    win.state.error.connect(msgs.append)
    p = tmp_path / "x.txt"; p.write_text("a;b\n1;2\n3;4\n")
    assert win.state.open_file(str(p)) is False
    assert msgs and "Unbekanntes Format" in msgs[0]


def test_too_short_window_message(app, win, easi_file):
    win.open_path(str(easi_file[0]))
    assert pump(app, lambda: win.state.derived is not None)
    errs = []
    win.state.derived_error.connect(errs.append)
    win.state.set_window(10, 12)
    assert pump(app, lambda: bool(errs))
    assert "zu kurz" in errs[0]


def test_export_bundle_via_state(app, win, easi_file, tmp_path):
    win.open_path(str(easi_file[0]))
    assert pump(app, lambda: win.state.derived is not None)
    from ecg_breathing_app.core.export import export_bundle
    out = export_bundle(tmp_path / "o", win.state.result, win.state.derived, win.state.protocol)
    assert "beats.csv" in out


def test_preset_roundtrip_through_panel(app, win, tmp_path):
    win.panel.hp.setValue(0.8); win.panel.art_on.setChecked(True)
    win.panel.read_into(win.state.settings)
    p = tmp_path / "p.json"; win.state.settings.save(p)
    from ecg_breathing_app.core.settings import Settings
    s = Settings.load_file(p)
    win.panel.hp.setValue(1.5); win.panel.art_on.setChecked(False)
    win.panel.write_from(s)
    assert win.panel.hp.value() == pytest.approx(0.8) and win.panel.art_on.isChecked()
    # Hochpass-Taps (nur Geometrie): None = automatisch (Sonderwert der Spinbox), sonst ungerade Zahl
    assert s.ecg_filter.hp_taps is None and win.panel.hp_taps.text() == _load("de")["gui.filter.hp_taps_auto"]
    win.panel.hp_taps.setValue(301); win.panel.read_into(win.state.settings)
    assert win.state.settings.ecg_filter.hp_taps == 301
    win.panel.write_from(s); win.panel.read_into(win.state.settings)
    assert win.state.settings.ecg_filter.hp_taps is None


# ── Zeitfenster per Maus ──────────────────────────────────────────────────

def _settle(app, sec):
    t = time.time()
    while time.time() - t < sec:
        app.processEvents()
        time.sleep(0.02)


def drag_select(app, view, axis, t0, t1):
    """Echte Mausbewegung im Plot (QTest) von Zeit t0 nach t1 auf der x-Achse ``axis`` ('x', 'x2', ...)."""
    import json
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest
    ready = {}
    def poll():
        ready.pop("v", None)
        view.page().runJavaScript("window.__bridgeReady === true", lambda v: ready.update(v=v))
    t_end = time.time() + 40
    while time.time() < t_end:                           # warten, bis Plotly und die Bruecke geladen sind
        poll(); pump(app, lambda: "v" in ready, 5)
        if ready.get("v") is True:
            break
        _settle(app, 0.3)
    assert ready.get("v") is True, "Seite/Bruecke nicht bereit"
    res = {}
    js = ("(function(){var gd=document.querySelector('.plotly-graph-div');var fl=gd._fullLayout;"
          f"var xa=fl['{axis.replace('x', 'xaxis')}'];var ya=fl._plots[xa._mainSubplot].yaxis;var r=gd.getBoundingClientRect();"
          f"return JSON.stringify([r.left+xa._offset+xa.d2p({t0}), r.top+ya._offset+ya._length/2, r.left+xa._offset+xa.d2p({t1})]);}})()")
    view.page().runJavaScript(js, lambda v: res.update(v=v))
    assert pump(app, lambda: "v" in res, 10) and res["v"], "Achsen nicht gefunden"
    x0, y, x1 = json.loads(res["v"])
    tgt = view.focusProxy() or view
    QTest.mousePress(tgt, Qt.LeftButton, Qt.NoModifier, QPoint(int(x0), int(y)))
    _settle(app, 0.3)
    for k in range(1, 11):
        QTest.mouseMove(tgt, QPoint(int(x0 + (x1 - x0) * k / 10), int(y)))
        _settle(app, 0.04)
    QTest.mouseRelease(tgt, Qt.LeftButton, Qt.NoModifier, QPoint(int(x1), int(y)))
    _settle(app, 1.0)


def _loaded(app, win, easi_file):
    win.tabs.setCurrentWidget(win.edr_tab)              # Atmung zeichnet nur, wenn sichtbar (Start: Signal pruefen)
    win.open_path(str(easi_file[0]))
    assert pump(app, lambda: win.state.derived is not None)
    assert pump(app, lambda: win.edr_tab.view.figure is not None)
    _settle(app, 2.5)                                   # Seite fertig laden (Plotly + Bruecke)


@pytest.mark.parametrize("axis", ["x", "x2"])
def test_mouse_selection_sets_window_in_dashboard(app, win, easi_file, axis):
    _loaded(app, win, easi_file)
    drag_select(app, win.edr_tab.view, axis, 15, 45)           # x: Tachogramm, x2: Scalogramm (Heatmap)
    assert pump(app, lambda: win.state.window == (15.0, 45.0), 10), win.state.window
    assert pump(app, lambda: win.state.derived is not None and win.state.derived.window == (15.0, 45.0))
    assert win.window_bar.start.value() == 15 and win.window_bar.width.value() == 30


def test_mouse_selection_in_compare_view_heatmap(app, win, easi_file):
    _loaded(app, win, easi_file)
    from ecg_breathing_app.gui.widgets import set_combo
    win.state.settings.edr.window_s = 20
    set_combo(win.edr_tab.mode, "compare"); win.edr_tab.refresh()
    assert pump(app, lambda: win.state.comparison is not None)
    assert pump(app, lambda: win.edr_tab.view.figure is not None and win.edr_tab.view.figure.layout.title.text.startswith("Atem"))
    _settle(app, 2.5)
    drag_select(app, win.edr_tab.view, "x", 20, 50)             # oberes Panel = Heatmap
    assert pump(app, lambda: win.state.window == (20.0, 50.0), 10), win.state.window


def test_too_short_selection_is_ignored(app, win, easi_file):
    _loaded(app, win, easi_file)
    before = win.state.window
    msgs = []
    win.state.status.connect(msgs.append)
    win.edr_tab.pick_window(10.2, 14.4)
    assert win.state.window == before and any("zu kurz" in m for m in msgs)


def test_selection_signal_reaches_pick_window_via_bridge(app, win, easi_file):
    _loaded(app, win, easi_file)
    win.edr_tab.view._bridge.timeSelected(5.4, 40.6)            # Bruecke direkt (ohne Maus)
    assert pump(app, lambda: win.state.window == (5.0, 41.0), 10)


def test_rpeak_tab_selection_sets_analysis_window_and_shades(app, win, easi_file):
    _loaded(app, win, easi_file)
    win.tabs.setCurrentWidget(win.rpeak_tab); win.rpeak_tab.refresh()
    assert pump(app, lambda: win.rpeak_tab.view.figure is not None)
    _settle(app, 2.5)
    drag_select(app, win.rpeak_tab.view, "x", 10, 40)
    assert pump(app, lambda: win.state.window == (10.0, 40.0), 10)
    assert pump(app, lambda: len(win.rpeak_tab.view.figure.layout.shapes) >= 2)    # Fenster in beiden Zeilen schattiert


def test_signal_tab_selection_zooms_display_range_only(app, win, easi_file):
    _loaded(app, win, easi_file)
    win.tabs.setCurrentWidget(win.signal_tab); win.signal_tab.refresh()
    assert pump(app, lambda: win.signal_tab.view.figure is not None)
    _settle(app, 2.5)
    before = win.state.window
    drag_select(app, win.signal_tab.view, "x", 2, 5)
    assert pump(app, lambda: abs(win.signal_tab.t0.value() - 2) < 0.3 and abs(win.signal_tab.dur.value() - 3) < 0.4, 10)
    assert win.state.window == before                          # Analysefenster unveraendert


def test_signal_tab_has_3d_and_lead_options(app, win, easi_file):
    _loaded(app, win, easi_file)
    win.tabs.setCurrentWidget(win.signal_tab); win.signal_tab.refresh()
    st = win.signal_tab
    assert [st.sig.itemData(i) for i in range(3)] == ["V_IS", "V_ES", "V_AS"]            # Rohkanaele (EASI)
    assert st.view3d.figure is not None and st.view3d.figure.data[0].type == "scatter3d"
    from ecg_breathing_app.gui.widgets import set_combo
    for mode in ("mean", "overlay", "single"):
        set_combo(st.mode3, mode); st.refresh()
        assert st.view3d.figure is not None and st.view3d.figure.data[0].type == "scatter3d"
    set_combo(st.mode3, "overlay")
    st._enable()
    assert not st.axes3.isEnabled() and st.maxb.isEnabled() and not st.beat.isEnabled()
    set_combo(st.mode3, "single"); st._enable()
    assert st.beat.isEnabled() and st.axes3.isEnabled() and not st.maxb.isEnabled()
    set_combo(st.cam3, "xy"); st.proj3.setChecked(True); st.axes3.setChecked(True); st.refresh()
    assert st.view3d.figure.layout.scene.camera.eye.z == 2.6
    assert st.vec3.isEnabled() and st.vec3.currentData() == "peak"                            # Standard: Spitzenvektoren
    for kind, n_arrows in (("peak", 3), ("mean_bc", 3), ("mean", 3), ("peak+mean_bc", 6)):    # P, QRS und T
        set_combo(st.vec3, kind); st.refresh()
        assert len([t for t in st.view3d.figure.data if t.mode == "lines+text"]) == n_arrows
    set_combo(st.vec3, "peak"); st.refresh()
    for lab in ("∠P–QRS", "∠QRS–T", "∠P–T"):
        assert lab in st.view3d.figure.layout.title.text
    st.axes3.setChecked(False); st._enable()
    assert not st.vec3.isEnabled()


def test_vcg_tab_table_plot_and_window_following(app, win, easi_file):
    _loaded(app, win, easi_file)
    assert pump(app, lambda: win.state.vcg_table is not None, 60)
    v = win.vcg_tab
    win.tabs.setCurrentWidget(v)                                        # Bereiche zeichnen erst, wenn sichtbar
    assert pump(app, lambda: v.view.figure is not None and v.table.rowCount() > 25)
    from ecg_breathing_app.core.vcg import DEFAULT_PLOT
    checked = [v.table.item(r, 0).data(Qt.UserRole) for r in range(v.table.rowCount())
               if v.table.item(r, 0) is not None and v.table.item(r, 0).checkState() == Qt.Checked]
    assert set(checked) == set(DEFAULT_PLOT)
    assert len([t for t in v.view.figure.data if t.mode == "markers"]) >= 3
    medians = lambda: [v.table.item(r, 1).text() for r in range(v.table.rowCount()) if v.table.item(r, 1) is not None]
    before = medians()
    win.state.set_window(10.0, 40.0)
    assert pump(app, lambda: win.state.window == (10.0, 40.0))
    assert pump(app, lambda: medians() != before)
    # Haekchen im Tisch aendert den Plot
    for r in range(v.table.rowCount()):
        it = v.table.item(r, 0)
        if it is not None and it.data(Qt.UserRole) == "QRS_dur_ms":
            it.setCheckState(Qt.Checked)
    assert pump(app, lambda: len(v.view.figure.layout.meta["time_axes"]) == 4, 10)
    assert win.vcg_tab.table.item(1, 0) is not None
    caution = [v.table.item(r, 0) for r in range(v.table.rowCount()) if v.table.item(r, 0) is not None
               and v.table.item(r, 0).data(Qt.UserRole) == "QTc_Bazett"][0]
    assert "Bazett" in caution.toolTip()
    theta = [v.table.item(r, 0) for r in range(v.table.rowCount()) if v.table.item(r, 0) is not None
             and v.table.item(r, 0).data(Qt.UserRole) == "theta_QT_deg"][0]
    assert "Zeitintegrale" in theta.toolTip() and "Amplitude × Zeit" in theta.toolTip()           # Definition im Tooltip
    assert "NICHT ab der Grundlinie" in theta.toolTip()                                          # Referenz-Hinweis (Findings 11)
    bc = [v.table.item(r, 0) for r in range(v.table.rowCount()) if v.table.item(r, 0) is not None
          and v.table.item(r, 0).data(Qt.UserRole) == "theta_QT_bc"][0]
    assert "Grundlinie D" in bc.toolTip() and "flachsten 35-ms-Fensters" in bc.toolTip()


def test_vcg_mouse_selection_sets_window(app, win, easi_file):
    _loaded(app, win, easi_file)
    assert pump(app, lambda: win.state.vcg_table is not None, 60)
    win.tabs.setCurrentWidget(win.vcg_tab); win.vcg_tab.refresh()
    assert pump(app, lambda: win.vcg_tab.view.figure is not None)
    _settle(app, 2.5)
    drag_select(app, win.vcg_tab.view, "x", 12, 42)
    assert pump(app, lambda: win.state.window == (12.0, 42.0), 10), win.state.window


# ── Artefakte: Verfahren, Klick-Korrektur ─────────────────────────────────

def _with_artifacts(app, win, easi_file):
    from ecg_breathing_app.gui.widgets import set_combo
    win.panel.art_on.setChecked(True)
    win.panel.read_into(win.state.settings)
    win.open_path(str(easi_file[0]))
    assert pump(app, lambda: win.state.derived is not None)
    assert win.state.result.artifacts is not None and win.state.result.artifacts.method == "resp_model"


def test_artifact_panel_enables_widgets_by_method(app, win):
    from ecg_breathing_app.gui.widgets import set_combo
    p = win.panel
    set_combo(p.art_method, "resp_model"); p._art_method_changed()
    assert p.k_sigma.isEnabled() and p.max_run.isEnabled() and not p.w_drr.isEnabled() and not p.a.isEnabled()
    set_combo(p.art_method, "mahalanobis"); p._art_method_changed()
    assert not p.k_sigma.isEnabled() and p.w_drr.isEnabled() and p.a.isEnabled()
    s = win.state.settings; p.read_into(s)
    assert s.artifacts.method == "mahalanobis"
    p.k_sigma.setValue(4.5); p.read_into(s); p.write_from(s)
    assert p.k_sigma.value() == 4.5


def test_click_toggles_beat_state_and_updates_everything(app, win, easi_file):
    _with_artifacts(app, win, easi_file)
    st = win.state; res = st.result
    t = res.df_rr_raw.Time.to_numpy()
    i = 20
    assert not res.artifacts.mask[i]
    seen = []
    st.artifacts_changed.connect(lambda: seen.append(1))
    assert st.toggle_beat_at(t[i] + 0.1)                       # markieren
    assert res.artifacts.mask[i] and i in res.artifacts.manual_add and seen
    assert st.toggle_beat_at(t[i])                              # wieder freigeben (= zurueck zum Automatikzustand)
    assert not res.artifacts.mask[i] and i not in res.artifacts.manual_add
    first = int(np.flatnonzero(res.artifacts.auto_mask)[0])     # automatisch markierter Schlag -> freigeben
    assert st.toggle_beat_at(t[first])
    assert not res.artifacts.mask[first] and first in res.artifacts.manual_remove
    assert not st.toggle_beat_at(t[-1] + 50)                    # zu weit weg: ignoriert
    win.tabs.setCurrentWidget(win.rpeak_tab); win.rpeak_tab.refresh()
    assert win.rpeak_tab.reset.isEnabled()
    st.clear_manual_artifacts()
    assert res.artifacts.mask[first] and not res.artifacts.manual_remove


def test_click_without_detection_gives_hint(app, win, easi_file):
    _loaded(app, win, easi_file)
    msgs = []
    win.state.status.connect(msgs.append)
    assert not win.state.toggle_beat_at(10.0) and any("Artefakte erkennen" in m for m in msgs)


def test_manual_marks_flow_into_hrv_and_export(app, win, easi_file, tmp_path):
    _with_artifacts(app, win, easi_file)
    win.panel.art_excl.setChecked(True); win.panel.read_into(win.state.settings)
    win.state.run_pipeline()
    assert pump(app, lambda: not win.state.pipeline_busy and win.state.derived is not None)
    st = win.state; t = st.result.df_rr_raw.Time.to_numpy()
    before = st.derived.hrv.n_excluded
    st.toggle_beat_at(t[30])
    assert pump(app, lambda: st.derived is not None and st.derived.hrv.n_excluded == before + 1, 20)
    from ecg_breathing_app.core.export import beats_table
    bt = beats_table(st.result)
    assert bt.loc[30, "artifact_manual"] == 1 and bt.loc[30, "artifact"] == 1 and bt.loc[30, "artifact_auto"] == 0


def test_manual_marks_survive_cached_rerun(app, win, easi_file):
    _with_artifacts(app, win, easi_file)
    st = win.state; t = st.result.df_rr_raw.Time.to_numpy()
    st.toggle_beat_at(t[25])
    win.recompute()                                            # gleiche Einstellungen -> Cache-Treffer
    assert pump(app, lambda: not st.pipeline_busy and st.result is not None and st.derived is not None)
    assert st.result.artifacts.mask[25] and 25 in st.result.artifacts.manual_add


def test_marks_survive_changed_artifact_parameters_and_toggle_stays_visible(app, win, easi_file):
    """Neue Artefakt-Parameter, gleiche Schlaege: Klicks bleiben; ein jetzt auch automatisch erkannter Schlag laesst
    sich trotzdem per Klick freigeben."""
    _with_artifacts(app, win, easi_file)
    st = win.state; t = st.result.df_rr_raw.Time.to_numpy()
    st.toggle_beat_at(t[25])
    win.panel.k_sigma.setValue(2.0); win.recompute()             # Cache verfehlt (andere Parameter)
    assert pump(app, lambda: not st.pipeline_busy and st.derived is not None and st.result.settings.artifacts.k_sigma == 2.0)
    art = st.result.artifacts
    assert art.mask[25] and 25 in art.manual_add
    art.auto_mask[25] = True                                     # als haette die Automatik ihn jetzt auch
    assert st.toggle_beat_at(t[25]) and not art.mask[25] and 25 in art.manual_remove and 25 not in art.manual_add
    win.panel.hp.setValue(win.panel.hp.value() + 0.2); win.recompute()   # andere Schlaege: Klicks entfallen
    assert pump(app, lambda: not st.pipeline_busy and st.derived is not None and st.result.artifacts is not art)
    if not np.array_equal(st.result.df_rr_raw.Time.to_numpy(), t):
        assert not st.result.artifacts.manual_add and not st.result.artifacts.manual_remove


def test_marks_are_saved_and_restored_when_the_file_is_opened_again(app, win, easi_file, tmp_path):
    """Jeder Klick speichert die Markierungen der Aufnahme (lokaler Ordner); beim erneuten Oeffnen kommen sie zurueck.
    Zuruecksetzen speichert „keine“; abgeschaltet wird weder gespeichert noch wiederhergestellt."""
    import os
    from ecg_breathing_app.core import labels as L
    from ecg_breathing_app.gui.state import label_dir
    d = label_dir()
    assert str(d) == os.environ["ECG_APP_LABEL_DIR"] and not d.exists()            # Tests: eigener Ordner
    _with_artifacts(app, win, easi_file)
    st = win.state; t = st.result.df_rr_raw.Time.to_numpy()
    st.toggle_beat_at(t[25]); st.toggle_beat_at(t[40])
    files = list(d.glob("*.json"))
    assert len(files) == 1 and st.label_file == files[0]
    marks = L.load_labels(files[0])["marks"]
    assert [m["beat"] for m in marks["add"]] == [25, 40]
    # erneut oeffnen: Markierungen zurueck, Meldung in der Statuszeile
    msgs = []
    st.status.connect(msgs.append)
    win.open_path(str(easi_file[0]))
    assert pump(app, lambda: not st.pipeline_busy and st.result is not None and st.derived is not None)
    assert st.result.artifacts.manual_add == {25, 40} and st.result.artifacts.mask[25]
    assert tr_("gui.labels.restored", n=2) in msgs
    # Zuruecksetzen: Datei bleibt, aber ohne Markierungen -> beim naechsten Oeffnen nichts
    st.clear_manual_artifacts()
    assert not L.load_labels(files[0])["marks"]["add"]
    win.open_path(str(easi_file[0]))
    assert pump(app, lambda: not st.pipeline_busy and st.result is not None and st.derived is not None)
    assert not st.result.artifacts.manual_add
    # abgeschaltet (Menue): Klick schreibt nichts
    win.act_labels.setChecked(False)
    before = files[0].read_text(encoding="utf-8")
    st.toggle_beat_at(t[30])
    assert 30 in st.result.artifacts.manual_add and files[0].read_text(encoding="utf-8") == before
    win.act_labels.setChecked(True)
    # Sammeltabelle aller Aufnahmen
    st.toggle_beat_at(t[50])
    n, k = win.export_labels_to(tmp_path / "alle.csv")
    import pandas as pd
    df = pd.read_csv(tmp_path / "alle.csv")
    assert (n, k) == (len(t), 1) and len(df) == n and set(df.loc[df.artifact_manual == 1, "beat"]) == {30, 50}


def test_tune_button_proposes_and_applies_parameters(app, win, easi_file, monkeypatch):
    from ecg_breathing_app.core import artifact_tune
    from ecg_breathing_app.gui import state as state_mod
    _with_artifacts(app, win, easi_file)
    win.tabs.setCurrentWidget(win.rpeak_tab); win.rpeak_tab.refresh()
    tab, st = win.rpeak_tab, win.state
    assert not tab.tune.isEnabled()                              # ohne Klicks nichts anzupassen
    t = st.result.df_rr_raw.Time.to_numpy()
    st.toggle_beat_at(t[30]); st.toggle_beat_at(t[60 % len(t)])
    assert pump(app, lambda: tab.tune.isEnabled(), 10)
    seen = {}

    def fake(df, params, add, remove, feats):                    # bekanntes Ergebnis statt echter Suche
        seen.update(add=set(add), remove=set(remove), method=params.method)
        cur = {k: getattr(params, k) for k in artifact_tune.RESP_GRID}
        best = dict(cur, k_sigma=2.0, min_dev_ms=50.0)
        return artifact_tune.TuneResult(method=params.method, current=cur, best=best, n_add=2, n_remove=0,
                                        before=artifact_tune.TuneScore(hits=0, n_auto=3),
                                        after=artifact_tune.TuneScore(hits=2, extra=1, n_auto=6),
                                        new_beats=[50], lost_beats=[], n_tried=4320)
    monkeypatch.setattr(state_mod, "tune_artifacts", fake)
    msgs = []; st.status.connect(msgs.append)
    tab.tune.click()
    assert pump(app, lambda: tab.tune_dlg is not None, 20), msgs
    assert seen == {"add": {30, 60}, "remove": set(), "method": "resp_model"}
    dlg = tab.tune_dlg
    html = dlg.text.text()
    for part in ("Toleranz (Streuungen)", "3 → <b>2</b>", "80 ms → <b>50 ms</b>", "0 → <b>2</b> von 2", f"{t[50]:.1f}"):
        assert part in html, part
    assert dlg.apply is not None
    dlg.apply.click()
    assert win.panel.k_sigma.value() == 2.0 and win.panel.min_dev.value() == 50.0   # Einstellungsleiste folgt
    assert pump(app, lambda: not st.pipeline_busy and st.derived is not None and st.result.settings.artifacts.k_sigma == 2.0)
    art = st.result.artifacts
    assert art.params.k_sigma == 2.0 and art.params.min_dev_ms == 50.0
    assert {30, 60} <= art.manual_add and art.mask[30] and art.mask[60]     # Klicks bleiben


def test_tune_runs_the_real_search_and_can_be_discarded(app, win, easi_file):
    _with_artifacts(app, win, easi_file)
    win.tabs.setCurrentWidget(win.rpeak_tab); win.rpeak_tab.refresh()
    tab, st = win.rpeak_tab, win.state
    t = st.result.df_rr_raw.Time.to_numpy()
    st.toggle_beat_at(t[40])
    before = st.settings.artifacts
    assert st.tune_artifacts()
    assert not st.tune_artifacts()                                # laeuft schon
    assert pump(app, lambda: tab.tune_dlg is not None, 60)
    r = tab.tune_dlg.result
    assert r.n_add == 1 and r.n_tried > 100
    tab.tune_dlg.reject()
    assert st.settings.artifacts == before and not st.tuning and tab.tune.isEnabled()


def test_real_mouse_click_on_tachogram_point_toggles(app, win, easi_file):
    """Echter Mausklick (QTest) auf einen RR-Punkt im Tachogramm des R-Peaks-Tabs."""
    import json
    from PySide6.QtCore import QPoint
    from PySide6.QtTest import QTest
    _with_artifacts(app, win, easi_file)
    win.tabs.setCurrentWidget(win.rpeak_tab); win.rpeak_tab.refresh()
    assert pump(app, lambda: win.rpeak_tab.view.figure is not None)
    _settle(app, 2.5)
    view = win.rpeak_tab.view
    ready = {}
    def poll():
        ready.pop("v", None); view.page().runJavaScript("window.__bridgeReady === true", lambda v: ready.update(v=v))
    t_end = time.time() + 40
    while time.time() < t_end:
        poll(); pump(app, lambda: "v" in ready, 5)
        if ready.get("v") is True:
            break
        _settle(app, 0.3)
    assert ready.get("v") is True
    st = win.state; times = st.result.df_rr_raw.Time.to_numpy(); rr = st.result.df_rr_raw.RR_interval.to_numpy() * 1000
    i = 30
    res = {}
    js = ("(function(){var gd=document.querySelector('.plotly-graph-div');var fl=gd._fullLayout;var xa=fl.xaxis2;"
          "var ya=fl._plots[xa._mainSubplot].yaxis;var r=gd.getBoundingClientRect();"
          f"return JSON.stringify([r.left+xa._offset+xa.d2p({times[i]}), r.top+ya._offset+ya.d2p({rr[i]})]);}})()")
    view.page().runJavaScript(js, lambda v: res.update(v=v)); assert pump(app, lambda: "v" in res, 10)
    x, y = json.loads(res["v"])
    tgt = view.focusProxy() or view
    before = st.result.artifacts.mask[i]
    QTest.mouseClick(tgt, Qt.LeftButton, Qt.NoModifier, QPoint(int(x), int(y)))
    assert pump(app, lambda: st.result.artifacts.mask[i] != before, 10), "Klick wurde nicht als Umschalten erkannt"
    assert i in st.result.artifacts.manual_add or i in st.result.artifacts.manual_remove


def test_plot_pages_do_not_scroll_and_allow_wheel_zoom(app, win, easi_file):
    _loaded(app, win, easi_file)
    view = win.edr_tab.view
    path = sorted(view._dir.glob("fig_*.html"))[-1]
    html = path.read_text(encoding="utf-8")
    assert "overflow:hidden" in html and '"scrollZoom": true' in html.replace('"scrollZoom":true', '"scrollZoom": true')
    assert "plotly.min.js" in html                                                  # Bibliothek daneben, nicht eingebettet
    ready = {}
    t_end = time.time() + 40
    while time.time() < t_end:                                                      # warten, bis der Plot wirklich geladen ist
        ready.pop("v", None)
        view.page().runJavaScript("!!document.querySelector('.plotly-graph-div') && window.__bridgeReady === true", lambda v: ready.update(v=v))
        pump(app, lambda: "v" in ready, 5)
        if ready.get("v") is True:
            break
        _settle(app, 0.3)
    assert ready.get("v") is True
    res = {}
    view.page().runJavaScript("JSON.stringify([document.documentElement.scrollHeight, document.documentElement.clientHeight,"
                              " getComputedStyle(document.body).overflow, getComputedStyle(document.documentElement).overflow])",
                              lambda v: res.update(v=v))
    assert pump(app, lambda: "v" in res, 10) and res["v"]
    import json
    sh, ch, ov_body, ov_html = json.loads(res["v"])
    assert sh - ch <= 1, (sh, ch)                                                    # kein ueberstehender Inhalt
    assert ov_body == "hidden" and ov_html == "hidden"                               # kein Scrollbalken


def test_hrv_tab_layout_wide_spectrum_compact_tables_ans_stacked(app, win, easi_file):
    """Wie Atmung: Spektrum breit neben Poincare, Kennwerte in drei kompakten Tabellen, daneben die ANS-Balance mit
    PNS ueber SNS (so schmal wie eine Tabelle, einklappbar)."""
    _loaded(app, win, easi_file)
    h = win.hrv_tab
    h.ans_box.set_expanded(True)
    win.tabs.setCurrentWidget(h); h.refresh()
    assert pump(app, lambda: h.v_psd.figure is not None and h.v_ans.figure is not None)
    _settle(app, 1.0)
    assert h.v_psd.width() > 1.2 * h.v_poi.width()                                     # Spektrum breiter
    assert set(h.tables) == {"time", "frequency", "nonlinear"}
    for t in h.tables.values():                                                        # Tabellen ohne Scrollen
        assert t.rowCount() >= 5 and t.height() == t.ROW_PX * t.rowCount() + 2 * t.frameWidth()
        assert t.verticalScrollBar().maximum() == 0
    tables_h = max(t.height() for t in h.tables.values())
    assert h.v_psd.height() > tables_h                                                 # Plots bekommen den meisten Platz
    # ANS: aufgeklappt, PNS ueber SNS (gemeinsame z-Achse), so breit wie eine Tabelle
    lay = h.v_ans.figure.layout
    assert h.v_ans.isVisible() and h.v_ans.height() <= tables_h + 60
    assert lay.yaxis.domain[0] > lay.yaxis2.domain[1] and tuple(lay.xaxis.domain) == tuple(lay.xaxis2.domain)
    assert abs(h.v_ans.width() - h.tables["time"].width()) < 0.25 * h.tables["time"].width()
    assert any("PNS" in a.text and f"{win.state.derived.hrv.pns_index:+.2f}" in a.text for a in lay.annotations)
    psd_h, table_w = h.v_psd.height(), h.tables["time"].width()
    h.ans_box.btn.click(); _settle(app, 0.5)                                           # einklappen: Kurzfassung
    assert not h.ans_box.expanded and not h.v_ans.isVisible()
    assert "PNS" in h.ans_box.summary.text() and "SNS" in h.ans_box.summary.text()
    assert h.tables["time"].width() > table_w and h.v_psd.height() >= psd_h            # Tabellen breiter, Plots hoeher
    h.ans_box.btn.click(); _settle(app, 0.3)
    assert h.ans_box.expanded


def test_vcg_tab_defaults_no_smoothing_with_connecting_line_and_colored_swatches(app, win, easi_file):
    _loaded(app, win, easi_file)
    assert pump(app, lambda: win.state.vcg_table is not None, 60)
    v = win.vcg_tab
    win.tabs.setCurrentWidget(v)                                        # Bereiche zeichnen erst, wenn sichtbar
    assert pump(app, lambda: v.view.figure is not None and v.table.rowCount() > 25)
    assert v.smooth.value() == 0 and v.connect_.isChecked() and v.points_.isChecked()
    assert len([t for t in v.view.figure.data if t.mode == "lines"]) == 3                 # Verbindungslinie, keine Glaettung
    swatch = lambda key: next(v.table.item(r, 0).icon().pixmap(14, 14).toImage().pixelColor(7, 7).name().lower()
                              for r in range(v.table.rowCount())
                              if v.table.item(r, 0) is not None and v.table.item(r, 0).data(Qt.UserRole) == key)
    th = win.state.theme
    line_colors = {t.line.color.lower() for t in v.view.figure.data if t.mode == "lines"}
    assert {swatch("QRS_area"), swatch("T_area"), swatch("theta_QT_peak")} == line_colors      # Farbmarke = Linienfarbe im Plot
    assert swatch("QT_ms") == "#d8d8d8"                                                       # nicht gewaehlt: blasses Grau
    # Parameter dazuwaehlen: bekommt eine freie Farbe, die anderen behalten ihre
    before = swatch("QRS_area")
    for r in range(v.table.rowCount()):
        it = v.table.item(r, 0)
        if it is not None and it.data(Qt.UserRole) == "QT_ms":
            it.setCheckState(Qt.Checked)
    assert pump(app, lambda: len(v.view.figure.layout.meta["time_axes"]) == 4, 10)
    assert swatch("QRS_area") == before and swatch("QT_ms") not in line_colors and swatch("QT_ms") != "#d8d8d8"
    v.connect_.setChecked(False); v._plot()
    assert not any(t.mode == "lines" for t in v.view.figure.data)


# ── Herzvektor (Praesentation Folien 4 und 5) ─────────────────────────────

def _js(app, view, code, timeout=10):
    out = {}
    view.page().runJavaScript(code, lambda v: out.update(v=v))
    assert pump(app, lambda: "v" in out, timeout), code
    return out["v"]


def _anim_ready(app, view, timeout=40):
    t_end = time.time() + timeout
    while time.time() < t_end:
        if _js(app, view, "!!(window.ecgAnim && document.querySelector('.plotly-graph-div'))") is True:
            return True
        _settle(app, 0.3)
    return False


def test_signal_tab_projection_mode_plays_and_follows_lead(app, win, easi_rot_file):
    from ecg_breathing_app.gui.widgets import set_combo
    win.open_path(str(easi_rot_file[0]))
    assert pump(app, lambda: win.state.derived is not None)
    st = win.signal_tab
    win.tabs.setCurrentWidget(st)
    assert [st.lead3.itemData(i) for i in range(st.lead3.count())] == ["V_IS", "V_ES", "V_AS"]
    assert st.lead3.currentData() == "V_ES" and st.lead3.isHidden() and st.anim3.isHidden()
    set_combo(st.mode3, "projection"); st._enable(); st.refresh()
    assert not st.lead3.isHidden() and not st.anim3.isHidden() and not st.color3.isEnabled() and st.beat.isEnabled()
    assert pump(app, lambda: st.view3d.anim_kind == "projection")
    assert "V_ES" in st.view3d.figure.layout.title.text
    assert _anim_ready(app, st.view3d)
    f0 = _js(app, st.view3d, "window.ecgAnim.frame")
    st.anim3.toggle()
    assert pump(app, lambda: st.anim3.playing, 10) and st.anim3.play.text() == tr_("gui.hv.stop")
    _settle(app, 0.8)
    assert _js(app, st.view3d, "window.ecgAnim.frame") != f0                 # Punkt laeuft
    st.anim3.toggle()
    assert pump(app, lambda: not st.anim3.playing, 10)
    set_combo(st.lead3, "V_AS"); st.refresh()
    assert pump(app, lambda: "V_AS" in st.view3d.figure.layout.title.text)
    set_combo(st.mode3, "single"); st._enable()
    assert st.lead3.isHidden() and st.color3.isEnabled()


def tr_(key, **kw):
    from ecg_breathing_app.i18n import tr
    return tr(key, **kw)


def test_heartvector_tab_views_window_and_animation(app, win, easi_rot_file):
    win.open_path(str(easi_rot_file[0]))
    assert pump(app, lambda: win.state.derived is not None)
    hv = win.hv_tab
    win.tabs.setCurrentWidget(hv)
    assert pump(app, lambda: hv.view.anim_kind == "lapse")
    w = win.state.window
    assert tuple(hv.view.figure.layout.xaxis.range) == pytest.approx(w)            # Datenbasis = Analysefenster
    assert "atan2" in hv.definition.text() and hv.pv_time.isHidden()
    assert _anim_ready(app, hv.view)
    hv.anim.toggle()
    assert pump(app, lambda: hv.anim.playing, 10)
    _settle(app, 1.2)
    assert _js(app, hv.view, "window.ecgAnim.frame") > 0                          # Zeitraffer laeuft Schlag fuer Schlag
    cursor = _js(app, hv.view, "document.querySelector('.plotly-graph-div').layout.shapes[0].x0")
    assert float(cursor) > w[0]                                                   # Cursor im Surrogat-Panel folgt
    hv.anim.toggle()
    assert pump(app, lambda: not hv.anim.playing, 10)
    hv.set_view("sphere")
    assert pump(app, lambda: hv.view.anim_kind == "sphere") and hv.anim.play.isEnabled()
    hv.set_view("pointer")
    assert pump(app, lambda: hv.view.anim_kind == "pointer")
    assert not hv.pv_side.isHidden() and not hv.anim.play.isEnabled()             # Zeiger: kein Abspielen, Ansichtswahl
    assert _anim_ready(app, hv.view)
    hv._turn("side")
    _settle(app, 1.6)
    # Die Kameradrehung selbst braucht WebGL (offscreen meist nicht vorhanden; im Browser per Playwright geprueft)
    if _js(app, hv.view, "!!document.createElement('canvas').getContext('webgl')"):
        eye_x = _js(app, hv.view, "document.querySelector('.plotly-graph-div').layout.scene.camera.eye.x")
        assert float(eye_x) < -2.0                                                # Kamera in die Seitenansicht gedreht
    assert hv.pointer_view == "side" and hv.pv_time.isEnabled() and not hv.pv_side.isEnabled()
    win.state.set_window(10.0, 40.0)
    assert pump(app, lambda: hv.view.figure is not None and tuple(hv.view.figure.layout.xaxis.range) == (10.0, 40.0))
    assert hv.view.figure.layout.scene.camera.eye.x < -2.0                         # neue Figur startet in der gewaehlten Ansicht


def test_heartvector_html_export_keeps_animation(app, win, easi_rot_file, tmp_path):
    win.open_path(str(easi_rot_file[0]))
    assert pump(app, lambda: win.state.derived is not None)
    win.tabs.setCurrentWidget(win.hv_tab)
    assert pump(app, lambda: win.hv_tab.view.figure is not None)
    p = tmp_path / "hv.html"
    win.hv_tab.view.save_html(p)
    assert "window.ecgAnim" in p.read_text(encoding="utf-8")
    assert "heartvector" in win.export_tab.views


def test_theta_jump_warnings_in_heartvector_and_edr(app, win, easi_minusx_file, easi_rot_file):
    """R-Vektor nahe −X: Hinweis im Herzvektor-Bereich; im Atmungsbereich nur, wenn Rpeak_ca ausgewertet wird."""
    win.open_path(str(easi_minusx_file[0]))
    assert pump(app, lambda: win.state.derived is not None)
    assert win.state.derived.theta_wrap
    hv, e = win.hv_tab, win.edr_tab
    win.tabs.setCurrentWidget(hv)
    assert pump(app, lambda: hv.view.figure is not None and not hv.busy)
    assert not hv.warn.isHidden() and hv.warn.text() == tr_("gui.hv.theta_wrap")
    win.tabs.setCurrentWidget(e)
    assert pump(app, lambda: e.view.figure is not None)
    assert tr_("gui.edr.theta_wrap") not in e.warn.text()                       # Standardkanal Rpeak_r: nicht betroffen
    _pick(e, "Rpeak_ca")
    assert pump(app, lambda: win.state.derived is not None and win.state.derived.edr.channel == "Rpeak_ca"
                and tr_("gui.edr.theta_wrap") in e.warn.text())
    # Aufnahme ohne Sprung: Hinweise verschwinden
    win.open_path(str(easi_rot_file[0]))
    assert pump(app, lambda: win.state.derived is not None and not win.state.derived.theta_wrap
                and tr_("gui.edr.theta_wrap") not in e.warn.text())
    win.tabs.setCurrentWidget(hv)
    assert pump(app, lambda: hv.view.figure is not None and not hv.busy and hv.warn.isHidden())


# ── Einkanal-EKG ──────────────────────────────────────────────────────────

def test_single_lead_recording_through_all_areas(app, win, single_lead_file, easi_file):
    """Unicorn-artige CSV: EDR-Kanaele RR/QRS_amp, Signal und R-Zacken mit dem EKG, Herzvektor/VCG/3D mit Hinweis.
    Danach EASI: Kanalwahl kehrt zu Rpeak_r zurueck."""
    win.open_path(str(single_lead_file[0]))
    assert pump(app, lambda: win.state.derived is not None)
    st, e = win.state, win.edr_tab
    assert st.result.info.mode == "1ch" and st.settings.edr.channel == "QRS_amp"
    assert [e.signal.itemData(i) for i in range(e.signal.count())] == ["cca", "QRS_amp", "RR_derived", "manual"]
    assert e.signal.itemText(0) == tr_("gui.edr.signal.cca", chans="RR + Amplitude")
    assert e.signal.currentData() == "cca" and tr_("gui.mode.1ch") in win.subtitle.text()
    win.tabs.setCurrentWidget(e)
    assert pump(app, lambda: e.view.figure is not None and tr_("gui.edr.coupled").split(" {")[0][:10] in e.info.text())
    sig = win.signal_tab
    win.tabs.setCurrentWidget(sig)
    assert pump(app, lambda: sig.view.figure is not None)
    assert [sig.sig.itemData(i) for i in range(sig.sig.count())] == ["ECG"] and sig.sig.currentData() == "ECG"
    assert sig.view3d.figure is None and not sig.mode3.isEnabled() and not sig.one.isEnabled()
    assert sig.view3d.isHidden() and sig.bar3w.isHidden() and sig.split.sizes()[1] == 0     # Signal ueber die ganze Breite
    assert sig.waves["QRS"].isEnabled() and not sig.waves["P"].isEnabled()
    win.tabs.setCurrentWidget(win.rpeak_tab)
    assert pump(app, lambda: win.rpeak_tab.view.figure is not None)
    win.tabs.setCurrentWidget(win.hv_tab)
    assert pump(app, lambda: not win.hv_tab.busy) and win.hv_tab.view.figure is None
    win.tabs.setCurrentWidget(win.vcg_tab)
    app.processEvents()
    assert st.vcg_table is None and win.vcg_tab.table.rowCount() == 0
    # zurueck zu EASI
    win.open_path(str(easi_file[0]))
    assert pump(app, lambda: win.state.derived is not None and win.state.result.info.mode == "easi")
    assert st.settings.edr.channel == "Rpeak_r" and e.signal.count() == 5 and sig.mode3.isEnabled()
    assert not sig.view3d.isHidden() and not sig.bar3w.isHidden()
    assert pump(app, lambda: st.vcg_table is not None, 120)


def test_single_lead_rr_hint_when_rr_peak_is_not_breathing(app, win, single_lead_mayer_file):
    win.open_path(str(single_lead_mayer_file[0]))
    assert pump(app, lambda: win.state.derived is not None)
    e = win.edr_tab
    win.tabs.setCurrentWidget(e)
    assert pump(app, lambda: e.view.figure is not None)
    note = tr_("gui.edr.rr_not_resp").split("(")[0]
    assert note not in e.warn.text()                                    # Amplitude ausgewertet: kein Hinweis noetig
    _pick(e, "RR_derived")
    assert pump(app, lambda: win.state.derived is not None and win.state.derived.edr.channel == "RR_derived"
                and note in e.warn.text())
    ridge_note = tr_("gui.edr.ridge_vs_coupled").split(" {")[0]
    assert ridge_note not in e.warn.text()                              # RR-Hinweis sagt es schon


def test_single_lead_note_when_ridge_disagrees_with_coupling(app, win, single_lead_file):
    """Springt der Ridge (Kachel Atemfrequenz) weit neben die gekoppelte Frequenz, steht ein Hinweis da."""
    win.open_path(str(single_lead_file[0]))
    assert pump(app, lambda: win.state.derived is not None)
    e, d = win.edr_tab, win.state.derived
    win.tabs.setCurrentWidget(e)
    assert pump(app, lambda: e.view.figure is not None)
    note = tr_("gui.edr.ridge_vs_coupled").split(" {")[0]
    assert note not in e.warn.text()                                    # synthetisch: Ridge trifft 15/min
    d.summary.rpm = d.coupling.coupled_bpm + 8.0                       # wie bei der Belastungs-Aufnahme: Ridge 16, Kopplung 24
    e.refresh()
    assert note not in e.warn.text()                    # Kombination: Hinweis nicht noetig
    d.rate.used = "ridge"                               # Ridge allein (ein Signal oder ohne CCA): Hinweis
    e.refresh()
    assert note in e.warn.text()


def test_single_lead_detector_choice_in_settings(app, win, single_lead_file, easi_file):
    """R-Zacken-Wahl nur bei Einkanal-Dateien aktiv; nach „Neu berechnen“ laeuft der gewaehlte Detektor."""
    from ecg_breathing_app.gui.widgets import set_combo
    p = win.panel
    win.open_path(str(single_lead_file[0]))
    assert pump(app, lambda: win.state.derived is not None)
    assert p.detector.isEnabled() and win.state.settings.beats.detector_1ch == "nvg"
    set_combo(p.detector, "envelope"); p.read_into(win.state.settings)
    win.state.run_pipeline()
    assert pump(app, lambda: win.state.result is not None and not win.state.pipeline_busy
                and win.state.result.df_rr_raw.attrs.get("detector") == "envelope")
    win.open_path(str(easi_file[0]))
    assert pump(app, lambda: win.state.result is not None and win.state.derived is not None)
    assert win.state.result.info.mode == "easi" and not p.detector.isEnabled()   # EASI: immer vcgsuite


def test_vg_detectors_greyed_out_without_package(app, monkeypatch):
    """Ohne vg-beat-detectors (App-Builds): VG-Eintraege gesperrt, Standard ist die Huelle."""
    from ecg_breathing_app.gui import settings_panel
    from ecg_breathing_app.gui.state import AppState
    monkeypatch.setattr(settings_panel, "vg_available", lambda: False)
    monkeypatch.setattr(settings_panel, "default_detector_1ch", lambda: "envelope")
    p = settings_panel.SettingsPanel(AppState())
    try:
        assert p.detector.currentData() == "envelope"
        items = {p.detector.itemData(i): p.detector.model().item(i) for i in range(p.detector.count())}
        assert not items["nvg"].isEnabled() and not items["whvg"].isEnabled() and items["envelope"].isEnabled()
        assert items["nvg"].text() == tr_("gui.detector.unavailable", name=tr_("gui.detector.nvg"))
    finally:
        p.deleteLater()


def test_opening_a_file_drops_jobs_of_the_previous_one(app, win, single_lead_file, easi_file):
    """Neue Datei waehrend die alte noch rechnet: die neue wird gerechnet, Ergebnisse der alten kommen nicht an."""
    st = win.state
    win.open_path(str(single_lead_file[0]))
    assert st.pipeline_busy
    win.open_path(str(easi_file[0]))                                     # alte Pipeline laeuft noch
    assert pump(app, lambda: st.result is not None and st.derived is not None)
    st.wait_idle(); app.processEvents()
    assert st.result.info.path == st.path == easi_file[0]
    st.recompute_derived()                                               # Ableitung der EASI-Datei laeuft ...
    win.open_path(str(single_lead_file[0]))                              # ... und wird verworfen
    st.wait_idle(); app.processEvents()
    assert st.derived is None or st.result is not None
    assert pump(app, lambda: st.result is not None and st.derived is not None)
    assert st.result.info.mode == "1ch" and st.derived.scalo is not None


# ── Design: Seitenleiste, Kennwerte, Einstellungsleiste, Theme ────────────

def test_control_bars_collapse_show_summary_and_are_remembered(app, win, easi_file):
    from ecg_breathing_app.gui.widgets import Collapsible
    _loaded(app, win, easi_file)
    c = win.edr_tab.ctl
    assert c.expanded and c.body.isVisible() and c.summary.isHidden()
    h0 = win.edr_tab.view.height()
    c.btn.click()
    app.processEvents()
    assert not c.expanded and c.body.isHidden() and c.summary.isVisible()
    assert win.edr_tab.signal.currentText() in c.summary.text() and "Hz" in c.summary.text()
    assert win.edr_tab.view.height() > h0                                         # mehr Platz fuer den Plot
    assert not Collapsible("edr").expanded and Collapsible("signal").expanded     # gemerkt, je Bereich
    c.btn.click()
    assert c.expanded and Collapsible("edr").expanded


def test_every_formula_renders_with_the_window_parameters(app, win, easi_file):
    """Formeln ohne Ergebnis (Platzhalter „–“) und mit Ergebnis: konkrete Parameter des Fensters stehen drin."""
    from ecg_breathing_app.core.hrv import RESP_BW_HZ
    from ecg_breathing_app.gui.formulas import FORMULA_KEYS, formula_html
    for k in FORMULA_KEYS:
        assert tr_("gui.formula.none") in formula_html(k, win.state)
    _loaded(app, win, easi_file)
    d = win.state.derived
    h = d.hrv
    for k in FORMULA_KEYS:
        html = formula_html(k, win.state)
        assert "{" not in html and f"{d.window[0]:.0f}–{d.window[1]:.0f} s" in html, k
    assert f"M = {h.n_pairs} Paare" in formula_html("rmssd_ms", win.state)
    band = formula_html("resp_band_ms2", win.state)
    assert f"{h.resp_band_hz[0]:.3f}–{h.resp_band_hz[1]:.3f} Hz" in band and f"{RESP_BW_HZ:g}" in band
    assert f"{d.summary.rpm:.1f}/min" in formula_html("psd", win.state) and "Hann" in formula_html("psd", win.state)
    assert f"{h.pns_index:.2f}" in formula_html("ans", win.state) and f"{h.sns_index:.2f}" in formula_html("ans", win.state)
    assert tr_(f"ch.{d.edr.channel}") in formula_html("resp_rate", win.state)
    assert f"{h.rmssd_ms:.2f} ms" in formula_html("rmssd_ms", win.state)                  # Wert im Fenster


def test_right_click_menus_show_formulas(app, win, easi_file):
    from ecg_breathing_app.gui.formulas import FormulaDialog
    _loaded(app, win, easi_file)
    win.tabs.setCurrentWidget(win.hrv_tab); win.hrv_tab.refresh()
    formulas = lambda menu: [a.data() for a in menu.actions() if a.text().startswith(tr_("gui.formula.show", name=""))]
    m = win.kpis.menu("rmssd")                                                    # Kachel
    assert formulas(m) == ["rmssd_ms"]
    t = win.hrv_tab.tables["time"]                                                # Tabellenzeile
    row = t.keys.index("sdnn_ms")
    pos = t.visualItemRect(t.item(row, 0)).center()
    assert formulas(t.menu_at(pos)) == ["sdnn_ms"]
    assert "psd" in [a.data() for a in win.hrv_tab.v_psd.menu_builder().actions()]   # Plots
    assert "resp_rate" in [a.data() for a in win.edr_tab.view.menu_builder().actions()]
    next(a for a in m.actions() if a.data() == "rmssd_ms").trigger()
    dlgs = [w for w in app.topLevelWidgets() if isinstance(w, FormulaDialog) and w.isVisible()]
    assert dlgs and dlgs[-1].key == "rmssd_ms" and "RMSSD" in dlgs[-1].text.text()
    dlg = t.show_formula(row)                                                     # Doppelklick
    assert dlg.key == "sdnn_ms" and "SDNN" in dlg.text.text()
    for w in dlgs + [dlg]:
        w.close()


def test_copy_formats():
    from ecg_breathing_app.gui.copying import format_rows
    rows = [("RMSSD", "22.4", "ms"), ("LF/HF", "940.2", ""), ("VLF-Leistung", "–", "ms²")]
    assert format_rows(rows[:1], "value") == "22.4"
    assert format_rows(rows[:1], "value", comma=True) == "22,4"
    assert format_rows(rows[:1], "value_unit") == "22.4 ms"
    assert format_rows(rows[:1], "label", comma=True) == "RMSSD: 22,4 ms"
    assert format_rows(rows, "tabs") == "RMSSD\t22.4\tms\nLF/HF\t940.2\t\nVLF-Leistung\t–\tms²"
    assert format_rows(rows[1:], "label") == "LF/HF: 940.2\nVLF-Leistung: – ms²"           # ohne Einheit kein Leerzeichen
    assert format_rows([("x", "1.2e+04", "")], "value", comma=True) == "1,2e+04"
    assert format_rows([("x", "10.1 … 14.2", "")], "value", comma=True) == "10.1 … 14.2"   # nur reine Zahlen
    with pytest.raises(ValueError):
        format_rows(rows, "csv")


def test_copy_values_by_right_click_and_shortcut(app, win, easi_file):
    """Rechtsklick: „Wert kopieren“ / „Mit Bezeichnung kopieren“; ⌘C (hier Strg+C) kopiert die gewaehlten Werte im
    eingestellten Format (Voreinstellung: nur der Wert); Format und Dezimalkomma im Untermenue."""
    from PySide6.QtCore import QItemSelectionModel
    from PySide6.QtTest import QTest
    from ecg_breathing_app.gui import copying
    clip = QApplication.clipboard()
    copying.set_decimal_comma(False)
    assert copying.copy_format() == "value"                                        # Voreinstellung
    msgs = []
    win.state.status.connect(msgs.append)
    _loaded(app, win, easi_file)
    win.tabs.setCurrentWidget(win.hrv_tab); win.hrv_tab.refresh()
    t = win.hrv_tab.tables["time"]
    r = t.keys.index("rmssd_ms")
    val, unit = t.item(r, 1).text(), t.item(r, 2).text()
    t.setFocus(); t.selectRow(r)
    QTest.keyClick(t, Qt.Key_C, Qt.ControlModifier)
    assert clip.text() == val and msgs[-1] == tr_("gui.copy.done", text=val)
    # Rechtsklick: Wert / mit Bezeichnung, Vorschau im Menue
    menu = t.menu_at(t.visualItemRect(t.item(r, 1)).center())
    acts = {a.data(): a for a in menu.actions() if a.data()}
    assert val in acts["value"].text() and f"RMSSD: {val} {unit}" in acts["label"].text()
    acts["label"].trigger()
    assert clip.text() == f"RMSSD: {val} {unit}"
    # Untermenue: ⌘C-Format umstellen und Dezimalkomma
    sub = next(a.menu() for a in menu.actions() if a.menu() is not None)
    fmts = {a.data(): a for a in sub.actions() if a.data()}
    assert set(fmts) == set(copying.FORMATS) | {"decimal_comma"} and fmts["value"].isChecked()
    fmts["tabs"].trigger(); fmts["decimal_comma"].trigger()
    assert copying.copy_format() == "tabs" and copying.decimal_comma()
    rows = [t.keys.index("sdnn_ms"), r]
    t.clearSelection()
    for i in rows:
        t.selectionModel().select(t.model().index(i, 0), QItemSelectionModel.Select | QItemSelectionModel.Rows)
    QTest.keyClick(t, Qt.Key_C, Qt.ControlModifier)
    lines = clip.text().split("\n")
    assert len(lines) == 2 and lines[1] == f"RMSSD\t{val.replace('.', ',')}\t{unit}"
    many = t.menu_at(t.visualItemRect(t.item(r, 1)).center())                      # Rechtsklick in die Auswahl
    assert next(a for a in many.actions() if a.data() == "value").text() == tr_("gui.copy.values", n=2)
    # Kachel: anklicken, ⌘C; Rechtsklick wie in der Tabelle
    copying.set_copy_format("value"); copying.set_decimal_comma(False)
    tile = win.kpis.tiles["rmssd"]
    tile.setFocus()
    QTest.keyClick(tile, Qt.Key_C, Qt.ControlModifier)
    assert clip.text() == tile.value.text() and tile.value.text() not in ("", "–")
    km = win.kpis.menu("rmssd")
    next(a for a in km.actions() if a.data() == "label").trigger()
    assert clip.text() == f"{tile.label.text()}: {tile.value.text()} {tile.unit.text()}"


def test_copy_vcg_median(app, win, easi_file):
    from PySide6.QtTest import QTest
    from ecg_breathing_app.gui import copying
    copying.set_decimal_comma(False); copying.set_copy_format("value")
    _loaded(app, win, easi_file)
    v = win.vcg_tab
    win.tabs.setCurrentWidget(v)
    assert pump(app, lambda: v.table.rowCount() > 25, 60)
    r = next(i for i in range(v.table.rowCount()) if v.table.item(i, 0).data(Qt.UserRole) == "QRS_area")
    med, unit = v.table.item(r, 1).text(), v.table.item(r, 3).text()
    v.table.setFocus(); v.table.selectRow(r)
    QTest.keyClick(v.table, Qt.Key_C, Qt.ControlModifier)
    assert QApplication.clipboard().text() == med
    m = v.copy_menu(v.table.visualItemRect(v.table.item(r, 1)).center())
    next(a for a in m.actions() if a.data() == "label").trigger()
    assert QApplication.clipboard().text() == f"{v.table.item(r, 0).text()}: {med} {unit}"
    assert v.copy_menu(v.table.visualItemRect(v.table.item(0, 0)).center()) is None   # Gruppenkopf: nichts


def test_plot_titles_only_in_export(app, win, easi_file):
    """Oberflaeche ohne lange Titelzeile (mehr Platz), Export-Figur mit Titel; Hinweise per meta.gui_title bleiben."""
    import plotly.graph_objects as go
    from ecg_breathing_app.plots.page import gui_title
    f = go.Figure(layout=dict(title="A | B<br>C", margin=dict(t=100))).to_dict()["layout"]
    gui_title(f)
    assert "text" not in f["title"] and f["margin"]["t"] == 40
    g = go.Figure(layout=dict(title="A<br><sup>Hinweis</sup>", margin=dict(t=92), meta=dict(gui_title="<sup>Hinweis</sup>")))
    g = g.to_dict()["layout"]
    gui_title(g)
    assert g["title"]["text"] == "<sup>Hinweis</sup>" and g["margin"]["t"] == 62
    _loaded(app, win, easi_file)
    win.tabs.setCurrentWidget(win.edr_tab)
    v = win.edr_tab.view
    assert pump(app, lambda: v.figure is not None)
    title = v.figure.layout.title.text
    assert title and title.startswith("EDR/RSA-Dashboard")                       # Export: mit Titel
    assert pump(app, lambda: not v.loading)
    shown = _js(app, v, "JSON.stringify(document.querySelector('.plotly-graph-div').layout)")
    assert "RSA-Dashboard" not in shown and "RR-Tachogramm" in shown              # Oberflaeche: ohne



def test_sidebar_navigation_switches_pages_and_follows_code(app, win):
    from ecg_breathing_app.gui.main_window import NAV
    keys = [k for _, ks in NAV for k in ks]
    assert keys[:2] == ["signal", "rpeaks"] and win.tabs.currentWidget() is win.signal_tab   # erst Signal pruefen
    assert keys.index("rpeaks") < keys.index("edr")
    assert set(keys) == set(win.pages) and win.tabs.count() == len(win.pages)
    win.nav.setCurrentRow(win._nav_rows["hrv"])
    assert win.tabs.currentWidget() is win.hrv_tab and win.title.text() == tr_("tab.hrv")
    win.tabs.setCurrentWidget(win.vcg_tab)                                       # Code -> Seitenleiste folgt
    assert win.nav.currentRow() == win._nav_rows["vcg"] and win.title.text() == tr_("tab.vcg")
    head = win.nav.item(0)
    assert not (head.flags() & Qt.ItemIsSelectable)                              # Abschnittstitel nicht waehlbar
    win.tabs.setCurrentWidget(win.export_tab)
    assert win.kpis.isHidden() and win.window_bar.parentWidget().isHidden()
    win.tabs.setCurrentWidget(win.edr_tab)
    assert not win.kpis.isHidden()


def test_kpi_tiles_show_computed_window_values(app, win, easi_file):
    win.open_path(str(easi_file[0]))
    assert pump(app, lambda: win.state.derived is not None)
    d = win.state.derived
    k = win.kpis.tiles
    assert pump(app, lambda: k["hr"].value.text() == f"{d.hrv.mean_hr_bpm:.0f}")
    assert k["rmssd"].value.text() == f"{d.hrv.rmssd_ms:.0f}" and k["sdnn"].value.text() == f"{d.hrv.sdnn_ms:.0f}"
    assert k["beats"].value.text() == str(d.hrv.n_beats)
    resp = "–" if d.summary.rpm is None else f"{d.summary.rpm:.1f}"
    assert k["resp"].value.text() == resp
    assert win.subtitle.text().startswith(easi_file[0].name) and "EASI" in win.subtitle.text()


def test_kpi_tiles_show_dash_without_data(app, win):
    assert all(t.value.text() == "–" for t in win.kpis.tiles.values())


def test_inspector_toggle_and_recompute_button_is_primary(app, win):
    win.settings_btn.setChecked(True)
    assert not win.inspector.isHidden()
    win.settings_btn.setChecked(False)
    assert win.inspector.isHidden()
    assert win.panel.btn.objectName() == "primary" and win.open_btn.objectName() == "primary"


def test_theme_switch_restyles_whole_app(app, win):
    from ecg_breathing_app.themes import BUILTIN
    from ecg_breathing_app.themes.ui import DARK, LIGHT
    win._select_theme("dunkel")
    assert app.property("ui_tokens") == DARK.name and DARK.sidebar in app.styleSheet()
    assert app.palette().window().color().name() == BUILTIN["dunkel"].paper
    win._select_theme("standard")
    assert app.property("ui_tokens") == LIGHT.name and app.palette().window().color().name() == LIGHT.window
    assert app.property("ui_base_style") == "fusion"


def test_window_fits_1440_wide_screen(app, win):
    win.resize(1440, 900)
    app.processEvents()
    assert win.minimumSizeHint().width() <= 1440 and win.width() == 1440


def test_signal_and_3d_side_by_side_fully_visible(app, win, easi_file):
    """Signal links, 3D rechts, Leisten darueber. Untereinander bekam die 3D-Szene 1230 x 292 px (Wuerfel ~180 px hoch),
    und der Signalplot ragte unter der umbrechenden Leiste aus seinem Bereich."""
    win.resize(1500, 950)
    win.open_path(str(easi_file[0]))
    assert pump(app, lambda: win.state.derived is not None)
    st = win.signal_tab
    win.tabs.setCurrentWidget(st)
    app.processEvents()
    v, v3 = st.view, st.view3d
    assert st.split.orientation() == Qt.Horizontal and st.split.widget(0) is v and st.split.widget(1) is v3
    for w in (v, v3):
        assert w.parentWidget().rect().contains(w.geometry()) and w.height() >= w.minimumHeight()
    assert v.geometry().right() < v3.geometry().left()
    assert v3.height() >= 400 and v3.height() >= 0.75 * v3.width()           # annaehernd quadratisch


def test_shots_wait_until_3d_page_is_loaded_and_drawn(app, win, easi_rot_file):
    """--shots fotografiert erst, wenn die Seiten fertig sind (feste 3 s reichten fuer die 3D-Seite nicht: Foto 06 leer)."""
    from ecg_breathing_app.gui.app import _page_ready
    from ecg_breathing_app.gui.widgets import set_combo
    win.open_path(str(easi_rot_file[0]))
    assert pump(app, lambda: win.state.derived is not None)
    st = win.signal_tab
    win.tabs.setCurrentWidget(st)
    set_combo(st.mode3, "projection"); st._enable(); st.refresh()
    assert st.view3d.loading                                                  # Seite laedt gerade
    assert _page_ready(app, win)
    assert not st.view3d.loading and st.view3d.figure is not None and not st.dirty


def test_projection_mode_gives_3d_view_the_space(app, win, easi_rot_file):
    from ecg_breathing_app.gui.widgets import set_combo
    win.open_path(str(easi_rot_file[0]))
    assert pump(app, lambda: win.state.derived is not None)
    st = win.signal_tab
    win.tabs.setCurrentWidget(st)
    set_combo(st.mode3, "projection"); st._enable(); app.processEvents()
    assert st.view.isHidden() and not st.beat.isHidden()                  # Signalplot weg, Schlagwahl bleibt
    assert st.split.sizes()[0] == 0 and st.view3d.width() > 0.9 * st.split.width()
    set_combo(st.mode3, "single"); st._enable(); app.processEvents()
    assert not st.view.isHidden() and st.split.sizes()[0] > 0.4 * st.split.width()   # Signal wieder links daneben


def test_heartvector_window_change_loads_page_once_and_playback_survives(app, win, easi_rot_file):
    win.open_path(str(easi_rot_file[0]))
    assert pump(app, lambda: win.state.derived is not None)
    hv = win.hv_tab
    win.tabs.setCurrentWidget(hv)
    assert pump(app, lambda: hv.view.anim_kind == "lapse")
    loads = []
    hv.view.figure_shown.connect(lambda: loads.append(1))
    win.state.set_window(5.0, 45.0)
    assert pump(app, lambda: hv.view.figure is not None and tuple(hv.view.figure.layout.xaxis.range) == (5.0, 45.0))
    _settle(app, 1.5)                                                   # evtl. zweites Laden abwarten
    assert len(loads) == 1, loads                                       # Figur im Hintergrund gebaut, genau einmal geladen
    assert _anim_ready(app, hv.view)
    hv.anim.toggle()
    assert pump(app, lambda: hv.anim.playing, 10)
    _settle(app, 1.5)
    assert hv.anim.playing and _js(app, hv.view, "window.ecgAnim.frame") > 0
    hv.anim.stop()



# ── Bereiche zeichnen nur, wenn sichtbar ──────────────────────────────────

def test_hidden_tabs_do_not_redraw_until_shown(app, win, easi_file):
    _loaded(app, win, easi_file)
    assert pump(app, lambda: win.state.vcg_table is not None, 60)
    hidden = {"hrv": win.hrv_tab.v_psd, "vcg": win.vcg_tab.view, "rpeaks": win.rpeak_tab.view, "signal": win.signal_tab.view,
              "hv": win.hv_tab.view}
    loads = {k: [] for k in hidden}
    for k, v in hidden.items():
        v.figure_shown.connect(lambda k=k: loads[k].append(1))
    edr_loads = []
    win.edr_tab.view.figure_shown.connect(lambda: edr_loads.append(1))
    win.state.set_window(10.0, 40.0)
    assert pump(app, lambda: win.state.derived is not None and win.state.derived.window == (10.0, 40.0))
    _settle(app, 1.0)
    assert all(not v for v in loads.values()), loads                    # unsichtbar: nichts gezeichnet
    assert len(edr_loads) == 1                                          # sichtbar: genau einmal (entprellt)
    assert win.hrv_tab.dirty and win.vcg_tab.dirty and win.rpeak_tab.dirty
    win.tabs.setCurrentWidget(win.hrv_tab)                              # beim Einblenden nachgeholt
    assert pump(app, lambda: len(loads["hrv"]) == 1) and not win.hrv_tab.dirty
    assert win.hrv_tab.v_psd.figure is not None
    win.tabs.setCurrentWidget(win.vcg_tab)
    assert pump(app, lambda: len(loads["vcg"]) == 1)
    shapes = win.vcg_tab.view.figure.layout.shapes
    assert any(sh.x0 == 10.0 and sh.x1 == 40.0 for sh in shapes)        # nachgeholt mit dem aktuellen Fenster


def test_export_html_of_never_shown_view_is_fresh(app, win, easi_file, tmp_path):
    from ecg_breathing_app.gui.widgets import set_combo
    _loaded(app, win, easi_file)
    win.state.set_window(12.0, 42.0)
    assert pump(app, lambda: win.state.derived is not None and win.state.derived.window == (12.0, 42.0))
    assert win.hrv_tab.v_psd.figure is None                             # nie eingeblendet -> nie gezeichnet
    win.tabs.setCurrentWidget(win.export_tab)
    set_combo(win.export_tab.which, "psd")
    name, view = win.export_tab._current()                              # frischt auf
    assert name == "psd" and view.figure is not None and not win.hrv_tab.dirty
    set_combo(win.export_tab.which, "heartvector")
    name, view = win.export_tab._current()                              # Herzvektor: wartet auf den Hintergrund-Job
    assert view.figure is not None and tuple(view.figure.layout.xaxis.range) == (12.0, 42.0)
    p = tmp_path / "hv.html"; view.save_html(p)
    assert "window.ecgAnim" in p.read_text(encoding="utf-8")



# ── Drag & Drop, zuletzt geoeffnet, Fensterzustand ────────────────────────

def _drop(win, path):
    from PySide6.QtCore import QMimeData, QPointF, QUrl
    from PySide6.QtGui import QDropEvent
    md = QMimeData(); md.setUrls([QUrl.fromLocalFile(str(path))])
    ev = QDropEvent(QPointF(10, 10), Qt.CopyAction, md, Qt.LeftButton, Qt.NoModifier)
    win.dropEvent(ev)
    return ev


def test_drop_file_opens_it_and_remembers_recent(app, win, easi_file, tmp_path):
    _drop(win, easi_file[0])
    assert pump(app, lambda: win.state.derived is not None)
    assert win.state.path == Path(easi_file[0])
    assert win.recent_files()[0] == str(Path(easi_file[0]).resolve())
    win._fill_recent()
    assert [a.text() for a in win.recent_menu.actions()][0] == Path(easi_file[0]).name
    before = win.state.path
    _drop(win, tmp_path)                                                # Ordner statt Datei: ignoriert
    assert win.state.path == before


def test_window_state_restored_on_next_start(app, win):
    from ecg_breathing_app.gui.main_window import MainWindow
    win._select_theme("dunkel")
    win.tabs.setCurrentWidget(win.hv_tab)
    win.close()                                                          # speichert
    w2 = MainWindow()
    try:
        assert w2.state.settings.theme == "dunkel" and w2.tabs.currentWidget() is w2.hv_tab
    finally:
        w2.close(); w2.deleteLater()
        win._select_theme("standard")


# ── PlotView: eine Seite, danach nur neue Figuren ─────────────────────────

@pytest.fixture
def view(app):
    from ecg_breathing_app.gui.plotview import PlotView
    v = PlotView("test")
    v.resize(700, 450)
    v.show_message("Moment")
    v.show()
    assert pump(app, lambda: not v.loading)
    yield v
    from PySide6.QtCore import QEvent
    v.close(); v.deleteLater()
    QApplication.sendPostedEvents(None, QEvent.DeferredDelete)


def _bar(name, n=3, **layout):
    import plotly.graph_objects as go
    return go.Figure(go.Scatter(x=list(range(n)), y=list(range(n)), name=name), layout=layout)


_NAME = "document.querySelector('.plotly-graph-div').data[0].name"


def test_plotview_updates_in_the_same_page(app, view):
    loads = []
    view.loadFinished.connect(loads.append)
    view.show_figure(_bar("a"))
    assert view.loading and pump(app, lambda: not view.loading) and _js(app, view, _NAME) == "a"
    _js(app, view, "window.__mark = 1")
    view.show_message("Fehler <b>x</b>")
    assert pump(app, lambda: not view.loading) and view.figure is None
    assert _js(app, view, "[document.getElementById('ecgover').textContent, getComputedStyle(document.getElementById('ecgover')).display].join()") == "Fehler <b>x</b>,flex"
    view.show_figure(_bar("b", xaxis2=dict(domain=[0, 1])))                # anderer Aufbau: neu gezeichnet, dieselbe Seite
    assert pump(app, lambda: not view.loading) and _js(app, view, _NAME) == "b"
    assert _js(app, view, "getComputedStyle(document.getElementById('ecgover')).display") == "none"
    assert _js(app, view, "window.__mark") == 1 and not loads


def test_plotview_only_last_figure_counts_even_while_page_loads(app):
    from ecg_breathing_app.gui.plotview import PlotView
    v = PlotView("test"); shown = []
    v.figure_shown.connect(lambda: shown.append(1))
    try:
        for i in range(6):                                                  # Seite laedt noch
            v.show_figure(_bar(f"f{i}"))
        assert v.loading and pump(app, lambda: not v.loading) and _js(app, v, _NAME) == "f5" and len(shown) == 6
        for i in range(6, 12):                                              # Seite steht
            v.show_figure(_bar(f"f{i}"))
        assert v.loading and pump(app, lambda: not v.loading) and _js(app, v, _NAME) == "f11"
        assert len(list(v._dir.glob("*.html"))) == 1                        # alte Seiten aufgeraeumt
    finally:
        v.close(); v.deleteLater()


def test_plotview_reloads_after_failure_and_after_browser_reload(app, view):
    view.show_figure(_bar("a")); assert pump(app, lambda: not view.loading)
    _js(app, view, "ecgPlot.show = function () { throw new Error('kaputt'); }; 1")
    view._watchdog.setInterval(300)
    view.show_figure(_bar("b"))
    assert pump(app, lambda: not view.loading and view._ready, 20) and _js(app, view, _NAME) == "b"      # keine Antwort -> neue Seite
    view._watchdog.setInterval(20_000)
    view.show_figure(_bar("c")); assert pump(app, lambda: not view.loading)
    view._ready = False
    view.reload()                                                           # Browser-Menue: Datei enthaelt noch "b"
    assert pump(app, lambda: view._ready, 20)
    assert pump(app, lambda: _js(app, view, f"{_NAME}") == "c", 20)


def test_plotview_zoom_loads_all_beats_and_double_click_restores(app, view):
    import plotly.graph_objects as go
    from ecg_breathing_app.plots import thin
    t = np.arange(50_000) * 0.8
    fig = go.Figure(); thin.add_points(fig, t, 800 + np.sin(t) * 50, meta="beat_click")
    view.show_figure(fig); assert pump(app, lambda: not view.loading)
    count = "document.querySelector('.plotly-graph-div')._fullData[0].x.filter(x => x >= 10000 && x <= 10400).length"
    note = "document.getElementById('ecgnote').textContent"
    assert _js(app, view, count) < 100 and _js(app, view, note) == tr_("gui.plot.thinned")
    view.run_js("Plotly.relayout(document.querySelector('.plotly-graph-div'), {'xaxis.range': [10000, 10400]})")
    assert pump(app, lambda: _js(app, view, count) == 501, 10) and _js(app, view, note) == ""
    assert _js(app, view, "document.querySelector('.plotly-graph-div').layout.xaxis.range[1]") == 10400          # Zoom bleibt
    view.run_js("Plotly.relayout(document.querySelector('.plotly-graph-div'), {'xaxis.autorange': true})")
    assert pump(app, lambda: _js(app, view, count) < 100, 10) and _js(app, view, note)
    assert len(fig.data[0].x) < 5000                                        # Exportfigur unveraendert


def test_plotview_new_figure_resets_zoom(app, view):
    view.show_figure(_bar("a")); assert pump(app, lambda: not view.loading)
    view.run_js("Plotly.relayout(document.querySelector('.plotly-graph-div'), {'xaxis.range': [0.5, 0.6]})")
    view.show_figure(_bar("b", 11)); assert pump(app, lambda: not view.loading)
    assert _js(app, view, "document.querySelector('.plotly-graph-div')._fullLayout.xaxis.range[1]") >= 10


def test_long_recording_in_all_pages(app, win, easi_rot_file, monkeypatch):
    """Lange Aufnahme (blockweise, ohne ``df_analysis``): alle Bereiche zeigen etwas, auch die Uebersicht ueber alles."""
    from ecg_breathing_app.core import long_recording
    from ecg_breathing_app.plots import signal
    if not long_recording.available():
        pytest.skip("braucht vcgsuite ab 0.5.0")
    monkeypatch.setattr(long_recording, "LONG_S", 30.0)
    win.open_path(str(easi_rot_file[0]))
    st = win.state
    assert pump(app, lambda: st.vcg_table is not None and st.derived is not None)
    assert st.result.long is not None and st.result.df_analysis is None
    for key, page in win.pages.items():
        win.tabs.setCurrentWidget(page)
        pump(app, lambda: not getattr(page, "dirty", False) and not getattr(page, "busy", False), timeout=20)
    assert win.signal_tab.view.figure is not None and win.signal_tab.view3d.figure is not None
    monkeypatch.setattr(signal, "MAX_SIGNAL_S", 10.0)
    fig = signal.rpeak_figure(st.result, st.theme, 0, 50)
    rr = [t for t in fig.data if t.yaxis == "y2" and t.meta == "beat_click"]
    assert "ausgeblendet" in fig.layout.annotations[0].text and len(rr[0].x) > 30
