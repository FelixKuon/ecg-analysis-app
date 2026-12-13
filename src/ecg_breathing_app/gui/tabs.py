"""Die fuenf Tabs. Jeder rendert aus ``AppState`` und meldet Fehler als Text im Plotbereich."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QIcon, QPixmap
from PySide6.QtWidgets import (QCheckBox, QFileDialog, QGridLayout, QHBoxLayout, QHeaderView, QLabel, QMenu, QMessageBox,
                               QPushButton, QSizePolicy, QSplitter, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from ..core.edr import COUPLING_MIN_DIFF, EdrSettings
from ..core.export import export_bundle
from ..core.pipeline import has_vcg
from ..core.fusion import AGREE_BPM
from ..core.settings import EDR_CHANNELS, available_channels, default_channel
from ..i18n import tr
from ..core.vcg import DEFAULT_PLOT, GROUPS, PARAMS, window_summary
from ..core.heartvector import lead_names, projection_beat
from ..plots import edr as pedr, hrv as phrv, signal as psig, vcg3d
from ..plots.heartvector import projection_figure
from ..plots.vcg import assign_slots, vcg_timeseries_figure
from ..plots._common import PlotError
from ..plots.export import to_png
from .base import LazyTab
from .copying import CopyShortcut, add_copy_actions, table_rows
from .formulas import formula_menu, show_formula, signal_name
from .heartvector import AnimBar
from .plotview import PlotView
from .state import AppState, describe_error
from .tune import TuneDialog
from .widgets import Collapsible, Debouncer, FlowLayout, check, combo, dspin, ispin, set_combo, wait_until


_Tab = LazyTab                                   # Basis: zeichnet nur, wenn sichtbar (gui/base.py)


# ── Signal ────────────────────────────────────────────────────────────────

_SIGNAL_SHARE = 0.56                    # Breitenanteil des Signalplots (Rest: 3D-Ansicht)


class SignalTab(_Tab):
    """Links eine Ableitung/ein Kanal, rechts die 3D-Vektorschleife (einzelner Schlag, Median, Ueberlagerung, Projektion)."""

    def __init__(self, state: AppState):
        super().__init__(state)
        self.view = PlotView("signal")
        self.view3d = PlotView("vcg3d")
        self.sig = combo([(s, s) for s in psig.SIGNALS], "X")
        self.t0 = dspin(0, 1e5, 0, 1, 1, " s"); self.dur = dspin(1, 600, 8, 1, 1, " s")
        self.one = check(tr("gui.signal.one_beat")); self.beat = ispin(0, 99999, 10)
        self.waves = {w: check(tr(f"wave.{w}"), True) for w in ("P", "QRS", "T", "PQ", "ST")}
        self.mark = check(tr("gui.signal.markers"), True)
        # 3D
        self.mode3 = combo([(tr("gui.vcg3d.single"), "single"), (tr("gui.vcg3d.mean"), "mean"), (tr("gui.vcg3d.overlay"), "overlay"),
                            (tr("gui.vcg3d.projection"), "projection")], "single")
        self.lead3 = combo([])                                   # Ableitung fuer die Projektion (nach dem Laden gefuellt)
        self.anim3 = AnimBar(self.view3d)
        self.maxb = ispin(2, 200, 30)
        self.color3 = combo([(tr("gui.vcg3d.by_wave"), "wave"), (tr("gui.vcg3d.by_time"), "time")], "wave")
        self.cam3 = combo([(tr("gui.vcg3d.cam.persp"), "persp"), (tr("gui.vcg3d.cam.xy"), "xy"), (tr("gui.vcg3d.cam.xz"), "xz"),
                           (tr("gui.vcg3d.cam.yz"), "yz")], "persp")
        self.proj3 = check(tr("gui.vcg3d.projections")); self.axes3 = check(tr("gui.vcg3d.axes"))
        self.vec3 = combo([(tr(f"gui.vcg3d.vec.{k}"), k) for k in vcg3d.VECTORS], "peak")
        self.mark3 = check(tr("gui.vcg3d.markers"), True)

        bar = FlowLayout()
        for lab, w in ((tr("gui.signal.signal"), self.sig), (tr("gui.signal.start"), self.t0), (tr("gui.signal.dur"), self.dur)):
            bar.add_pair(lab, w)
        bar.addWidget(self.one); bar.add_pair(tr("gui.signal.beat"), self.beat)
        for c in (*self.waves.values(), self.mark):
            bar.addWidget(c)
        bar3 = FlowLayout()
        for lab, w in ((tr("gui.vcg3d.mode"), self.mode3), (tr("gui.vcg3d.max_beats"), self.maxb), (tr("gui.vcg3d.color"), self.color3),
                       (tr("gui.vcg3d.camera"), self.cam3)):
            bar3.add_pair(lab, w)
        for c in (self.mark3, self.proj3, self.axes3):
            bar3.addWidget(c)
        bar3.addWidget(self.vec3)
        self.lead3_label = QLabel(tr("gui.vcg3d.lead"))
        bar3.addWidget(self.lead3_label); bar3.addWidget(self.lead3)
        bar3.addWidget(self.anim3)
        hint = QLabel(tr("gui.signal.pick_hint")); hint.setObjectName("secondary"); hint.setWordWrap(True)
        self.sig_hint = hint
        # Leisten ueber volle Breite, darunter Signal | 3D nebeneinander. Untereinander bekam die 3D-Szene eine sehr flache
        # Flaeche (bei 1500 x 950 z. B. 1230 x 292 px, Wuerfel ~180 px hoch, bei 1280 x 800 nur noch 200 px); ein Wuerfel
        # braucht eine annaehernd quadratische Flaeche. Leisten ausserhalb des Splitters: dort rechnete Qt fuer umbrechende
        # Leisten nur eine Zeile, und der Plot ragte aus seinem Bereich.
        sp = QSplitter(Qt.Horizontal); sp.addWidget(self.view); sp.addWidget(self.view3d)
        sp.setSizes([int(_SIGNAL_SHARE * 1000), 1000 - int(_SIGNAL_SHARE * 1000)])
        self.split = sp
        self.bar3w = QWidget(); bar3.setContentsMargins(0, 0, 0, 0); self.bar3w.setLayout(bar3)   # Einkanal: ausgeblendet
        self.ctl = Collapsible("signal", tr("gui.controls.signal"), self._summary)                 # einklappbar: mehr Platz
        self.ctl.add_layout(bar); self.ctl.add_widget(hint); self.ctl.add_widget(self.bar3w)
        lay = QVBoxLayout(self); lay.addWidget(self.ctl); lay.addWidget(sp, 1)

        self._d = Debouncer(self.refresh, 200, self)
        self.sig.currentIndexChanged.connect(self._d)
        for w in (self.t0, self.dur, self.beat, self.maxb):
            w.valueChanged.connect(self._d)
        for c in (self.one, self.mark, *self.waves.values(), self.mark3, self.proj3, self.axes3):
            c.toggled.connect(self._d)
        for w in (self.mode3, self.color3, self.cam3, self.vec3, self.lead3):
            w.currentIndexChanged.connect(self._d)
        self.mode3.currentIndexChanged.connect(self._enable)
        self.one.toggled.connect(self._enable); self.axes3.toggled.connect(self._enable)
        self._enable()
        state.result_changed.connect(self._result)
        state.theme_changed.connect(self.request_refresh)
        self.view.time_selected.connect(self._zoom_to)
        self.msg(self.view, tr("gui.no_file")); self.msg(self.view3d, tr("gui.no_file"))

    def _enable(self, *_):
        mode = self.mode3.currentData()
        proj = mode == "projection"
        single = self.one.isChecked() or mode in ("single", "projection")
        self.beat.setEnabled(single)
        self.t0.setEnabled(not self.one.isChecked()); self.dur.setEnabled(not self.one.isChecked())
        self.maxb.setEnabled(mode == "overlay")
        self.axes3.setEnabled(mode not in ("overlay", "projection"))
        self.vec3.setEnabled(self.axes3.isEnabled() and self.axes3.isChecked())
        for w in (self.color3, self.cam3, self.proj3, self.mark3):
            w.setEnabled(not proj)
        # Projektion (aus einer Praesentation): Ableitungswahl und Abspielen nur in diesem Modus; die 3D-Szene mit der
        # Ableitung darunter braucht die ganze Flaeche -> Signalplot ausblenden (oben bleibt die Leiste mit der Schlagwahl)
        for w in (self.lead3, self.lead3_label, self.anim3):
            w.setVisible(proj)
        if proj != getattr(self, "_proj_layout", False):
            self.view.setVisible(not proj); self.sig_hint.setVisible(not proj)
            if not proj:
                total = sum(self.split.sizes()) or 1000
                left = int(total * _SIGNAL_SHARE)
                self.split.setSizes([left, total - left])
            self._proj_layout = proj
        # Einkanal: kein Herzvektor (keine 3D-Ansicht) und keine Wellengrenzen; QRS + Fiducials zeigen die R-Zacken.
        # 3D-Leiste und -Ansicht ausgeblendet, das Signal bekommt die ganze Breite.
        vcg = self.state.result is None or has_vcg(self.state.result)
        for w in (self.mode3, self.one, *(self.waves[k] for k in ("P", "T", "PQ", "ST"))):
            w.setEnabled(vcg)
        if not vcg:
            for w in (self.beat, self.maxb, self.color3, self.cam3, self.proj3, self.axes3, self.vec3, self.mark3):
                w.setEnabled(False)
        if (not vcg) != getattr(self, "_one_layout", False):
            self.view3d.setVisible(vcg); self.bar3w.setVisible(vcg)
            if vcg:
                total = sum(self.split.sizes()) or 1000
                left = int(total * _SIGNAL_SHARE)
                self.split.setSizes([left, total - left])
            self._one_layout = not vcg

    def _result(self):
        res = self.state.result
        if not has_vcg(res):                             # Einkanal: einzelner Schlag und Projektion gibt es nicht
            for w in (self.one, self.mode3):
                w.blockSignals(True)
            self.one.setChecked(False); set_combo(self.mode3, "single")
            for w in (self.one, self.mode3):
                w.blockSignals(False)
        cur = self.sig.currentData()
        self.sig.blockSignals(True)
        self.sig.clear()
        for s in psig.available_signals(res):
            self.sig.addItem(s, s)
        i = self.sig.findData(cur)
        self.sig.setCurrentIndex(i if i >= 0 else max(0, self.sig.findData("X")))
        self.sig.blockSignals(False)
        self.beat.setMaximum(int(res.df_annotations["beat_id"].max()))
        cur = self.lead3.currentData()
        leads = lead_names(res) if has_vcg(res) else []
        self.lead3.blockSignals(True)
        self.lead3.clear()
        for name in leads:
            self.lead3.addItem(name, name)
        if leads:
            set_combo(self.lead3, cur if cur in leads else ("II" if "II" in leads else leads[min(1, len(leads) - 1)]))
        self.lead3.blockSignals(False)
        self._enable()
        self.request_refresh()

    def _summary(self) -> str:
        if self.one.isChecked():
            part = f"{self.sig.currentText()} · {tr('gui.signal.beat')} {self.beat.value()}"
        else:
            part = f"{self.sig.currentText()} · {self.t0.value():.0f}–{self.t0.value() + self.dur.value():.0f} s"
        res = self.state.result
        return part + (f" · 3D: {self.mode3.currentText()}" if res is None or has_vcg(res) else "")

    def _zoom_to(self, t0: float, t1: float):
        """Auswahl im Signalplot = neuer Anzeigebereich (kein Analysefenster)."""
        if self.one.isChecked() or t1 - t0 < 0.3:
            return
        for w in (self.t0, self.dur):
            w.blockSignals(True)
        self.t0.setValue(t0); self.dur.setValue(min(max(t1 - t0, 1.0), 600.0))
        for w in (self.t0, self.dur):
            w.blockSignals(False)
        self.refresh()

    def refresh(self):
        self._dirty = False
        res = self.state.result
        if res is None:
            self.msg(self.view, tr("gui.no_file")); return self.msg(self.view3d, tr("gui.no_file"))
        self.ctl.refresh_summary()
        waves = tuple(w for w, c in self.waves.items() if c.isChecked())
        t0 = self.t0.value(); th = self.state.theme
        if self.mode3.currentData() != "projection":     # im Projektionsmodus ist der Signalplot ausgeblendet
            self.safe(self.view, lambda: psig.signal_figure(
                res, th, self.sig.currentData(), t0, t0 + self.dur.value(),
                beat_id=self.beat.value() if self.one.isChecked() else None, waves=waves, show_markers=self.mark.isChecked()))
        if not has_vcg(res):
            return self.msg(self.view3d, tr("gui.needs_vcg"))
        if self.mode3.currentData() == "projection":
            return self.safe(self.view3d, lambda: projection_figure(projection_beat(res, self.beat.value()), th,
                                                                   self.lead3.currentData()))
        self.safe(self.view3d, lambda: vcg3d.vcg_loop_figure(
            res, th, mode=self.mode3.currentData(), beat_id=self.beat.value(), window=(t0, t0 + self.dur.value()),
            waves=waves, color_by=self.color3.currentData(), show_markers=self.mark3.isChecked(),
            projections=self.proj3.isChecked(), show_axes=self.axes3.isChecked() and self.mode3.currentData() != "overlay",
            camera=self.cam3.currentData(), max_beats=self.maxb.value(), vectors=self.vec3.currentData()))


# ── R-Peaks ───────────────────────────────────────────────────────────────

class RPeakTab(_Tab):
    def __init__(self, state: AppState):
        super().__init__(state)
        self.view = PlotView("rpeaks")
        self.t0 = dspin(0, 1e5, 0, 10, 1, " s"); self.dur = dspin(5, 1e5, 60, 10, 0, " s")
        self.info = QLabel(""); self.info.setWordWrap(True); self.info.setObjectName("secondary")
        bar = QHBoxLayout()
        for lab, w in ((tr("gui.signal.start"), self.t0), (tr("gui.signal.dur"), self.dur)):
            bar.addWidget(QLabel(lab)); bar.addWidget(w)
        bar.addStretch(1)
        hint = QLabel(tr("gui.rpeak.pick_hint")); hint.setObjectName("secondary"); hint.setWordWrap(True)
        self.reset = QPushButton(tr("gui.rpeak.reset_manual")); self.reset.clicked.connect(state.clear_manual_artifacts)
        self.tune = QPushButton(tr("gui.art.tune")); self.tune.setToolTip(tr("gui.art.tune_tip"))
        self.tune.clicked.connect(state.tune_artifacts)
        self.tune_dlg = None
        self.ctl = Collapsible("rpeaks", tr("gui.controls.rpeaks"),
                               lambda: f"{self.t0.value():.0f}–{self.t0.value() + self.dur.value():.0f} s")
        self.ctl.add_layout(bar); self.ctl.add_widget(hint)
        acts = QHBoxLayout(); acts.addWidget(self.info, 1)                # Artefakt-Werkzeuge immer sichtbar
        acts.addWidget(self.tune); acts.addWidget(self.reset)
        lay = QVBoxLayout(self); lay.addWidget(self.ctl); lay.addLayout(acts); lay.addWidget(self.view, 1)
        self._d = Debouncer(self.refresh, 200, self)
        self.t0.valueChanged.connect(self._d); self.dur.valueChanged.connect(self._d)
        for sig in (state.result_changed, state.theme_changed, state.window_changed, state.artifacts_changed):
            sig.connect(self.request_refresh)
        self.view.time_selected.connect(self.pick_window)
        self.view.beat_clicked.connect(state.toggle_beat_at)
        state.tune_busy.connect(self._update_tune)
        state.busy_changed.connect(self._update_tune)
        state.artifacts_changed.connect(self._update_tune)
        state.tune_done.connect(self._tune_done)
        self._update_tune()
        self.msg(self.view, tr("gui.no_file"))

    def _manual_count(self) -> int:
        res = self.state.result
        art = res.artifacts if res is not None else None
        return 0 if art is None else len(art.manual_add) + len(art.manual_remove)

    def _update_tune(self, *_):
        """„An Markierungen anpassen“ nur mit manuellen Eingriffen und nicht waehrend einer Rechnung."""
        st = self.state
        self.tune.setText(tr("gui.art.tune_busy") if st.tuning else tr("gui.art.tune"))
        self.tune.setEnabled(self._manual_count() > 0 and not st.tuning and not st.pipeline_busy)

    def _tune_done(self, r):
        if self.tune_dlg is not None:
            self.tune_dlg.close()
        times = self.state.result.df_rr_raw["Time"].to_numpy(float)
        self.tune_dlg = TuneDialog(self, r, times, self.state)
        self.tune_dlg.destroyed.connect(lambda *_: setattr(self, "tune_dlg", None))
        self.tune_dlg.open()

    def refresh(self):
        self._dirty = False
        res = self.state.result
        if res is None:
            return self.msg(self.view, tr("gui.no_file"))
        art = res.artifacts
        n_art = 0 if art is None else art.n_artifacts
        manual = self._manual_count()
        self.reset.setEnabled(manual > 0)
        self._update_tune()
        self.ctl.refresh_summary()
        n_partner = 0 if (art is None or art.partner is None) else int(np.sum(art.partner))
        self.info.setText(tr("gui.rpeak.info", n=len(res.df_rr_raw), art=n_art, hr=f"{60 / res.df_rr_raw.RR_interval.mean():.0f}")
                          + (tr("gui.rpeak.manual", n=manual) if manual else "")
                          + (tr("gui.rpeak.partner", n=n_partner) if n_partner else "")
                          + (("  " + art.warning) if (art is not None and art.warning) else ""))
        t0 = self.t0.value()
        win = self.state.window
        self.safe(self.view, lambda: psig.rpeak_figure(res, self.state.theme, t0, t0 + self.dur.value(), window=win))


# ── EDR / RSA ─────────────────────────────────────────────────────────────

class EdrTab(_Tab):
    def __init__(self, state: AppState):
        super().__init__(state)
        self.view = PlotView("edr")
        es = state.settings.edr
        # Atemfrequenz aus: Kombination (CCA), ein Signal allein (Ridge) oder von Hand; Eintraege je Aufnahme (_result):
        # EASI/12 Kanaele RR/Amplitude/Rotation, Einkanal RR/QRS-Amplitude. Das Scalogramm zeigt das gewaehlte Signal,
        # bei der Kombination die Amplitude (ihr Ridge bestaetigt), bei „Von Hand“ das zuletzt gewaehlte.
        self.signal = combo(signal_items([c for c in EDR_CHANNELS if c != "QRS_amp"]), signal_of(es))
        self.signal.setToolTip(tr("gui.edr.rate.tip", agree=f"{AGREE_BPM:g}"))
        self.ftype = combo([(tr("gui.edr.hp"), "hp"), (tr("gui.edr.bp"), "bp"), (tr("gui.edr.none"), "none")], es.filter_type)
        self.f_low = dspin(0.005, 1.9, es.f_low, 0.01, 3, " Hz"); self.f_high = dspin(0.01, 1.99, 0.5, 0.05, 3, " Hz")
        self.order = ispin(1, 8, es.order)
        self.mode = combo([(tr("gui.edr.view.dashboard"), "dashboard"), (tr("gui.edr.view.compare"), "compare")], "dashboard")
        self.unit = combo([("Hz", "Hz"), ("1/min", "bpm")], "Hz")
        self.scale = combo([(tr("gui.edr.scale.linear"), "linear"), (tr("gui.edr.scale.log"), "log")], "linear")
        self.spec_win = dspin(20, 300, es.window_s, 10, 0, " s")
        self.ridge_edge = dspin(0, 120, es.ridge_edge_s, 5, 0, " s")
        self.hr_adaptive = check(tr("gui.edr.hr_adaptive"), es.hr_adaptive)     # Atemband folgt der Herzfrequenz
        self.hr_adaptive.setToolTip(tr("gui.edr.hr_adaptive_tip", hi=f"{es.prq_min:g}", lo=f"{es.prq_max:g}"))
        self.manual_rpm = dspin(1, 120, es.manual_rpm, 0.5, 1, " /min")
        self.manual_rpm.setToolTip(tr("gui.edr.rate.manual_tip"))
        self.warn = QLabel(""); self.warn.setWordWrap(True); self.warn.setObjectName("warning")
        self.info = QLabel(""); self.info.setWordWrap(True); self.info.setObjectName("secondary")   # RR <-> Amplitude

        r1 = FlowLayout()                         # woraus die Atemfrequenz kommt
        r1.add_pair(tr("gui.edr.rate"), self.signal)
        r1.addWidget(self.manual_rpm)
        r1.addWidget(self.hr_adaptive)
        r2 = FlowLayout()                         # Filter des Scalogramm-Signals und Darstellung
        for lab, w in ((tr("gui.edr.filter"), self.ftype), (tr("gui.edr.f_low"), self.f_low),
                       (tr("gui.edr.f_high"), self.f_high), (tr("gui.edr.order"), self.order), (tr("gui.edr.view"), self.mode),
                       (tr("gui.edr.unit"), self.unit), (tr("gui.edr.scale"), self.scale), (tr("gui.edr.spec_win"), self.spec_win),
                       (tr("gui.edr.ridge_edge"), self.ridge_edge)):
            r2.add_pair(lab, w)
        hint = QLabel(tr("gui.edr.pick_hint")); hint.setObjectName("secondary"); hint.setWordWrap(True)
        self.ctl = Collapsible("edr", tr("gui.controls.edr"), self._summary)    # einklappbar: mehr Platz fuer die Plots
        self.ctl.add_layout(r1); self.ctl.add_layout(r2); self.ctl.add_widget(hint)
        lay = QVBoxLayout(self); lay.addWidget(self.ctl); lay.addWidget(self.info); lay.addWidget(self.warn)
        lay.addWidget(self.view, 1)

        self._commit = Debouncer(self._edr_changed, 300, self)
        self.signal.activated.connect(self._signal_picked)
        for w in (self.ftype,):
            w.currentIndexChanged.connect(self._commit)
        for w in (self.f_low, self.f_high, self.order, self.spec_win, self.ridge_edge, self.manual_rpm):
            w.valueChanged.connect(self._commit)
        self.hr_adaptive.toggled.connect(self._commit)
        for w in (self.mode, self.unit, self.scale):
            w.currentIndexChanged.connect(self.refresh)
        self.ftype.currentIndexChanged.connect(self._enable)
        self._enable()
        for sig in (state.derived_changed, state.comparison_changed, state.theme_changed, state.protocol_changed):
            sig.connect(self.request_refresh)
        state.derived_error.connect(lambda m: self.msg(self.view, m))
        state.result_changed.connect(self._result)
        self.view.time_selected.connect(self.pick_window)
        self.view.menu_builder = lambda: formula_menu(self, ["resp_rate", "resp_cca", "rsa", "psd", "poincare"], state)
        self.msg(self.view, tr("gui.no_file"))

    def _result(self):
        """Auswahl an die Aufnahme anpassen (der Zustand hat den Kanal schon passend gesetzt)."""
        res, es = self.state.result, self.state.settings.edr
        widgets = (self.signal, self.ftype, self.f_low)
        for w in widgets:
            w.blockSignals(True)
        self.signal.clear()
        for label, data in signal_items(available_channels(res.df_rr.columns)):
            self.signal.addItem(label, data)
        set_combo(self.signal, signal_of(es))
        set_combo(self.ftype, es.filter_type); self.f_low.setValue(es.f_low)
        for w in widgets:
            w.blockSignals(False)
        self._enable()

    def select_signal(self, es: EdrSettings) -> None:
        """Auswahl aus Einstellungen (Preset) setzen, ohne neu zu rechnen."""
        self.signal.blockSignals(True)
        set_combo(self.signal, signal_of(es))
        self.signal.blockSignals(False)
        self._enable()

    def _enable(self, *_):
        t = self.ftype.currentData()
        self.f_low.setEnabled(t != "none"); self.f_high.setEnabled(t == "bp"); self.order.setEnabled(t != "none")
        self.manual_rpm.setEnabled(self.signal.currentData() == "manual")

    def _scalo_channel(self) -> str:
        """Signal des Scalogramms (und des Ridge): das gewaehlte; Kombination -> Amplitude; von Hand -> wie bisher."""
        v, es, res = self.signal.currentData(), self.state.settings.edr, self.state.result
        if v == "cca":
            return default_channel(res.df_rr.columns) if res is not None else default_channel(EDR_CHANNELS)
        return es.channel if v in (None, "manual") else v

    def _summary(self) -> str:
        t = self.ftype.currentData()
        filt = self.ftype.currentText() + ("" if t == "none" else f" {self.f_low.value():g} Hz"
                                           + (f"–{self.f_high.value():g} Hz" if t == "bp" else ""))
        band = f" · {tr('gui.edr.hr_adaptive_short')}" if self.hr_adaptive.isChecked() else ""
        v = self.signal.currentData()
        sig = tr("gui.edr.rate.short.manual", rpm=f"{self.manual_rpm.value():g}") if v == "manual" else self.signal.currentText()
        if v in ("cca", "manual"):
            sig += " · " + tr("gui.edr.scalo_short", ch=signal_name(self._scalo_channel()))
        return f"{sig} · {filt}{band} · {self.mode.currentText()}"

    def _signal_picked(self, _):
        """Neue Auswahl -> bei neuem Scalogramm-Signal dessen Voreinstellung (RR_derived: Hochpass 0.05 Hz)."""
        ch = self._scalo_channel()
        if ch != self.state.settings.edr.channel:
            d = EdrSettings.for_channel(ch)
            for w in (self.ftype, self.f_low):
                w.blockSignals(True)
            set_combo(self.ftype, d.filter_type); self.f_low.setValue(d.f_low)
            for w in (self.ftype, self.f_low):
                w.blockSignals(False)
        self._enable()
        self._edr_changed()

    def _edr_changed(self):
        es = self.state.settings.edr
        v = self.signal.currentData()
        src = v if v in ("cca", "manual") else "ridge"
        new = EdrSettings(**{**vars(es), "channel": self._scalo_channel(), "filter_type": self.ftype.currentData(),
                             "f_low": self.f_low.value(), "f_high": self.f_high.value() if self.ftype.currentData() == "bp" else None,
                             "order": self.order.value(), "window_s": self.spec_win.value(), "ridge_edge_s": self.ridge_edge.value(),
                             "hr_adaptive": self.hr_adaptive.isChecked(), "rate_source": src,
                             "manual_rpm": self.manual_rpm.value()})
        self.state.set_edr(new)

    def refresh(self):
        self._dirty = False
        st = self.state
        d, res = st.derived, st.result
        if res is None:
            return self.msg(self.view, tr("gui.no_file"))
        self.ctl.refresh_summary()
        notes, info = [], ""
        if d is not None:
            notes = d.warnings + d.summary.notes
            band = d.band_bpm()
            if band is not None:
                info = tr("gui.edr.band_info", hr=f"{band[0]:.0f}", lo=f"{band[1]:.1f}", hi=f"{band[2]:.0f}") + "  "
            r_info, r_notes = rate_texts(d)
            info += r_info
            notes += r_notes
            # Rpeak_ca (Heartmovement) faltet sich bei θ-Sprung um ±180°: doppelte Atemfrequenz (Dashboard oder Vergleich)
            if d.theta_wrap and (d.edr.channel == "Rpeak_ca" or self.mode.currentData() == "compare"):
                notes.append(tr("gui.edr.theta_wrap"))
            c = d.coupling                            # RR und Amplitude gemeinsam: Atmung; staerkste RR-Schwingung woanders?
            if c is not None and c.coupled_bpm is not None:
                fmt = dict(ch=tr(f"ch.{c.amp_channel}"), f_c=f"{c.coupled_bpm:.0f}", coh=f"{c.coupled_coh:.2f}")
                info += "  " + tr("gui.edr.coupled", t0=f"{c.t0:.0f}", t1=f"{c.t1:.0f}", **fmt)
                if c.rr_not_resp and (d.edr.channel == "RR_derived" or self.mode.currentData() == "compare"):
                    notes.append(tr("gui.edr.rr_not_resp", f_rr=f"{c.rr_peak_bpm:.0f}", **fmt))
                elif (d.rate is None or d.rate.used == "ridge") and d.summary.rpm is not None \
                        and abs(d.summary.rpm - c.coupled_bpm) > COUPLING_MIN_DIFF:
                    # Ridge eines verrauschten Kanals springt (Einkanal-Amplitude bei hoher HF): Kachel und Kopplung
                    # nicht kommentarlos widersprechen lassen
                    notes.append(tr("gui.edr.ridge_vs_coupled", sel=tr(f"ch.{d.edr.channel}"), f_r=f"{d.summary.rpm:.0f}", **fmt))
        self.warn.setText("  ".join(notes))
        self.info.setText(info)
        if self.mode.currentData() == "compare":
            if st.comparison is None:
                st.request_comparison()
                return self.msg(self.view, tr("gui.computing"))
            return self.safe(self.view, lambda: pedr.comparison_figure(st.comparison, st.theme, st.protocol, st.kubios,
                                                                      power_scale=self.scale.currentData(), window=st.window))
        if d is None:
            return self.msg(self.view, tr("gui.computing"))
        if d.hrv is None:
            return self.msg(self.view, d.hrv_error)
        mask = res.artifacts.mask if res.artifacts is not None else None
        self.safe(self.view, lambda: pedr.edr_dashboard(res.df_rr, d.edr, d.scalo, d.window, d.hrv, d.summary, st.theme,
                                                        protocol=st.protocol, artifact_mask=mask, kubios=st.kubios,
                                                        freq_unit=self.unit.currentData(), rate=d.rate))


def signal_items(chans) -> list:
    """Eintraege von „Atemfrequenz aus“ als (Text, Daten): Kombination der vorhandenen Signale (``cca``), jedes Signal
    allein (Kanalname, Ridge), von Hand (``manual``)."""
    amp = next((c for c in ("Rpeak_r", "QRS_amp") if c in chans), None)
    items = []
    if amp is not None and "RR_derived" in chans:
        parts = [c for c in ("RR_derived", amp, "Rpeak_ca") if c in chans]
        items.append((tr("gui.edr.signal.cca", chans=" + ".join(signal_name(c) for c in parts)), "cca"))
    order = ("Rpeak_r", "QRS_amp", "Rpeak_ca", "RR_derived")
    items += [(tr("gui.edr.signal.single", name=signal_name(c)), c) for c in sorted(chans, key=order.index)]
    return items + [(tr("gui.edr.signal.manual"), "manual")]


def signal_of(es: EdrSettings) -> str:
    """Eintrag von „Atemfrequenz aus“ zu den Einstellungen."""
    return es.rate_source if es.rate_source in ("cca", "manual") else es.channel


def rate_texts(d) -> tuple:
    """(Info, Hinweise) zur Atemfrequenz des Fensters: Quelle, Bestaetigung durch den anderen Schaetzer, Pruefung gegen
    die Herzfrequenz (core/fusion.RateChoice in ``d.rate``)."""
    rate = d.rate
    if rate is None:
        return "", []
    f = lambda v: "–" if v is None else f"{v:.1f}"                          # noqa: E731
    chans = "" if rate.cca is None else " + ".join(signal_name(c) for c in rate.cca.channels)
    fmt = dict(rpm=f(rate.rpm), r=f(rate.ridge_rpm), c=f(rate.cca_rpm), agree=f"{AGREE_BPM:g}", chans=chans,
               ch=signal_name(d.edr.channel))
    if rate.used is None:
        key = "none"
    elif rate.used == "manual":
        key = "manual"
    elif rate.used == "cca":
        key = {True: "cca_ok", False: "cca_differs"}.get(rate.agree, "cca_alone")
    elif rate.source == "cca":                                              # Kombination nicht moeglich: Ridge
        key = "cca_missing"
    else:
        key = {True: "ridge_ok", False: "ridge_differs"}.get(rate.agree, "ridge_alone")
    info, notes = tr(f"gui.edr.rate.info.{key}", **fmt), []
    if rate.cca is not None and d.theta_wrap and "Rpeak_ca" not in rate.cca.channels:   # nur mit Herzvektor moeglich
        info += " " + tr("gui.edr.rate.rot_skipped")
    if rate.agree is False and rate.used in ("cca", "ridge") and key != "cca_missing":
        notes.append(tr(f"gui.edr.rate.differs.{rate.used}", **fmt))
    if rate.hr_ok is False:                                                 # Pruefung gegen die Herzfrequenz
        es = d.edr.settings
        slow = rate.beats_per_breath > es.prq_max
        notes.append(tr("gui.edr.rate.hr_slow" if slow else "gui.edr.rate.hr_fast", rpm=f(rate.rpm),
                        hr=f"{rate.hr_bpm:.0f}", bpb=f"{rate.beats_per_breath:.1f}", pmin=f"{es.prq_min:g}",
                        pmax=f"{es.prq_max:g}"))
    return info, notes


# ── HRV ───────────────────────────────────────────────────────────────────

HRV_TABLE_GROUPS = ("time", "frequency", "nonlinear")         # ANS-Balance: eigener, einklappbarer Abschnitt


class ValueTable(QTableWidget):
    """Kompakte Kennwert-Tabelle (Name | Wert | Einheit): ohne Kopfzeile, ohne Scrollen, so hoch wie ihr Inhalt.
    Rechts- oder Doppelklick auf eine Zeile zeigt die Formel des Werts (gui/formulas.py); Rechtsklick und ⌘C kopieren
    die gewaehlten Werte (gui/copying.py)."""

    ROW_PX = 24

    def __init__(self, state: AppState):
        super().__init__(0, 3)
        self.state = state
        self.keys: list = []
        self.horizontalHeader().setVisible(False); self.verticalHeader().setVisible(False)
        self.verticalHeader().setDefaultSectionSize(self.ROW_PX)
        self.setEditTriggers(QTableWidget.NoEditTriggers); self.setSelectionBehavior(QTableWidget.SelectRows)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff); self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setShowGrid(False); self.setWordWrap(False)
        hh = self.horizontalHeader()                       # Name dehnt sich, Wert und Einheit bleiben ganz sichtbar
        hh.setSectionResizeMode(0, QHeaderView.Stretch)
        hh.setSectionResizeMode(1, QHeaderView.ResizeToContents); hh.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setContextMenuPolicy(Qt.CustomContextMenu)
        self.customContextMenuRequested.connect(self._context)
        self.cellDoubleClicked.connect(lambda r, _c: self.show_formula(r))
        self.copy = CopyShortcut(self, lambda: self.copy_rows(table_rows(self)), state.status.emit)

    def set_rows(self, rows) -> None:
        """rows = [(Schluessel, Name, Wert, Einheit)]"""
        self.keys = [k for k, *_ in rows]
        self.setRowCount(len(rows))
        for r, (_k, name, val, unit) in enumerate(rows):
            it = QTableWidgetItem(name); it.setToolTip(name + "\n" + tr("gui.kpi.formula_tip"))   # voller Name
            v = QTableWidgetItem(val); v.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
            self.setItem(r, 0, it); self.setItem(r, 1, v); self.setItem(r, 2, QTableWidgetItem(unit))
        self.setFixedHeight(self.ROW_PX * len(rows) + 2 * self.frameWidth())

    def copy_rows(self, rows) -> list:
        """[(Name, Wert, Einheit)] der Zeilen ``rows`` wie angezeigt."""
        return [tuple(self.item(r, c).text() for c in range(3)) for r in rows if 0 <= r < len(self.keys)]

    def menu_at(self, pos):
        r = self.rowAt(pos.y())
        if not 0 <= r < len(self.keys):
            return None
        sel = table_rows(self)
        rows = sel if r in sel else [r]                    # Rechtsklick in die Auswahl: alle gewaehlten kopieren
        return formula_menu(self, [self.keys[r]], self.state, copy_rows=self.copy_rows(rows))

    def show_formula(self, row: int):
        return show_formula(self, self.keys[row], self.state) if 0 <= row < len(self.keys) else None

    def _context(self, pos):
        m = self.menu_at(pos)
        if m is not None:
            m.exec(self.viewport().mapToGlobal(pos))


class HrvTab(_Tab):
    """Aufbau wie der Atmung-Bereich: oben Leistungsspektrum (breit) und Poincare, darunter die Kennwerte kompakt in drei
    Tabellen (Zeit, Frequenz, Nichtlinear) und als vierte Spalte die ANS-Balance (PNS ueber SNS, einklappbar).
    Rechts-/Doppelklick auf einen Wert und Rechtsklick auf einen Plot zeigen Formel und Berechnungsweg, Werte lassen
    sich kopieren (Rueckmeldung 2026-12)."""

    ANS_PX = 240                       # PNS ueber SNS: etwas hoeher als die laengste Tabelle

    def __init__(self, state: AppState):
        super().__init__(state)
        self.v_psd, self.v_poi, self.v_ans = PlotView("psd"), PlotView("poincare"), PlotView("ans")
        self.v_psd.menu_builder = lambda: formula_menu(self, ["psd", "resp_band_ms2", "lf_hf"], state)
        self.v_poi.menu_builder = lambda: formula_menu(self, ["poincare", "sd1_ms", "sd2_ms"], state)
        self.v_ans.menu_builder = lambda: formula_menu(self, ["pns_index", "sns_index"], state)
        self.tables = {g: ValueTable(state) for g in HRV_TABLE_GROUPS}
        hint = QLabel(tr("gui.hrv.rr_only") + " " + tr("gui.formula.hint")); hint.setWordWrap(True); hint.setObjectName("secondary")
        self.notes = QLabel(""); self.notes.setWordWrap(True); self.notes.setObjectName("warning")
        plots = QSplitter(Qt.Horizontal); plots.addWidget(self.v_psd); plots.addWidget(self.v_poi)
        plots.setStretchFactor(0, 3); plots.setStretchFactor(1, 2); plots.setSizes([780, 520])   # Spektrum breiter
        self.plots = plots
        trow = QHBoxLayout(); trow.setSpacing(16)
        for g in HRV_TABLE_GROUPS:
            col = QVBoxLayout(); col.setSpacing(4)
            head = QLabel(tr(f"hrv.group.{g}")); head.setObjectName("sectionTitle")
            col.addWidget(head); col.addWidget(self.tables[g]); col.addStretch(1)
            trow.addLayout(col, 1)
        # ANS-Balance als vierte Spalte neben den Tabellen (darunter kostete sie den Plots die Hoehe), PNS ueber SNS:
        # so schmal wie eine Tabelle; eingeklappt nur Knopf und Kurzfassung, die Tabellen teilen sich dann die Breite
        self.v_ans.setFixedHeight(self.ANS_PX)
        self.ans_box = Collapsible("hrv_ans", tr("hrv.group.ans"), self._ans_summary, expanded=True)
        self.ans_box.add_widget(self.v_ans)
        acol = QVBoxLayout(); acol.addWidget(self.ans_box); acol.addStretch(1)
        trow.addLayout(acol, 0)
        self.trow = trow
        self.ans_box.btn.toggled.connect(self._ans_toggled)
        self._ans_toggled(self.ans_box.expanded)
        lay = QVBoxLayout(self)
        lay.addWidget(hint); lay.addWidget(plots, 1); lay.addLayout(trow); lay.addWidget(self.notes)
        state.derived_changed.connect(self.request_refresh); state.theme_changed.connect(self.request_refresh)
        state.derived_error.connect(lambda m: self.msg(self.v_psd, m))
        for v in (self.v_psd, self.v_poi, self.v_ans):
            self.msg(v, tr("gui.no_file"))

    def _ans_toggled(self, on: bool) -> None:
        self.trow.setStretch(len(HRV_TABLE_GROUPS), 1 if on else 0)

    def _ans_summary(self) -> str:
        d = self.state.derived
        if d is None or d.hrv is None:
            return ""
        return f"PNS {d.hrv.pns_index:+.2f} · SNS {d.hrv.sns_index:+.2f}"

    def refresh(self):
        self._dirty = False
        d = self.state.derived
        th = self.state.theme
        if d is None:
            return
        if d.hrv is None:
            for t in self.tables.values():
                t.set_rows([])
            for v in (self.v_psd, self.v_poi, self.v_ans):
                self.msg(v, d.hrv_error)
            self.notes.setText(d.hrv_error)
            self.ans_box.refresh_summary()
            return
        groups = phrv.hrv_table_groups(d.hrv)
        for g, t in self.tables.items():
            t.set_rows(groups.get(g, []))
        self.notes.setText("  ·  ".join(d.hrv.notes + d.warnings))       # eine Zeile statt einer Liste: Platz fuer Plots
        self.ans_box.refresh_summary()
        self.safe(self.v_psd, lambda: phrv.psd_figure(d.hrv, th))
        self.safe(self.v_poi, lambda: phrv.poincare_figure(d.hrv, th))
        self.safe(self.v_ans, lambda: phrv.ans_balance_figure(d.hrv, th, stacked=True))


# ── VCG-Kennzahlen ────────────────────────────────────────────────────────

class VcgTab(_Tab):
    """Kennzahlen der VCG-Schleifen: Tabelle je Analysefenster (Median, Q1–Q3), Zeitverlauf gewaehlter Parameter."""

    def __init__(self, state: AppState):
        super().__init__(state)
        self.view = PlotView("vcg")
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels([tr("gui.vcg.param"), tr("gui.vcg.median"), tr("gui.vcg.iqr"), tr("gui.vcg.unit")])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        hh = self.table.horizontalHeader()                 # Name dehnt sich, Zahlen und Einheit bleiben ganz sichtbar
        hh.setSectionResizeMode(0, QHeaderView.Stretch)
        for c in (1, 2, 3):
            hh.setSectionResizeMode(c, QHeaderView.ResizeToContents)
        # Median kopieren: Rechtsklick und ⌘C (gui/copying.py)
        self.table.setContextMenuPolicy(Qt.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._context)
        self.copy = CopyShortcut(self.table, lambda: self.copy_rows(table_rows(self.table)), state.status.emit)
        self.note = QLabel(tr("gui.vcg.note")); self.note.setWordWrap(True); self.note.setObjectName("secondary")
        self.smooth = ispin(0, 99, 0); self.smooth.setSpecialValueText(tr("gui.vcg.smooth_off"))
        self.connect_ = check(tr("gui.vcg.connect"), True); self.points_ = check(tr("gui.vcg.points"), True)
        self.excl = check(tr("gui.vcg.exclude_art"))
        bar = FlowLayout()
        bar.addWidget(self.connect_); bar.addWidget(self.points_)
        bar.add_pair(tr("gui.vcg.smooth"), self.smooth); bar.addWidget(self.excl)
        hint = QLabel(tr("gui.vcg.pick_hint")); hint.setObjectName("secondary"); hint.setWordWrap(True)
        left = QWidget(); ll = QVBoxLayout(left)
        ll.addWidget(QLabel("<b>" + tr("gui.vcg.table_title") + "</b>")); ll.addWidget(self.table, 1); ll.addWidget(self.note)
        right = QWidget(); rl = QVBoxLayout(right); rl.addLayout(bar); rl.addWidget(hint); rl.addWidget(self.view, 1)
        sp = QSplitter(Qt.Horizontal); sp.addWidget(left); sp.addWidget(right); sp.setStretchFactor(1, 3); sp.setSizes([600, 800])
        left.setMinimumWidth(440)
        lay = QVBoxLayout(self); lay.addWidget(sp)
        self._checked = set(DEFAULT_PLOT)
        self._slots = assign_slots(DEFAULT_PLOT)
        self._building = False
        self._d = Debouncer(self._plot, 250, self)
        self.table.itemChanged.connect(self._item_changed)
        self.smooth.valueChanged.connect(self._d); self.excl.toggled.connect(self._d); self.excl.toggled.connect(self._fill)
        self.connect_.toggled.connect(self._d); self.points_.toggled.connect(self._d)
        for sig in (state.vcg_changed, state.window_changed, state.derived_changed, state.theme_changed, state.artifacts_changed):
            sig.connect(self.request_refresh)
        state.vcg_error.connect(lambda m: self.msg(self.view, m))
        state.result_changed.connect(lambda: self.msg(self.view, tr("gui.computing")))
        self.view.time_selected.connect(self.pick_window)
        self.msg(self.view, tr("gui.no_file"))

    def _mask(self):
        r = self.state.result
        return r.artifacts.mask if (self.excl.isChecked() and r is not None and r.artifacts is not None) else None

    def refresh(self):
        self._dirty = False
        self._fill()
        self._plot()

    def _fill(self, *_):
        st = self.state
        if st.vcg_table is None or st.window is None:
            self.table.setRowCount(0)                    # keine Werte einer vorigen Aufnahme stehen lassen (z. B. Einkanal)
            return
        summ = window_summary(st.vcg_table, *st.window, exclude=self._mask()).set_index("key")
        self._building = True
        self.table.setRowCount(0)
        for g in GROUPS:
            r = self.table.rowCount(); self.table.insertRow(r)
            it = QTableWidgetItem(tr(f"vcg.group.{g}")); f = it.font(); f.setBold(True); it.setFont(f)
            it.setFlags(Qt.ItemIsEnabled); self.table.setItem(r, 0, it); self.table.setSpan(r, 0, 1, 4)
            for p in (q for q in PARAMS if q.group == g):
                row = summ.loc[p.key]
                r = self.table.rowCount(); self.table.insertRow(r)
                name = QTableWidgetItem(tr(f"vcg.{p.key}"))
                name.setFlags(Qt.ItemIsEnabled | Qt.ItemIsUserCheckable | Qt.ItemIsSelectable)
                name.setCheckState(Qt.Checked if p.key in self._checked else Qt.Unchecked)
                name.setData(Qt.UserRole, p.key)
                name.setIcon(self._swatch(p.key))
                tip = [tr(f"vcg.{k}.{p.key}") for k in ("def", "caution") if tr(f"vcg.{k}.{p.key}") != f"vcg.{k}.{p.key}"]
                if tip:
                    name.setToolTip("\n\n".join(tip))
                self.table.setItem(r, 0, name)
                med = "–" if not np.isfinite(row["median"]) else f"{row['median']:.4g}"
                iqr = "–" if not np.isfinite(row["q1"]) else f"{row['q1']:.3g} … {row['q3']:.3g}"
                for c, txt in ((1, med), (2, iqr), (3, p.unit)):
                    it = QTableWidgetItem(txt); it.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                    if c < 3:
                        it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                    self.table.setItem(r, c, it)
        self._building = False

    def copy_rows(self, rows) -> list:
        """[(Parameter, Median, Einheit)] der Parameterzeilen unter ``rows`` (Gruppenkoepfe zaehlen nicht)."""
        t = self.table
        out = []
        for r in rows:
            name = t.item(r, 0)
            if name is not None and name.data(Qt.UserRole) is not None and t.item(r, 1) is not None:
                out.append((name.text(), t.item(r, 1).text(), t.item(r, 3).text()))
        return out

    def copy_menu(self, pos) -> Optional[QMenu]:
        r = self.table.rowAt(pos.y())
        sel = table_rows(self.table)
        rows = self.copy_rows(sel if r in sel else [r])
        if not rows:
            return None
        m = QMenu(self)
        add_copy_actions(m, rows, self.state.status.emit)
        return m

    def _context(self, pos) -> None:
        m = self.copy_menu(pos)
        if m is not None:
            m.exec(self.table.viewport().mapToGlobal(pos))

    def _swatch(self, key: str) -> QIcon:
        """Farbmarke = Farbe der Linie im Plot (gewaehlt) bzw. blasses Grau (nicht gewaehlt)."""
        pm = QPixmap(14, 14)
        pm.fill(QColor(self.state.theme.series_color(self._slots[key])) if key in self._slots else QColor("#d8d8d8"))
        return QIcon(pm)

    def _update_swatches(self):
        self._building = True
        for r in range(self.table.rowCount()):
            it = self.table.item(r, 0)
            if it is not None and it.data(Qt.UserRole):
                it.setIcon(self._swatch(it.data(Qt.UserRole)))
        self._building = False

    def _item_changed(self, item):
        if self._building or item.column() != 0 or item.data(Qt.UserRole) is None:
            return
        (self._checked.add if item.checkState() == Qt.Checked else self._checked.discard)(item.data(Qt.UserRole))
        self._slots = assign_slots(self._checked, self._slots)
        self._update_swatches()
        self._d()

    def _plot(self):
        st = self.state
        if st.vcg_table is None:
            return
        keys = [p.key for p in PARAMS if p.key in self._checked]
        if not keys:
            return self.msg(self.view, tr("plot.vcg.ts.none"))
        self.safe(self.view, lambda: vcg_timeseries_figure(st.vcg_table, keys, st.theme, window=st.window,
                                                           smooth=self.smooth.value(), exclude=self._mask(),
                                                           connect=self.connect_.isChecked(), points=self.points_.isChecked(),
                                                           slots=self._slots))


# ── Export ────────────────────────────────────────────────────────────────

class ExportTab(_Tab):
    def __init__(self, state: AppState, views: dict, show_view):
        """``views``: Name -> (Tab-Widget, PlotView); ``show_view(name)`` blendet den Tab ein (fuer PNG)."""
        super().__init__(state)
        self.views, self.show_view = views, show_view
        self.sync = lambda: None                        # vom Hauptfenster gesetzt: Panel -> Settings
        self.status = QLabel(""); self.status.setWordWrap(True)
        self.which = combo([(tr(f"gui.export.plot.{n}"), n) for n in views], next(iter(views)))
        b_all = QPushButton(tr("gui.export.bundle")); b_html = QPushButton(tr("gui.export.html")); b_png = QPushButton(tr("gui.export.png"))
        b_pre = QPushButton(tr("gui.export.preset"))
        b_all.clicked.connect(self.export_bundle); b_html.clicked.connect(self.export_html); b_png.clicked.connect(self.export_png)
        b_pre.clicked.connect(self.save_preset)
        info = QLabel(tr("gui.export.bundle_info")); info.setWordWrap(True); info.setObjectName("secondary")
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel("<b>" + tr("gui.export.data") + "</b>")); lay.addWidget(b_all); lay.addWidget(info)
        lay.addSpacing(16)
        lay.addWidget(QLabel("<b>" + tr("gui.export.plots") + "</b>"))
        row = QHBoxLayout(); row.addWidget(self.which, 1); row.addWidget(b_html); row.addWidget(b_png); lay.addLayout(row)
        lay.addSpacing(16)
        lay.addWidget(QLabel("<b>" + tr("gui.export.settings") + "</b>")); lay.addWidget(b_pre)
        lay.addSpacing(16); lay.addWidget(self.status); lay.addStretch(1)

    def _say(self, text, ok=True):
        self.status.setText(text)
        self.status.setObjectName("success" if ok else "error")
        self.status.style().unpolish(self.status); self.status.style().polish(self.status)   # Rolle neu anwenden

    def export_bundle(self):
        st = self.state
        if st.result is None or st.derived is None:
            return self._say(tr("gui.export.nothing"), False)
        folder = QFileDialog.getExistingDirectory(self, tr("gui.export.bundle"), str(st.path.parent if st.path else ""))
        if not folder:
            return
        out = Path(folder) / (st.path.stem + "_ergebnis" if st.path else "ergebnis")
        try:
            self.sync()
            written = export_bundle(out, st.result, st.derived, st.protocol, st.vcg_table)
        except Exception as e:                       # noqa: BLE001
            return self._say(describe_error(e), False)
        self._say(tr("gui.export.done", n=len(written), path=str(out)))

    def _current(self):
        """Gewaehlter Plot, vorher aufgefrischt: Bereiche zeichnen nur, wenn sichtbar -- ohne das kaeme ein veralteter
        oder (nie besuchter Bereich) gar kein Plot in den Export."""
        name = self.which.currentData()
        tab, view = self.views[name]
        tab.ensure_fresh()
        wait_until(lambda: not tab.busy, 30)
        return name, view

    def export_html(self):
        name, view = self._current()
        if view.figure is None:
            return self._say(tr("gui.export.nofig"), False)
        path, _ = QFileDialog.getSaveFileName(self, tr("gui.export.html"), f"{name}.html", "HTML (*.html)")
        if path:
            try:
                view.save_html(path)
                self._say(tr("gui.export.saved", path=path))
            except Exception as e:                   # noqa: BLE001
                self._say(describe_error(e), False)

    def export_png(self):
        name, view = self._current()
        if view.figure is None:
            return self._say(tr("gui.export.nofig"), False)
        path, _ = QFileDialog.getSaveFileName(self, tr("gui.export.png"), f"{name}.png", "PNG (*.png)")
        if not path:
            return
        try:
            to_png(view.figure, path)                  # scharf, braucht Chrome
        except PlotError:
            self.show_view(name)                       # Rueckfall: Bildschirmfoto des sichtbaren Plots
            tab = self.views[name][0]
            wait_until(lambda: not tab.busy and not view.loading, 15)
            from PySide6.QtCore import QEventLoop, QTimer
            fig = view.figure
            view.show_figure(fig, titled=True)         # im Export mit vollem Titel (die Oberflaeche zeigt ihn nicht)
            wait_until(lambda: not view.loading, 15)
            loop = QEventLoop(); QTimer.singleShot(800, loop.quit); loop.exec()     # Plotly zeichnet nach dem Laden
            ok = view.save_png(path)
            view.show_figure(fig)
            if not ok:
                return self._say(tr("gui.export.png_failed"), False)
            return self._say(tr("gui.export.saved_grab", path=path))
        self._say(tr("gui.export.saved", path=path))

    def save_preset(self):
        path, _ = QFileDialog.getSaveFileName(self, tr("gui.export.preset"), "preset.json", "JSON (*.json)")
        if path:
            self.sync()
            self.state.settings.save(path)
            self._say(tr("gui.export.saved", path=path))
