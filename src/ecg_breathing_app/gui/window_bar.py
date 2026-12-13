"""Analysefenster (Start/Breite/Protokollstufe) -- gilt fuer die Tabs EDR/RSA und HRV."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QHBoxLayout, QLabel, QSlider, QWidget

from ..i18n import tr
from .state import AppState
from .widgets import Debouncer, combo, dspin


class WindowBar(QWidget):
    def __init__(self, state: AppState):
        super().__init__()
        self.state = state
        lay = QHBoxLayout(self)
        lay.setContentsMargins(6, 2, 6, 2)
        self.start = dspin(0, 1e5, 0, 5, 0, " s")
        self.width = dspin(10, 1e5, 60, 10, 0, " s")
        self.slider = QSlider(Qt.Horizontal); self.slider.setRange(0, 0)
        self.stage = combo([(tr("gui.win.stage_none"), -1)])
        self.label = QLabel("")
        for w, t in ((QLabel(tr("gui.win.title") + ":"), None), (QLabel(tr("gui.win.start")), None), (self.start, None),
                     (QLabel(tr("gui.win.width")), None), (self.width, None)):
            lay.addWidget(w)
        lay.addWidget(self.slider, 1)
        lay.addWidget(QLabel(tr("gui.win.stage"))); lay.addWidget(self.stage); lay.addWidget(self.label)
        self._apply = Debouncer(self._emit, 300, self)
        self.start.valueChanged.connect(self._start_changed)
        self.width.valueChanged.connect(self._apply)
        self.slider.valueChanged.connect(self._slider_changed)
        self.stage.activated.connect(self._stage_picked)
        state.result_changed.connect(self._result)
        state.protocol_changed.connect(self._protocol)
        state.derived_changed.connect(self._sync)
        self.setEnabled(False)

    def _result(self):
        res = self.state.result
        lo, hi = float(res.df_rr["Time"].iloc[0]), float(res.df_rr["Time"].iloc[-1])
        self._max = hi
        self.start.blockSignals(True); self.start.setRange(0, hi); self.start.blockSignals(False)
        self.width.blockSignals(True); self.width.setRange(10, max(10.0, hi - lo)); self.width.setValue(self.state.settings.edr.window_s)
        self.width.blockSignals(False)
        self.slider.blockSignals(True); self.slider.setRange(0, int(hi)); self.slider.blockSignals(False)
        self.setEnabled(True)
        self._protocol()
        self._sync()

    def _protocol(self):
        self.stage.blockSignals(True)
        self.stage.clear()
        self.stage.addItem(tr("gui.win.stage_none"), -1)
        p = self.state.protocol
        if p is not None:
            for i, label, t0, t1, mean in p.stages():
                if mean is not None:
                    self.stage.addItem(f"{label}  ({t0:.0f}–{t1:.0f} s)", i)
        self.stage.blockSignals(False)

    def _sync(self):
        w = self.state.window
        if w is None:
            return
        for wd, v in ((self.start, w[0]), (self.width, w[1] - w[0])):
            wd.blockSignals(True); wd.setValue(v); wd.blockSignals(False)
        self.slider.blockSignals(True); self.slider.setValue(int(w[0])); self.slider.blockSignals(False)
        self.label.setText(f"{w[0]:.0f}–{w[1]:.0f} s")

    def _start_changed(self, v):
        self.slider.blockSignals(True); self.slider.setValue(int(v)); self.slider.blockSignals(False)
        self._apply()

    def _slider_changed(self, v):
        self.start.blockSignals(True); self.start.setValue(v); self.start.blockSignals(False)
        self._apply()

    def _emit(self):
        t0 = self.start.value()
        self.state.set_window(t0, t0 + self.width.value())

    def _stage_picked(self, idx):
        i = self.stage.itemData(idx)
        if i is None or i < 0 or self.state.protocol is None:
            return
        self.state.set_window(*self.state.protocol.stage_window(i))
