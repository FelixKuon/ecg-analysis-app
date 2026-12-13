"""Herzvektor-Bedienung: Abspielleiste fuer animierte Plots und der Bereich „Herzvektor und Atmung“.

Berechnung in ``core.heartvector``, Figuren in ``plots.heartvector``, Animation per JavaScript (``plots.anim``); hier nur
Bedienung. Die Animation laeuft in der Webseite, Qt steuert sie ueber ``window.ecgAnim`` (``PlotView.run_js``).
"""

from __future__ import annotations

from PySide6.QtCore import QTimer, Qt
from PySide6.QtWidgets import (QButtonGroup, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QSplitter, QVBoxLayout, QWidget)

from ..core.heartvector import heart_vector_series
from ..core.pipeline import has_vcg
from ..i18n import tr
from ..plots.heartvector import VIEWS, heartvector_figure
from .plotview import PlotView
from .base import LazyTab
from .state import AppState, describe_error


class AnimBar(QWidget):
    """„Ansicht zuruecksetzen“ und „Abspielen/Stopp“ fuer eine PlotView mit animierter Figur."""

    def __init__(self, view: PlotView, parent=None):
        super().__init__(parent)
        self.view = view
        self.home = QPushButton(tr("gui.hv.home"))
        self.play = QPushButton(tr("gui.hv.play"))
        self.play.setObjectName("primary")
        self.home.setToolTip(tr("gui.hv.home_tip"))
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)
        lay.addWidget(self.home)
        lay.addWidget(self.play)
        self.playing = False
        self._poll = QTimer(self)
        self._poll.setInterval(400)
        self._poll.timeout.connect(self._check)
        self.play.clicked.connect(self.toggle)
        self.home.clicked.connect(lambda: view.run_js("window.ecgAnim && window.ecgAnim.home()"))
        view.figure_shown.connect(lambda: self._set(False))           # neue Seite: Animation steht
        self.update_enabled()
        view.figure_shown.connect(self.update_enabled)

    def hideEvent(self, e) -> None:                    # Seite gewechselt: Animation im Hintergrund nicht weiterlaufen lassen
        super().hideEvent(e)
        if self.playing:
            self.stop()

    def update_enabled(self) -> None:
        kind = self.view.anim_kind
        self.home.setEnabled(kind is not None)
        self.play.setEnabled(kind is not None and kind != "pointer")

    def toggle(self) -> None:
        self.view.run_js("window.ecgAnim ? window.ecgAnim.toggle() : false", self._set)

    def stop(self) -> None:
        self.view.run_js("window.ecgAnim && window.ecgAnim.stop()")
        self._set(False)

    def _check(self) -> None:
        self.view.run_js("window.ecgAnim ? window.ecgAnim.playing : false", self._set)

    def _set(self, playing) -> None:
        self.playing = bool(playing)
        self.play.setText(tr("gui.hv.stop") if self.playing else tr("gui.hv.play"))
        (self._poll.start if self.playing else self._poll.stop)()


class HeartVectorTab(LazyTab):
    """Herzvektor und Atmung: Zeitraffer der Schleifen, R-Vektor auf der Kugel, komplexer Zeiger; Daten = Analysefenster."""

    def __init__(self, state: AppState):
        super().__init__(state)
        self._pending = False                      # Figur wird gerade im Hintergrund gebaut
        self.view = PlotView("heartvector")
        self.anim = AnimBar(self.view)
        self.views = QButtonGroup(self)
        self.views.setExclusive(True)
        seg = QWidget(); seg.setObjectName("segmented")
        sl = QHBoxLayout(seg); sl.setContentsMargins(0, 0, 0, 0); sl.setSpacing(0)
        self.view_buttons = {}
        for i, v in enumerate(VIEWS):
            b = QPushButton(tr(f"gui.hv.tab.{v}"))
            b.setCheckable(True)
            b.setProperty("segment", "first" if i == 0 else ("last" if i == len(VIEWS) - 1 else "middle"))
            self.views.addButton(b, i)
            sl.addWidget(b)
            self.view_buttons[v] = b
        self.view_buttons["lapse"].setChecked(True)
        self.pv_time = QPushButton(tr("gui.hv.view.time")); self.pv_side = QPushButton(tr("gui.hv.view.side"))
        self.pointer_view = "time"
        self.desc = QLabel(""); self.desc.setWordWrap(True); self.desc.setObjectName("secondary")
        self.warn = QLabel(tr("gui.hv.theta_wrap")); self.warn.setWordWrap(True); self.warn.setObjectName("warning")
        self.warn.setVisible(False)
        top = QHBoxLayout()
        top.addWidget(seg); top.addStretch(1)
        top.addWidget(self.pv_time); top.addWidget(self.pv_side); top.addSpacing(12); top.addWidget(self.anim)
        self.definition = QLabel(tr("gui.hv.definition"))
        self.definition.setObjectName("card")
        self.definition.setWordWrap(True)
        self.definition.setTextFormat(Qt.RichText)
        self.definition.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.definition.setMinimumWidth(230)
        self.definition.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Expanding)
        sp = QSplitter(Qt.Horizontal)
        sp.addWidget(self.view); sp.addWidget(self.definition)
        sp.setStretchFactor(0, 5); sp.setStretchFactor(1, 1); sp.setSizes([1100, 280])
        lay = QVBoxLayout(self)
        lay.addLayout(top); lay.addWidget(self.desc); lay.addWidget(self.warn); lay.addWidget(sp, 1)

        self.views.idClicked.connect(lambda _: self.refresh())
        self.pv_time.clicked.connect(lambda: self._turn("time"))
        self.pv_side.clicked.connect(lambda: self._turn("side"))
        # Nicht auf window_changed: nach jeder Fensteraenderung folgt derived_changed (bzw. derived_error). Sonst wird die
        # grosse 3D-Seite zweimal geladen, und das zweite Laden beendet eine gerade gestartete Wiedergabe.
        for sig in (state.result_changed, state.derived_changed, state.derived_error, state.theme_changed):
            sig.connect(self.request_refresh)
        self._enable()
        self._msg(tr("gui.no_file"))

    @property
    def busy(self) -> bool:
        return self._pending

    @property
    def current_view(self) -> str:
        return VIEWS[max(0, self.views.checkedId())]

    def set_view(self, view: str) -> None:
        self.view_buttons[view].setChecked(True)
        self.refresh()

    def _enable(self) -> None:
        pointer = self.current_view == "pointer"
        self.pv_time.setVisible(pointer); self.pv_side.setVisible(pointer)
        self.pv_time.setEnabled(self.pointer_view != "time"); self.pv_side.setEnabled(self.pointer_view != "side")
        self.desc.setText(tr(f"gui.hv.desc.{self.current_view}"))

    def _turn(self, name: str) -> None:
        """Kamera animiert drehen, ohne die Seite neu zu laden; die naechste Neuberechnung startet in dieser Ansicht."""
        self.pointer_view = name
        self.view.run_js(f"window.ecgAnim && window.ecgAnim.view('{name}')")
        self._enable()

    def _msg(self, text: str) -> None:
        self._pending = False
        self.warn.setVisible(False)
        self.msg(self.view, text)

    def _show(self, out) -> None:
        fig, theta_wrapped = out
        self._pending = False
        self.warn.setVisible(theta_wrapped)                        # θ springt bei ±180°: Heartmovement gefaltet
        self.view.show_figure(fig)

    def refresh(self, *_) -> None:
        self._dirty = False
        self._enable()
        st = self.state
        if st.result is None or st.window is None:
            return self._msg(tr("gui.no_file"))
        if not has_vcg(st.result):                                 # Einkanal: kein Herzvektor
            return self._msg(tr("gui.needs_vcg"))
        f_resp = st.derived.summary.f_resp if st.derived is not None else None
        res, win, theme, view, pv = st.result, st.window, st.theme, self.current_view, self.pointer_view

        def build():                                               # im Hintergrund (ganze 30-min-Aufnahme: ~2 s)
            series = heart_vector_series(res, win, f_resp=f_resp, loop_step=2)
            return heartvector_figure(series, theme, view, pointer_view=pv), series.theta_wrapped

        self._pending = True
        st.run_job("heartvector", build, self._show, lambda e: self._msg(describe_error(e)))
