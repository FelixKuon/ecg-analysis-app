"""Kennwert-Kacheln: die wichtigsten Werte des Analysefensters zuerst (Herzfrequenz, Atemfrequenz, RSA, RMSSD, SDNN, Schlaege).

Nur berechnete Werte (``AppState.derived``); fehlt ein Wert, steht „–“ und der Tooltip sagt warum.
"""

from __future__ import annotations

import math

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QSizePolicy, QVBoxLayout, QWidget

from ..i18n import tr
from .copying import CopyShortcut
from .formulas import KPI_FORMULA, formula_menu
from .state import AppState

# (Schluessel, Einheit als i18n-Schluessel oder "", Nachkommastellen)
KPIS = (("hr", "gui.kpi.unit.per_min", 0), ("resp", "gui.kpi.unit.per_min", 1), ("rsa", "gui.kpi.unit.ms", 0),
        ("rmssd", "gui.kpi.unit.ms", 0), ("sdnn", "gui.kpi.unit.ms", 0), ("beats", "", 0))


def _fmt(v, digits: int) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "–"
    return f"{v:.{digits}f}"


class KpiTile(QFrame):
    def __init__(self, key: str, unit: str):
        super().__init__()
        self.key = key
        self.setObjectName("kpi")
        self.label = QLabel(tr(f"gui.kpi.{key}")); self.label.setObjectName("kpiLabel")
        self.value = QLabel("–"); self.value.setObjectName("kpiValue")
        self.unit = QLabel(tr(unit) if unit else ""); self.unit.setObjectName("kpiUnit")
        self.badge = QLabel(""); self.badge.setObjectName("kpiUnit")   # Herkunft (Atemfrequenz), nicht mitkopiert
        row = QHBoxLayout(); row.setSpacing(4); row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.value, 0, Qt.AlignBottom); row.addWidget(self.unit, 0, Qt.AlignBottom)
        row.addWidget(self.badge, 0, Qt.AlignBottom); row.addStretch(1)
        self._tip = tr(f"gui.kpi.{key}.tip") + "\n" + tr("gui.kpi.formula_tip")
        lay = QVBoxLayout(self); lay.setContentsMargins(14, 10, 14, 10); lay.setSpacing(2)
        lay.addWidget(self.label); lay.addLayout(row)
        self.setToolTip(self._tip)
        self.setContextMenuPolicy(Qt.CustomContextMenu)                   # Rechtsklick: kopieren, Formel
        self.setFocusPolicy(Qt.ClickFocus)                                # Klick waehlt die Kachel, ⌘C kopiert
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def set(self, text: str) -> None:
        self.value.setText(text)

    def set_badge(self, text: str, tip: str = "") -> None:
        """Kurzer Zusatz hinter der Einheit (z. B. „· bestaetigt“) und eine Tooltip-Zeile dazu."""
        self.badge.setText(text)
        self.setToolTip(self._tip + (f"\n{tip}" if tip else ""))

    def copy_row(self) -> tuple:
        """(Bezeichnung, Wert, Einheit) wie angezeigt."""
        return self.label.text(), self.value.text(), self.unit.text()


class KpiRow(QWidget):
    """Kachelreihe ueber dem Inhalt; folgt dem Analysefenster."""

    def __init__(self, state: AppState):
        super().__init__()
        self.state = state
        lay = QHBoxLayout(self); lay.setContentsMargins(0, 0, 0, 0); lay.setSpacing(10)
        self.tiles = {k: KpiTile(k, u) for k, u, _ in KPIS}
        for t in self.tiles.values():
            lay.addWidget(t)
            t.customContextMenuRequested.connect(lambda pos, t=t: self.menu(t.key).exec(t.mapToGlobal(pos)))
            t.copy = CopyShortcut(t, lambda t=t: [t.copy_row()], state.status.emit)
        state.derived_changed.connect(self.refresh)
        state.result_changed.connect(self.refresh)
        self.refresh()

    def menu(self, key: str):
        return formula_menu(self, [KPI_FORMULA[key]], self.state, copy_rows=[self.tiles[key].copy_row()])

    def values(self) -> dict:
        """Kennwerte des aktuellen Fensters (None = nicht berechnet)."""
        d = self.state.derived
        out = {k: None for k, _, _ in KPIS}
        if d is None:
            return out
        if d.hrv is not None:
            out.update(hr=d.hrv.mean_hr_bpm, rmssd=d.hrv.rmssd_ms, sdnn=d.hrv.sdnn_ms, beats=d.hrv.n_beats)
        s = d.summary
        out.update(resp=s.rpm, rsa=s.rsa_narrowband_ms)
        if out["beats"] is None:
            out["beats"] = s.n_beats
        return out

    def refresh(self, *_) -> None:
        vals = self.values()
        for key, _, digits in KPIS:
            self.tiles[key].set(_fmt(vals[key], digits))
        d = self.state.derived                                        # Herkunft der Atemfrequenz (core/fusion)
        r = None if d is None else d.rate
        if r is None or r.used is None or vals["resp"] is None:
            self.tiles["resp"].set_badge("")
        else:
            f = lambda v: "–" if v is None else f"{v:.1f}"            # noqa: E731
            # passt nicht zur HF > bestaetigt (der andere Schaetzer einig) > Quelle
            key = "hr" if r.hr_ok is False else ("confirmed" if r.agree and r.used in ("cca", "ridge") else r.used)
            hr = "–" if r.hr_bpm is None else f"{r.hr_bpm:.0f}"
            self.tiles["resp"].set_badge(tr(f"gui.kpi.resp.badge.{key}"),
                                         tr("gui.kpi.resp.badge_tip", r=f(r.ridge_rpm), c=f(r.cca_rpm), hr=hr,
                                            bpb=f(r.beats_per_breath)))
