"""Gemeinsame Basis der Bereiche: zeichnen nur, wenn sichtbar.

Jeder Bereich haengt an Zustandssignalen (Fenster, abgeleitete Werte, Theme, ...). Frueher zeichneten alle Bereiche bei jeder
Aenderung neu, auch unsichtbare; mit langen Aufnahmen kostete das 1-2 s je Fensterwechsel. Jetzt:

* ``request_refresh()`` (an die Zustandssignale angeschlossen): sichtbar -> kurz entprellt neu zeichnen (mehrere Signale
  derselben Aenderung ergeben ein Neuzeichnen), unsichtbar -> nur vormerken.
* Beim Einblenden (``showEvent``) wird Vorgemerktes sofort gezeichnet.
* ``refresh()`` zeichnet immer -- fuer Export, Selbsttest und Tests. Unterklassen setzen darin ``self._dirty = False``.
* ``ensure_fresh()`` zeichnet nur, wenn etwas vorgemerkt ist; ``busy`` meldet laufende Hintergrundarbeit (Herzvektor).
"""

from __future__ import annotations

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QWidget

from ..i18n import tr
from .plotview import PlotView
from .state import AppState, describe_error

REFRESH_DEBOUNCE_MS = 120


class LazyTab(QWidget):
    def __init__(self, state: AppState):
        super().__init__()
        self.state = state
        self._dirty = True                       # noch nie gezeichnet
        self._later = QTimer(self)
        self._later.setSingleShot(True)
        self._later.setInterval(REFRESH_DEBOUNCE_MS)
        self._later.timeout.connect(self._refresh_if_needed)

    # ── Neuzeichnen nur, wenn sichtbar ─────────────────────────────────────
    @property
    def dirty(self) -> bool:
        return self._dirty

    @property
    def busy(self) -> bool:
        """Laeuft noch Hintergrundarbeit fuer den Plot? (Standard: nein)"""
        return False

    def request_refresh(self, *_) -> None:
        self._dirty = True
        if self.isVisible():
            self._later.start()

    def showEvent(self, e) -> None:
        super().showEvent(e)
        if self._dirty:
            self._later.stop()
            self.refresh()

    def _refresh_if_needed(self) -> None:
        if self._dirty and self.isVisible():
            self.refresh()

    def ensure_fresh(self) -> None:
        if self._dirty:
            self.refresh()

    def refresh(self) -> None:                   # pragma: no cover - Unterklassen
        self._dirty = False

    # ── Hilfen ─────────────────────────────────────────────────────────────
    def pick_window(self, t0: float, t1: float) -> None:
        """Mit der Maus gewaehlter Zeitbereich -> Analysefenster (auf ganze Sekunden gerundet)."""
        t0, t1 = round(t0), round(t1)
        if t1 - t0 < 10:
            self.state.status.emit(tr("gui.pick.too_short", s=t1 - t0))
            return
        self.state.set_window(float(t0), float(t1))

    def msg(self, view: PlotView, text: str) -> None:
        t = self.state.theme
        view.show_message(text, bg=t.paper, fg=t.text)

    def safe(self, view: PlotView, build) -> None:
        try:
            view.show_figure(build())
        except Exception as e:                   # noqa: BLE001
            self.msg(view, describe_error(e))
