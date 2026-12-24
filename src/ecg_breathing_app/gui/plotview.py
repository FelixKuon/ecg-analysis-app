"""Plotly-Figur in einem QWebEngineView.

Titel nur im Export: in der Oberflaeche steht der Figurtitel nicht (Fenster, Kanal, N stehen schon in Kacheln und
Leisten; die Zeile kostete Platz). Was trotzdem sichtbar bleiben soll (Winkel, Methode, Hinweise), legt die Figur in
``layout.meta["gui_title"]``. ``self.figure`` bleibt unveraendert -- HTML/PNG-Export bekommen den vollen Titel.

Die Seite (``plots.page``) wird einmal geladen und zeichnet danach neue Figuren mit ``Plotly.react`` -- ein Neuladen samt
``plotly.min.js`` kostete 300-1000 ms je Aenderung. ``QWebEngineView.setHtml`` ist auf 2 MB begrenzt (Plotly.js allein hat
~4.5 MB) -- deshalb liegt die Seite als Datei in einem Temp-Ordner, ``plotly.min.js`` daneben, geladen wird per file-URL.

Ablauf: ``_n`` zaehlt Figuren und Meldungen, ``_call`` ist der JavaScript-Aufruf fuer den aktuellen Inhalt. Ist die Seite bereit, wird
er sofort ausgefuehrt; laedt sie noch, holt ``_page_ready`` ihn nach -- es zaehlt immer nur der letzte. ``loading`` endet mit der
Rueckmeldung ``drawn`` der Seite. Meldet sie einen Fehler oder gar nichts, wird neu geladen.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Callable, Optional

import plotly.graph_objects as go
from plotly.offline import get_plotlyjs
from PySide6.QtCore import QFile, QIODevice, QObject, QTimer, QUrl, Signal, Slot
from PySide6.QtGui import QColor
from PySide6.QtWebChannel import QWebChannel
from PySide6.QtWebEngineWidgets import QWebEngineView

from ..plots import page as plotpage
from ..plots.anim import anim_kind
from ..plots.export import to_html
from ..plots.thin import detail, sources

DRAW_TIMEOUT_MS = 20_000    # so lange auf ``drawn`` warten, dann Seite neu laden (3D mit Software-WebGL braucht gut 3 s)


class _Bridge(QObject):
    selected = Signal(float, float)
    clicked = Signal(float)
    ready = Signal(int, int)
    done = Signal(int, bool)
    view = Signal(int, str)

    @Slot(float)
    def beatClicked(self, t: float) -> None:
        self.clicked.emit(t)

    @Slot(float, float)
    def timeSelected(self, t0: float, t1: float) -> None:
        self.selected.emit(t0, t1)

    @Slot(int, int)
    def pageReady(self, token: int, shown: int) -> None:
        self.ready.emit(token, shown)

    @Slot(int, bool)
    def drawn(self, n: int, ok: bool) -> None:
        self.done.emit(n, ok)

    @Slot(int, str)
    def viewChanged(self, n: int, ranges: str) -> None:
        self.view.emit(n, ranges)


class PlotView(QWebEngineView):
    time_selected = Signal(float, float)        # Zeitbereich [s], per Maus im Plot aufgezogen
    beat_clicked = Signal(float)                # Zeit [s] eines angeklickten Schlags (Traces mit meta='beat_click')
    figure_shown = Signal()                     # neue Figur/Meldung uebergeben (laufende Animation ist damit beendet)

    def __init__(self, name: str = "plot", parent=None):
        super().__init__(parent)
        self.name = name
        self.figure: Optional[go.Figure] = None
        self.anim_kind: Optional[str] = None
        self.loading = False                             # Figur/Meldung noch nicht gezeichnet (Export wartet darauf)
        self.menu_builder: Optional[Callable] = None     # liefert das Rechtsklick-Menue (z. B. „Formel anzeigen“)
        self._tmp = tempfile.TemporaryDirectory(prefix="ecgapp_", ignore_cleanup_errors=True)     # raeumt sich selbst auf
        self._dir = Path(self._tmp.name)
        self._n = 0                                      # laufende Nummer des Inhalts
        self._call = ""                                  # JavaScript fuer den aktuellen Inhalt
        self._message: Optional[tuple] = None            # (Text, Hintergrund, Schrift), wenn eine Meldung steht
        self._page = 0                                   # Nummer der geladenen Plotseite; 0 = nur eine Meldungsseite
        self._pages = 0
        self._ready = False                              # Plotseite geladen, Bruecke steht
        self._file: Optional[Path] = None
        self._retried = -1                               # Inhalt, fuer den schon einmal neu geladen wurde
        self.setMinimumSize(300, 200)
        self._bridge = _Bridge(self)
        self._bridge.selected.connect(self.time_selected)
        self._bridge.clicked.connect(self.beat_clicked)
        self._bridge.ready.connect(self._page_ready)
        self._bridge.done.connect(self._drawn)
        self._bridge.view.connect(self._view_changed)
        self._channel = QWebChannel(self)
        self._channel.registerObject("bridge", self._bridge)
        self.page().setWebChannel(self._channel)
        self.page().renderProcessTerminated.connect(self._lost)
        self.loadFinished.connect(self._load_done)
        self._watchdog = QTimer(self)
        self._watchdog.setSingleShot(True)
        self._watchdog.setInterval(DRAW_TIMEOUT_MS)
        self._watchdog.timeout.connect(lambda: self._drawn(self._n, False))

    # ── Inhalt ─────────────────────────────────────────────────────────────
    def show_figure(self, fig: go.Figure, titled: bool = False) -> None:
        """``titled``: mit vollem Titel (Bildschirmfoto fuer den PNG-Export), sonst nur ``meta["gui_title"]``."""
        call = plotpage.show_call(self._n + 1, fig, titled)
        self.figure, self._message = fig, None
        self.anim_kind = anim_kind(fig)
        self._show(call, fig.layout.paper_bgcolor or "#ffffff")

    def show_message(self, text: str, bg: str = "#ffffff", fg: str = "#555555") -> None:
        self.figure, self._message = None, (text, bg, fg)
        self.anim_kind = None
        self._show(plotpage.message_call(self._n + 1, text, bg, fg), bg)

    def _show(self, call: str, bg: str) -> None:
        self._n += 1
        self._call = call
        self.set_background(bg)
        self.loading = True
        if self._page and self._ready:
            self._run_current()
        elif not self._page:
            if self.figure is None and not self.isVisible():
                self._load(plotpage.message_html(*self._message), "msg")
            else:
                self._load_plot_page()
        # sonst: Plotseite laedt noch, _page_ready holt den letzten Stand nach
        self.figure_shown.emit()

    def set_background(self, color: str) -> None:
        self.page().setBackgroundColor(QColor(color))

    def showEvent(self, e) -> None:            # noqa: N802 (Qt-API)
        """Beim ersten Einblenden die Plotseite schon mit der Meldung laden: die erste Figur erscheint dann ohne Seitenaufbau."""
        super().showEvent(e)
        if not self._page and self._message is not None:
            self.loading = True
            self._load_plot_page()

    # ── Seite ──────────────────────────────────────────────────────────────
    def _load(self, text: str, kind: str) -> None:
        old = self._file
        self._file = self._dir / f"{kind}_{self._n}_{self._pages}.html"
        self._file.write_text(text, encoding="utf-8")
        self.setUrl(QUrl.fromLocalFile(str(self._file)))
        if old is not None and old != self._file:
            old.unlink(missing_ok=True)

    def _load_plot_page(self) -> None:
        if not (self._dir / "plotly.min.js").exists():
            (self._dir / "plotly.min.js").write_text(get_plotlyjs(), encoding="utf-8")
            # qwebchannel.js aus den Qt-Ressourcen daneben legen (qrc: ist aus file:-Seiten nicht erreichbar)
            f = QFile(":/qtwebchannel/qwebchannel.js")
            if f.open(QIODevice.ReadOnly):
                (self._dir / "qwebchannel.js").write_bytes(bytes(f.readAll()))
        self._pages += 1
        self._page, self._ready = self._pages, False
        self._load(plotpage.page_html(self._page, self._call), "fig")
        self._watchdog.start()

    def _run_current(self) -> None:
        self._watchdog.start()
        self.page().runJavaScript(self._call)

    def _page_ready(self, token: int, shown: int) -> None:
        if token != self._page:                          # Rueckmeldung einer schon ersetzten Seite
            return
        self._ready = True
        if shown != self._n:                             # inzwischen kam etwas Neues (oder die Seite wurde per Browser-Menue neu geladen)
            self._run_current()

    def _drawn(self, n: int, ok: bool) -> None:
        if n != self._n or not self.loading:
            return
        if not ok and self._retried != n:                # Zeichnen misslungen oder keine Antwort: einmal frisch laden
            self._retried = n
            return self._load_plot_page()
        self._watchdog.stop()
        self.loading = False

    def _load_done(self, ok: bool) -> None:
        if not self._page:                               # Meldungsseite ohne Bruecke
            self.loading = False

    def _lost(self, *_) -> None:
        """Renderer-Prozess beendet (Speicher, Treiber): der naechste Inhalt laedt die Seite neu."""
        self._page, self._ready = 0, False
        self._watchdog.stop()
        self.loading = False

    # ── Zoom: genauere Daten fuer den Ausschnitt ───────────────────────────
    def _view_changed(self, n: int, ranges: str) -> None:
        if n != self._n or self.figure is None or not sources(self.figure) or not self._ready:
            return
        traces, missing = detail(self.figure, json.loads(ranges))
        self.page().runJavaScript(plotpage.detail_call(n, traces, missing))

    # ── Bedienung ──────────────────────────────────────────────────────────
    def contextMenuEvent(self, e) -> None:            # noqa: N802 (Qt-API)
        """Rechtsklick: eigenes Menue (Formeln) statt des Browser-Menues (Zurueck, Neu laden ...)."""
        menu = self.menu_builder() if self.menu_builder is not None else None
        if menu is None or menu.isEmpty():
            return super().contextMenuEvent(e)
        menu.exec(e.globalPos())

    def run_js(self, code: str, callback=None) -> None:
        """JavaScript in der aktuellen Plotseite ausfuehren (z. B. ``window.ecgAnim.toggle()``)."""
        if callback is None:
            self.page().runJavaScript(code)
        else:
            self.page().runJavaScript(code, callback)

    def save_html(self, path) -> None:
        if self.figure is None:
            raise ValueError("Kein Plot vorhanden.")
        to_html(self.figure, path)

    def save_png(self, path) -> bool:
        """Bildschirmfoto des sichtbaren Plots (unabhaengig von Chrome/kaleido)."""
        return self.grab().save(str(path), "PNG")
