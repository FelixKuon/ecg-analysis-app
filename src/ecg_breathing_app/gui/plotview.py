"""Plotly-Figur in einem QWebEngineView.

Titel nur im Export: in der Oberflaeche steht der Figurtitel nicht (Fenster, Kanal, N stehen schon in Kacheln und
Leisten; die Zeile kostete Platz). Was trotzdem sichtbar bleiben soll (Winkel, Methode, Hinweise), legt die Figur in
``layout.meta["gui_title"]``. ``self.figure`` bleibt unveraendert -- HTML/PNG-Export bekommen den vollen Titel.

``QWebEngineView.setHtml`` ist auf 2 MB begrenzt (Plotly.js allein hat ~4.5 MB) -- deshalb wird die
Figur als Datei in einen Temp-Ordner geschrieben, ``plotly.min.js`` liegt daneben, geladen wird per
file-URL.
"""

from __future__ import annotations

import html
import json
import os
import tempfile
from pathlib import Path
from typing import Callable, Optional

import plotly.graph_objects as go
from PySide6.QtCore import QFile, QIODevice, QObject, QUrl, Signal, Slot
from PySide6.QtGui import QColor
from PySide6.QtWebChannel import QWebChannel
from PySide6.QtWebEngineWidgets import QWebEngineView

from ..i18n import tr
from ..plots.anim import anim_kind, script_for
from ..plots.export import to_html
from ..themes import FONT_STACK


# Laeuft nach dem Zeichnen in der Plotly-Seite: leitet horizontale Bereichsauswahlen an Qt weiter.
# ``meta.time_axes`` der Figur nennt die x-Achsen, die Zeit sind (nur dort zaehlt eine Auswahl).
_BRIDGE_JS = """
var gd = document.getElementById('{plot_id}');
var s = document.createElement('script');
s.src = 'qwebchannel.js';
s.onload = function () {
  new QWebChannel(qt.webChannelTransport, function (ch) {
    var bridge = ch.objects.bridge;
    window.__bridgeReady = true;                  // fuer Tests: Seite und Bruecke sind bereit
    gd.on('plotly_click', function (ev) {            // Klick auf einen Schlag (Trace-meta 'beat_click')
      if (!ev || !ev.points || !ev.points.length) return;
      var p = ev.points[0];
      if (p.data && p.data.meta === 'beat_click') bridge.beatClicked(p.x);
    });
    gd.on('plotly_selected', function (ev) {
      if (!ev || !ev.range) return;
      var axes = (gd.layout.meta || {}).time_axes || ['x'];
      for (var i = 0; i < axes.length; i++) {
        var r = ev.range[axes[i]];
        if (r) { bridge.timeSelected(Math.min(r[0], r[1]), Math.max(r[0], r[1])); return; }
      }
    });
  });
};
document.head.appendChild(s);
"""


# 3D-Figuren brauchen WebGL; ohne bleibt der Plot leer -> Hinweis statt leerer Flaeche (Text per tr(), JSON-kodiert)
_WEBGL_CHECK_JS = """
(function () {
  var c = document.createElement('canvas');
  if (!(c.getContext('webgl') || c.getContext('webgl2'))) {
    var d = document.createElement('div');
    d.style.cssText = 'font-family:' + __FONT__ + ';padding:2em;color:#86868b;font-size:14px';
    d.textContent = __MSG__;
    var gd = document.getElementById('{plot_id}');
    gd.innerHTML = ''; gd.appendChild(d);
  }
})();
"""


TITLE_LINE_PX = 30          # Hoehe einer Titelzeile im oberen Rand (mit Abstand)
MIN_TOP_PX = 32             # Platz fuer Untertitel der Teilplots und Legenden ueber der Flaeche


def gui_title(fig: go.Figure) -> None:
    """Titel fuer die Oberflaeche kuerzen (siehe Moduldoku); der obere Rand schrumpft um die entfallenen Zeilen."""
    old = fig.layout.title.text or ""
    if not old:
        return
    meta = fig.layout.meta if isinstance(fig.layout.meta, dict) else {}
    keep = meta.get("gui_title") or ""
    dropped = (old.count("<br>") + 1) - ((keep.count("<br>") + 1) if keep else 0)
    top = fig.layout.margin.t if fig.layout.margin.t is not None else 100      # Plotly-Standard
    fig.update_layout(title_text=keep or None, margin_t=max(MIN_TOP_PX, int(top - TITLE_LINE_PX * dropped)))


class _Bridge(QObject):
    selected = Signal(float, float)
    clicked = Signal(float)

    @Slot(float)
    def beatClicked(self, t: float) -> None:
        self.clicked.emit(t)

    @Slot(float, float)
    def timeSelected(self, t0: float, t1: float) -> None:
        self.selected.emit(t0, t1)


class PlotView(QWebEngineView):
    time_selected = Signal(float, float)        # Zeitbereich [s], per Maus im Plot aufgezogen
    beat_clicked = Signal(float)                # Zeit [s] eines angeklickten Schlags (Traces mit meta='beat_click')
    figure_shown = Signal()                     # neue Figur/Meldung geladen (laufende Animation ist damit beendet)

    def __init__(self, name: str = "plot", parent=None):
        super().__init__(parent)
        self.name = name
        self.figure: Optional[go.Figure] = None
        self.anim_kind: Optional[str] = None
        self.loading = False                             # Seite wird gerade geladen (Export wartet darauf)
        self.menu_builder: Optional[Callable] = None     # liefert das Rechtsklick-Menue (z. B. „Formel anzeigen“)
        self.loadFinished.connect(self._load_done)
        self._dir = Path(tempfile.mkdtemp(prefix="ecgapp_"))
        self._n = 0
        self.setMinimumSize(300, 200)
        self._write_webchannel_js()
        self._bridge = _Bridge(self)
        self._bridge.selected.connect(self.time_selected)
        self._bridge.clicked.connect(self.beat_clicked)
        self._channel = QWebChannel(self)
        self._channel.registerObject("bridge", self._bridge)
        self.page().setWebChannel(self._channel)

    def _write_webchannel_js(self) -> None:
        """qwebchannel.js aus den Qt-Ressourcen neben die Plots legen (qrc: ist aus file:-Seiten nicht erreichbar)."""
        f = QFile(":/qtwebchannel/qwebchannel.js")
        if f.open(QIODevice.ReadOnly):
            (self._dir / "qwebchannel.js").write_bytes(bytes(f.readAll()))

    def set_background(self, color: str) -> None:
        self.page().setBackgroundColor(QColor(color))

    def show_figure(self, fig: go.Figure, titled: bool = False) -> None:
        """``titled``: mit vollem Titel (Bildschirmfoto fuer den PNG-Export), sonst nur ``meta["gui_title"]``."""
        self.figure = fig
        self._n += 1
        path = self._dir / f"fig_{self._n}.html"
        fit = go.Figure(fig)                              # Kopie: Export behaelt Originalhoehe und Titel
        fit.update_layout(height=None, width=None, autosize=True)
        if not titled:
            gui_title(fit)
        selectable = bool((fig.layout.meta or {}).get("time_axes")) if isinstance(fig.layout.meta, dict) else False
        selectable = selectable or any(getattr(t, "meta", None) == "beat_click" for t in fig.data)
        is3d = any(t.type == "scatter3d" for t in fig.data)
        # Animierte Figuren (Herzvektor): Skript aus plots.anim, Steuerung ueber window.ecgAnim (run_js)
        webgl = _WEBGL_CHECK_JS.replace("__MSG__", json.dumps(tr("gui.webgl_missing"))).replace("__FONT__", json.dumps(FONT_STACK))
        script = (_BRIDGE_JS if selectable else "") + (webgl if is3d else "") + (script_for(fig) or "")
        self.anim_kind = anim_kind(fig)
        fit.write_html(str(path), include_plotlyjs="directory", full_html=True,
                       config={"responsive": True, "scrollZoom": True, "displaylogo": False},
                       default_height="100%", default_width="100%", post_script=script or None)
        html_text = path.read_text(encoding="utf-8")
        # Seite fuellt exakt das Fenster und scrollt nicht: Scrollbalken stoeren Zoomen/Verschieben im Plot
        path.write_text(html_text.replace("<head>", "<head><style>html,body{margin:0;padding:0;height:100%;overflow:hidden}</style>", 1),
                        encoding="utf-8")
        self.set_background(fig.layout.paper_bgcolor or "#ffffff")
        self.loading = True
        self.setUrl(QUrl.fromLocalFile(str(path)))
        if self._n > 3:                                  # alte Dateien aufraeumen
            (self._dir / f"fig_{self._n - 3}.html").unlink(missing_ok=True)
        self.figure_shown.emit()

    def contextMenuEvent(self, e) -> None:            # noqa: N802 (Qt-API)
        """Rechtsklick: eigenes Menue (Formeln) statt des Browser-Menues (Zurueck, Neu laden ...)."""
        menu = self.menu_builder() if self.menu_builder is not None else None
        if menu is None or menu.isEmpty():
            return super().contextMenuEvent(e)
        menu.exec(e.globalPos())

    def _load_done(self, _ok: bool) -> None:
        self.loading = False

    def run_js(self, code: str, callback=None) -> None:
        """JavaScript in der aktuellen Plotseite ausfuehren (z. B. ``window.ecgAnim.toggle()``)."""
        if callback is None:
            self.page().runJavaScript(code)
        else:
            self.page().runJavaScript(code, callback)

    def show_message(self, text: str, bg: str = "#ffffff", fg: str = "#555555") -> None:
        self.figure = None
        self.anim_kind = None
        self._n += 1
        path = self._dir / f"msg_{self._n}.html"
        font = html.escape(FONT_STACK, quote=True)
        path.write_text(f"<html><head><meta charset='utf-8'><style>html,body{{overflow:hidden}}</style></head>"
                        f"<body style='margin:0;overflow:hidden;background:{bg};color:{fg};font-family:{font};"
                        f"display:flex;align-items:center;justify-content:center;height:100vh;'>"
                        f"<div style='max-width:60%;text-align:center;font-size:15px;line-height:1.5;opacity:0.75'>"
                        f"{html.escape(text)}</div></body></html>", encoding="utf-8")
        self.set_background(bg)
        self.loading = True
        self.setUrl(QUrl.fromLocalFile(str(path)))
        self.figure_shown.emit()

    def save_html(self, path) -> None:
        if self.figure is None:
            raise ValueError("Kein Plot vorhanden.")
        to_html(self.figure, path)

    def save_png(self, path) -> bool:
        """Bildschirmfoto des sichtbaren Plots (unabhaengig von Chrome/kaleido)."""
        return self.grab().save(str(path), "PNG")
