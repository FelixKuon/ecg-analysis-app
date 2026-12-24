"""Plotseite der Oberflaeche: einmal geladen, danach nur noch mit neuen Figuren versorgt (``Plotly.react``).

Gleicher Aufbau (Achsen, 3D-Beschriftungen): ``Plotly.react``; sonst neu aufgebaut, aber in derselben Seite (Begruendung im
JavaScript bei ``shape``). Frueher lud jede Aenderung eine ganze Seite samt ``plotly.min.js`` neu (300-1000 ms). Jetzt bleibt die Seite stehen, und
``gui.plotview.PlotView`` schickt ihr Aufrufe an ``window.ecgPlot``:

* ``show(n, figur, opt)``   Figur ``n`` zeichnen; ``opt.watch``: Achsenpaare, deren Zoom gemeldet wird, ``opt.note``: Hinweis unten rechts
* ``message(n, text, bg, fg)``  Meldung ueber dem Plot
* ``detail(n, traces, note)``   einzelne Traces ersetzen (genauere Daten nach dem Zoomen), Zoom und Kamera bleiben

Rueckmeldungen gehen ueber die Bruecke (QtWebChannel): ``pageReady``, ``drawn(n, ok)``, ``viewChanged``, ``timeSelected``,
``beatClicked``. Diese Datei ist frei von Qt; Tests erzeugen damit dieselbe Seite.

Jede Figur beginnt wie nach einem Neuladen: Zoom, Auswahl, Legende und Kamera zurueckgesetzt (``uirevision`` ist nicht gesetzt).
"""

from __future__ import annotations

import html
import json

import plotly.graph_objects as go
from _plotly_utils.utils import convert_to_base64
from plotly.io.json import to_json_plotly

from ..i18n import tr
from ..themes import FONT_STACK
from .anim import ANIM_JS
from .thin import axes, overview_incomplete

CONFIG = {"responsive": True, "scrollZoom": True, "displaylogo": False}
PLOT_ID = "ecgplot"
ZOOM_DEBOUNCE_MS = 150
TITLE_LINE_PX = 30          # Hoehe einer Titelzeile im oberen Rand (mit Abstand)
MIN_TOP_PX = 32             # Platz fuer Untertitel der Teilplots und Legenden ueber der Flaeche

PAGE_JS = r"""
window.ecgPlot = (function () {
  var gd = document.getElementById('{plot_id}'), over = document.getElementById('ecgover'), noteEl = document.getElementById('ecgnote');
  var CONFIG = {config}, TOKEN = {token}, bridge = null, waiting = [];
  var S = { n: 0, wired: false, form: '', watch: [], seen: '', timer: null, webgl: null };

  function send(name) {                                // vor dem Aufbau der Bruecke: merken
    var args = Array.prototype.slice.call(arguments, 1);
    if (bridge) bridge[name].apply(bridge, args); else waiting.push([name].concat(args));
  }

  // 3D braucht WebGL. Einmal pruefen: jede Probe belegt einen der wenigen WebGL-Kontexte der Seite (sonst verliert der Plot seinen)
  function hasWebgl() {
    if (S.webgl === null) {
      var gl = null;
      try { var c = document.createElement('canvas'); gl = c.getContext('webgl') || c.getContext('webgl2'); } catch (e) {}
      S.webgl = !!gl;
      var ext = gl && gl.getExtension('WEBGL_lose_context');
      if (ext) ext.loseContext();
    }
    return S.webgl;
  }

  function overlay(text, bg, fg) {
    over.style.display = text ? 'flex' : 'none';
    over.firstChild.textContent = text || '';
    if (bg) over.style.background = bg;
    if (fg) over.style.color = fg;
  }
  function note(text) { noteEl.textContent = text || ''; noteEl.style.display = text ? 'block' : 'none'; }

  function ranges() {
    var out = {}, L = gd._fullLayout || {};
    S.watch.forEach(function (pair) {
      pair.forEach(function (a) {
        var ax = L[a.charAt(0) + 'axis' + a.slice(1)];
        if (ax && ax.range) out[a] = [+ax.range[0], +ax.range[1]];
      });
    });
    return JSON.stringify(out);
  }
  function zoomed() {                                  // Zoom beruhigt sich -> genauere Daten fuer den Ausschnitt anfordern
    if (S.timer) clearTimeout(S.timer);
    S.timer = null;
    if (!S.watch.length) return;
    S.timer = setTimeout(function check() {
      S.timer = null;
      if (gd._dragging) { S.timer = setTimeout(check, {zoom_ms}); return; }      // waehrend des Ziehens nicht neu zeichnen
      var r = ranges();
      if (r !== S.seen) { S.seen = r; send('viewChanged', S.n, r); }
    }, {zoom_ms});
  }

  function wire() {                                    // einmal je Seite; die Figur wird bei jedem Ereignis neu gelesen
    if (S.wired) return;
    S.wired = true;
    gd.on('plotly_click', function (ev) {              // Klick auf einen Schlag (Trace-meta 'beat_click')
      if (!ev || !ev.points || !ev.points.length) return;
      var p = ev.points[0];
      if (p.data && p.data.meta === 'beat_click') send('beatClicked', p.x);
    });
    gd.on('plotly_selected', function (ev) {           // meta.time_axes: x-Achsen, die Zeit sind (nur dort zaehlt eine Auswahl)
      var axes = (gd.layout.meta || {}).time_axes;
      if (!ev || !ev.range || !axes) return;
      for (var i = 0; i < axes.length; i++) {
        var r = ev.range[axes[i]];
        if (r) { send('timeSelected', Math.min(r[0], r[1]), Math.max(r[0], r[1])); return; }
      }
    });
    gd.on('plotly_relayout', zoomed);
    gd.on('plotly_restyle', function () { S.form = ''; });      // Legende benutzt: naechste Figur neu aufbauen
  }

  function endAnim() {
    if (window.ecgAnim) { try { window.ecgAnim.dispose(); } catch (e) {} }
    window.ecgAnim = undefined;
  }
  function startAnim() { {anim_js} }

  // Plotly.react zeichnet nur bei gleichem Aufbau dasselbe wie eine frische Seite. Sonst bleiben Reste (plotly.js 4.1, per
  // Bildvergleich gefunden): bei anderen Achsen alte Hintergrundflaechen ueber den Kurven, bei geaenderten 3D-Beschriftungen falsche
  // Schriftgroessen, nach Klicks in der Legende eine andere Reihenfolge. Dann wird in derselben Seite neu aufgebaut -- bei 3D
  // deutlich langsamer (WebGL-Shader), aber immer noch ohne Seite und plotly.min.js neu zu laden.
  function shape(data, layout) {
    var axes = Object.keys(layout).filter(function (k) { return /^([xy]axis|scene)\d*$/.test(k); }).sort();
    var labels = data.filter(function (t) { return t.type === 'scatter3d' && /text/.test(t.mode || ''); })
      .map(function (t) { return [t.text, t.textfont, t.textposition]; });
    return JSON.stringify([axes, labels, axes.indexOf('scene') < 0 ? 0 : layout.paper_bgcolor]);
  }
  function clear() {
    var old = Array.prototype.slice.call(gd.querySelectorAll('canvas'));
    Plotly.purge(gd);                                  // loest auch die Ereignisse
    S.wired = false;
    old.forEach(function (c) {                         // WebGL-Kontexte sofort freigeben: die Seite hat nur etwa 16
      var gl = c.getContext('webgl') || c.getContext('webgl2'), ext = gl && gl.getExtension('WEBGL_lose_context');
      if (ext) ext.loseContext();
    });
  }
  function react(data, layout, keep, done) {
    var p, form = shape(data, layout);
    try {
      if (!keep && gd._fullLayout && S.form !== form) clear();
      S.form = form;
      p = Plotly.react(gd, data, layout, CONFIG);
    } catch (e) { p = Promise.reject(e); }
    Promise.resolve(p).then(function () { done(true); }).catch(function (e) { console.error(e); done(false); });
  }

  function show(n, fig, opt) {
    S.n = n;
    gd.classList.add('plotly-graph-div');              // erst ab der ersten Figur (Selbsttest wartet sonst auf einen Plot)
    endAnim();
    S.watch = [];                                      // bis die Figur steht, zaehlt kein Zoom
    if (S.timer) { clearTimeout(S.timer); S.timer = null; }
    note('');
    react(fig.data, fig.layout, false, function (ok) {
      if (S.n !== n) return;                           // inzwischen kam eine neuere Figur oder Meldung
      if (ok) {
        overlay(opt.gl && !hasWebgl() ? opt.webgl : '', opt.bg, opt.fg);
        wire(); note(opt.note); startAnim();
        S.watch = opt.watch || []; S.seen = ranges();
      }
      send('drawn', n, ok);
    });
  }

  function message(n, text, bg, fg) {
    S.n = n; S.watch = [];
    endAnim(); note(''); overlay(text, bg, fg);
    send('drawn', n, true);
  }

  function detail(n, traces, text) {
    if (n !== S.n) return;
    var data = gd.data.slice();
    Object.keys(traces).forEach(function (i) { data[i] = Object.assign({}, data[i], traces[i]); });
    react(data, gd.layout, true, function () { if (S.n === n) note(text); });
  }

  if (typeof QWebChannel !== 'undefined' && typeof qt !== 'undefined') {
    new QWebChannel(qt.webChannelTransport, function (ch) {
      bridge = ch.objects.bridge;
      window.__bridgeReady = true;                     // fuer Tests: Seite und Bruecke sind bereit
      bridge.pageReady(TOKEN, S.n);
      waiting.forEach(function (c) { bridge[c[0]].apply(bridge, c.slice(1)); });
      waiting = [];
    });
  }
  return { show: show, message: message, detail: detail };
})();
"""

_PAGE = """<!DOCTYPE html><html><head><meta charset="utf-8"><title></title><style>
html,body{margin:0;padding:0;height:100%;overflow:hidden}
#{plot_id}{width:100%;height:100%}
#ecgover{position:absolute;inset:0;display:none;align-items:center;justify-content:center;z-index:2000;font-family:{font}}
#ecgover div{max-width:60%;text-align:center;font-size:15px;line-height:1.5;opacity:.75}
#ecgnote{position:absolute;right:10px;bottom:4px;display:none;z-index:1500;pointer-events:none;font:11px {font};color:#86868b}
</style><script src="plotly.min.js"></script><script src="qwebchannel.js"></script></head><body>
<div id="{plot_id}"></div><div id="ecgover"><div></div></div><div id="ecgnote"></div>
<script>{js}</script>
<script>{first}</script></body></html>"""


def _js(obj) -> str:
    """JSON (Felder wie Plotly kodiert), das auch innerhalb von <script> gueltig bleibt."""
    s = to_json_plotly(obj)
    return s.replace("<", "\\u003c").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")


def gui_title(layout: dict) -> None:
    """Titel fuer die Oberflaeche kuerzen (siehe ``gui.plotview``); der obere Rand schrumpft um die entfallenen Zeilen."""
    title = layout.get("title") or {}
    old = title.get("text") or ""
    if not old:
        return
    meta = layout.get("meta")
    keep = (meta.get("gui_title") or "") if isinstance(meta, dict) else ""
    dropped = (old.count("<br>") + 1) - ((keep.count("<br>") + 1) if keep else 0)
    margin = dict(layout.get("margin") or {})
    top = margin.get("t")
    margin["t"] = max(MIN_TOP_PX, int((100 if top is None else top) - TITLE_LINE_PX * dropped))       # 100: Plotly-Standard
    layout["margin"] = margin
    layout["title"] = {k: v for k, v in title.items() if k != "text"} | ({"text": keep} if keep else {})


def thinned_note(missing: bool) -> str:
    return tr("gui.plot.thinned") if missing else ""


def show_call(n: int, fig: go.Figure, titled: bool = False) -> str:
    """JavaScript, das ``fig`` als Nummer ``n`` zeichnet. Die Figur selbst bleibt unveraendert (Export: Hoehe und Titel)."""
    d = fig.to_dict()                                    # Kopie; ``go.Figure(fig)`` prueft alle Daten neu (100-470 ms)
    layout = d["layout"]
    layout.pop("height", None); layout.pop("width", None)
    layout["autosize"] = True
    if not titled:
        gui_title(layout)
    opt = dict(gl=any(t.get("type") == "scatter3d" for t in d["data"]), webgl=tr("gui.webgl_missing"),
               bg=layout.get("paper_bgcolor") or "#ffffff", fg="#86868b", watch=axes(fig), note=thinned_note(overview_incomplete(fig)))
    return f"ecgPlot.show({n},{_js({'data': d['data'], 'layout': layout})},{_js(opt)});"


def message_call(n: int, text: str, bg: str, fg: str) -> str:
    return f"ecgPlot.message({n},{_js(text)},{_js(bg)},{_js(fg)});"


def detail_call(n: int, traces: dict, missing: bool) -> str:
    """Genauere Daten einzelner Traces (``thin.detail``)."""
    data = {str(i): dict(t) for i, t in traces.items()}
    convert_to_base64(data)                              # wie in ``Figure.to_dict``
    return f"ecgPlot.detail({n},{_js(data)},{_js(thinned_note(missing))});"


def page_html(token: int, first: str) -> str:
    """Ganze Seite; ``first``: erster Aufruf (``show_call`` oder ``message_call``). ``plotly.min.js`` und ``qwebchannel.js`` liegen daneben."""
    js = PAGE_JS.replace("{anim_js}", ANIM_JS)
    for key, val in (("config", json.dumps(CONFIG)), ("token", str(int(token))), ("zoom_ms", str(ZOOM_DEBOUNCE_MS)), ("plot_id", PLOT_ID)):
        js = js.replace("{" + key + "}", val)
    out = _PAGE
    for key, val in (("font", html.escape(FONT_STACK, quote=False)), ("plot_id", PLOT_ID), ("js", js), ("first", first)):
        out = out.replace("{" + key + "}", val)
    return out


def message_html(text: str, bg: str, fg: str) -> str:
    """Leichte Seite nur mit einer Meldung (noch nie gezeigte Bereiche brauchen kein Plotly)."""
    font = html.escape(FONT_STACK, quote=True)
    return (f"<html><head><meta charset='utf-8'><style>html,body{{overflow:hidden}}</style></head>"
            f"<body style='margin:0;overflow:hidden;background:{bg};color:{fg};font-family:{font};"
            f"display:flex;align-items:center;justify-content:center;height:100vh;'>"
            f"<div style='max-width:60%;text-align:center;font-size:15px;line-height:1.5;opacity:0.75'>"
            f"{html.escape(text)}</div></body></html>")
