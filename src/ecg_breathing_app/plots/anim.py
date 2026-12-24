"""JavaScript fuer animierte Figuren (Herzvektor-Ansichten), als ``post_script`` der Plotly-Seite.

Figuren mit ``layout.meta["anim"]`` (siehe ``plots.heartvector``) bekommen dieses Skript angehaengt -- in der App von
``gui.plotview.PlotView``, im HTML-Export von ``plots.export.to_html``. Es legt ``window.ecgAnim`` an:

* ``play()``, ``stop()``, ``toggle()`` (gibt den neuen Zustand zurueck), ``playing`` (bool), ``home()``,
  ``view(name)`` (komplexer Zeiger: ``"time"`` / ``"side"``, Kamera dreht animiert).

* ``dispose()``: haelt alles an, bevor dieselbe Seite die naechste Figur zeichnet (``plots.page``).

Regeln aus der Praesentation: Animationsschritte uebernehmen die *aktuelle* Kamera (``updKeep``-Prinzip), damit man waehrend
Play frei drehen kann; Takt per ``setInterval`` (``requestAnimationFrame`` pausiert in verdeckten Fenstern). Ausserhalb der App
(Export im Browser, kein ``qt``-Objekt) erscheinen eigene kleine Knoepfe in der Seite.
"""

from __future__ import annotations

from typing import Optional

import plotly.graph_objects as go

ANIM_JS = r"""
(function () {
  var gd = document.getElementById('{plot_id}');
  var A = (gd && gd.layout && gd.layout.meta) ? gd.layout.meta.anim : null;
  if (!A || typeof Plotly === 'undefined') return;
  var S = { timer: null, turn: null, k: A.k0 || 0, view: A.view || 'time', playing: false };
  var homeCam = JSON.parse(JSON.stringify((gd.layout.scene || {}).camera || {}));
  var listeners = [];

  function liveCam() { try { return gd._fullLayout.scene._scene.getCamera(); } catch (e) { return null; } }
  // Animationsschritt: Daten + Layout aendern, dabei die Kamera mitnehmen, die der Nutzer gerade eingestellt hat
  function upd(data, idx, lay) {
    lay = lay || {};
    var c = liveCam();
    if (c) lay['scene.camera'] = c;
    try { return Plotly.update(gd, data, lay, idx); } catch (e) { return null; }
  }
  function fmt(s, o) { return String(s || '').replace(/\{(\w+)\}/g, function (m, k) { return (k in o) ? o[k] : m; }); }
  function cursor(lay, t) {
    if (A.cursor === null || A.cursor === undefined) return lay;
    lay['shapes[' + A.cursor + '].x0'] = t; lay['shapes[' + A.cursor + '].x1'] = t;
    return lay;
  }
  function readout(lay, text) {
    if (A.readout === null || A.readout === undefined) return lay;
    lay['annotations[' + A.readout + '].text'] = text;
    return lay;
  }
  function changed() { listeners.forEach(function (f) { try { f(S.playing); } catch (e) {} }); }
  function stop() {
    if (S.timer) clearInterval(S.timer);
    S.timer = null; S.playing = false; changed();
  }

  // ── Projektion: Punkt laeuft ueber die Schleife, Lot auf die Ableitungsachse, synchron die Ableitung ueber der Zeit
  function projPos(i) {
    var a = A.axis, p = [A.x[i], A.y[i], A.z[i]];
    var d = p[0] * a[0] + p[1] * a[1] + p[2] * a[2], f = [a[0] * d, a[1] * d, a[2] * d];
    var lay = cursor({}, A.t[i]);
    readout(lay, fmt(A.labels.readout, { t: A.t[i].toFixed(0) }));
    upd({ x: [[p[0], f[0]], [p[0]], [f[0]], [A.t[i]]], y: [[p[1], f[1]], [p[1]], [f[1]], [A.v[i]]],
          z: [[p[2], f[2]], [p[2]], [f[2]], undefined] }, A.idx, lay);
  }

  // ── Zeitraffer: Schlag fuer Schlag, die zwei vorigen blass
  var E3 = [[], [], []];
  function lapseFrame(k) {
    var B = A.beats, b = B[k], p1 = B[k - 1], p2 = B[k - 2];
    var L = function (q) { return (q && q.loop) ? q.loop : E3; }, W = function (w) { return b[w] || E3; };
    var lay = cursor({}, b.t);
    readout(lay, fmt(A.labels.readout, { t: b.t.toFixed(1), k: k + 1, n: B.length }));
    var c = [0, 1, 2].map(function (j) {
      return [L(p2)[j], L(p1)[j], W('P')[j], W('QRS')[j], W('T')[j], [0, b.r[j]], [b.r[j]]];
    });
    upd({ x: c[0], y: c[1], z: c[2] }, A.idx, lay);
  }

  // ── Kugel: Spur der letzten Schlaege und aktueller Punkt
  function sphereFrame(k, tt) {
    var a = Math.max(0, k - 4), U = A.unit, seg = U.slice(a, k + 1);
    var lay = cursor({}, tt);
    readout(lay, fmt(A.labels.readout, { t: tt.toFixed(0) }));
    upd({ x: [seg.map(function (q) { return q[0]; }), [U[k][0]]], y: [seg.map(function (q) { return q[1]; }), [U[k][1]]],
          z: [seg.map(function (q) { return q[2]; }), [U[k][2]]] }, A.idx, lay);
  }

  function play() {
    if (S.playing || !A.playable) return;
    S.playing = true; changed();
    var wall = performance.now();
    if (A.kind === 'projection') {
      S.timer = setInterval(function () { S.k = (S.k + 1) % A.t.length; projPos(S.k); }, A.step_ms || 40);
    } else if (A.kind === 'lapse') {
      var B = A.beats;
      if (S.k >= B.length - 1) { S.k = 0; lapseFrame(0); }
      var tStart = B[S.k].t;
      S.timer = setInterval(function () {
        var ts = tStart + (performance.now() - wall) / 1000 * A.speed, k = S.k;
        while (k < B.length - 1 && B[k + 1].t <= ts) k++;
        if (k !== S.k) { S.k = k; lapseFrame(k); }
        if (k >= B.length - 1) stop();
      }, A.step_ms || 40);
    } else if (A.kind === 'sphere') {
      var t = A.t, n = t.length;
      if (S.k >= n - 1) S.k = 0;                     // am Ende: von vorn, sonst dort weiter, wo gestoppt wurde
      var t0 = t[S.k];
      S.timer = setInterval(function () {
        var tt = t0 + (performance.now() - wall) / 1000 * A.speed, k = S.k;
        while (k < n - 1 && t[k + 1] <= tt) k++;
        S.k = k;
        sphereFrame(k, Math.min(tt, t[n - 1]));
        if (tt > t[n - 1]) stop();
      }, A.step_ms || 80);
    }
  }

  // ── komplexer Zeiger: Kamera um die φ-Achse drehen (entlang der Zeit <-> Seitenansicht)
  function pcam(a) {
    var R = A.cam_r || 2.2;
    return { eye: { x: -R * Math.sin(a), y: 0, z: R * Math.cos(a) }, up: { x: 0, y: 1, z: 0 }, center: { x: 0, y: 0, z: 0 },
             projection: { type: 'orthographic' } };
  }
  var PANG = { time: 0, side: Math.PI / 2 };
  // Achse in Blickrichtung ohne Beschriftung (ihre Ziffern laegen sonst uebereinander); waehrend der Drehung beide zeigen
  function pointerAxes(name, lay) {
    var T = A.titles || {};
    lay['scene.xaxis.showticklabels'] = name !== 'side'; lay['scene.xaxis.title.text'] = name === 'side' ? '' : (T.x || '');
    lay['scene.zaxis.showticklabels'] = name !== 'time'; lay['scene.zaxis.title.text'] = name === 'time' ? '' : (T.z || '');
    return lay;
  }
  function setView(name) {
    if (A.kind !== 'pointer' || !(name in PANG)) return;
    S.view = name;
    var a1 = PANG[name], a0 = a1;
    try { var e = liveCam().eye; a0 = Math.atan2(-e.x, e.z); } catch (err) {}
    var t0 = performance.now(), T = 1100;
    if (S.turn) clearInterval(S.turn);
    try { Plotly.relayout(gd, pointerAxes(null, { 'scene.camera': pcam(a0) })); } catch (err) {}
    S.turn = setInterval(function () {
      var f = Math.min(1, (performance.now() - t0) / T), q = f < 0.5 ? 2 * f * f : 1 - Math.pow(-2 * f + 2, 2) / 2;
      var lay = { 'scene.camera': pcam(a0 + (a1 - a0) * q) };
      try { Plotly.relayout(gd, f >= 1 ? pointerAxes(name, lay) : lay); } catch (err) {}
      if (f >= 1) { clearInterval(S.turn); S.turn = null; }
    }, 25);
    homeCam = pcam(a1);
  }

  function home() {
    if (S.turn) { clearInterval(S.turn); S.turn = null; }
    try { Plotly.relayout(gd, { 'scene.camera': JSON.parse(JSON.stringify(homeCam)) }); } catch (e) {}
  }

  window.ecgAnim = {
    kind: A.kind,
    dispose: function () {                             // naechste Figur in derselben Seite: Takte anhalten, niemanden mehr melden
      listeners = [];
      if (S.turn) { clearInterval(S.turn); S.turn = null; }
      stop();
    },
    play: play, stop: stop, home: home, view: setView,
    toggle: function () { if (S.playing) stop(); else play(); return S.playing; },
    get playing() { return S.playing; },
    get frame() { return S.k; },
    onchange: function (f) { listeners.push(f); }
  };

  // Eigenstaendige HTML-Datei (kein Qt): kleine Bedienleiste in der Seite
  var inApp = (typeof qt !== 'undefined' && qt && qt.webChannelTransport);
  if (!inApp && A.labels) {
    var bar = document.createElement('div');
    bar.style.cssText = 'display:flex;justify-content:flex-end;gap:6px;padding:8px 12px 0;' +
      'font:13px -apple-system,BlinkMacSystemFont,"Segoe UI Variable","Segoe UI",system-ui,sans-serif';
    var mk = function (text, fn) {
      var b = document.createElement('button');
      b.textContent = text;
      b.style.cssText = 'font:inherit;padding:5px 12px;border-radius:8px;border:1px solid #d2d2d7;background:#fff;color:#1d1d1f;cursor:pointer';
      b.onclick = function () { b.blur(); fn(b); };
      bar.appendChild(b);
      return b;
    };
    if (A.kind === 'pointer') {
      mk(A.labels.view_time, function () { setView('time'); });
      mk(A.labels.view_side, function () { setView('side'); });
    }
    mk(A.labels.home, home);
    if (A.playable) {
      var pb = mk(A.labels.play, function () { window.ecgAnim.toggle(); });
      window.ecgAnim.onchange(function (on) { pb.textContent = on ? A.labels.stop : A.labels.play; });
    }
    gd.parentNode.insertBefore(bar, gd);
  }
})();
"""


def script_for(fig: go.Figure) -> Optional[str]:
    """Animationsskript, wenn die Figur Animationsdaten traegt (``layout.meta["anim"]``), sonst None."""
    meta = fig.layout.meta
    if isinstance(meta, dict) and isinstance(meta.get("anim"), dict):
        return ANIM_JS
    return None


def anim_kind(fig: Optional[go.Figure]) -> Optional[str]:
    if fig is None:
        return None
    meta = fig.layout.meta
    if isinstance(meta, dict) and isinstance(meta.get("anim"), dict):
        return meta["anim"].get("kind")
    return None
