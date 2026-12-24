"""Traces auf Bildschirmaufloesung ausduennen, ohne dass schmale Ereignisse verschwinden.

Ein Bildschirm hat hoechstens etwa 2000 Spalten; eine 30-min-Aufnahme hat 7200 Zeitpunkte bei 4 Hz, eine 24-h-Aufnahme 345 600 und
rund 100 000 Schlaege. Alles zu uebertragen kostet nur Zeit (Browser zeichnet mehrere Werte in dasselbe Pixel). Deshalb:

* **Heatmaps** (``add_heat``): Maximum je Spaltenblock (und Zeilenblock), nicht jede k-te Spalte -- ein kurzer heller Abschnitt und
  der Ridge bleiben sichtbar, das Gesamtmaximum stimmt. float32.
* **Linien** (``add_line``): kleinster und groesster Wert je Block in der richtigen Reihenfolge; NaN-Luecken bleiben Luecken.
* **Punkte ueber der Zeit** (``add_points``): je Zeitblock Schlaege an gleichmaessig verteilten Raengen (kleinster, groesster und dazwischen);
  die Punktwolke behaelt Rand und Dichte. Jeder gezeigte Punkt ist ein echter Schlag, Klick und Hover stimmen.
* **Punktwolken** (``add_cloud``, Poincare): hoechstens ein Punkt je Rasterzelle.

Kleine Datenmengen bleiben unveraendert. Ausgeduennte Traces merken sich in ``fig._thin`` ihre vollen Daten (nur Verweise, keine
Kopien): ``detail(fig, bereiche)`` liefert die Traces fuer einen gezoomten Ausschnitt nach -- im kurzen Fenster alle Punkte
(``gui.plotview``). ``core`` und die Datenexporte sind nicht beteiligt; ein HTML-Export enthaelt die ausgeduennte Uebersicht.

Zeitachsen muessen aufsteigend sortiert sein.
"""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np
import plotly.graph_objects as go

MAX_COLS = 2000             # Heatmap: Spalten ueber die Zeit
MAX_ROWS = 160              # Heatmap: Zeilen (Frequenzen)
LINE_BLOCKS = 2000          # Linie: Bloecke mit je 2 Punkten (min, max)
MAX_POINTS = 4000           # Punkte je Trace (SVG)
POINTS_PER_BLOCK = 8        # Raenge je Zeitblock
OUTSIDE = 0.25              # Anteil der Aufloesung ausserhalb des gezoomten Bereichs (sichtbar nur kurz beim Verschieben)


# ── Auswahl der Indizes ───────────────────────────────────────────────────

def _minmax(y: np.ndarray, lo: int, hi: int, blocks: int) -> np.ndarray:
    """Indizes in [lo, hi): je Block Minimum, Maximum und (falls vorhanden) die erste Luecke; Rand immer dabei."""
    n = hi - lo
    if n <= 2 * blocks:
        return np.arange(lo, hi)
    k = -(-n // blocks)
    m = n // k
    parts = [[lo, hi - 1]]
    for start, Y in ((lo, y[lo:lo + m * k].reshape(m, k)), (lo + m * k, y[lo + m * k:hi].reshape(1, -1))):
        if not Y.size:
            continue
        base = start + np.arange(len(Y)) * Y.shape[1]
        nan = np.isnan(Y)
        if nan.any():
            gap = nan.any(axis=1)
            parts += [base + np.where(nan, np.inf, Y).argmin(axis=1), base + np.where(nan, -np.inf, Y).argmax(axis=1),
                      base[gap] + nan.argmax(axis=1)[gap]]
        else:
            parts += [base + Y.argmin(axis=1), base + Y.argmax(axis=1)]
    return np.unique(np.concatenate(parts)).astype(int)


def _ranks(y: np.ndarray, lo: int, hi: int, limit: int, q: int) -> np.ndarray:
    """Indizes in [lo, hi): je Zeitblock ``q`` Werte an gleichmaessig verteilten Raengen (Minimum und Maximum immer dabei)."""
    n = hi - lo
    if n <= limit:
        return np.arange(lo, hi)
    k = -(-n // max(1, limit // q))
    parts = [[lo, hi - 1]]
    m = n // k
    for start, Y in ((lo, y[lo:lo + m * k].reshape(m, k)), (lo + m * k, y[lo + m * k:hi].reshape(1, -1))):
        if not Y.size:
            continue
        cnt = np.isfinite(Y).sum(axis=1)
        order = np.argsort(np.where(np.isfinite(Y), Y, np.inf), axis=1, kind="stable")      # NaN ans Ende
        rank = np.rint(np.linspace(0, 1, q)[None, :] * np.maximum(cnt - 1, 0)[:, None]).astype(int)
        idx = start + np.arange(len(Y))[:, None] * Y.shape[1] + np.take_along_axis(order, rank, axis=1)
        parts.append(idx[cnt > 0].ravel())
    return np.unique(np.concatenate(parts)).astype(int)


def _span(x: np.ndarray, xr, margin: float = 0.5) -> tuple:
    """Indexbereich des gezoomten Ausschnitts mit Rand (Anteil der Breite je Seite; Verschieben ohne Loch)."""
    x0, x1 = sorted((float(xr[0]), float(xr[1])))
    pad = (x1 - x0) * margin
    return int(np.searchsorted(x, x0 - pad)), int(np.searchsorted(x, x1 + pad, side="right"))


def _views(x, xr, pick: Callable) -> np.ndarray:
    """Ganzer Bereich, oder: grob, fein im Ausschnitt, grob. ``pick(lo, hi, anteil)`` waehlt Indizes."""
    n = len(x)
    if xr is None:
        return pick(0, n, 1.0)
    a, b = _span(x, xr)
    return np.concatenate([p for p in (pick(0, a, OUTSIDE) if a else None, pick(a, b, 2.0) if b > a else None,
                                       pick(b, n, OUTSIDE) if b < n else None) if p is not None])


# ── Volle Daten eines Trace ───────────────────────────────────────────────

class Line:
    def __init__(self, x, y, extra: Optional[Callable] = None, blocks: int = LINE_BLOCKS):
        x, y = np.asarray(x), np.asarray(y)              # keine Kopie: 24 h bei 250 Hz sind 21,6 Mio. Werte
        self.x, self.y = (v if v.dtype.kind == "f" else v.astype(float) for v in (x, y))
        self.extra, self.blocks = extra, blocks
        self.xs = self.x
        gap = np.isnan(self.x)
        if gap.any():                                    # zusammengesetzte Linienzuege: x an der Luecke auffuellen (nur zum Suchen)
            last = np.maximum.accumulate(np.where(gap, 0, np.arange(len(gap))))
            self.xs = self.x[last]
        self.partial = len(self.x) > 2 * blocks

    def sample(self, xr=None, yr=None) -> dict:
        i = _views(self.xs, xr, lambda a, b, f: _minmax(self.y, a, b, int(self.blocks * f))) if self.partial else slice(None)
        out = dict(x=self.x[i], y=self.y[i])
        if self.extra is not None:
            out.update(self.extra(np.arange(len(self.x))[i]))
        return out


class Points:
    counts = True                                        # fehlende Punkte in der Uebersicht melden (Hinweis im Plot)

    def __init__(self, x, y, extra: Optional[Callable] = None, limit: int = MAX_POINTS, per_block: int = POINTS_PER_BLOCK):
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        self.map = None
        self.partial = len(x) > limit
        if self.partial and not np.isfinite(x).all():    # Schlaege ohne Zeit sind unsichtbar, stoeren aber die Suche
            self.map = np.flatnonzero(np.isfinite(x))
            x, y = x[self.map], y[self.map]
        self.x, self.y, self.extra, self.limit, self.q = x, y, extra, limit, per_block

    def sample(self, xr=None, yr=None) -> dict:
        i = np.arange(len(self.x)) if not self.partial else \
            _views(self.x, xr, lambda a, b, f: _ranks(self.y, a, b, int(self.limit * min(f, 1.0)), self.q))
        out = dict(x=self.x[i], y=self.y[i])
        if self.extra is not None:
            out.update(self.extra(i if self.map is None else self.map[i]))
        return out


class Series(Points):
    """Punkte einer Kurve (Ridge je Zeitpunkt): Rand der Kurve genuegt, je Block Minimum und Maximum; kein Hinweis noetig."""
    counts = False

    def __init__(self, x, y, extra=None, limit: int = 2000):
        super().__init__(x, y, extra, limit, 2)


class Cloud:
    counts = True

    def __init__(self, x, y, extra=None, limit: int = MAX_POINTS):
        self.x, self.y, self.extra, self.limit = np.asarray(x, dtype=float), np.asarray(y, dtype=float), extra, limit
        self.partial = len(self.x) > limit

    def _pick(self, idx: np.ndarray) -> np.ndarray:
        cells = 512
        while len(idx) > self.limit:
            x, y = self.x[idx], self.y[idx]
            c = [np.floor((v - v.min()) / ((np.ptp(v) or 1.0) / cells)).astype(np.int64) for v in (x, y)]
            first = np.unique(c[0] * (cells + 1) + c[1], return_index=True)[1]
            if len(first) <= self.limit or cells <= 16:
                return idx[np.sort(first)]
            cells = int(cells / 1.2)
        return idx

    def sample(self, xr=None, yr=None) -> dict:
        i = np.arange(len(self.x))
        if self.partial:
            ok = np.isfinite(self.x) & np.isfinite(self.y)
            i = self._pick(np.flatnonzero(ok))
            if xr is not None and yr is not None:        # Uebersicht bleibt dabei: Doppelklick (ganzer Bereich) stimmt weiter
                ok &= (self.x >= min(xr)) & (self.x <= max(xr)) & (self.y >= min(yr)) & (self.y <= max(yr))
                i = np.union1d(i, self._pick(np.flatnonzero(ok)))
        out = dict(x=self.x[i], y=self.y[i])
        if self.extra is not None:
            out.update(self.extra(i))
        return out


def block_max(z: np.ndarray, k: int, axis: int) -> np.ndarray:
    """Maximum ueber je ``k`` Werte entlang ``axis`` (letzter Block darf kuerzer sein); NaN nur, wenn der ganze Block NaN ist."""
    if k <= 1:
        return z
    starts = np.arange(0, z.shape[axis], k)
    out = np.maximum.reduceat(z, starts, axis=axis)
    return np.fmax.reduceat(z, starts, axis=axis) if np.isnan(out).any() else out


def _centers(x: np.ndarray, k: int) -> np.ndarray:
    """Blockmitten; der (evtl. kuerzere) letzte Block behaelt den Abstand der uebrigen: ein gleichmaessiges Raster zeichnet Plotly als
    ein Bild, sonst Zelle fuer Zelle (0,2-1 s)."""
    if k <= 1:
        return x
    n = -(-len(x) // k)
    c = (x[:(n - 1) * k:k] + x[k - 1:(n - 1) * k:k]) / 2 if n > 1 else np.array([(x[0] + x[-1]) / 2])
    return np.append(c, c[-1] + (x[k] - x[0])) if n > 1 else c


class Heat:
    def __init__(self, x, y, z, scale: Optional[Callable] = None, cols: int = MAX_COLS, rows: int = MAX_ROWS):
        self.x, self.y, self.z = np.asarray(x, dtype=float), np.asarray(y, dtype=float), z
        self.scale, self.cols = scale, cols
        self.kr = -(-len(self.y) // rows)
        self.partial = len(self.x) > cols

    def sample(self, xr=None, yr=None) -> dict:
        a, b, cols = 0, len(self.x), self.cols
        if xr is not None and self.partial:              # nur Ausschnitt mit einer Breite Rand: gemischte Raster zeichnet Plotly langsam
            i, j = _span(self.x, xr, 1.0)
            if j - i >= 2:
                a, b, cols = i, j, int(1.5 * self.cols)
        k = -(-(b - a) // cols)
        z = block_max(block_max(self.z[:, a:b], k, 1), self.kr, 0)
        if k > 1:                                        # Browser verkleinern ohne Mittelung: bei weniger als ``cols`` Pixeln Breite faellt jede
            z = np.concatenate([np.fmax(z[:, :-1], z[:, 1:]), z[:, -1:]], axis=1)      # zweite Spalte weg -> alles belegt mindestens zwei
        return dict(x=_centers(self.x[a:b], k), y=_centers(self.y, self.kr),
                    z=np.asarray(z if self.scale is None else self.scale(z), dtype=np.float32))


# ── Traces anlegen ────────────────────────────────────────────────────────

def _add(fig: go.Figure, src, make, at: dict, kw: dict) -> None:
    fig.add_trace(make(**src.sample(), **kw), **at)
    if src.partial:
        if getattr(fig, "_thin", None) is None:
            fig._thin = {}
        fig._thin[len(fig.data) - 1] = src


def add_line(fig, x, y, at: Optional[dict] = None, extra: Optional[Callable] = None, **kw) -> None:
    """Linie (``go.Scatter``); ``at``: row/col/secondary_y; ``extra(idx)``: weitere Felder je Punkt (text, customdata)."""
    _add(fig, Line(x, y, extra), go.Scatter, at or {}, kw)


def add_points(fig, x, y, at: Optional[dict] = None, extra: Optional[Callable] = None, limit: int = MAX_POINTS, **kw) -> None:
    """Schlaege als Punkte ueber der Zeit; ``limit``: so viele hoechstens in der Uebersicht."""
    _add(fig, Points(x, y, extra, limit), go.Scatter, at or {}, {"mode": "markers", **kw})


def add_series(fig, x, y, at: Optional[dict] = None, **kw) -> None:
    """Kurve aus Einzelpunkten (Ridge)."""
    _add(fig, Series(x, y), go.Scatter, at or {}, {"mode": "markers", **kw})


def add_cloud(fig, x, y, at: Optional[dict] = None, **kw) -> None:
    """Punktwolke ohne Zeitachse (Poincare)."""
    _add(fig, Cloud(x, y), go.Scatter, at or {}, {"mode": "markers", **kw})


def add_heat(fig, x, y, z, at: Optional[dict] = None, scale: Optional[Callable] = None, **kw) -> None:
    """Heatmap ``z`` (Zeilen = ``y``, Spalten = ``x``); ``scale`` wird nach dem Ausduennen angewendet (z. B. dB)."""
    _add(fig, Heat(x, y, z, scale), go.Heatmap, at or {}, kw)


# ── Zoom ──────────────────────────────────────────────────────────────────

def sources(fig) -> dict:
    """{Traceindex: volle Daten} der ausgeduennten Traces."""
    return getattr(fig, "_thin", None) or {}


def axes(fig) -> list:
    """Achsen (``["x", "y"]``-Paare) mit ausgeduennten Traces -- nur deren Zoom ist interessant."""
    out = []
    for i in sources(fig):
        pair = [fig.data[i].xaxis or "x", fig.data[i].yaxis or "y"]
        if pair not in out:
            out.append(pair)
    return out


def _extent(src) -> tuple:
    x = getattr(src, "xs", src.x)
    if isinstance(src, Cloud):
        return float(np.nanmin(x)), float(np.nanmax(x))
    return float(x[0]), float(x[-1])


def detail(fig, ranges: dict) -> tuple:
    """({Traceindex: neue Felder}, Punkte fehlen?) fuer die sichtbaren Achsenbereiche ``{"x2": [a, b], "y2": [c, d]}``.

    Ist (fast) alles zu sehen, kommt wieder die Uebersicht."""
    out, missing = {}, False
    for i, src in sources(fig).items():
        xr, yr = ranges.get(fig.data[i].xaxis or "x"), ranges.get(fig.data[i].yaxis or "y")
        lo, hi = _extent(src)
        if xr is not None and abs(xr[1] - xr[0]) >= 0.9 * (hi - lo) and not isinstance(src, Cloud):
            xr = None
        out[i] = src.sample(xr, yr)
        if getattr(src, "counts", False):
            missing |= hidden_points(src, out[i], xr, yr)
    return out, missing


def hidden_points(src, shown: dict, xr=None, yr=None) -> bool:
    """Fehlen im sichtbaren Bereich Punkte?"""
    def n(x, y):
        m = np.isfinite(x) & np.isfinite(y)
        if xr is not None:
            m &= (x >= min(xr)) & (x <= max(xr))
        if yr is not None and isinstance(src, Cloud):
            m &= (y >= min(yr)) & (y <= max(yr))
        return int(m.sum())
    return bool(src.partial) and n(shown["x"], shown["y"]) < n(src.x, src.y)


def overview_incomplete(fig) -> bool:
    """Zeigt die Uebersicht nicht alle Schlaege?"""
    return any(getattr(s, "counts", False) for s in sources(fig).values())
