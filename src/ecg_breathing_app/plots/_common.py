from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go


class PlotError(Exception):
    """Plot nicht moeglich (z. B. leeres Fenster). Meldung ist fuer Anwender gedacht."""


def freq_factor(unit: str) -> float:
    if unit not in ("Hz", "bpm"):
        raise PlotError(f"Unbekannte Frequenzeinheit {unit!r} (Hz oder bpm).")
    return 60.0 if unit == "bpm" else 1.0


def window_or_all(t: np.ndarray, t0, t1) -> tuple:
    lo = float(t[0]) if t0 is None else float(t0)
    hi = float(t[-1]) if t1 is None else float(t1)
    if hi <= lo:
        raise PlotError("Das Zeitfenster ist leer (Ende <= Start).")
    return lo, hi


def kubios_xy(kubios: pd.DataFrame | None):
    """(t, bpm) aus einer Kubios-Tabelle mit ``time_s``, ``resp_bpm``; None, wenn nicht vorhanden."""
    if kubios is None or len(kubios) == 0:
        return None
    if not {"time_s", "resp_bpm"} <= set(kubios.columns):
        raise PlotError("Kubios-Tabelle braucht die Spalten time_s und resp_bpm.")
    return kubios["time_s"].to_numpy(float), kubios["resp_bpm"].to_numpy(float)


def make_time_selectable(fig, time_axes: list) -> None:
    """Horizontale Bereichsauswahl aktivieren; ``meta.time_axes`` sagt der GUI, welche x-Achsen Zeit sind."""
    fig.update_layout(dragmode="select", selectdirection="h", meta={"time_axes": list(time_axes)})


def cell_axes(fig, row: int, col: int = 1, **kw) -> tuple:
    """Achsennamen eines Teilplots, z. B. ``("x2", "y3")``."""
    cell = fig.get_subplot(row, col, **kw)
    return tuple(a.plotly_name.replace("axis", "") for a in (cell.xaxis, cell.yaxis))


def v_band(ax: tuple, x0: float, x1: float, fill: str, line: dict, **kw) -> dict:
    """Senkrechtes Band ueber die ganze Hoehe eines Teilplots (wie ``add_vrect``)."""
    return dict(type="rect", x0=x0, x1=x1, xref=ax[0], y0=0, y1=1, yref=f"{ax[1]} domain", fillcolor=fill, line=line, **kw)


def v_line(ax: tuple, x: float, line: dict) -> dict:
    return dict(type="line", x0=x, x1=x, xref=ax[0], y0=0, y1=1, yref=f"{ax[1]} domain", line=line)


def h_line(ax: tuple, y: float, line: dict) -> dict:
    return dict(type="line", x0=0, x1=1, xref=f"{ax[0]} domain", y0=y, y1=y, yref=ax[1], line=line)


def add_marks(fig, shapes: list, annotations: list = ()) -> None:
    """Formen und Beschriftungen gesammelt anhaengen: ``add_hline``/``add_vrect`` pruefen bei jedem Aufruf alle vorhandenen neu
    (40 % der Bauzeit des Dashboards)."""
    if shapes:
        fig.layout.shapes = [*fig.layout.shapes, *shapes]
    if annotations:
        fig.layout.annotations = [*fig.layout.annotations, *annotations]


def shade_window(fig, window, theme, rows: list, col: int = 1) -> None:
    """Aktuelles Analysefenster in den Zeitplots hervorheben."""
    if window is None:
        return
    add_marks(fig, [v_band(cell_axes(fig, r, col), window[0], window[1], theme.window_fill,
                           dict(color=theme.window_line, dash="dot", width=1.2), layer="above") for r in rows])
