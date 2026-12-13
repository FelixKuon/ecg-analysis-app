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


def shade_window(fig, window, theme, rows: list, col: int = 1) -> None:
    """Aktuelles Analysefenster in den Zeitplots hervorheben."""
    if window is None:
        return
    for r in rows:
        fig.add_vrect(x0=window[0], x1=window[1], fillcolor=theme.window_fill,
                      line=dict(color=theme.window_line, dash="dot", width=1.2), layer="above", row=r, col=col)


SVG_MAX_POINTS = 30_000


def scatter_for(n_points: int):
    """SVG-``Scatter`` bis ``SVG_MAX_POINTS`` Punkte, darueber ``Scattergl``.

    WebGL ist nicht ueberall verfuegbar (Remote-Desktop, VMs, ``--disable-gpu``); ohne WebGL bleiben
    ``Scattergl``-Plots leer bzw. nicht auswaehlbar. Fuer uebliche Fenster (60 s x 250 Hz = 15 000 Punkte)
    reicht SVG, groessere Bereiche brauchen WebGL fuer fluessiges Zoomen.
    """
    return go.Scatter if n_points <= SVG_MAX_POINTS else go.Scattergl
