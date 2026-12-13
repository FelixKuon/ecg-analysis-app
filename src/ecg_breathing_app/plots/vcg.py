from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from ..core.vcg import PARAMS, PARAM_BY_KEY
from ..i18n import tr
from ..themes import Theme, apply_theme
from ._common import PlotError, make_time_selectable, shade_window


_ORDER = {p.key: i for i, p in enumerate(PARAMS)}


def assign_slots(keys, current: dict | None = None) -> dict:
    """Farbplaetze (0, 1, 2, ...) fuer die gewaehlten Parameter: bestehende bleiben, neue bekommen den kleinsten freien.

    So sind gleichzeitig gewaehlte Parameter immer verschieden gefaerbt (bis zur Palettenbreite) und behalten ihre
    Farbe, solange sie gewaehlt bleiben.
    """
    keys = [k for k in PARAMS_KEYS if k in set(keys)]
    slots = {k: v for k, v in (current or {}).items() if k in keys}
    used = set(slots.values())
    for k in keys:
        if k not in slots:
            n = 0
            while n in used:
                n += 1
            slots[k] = n
            used.add(n)
    return slots


PARAMS_KEYS = [p.key for p in PARAMS]


def vcg_timeseries_figure(table: pd.DataFrame, keys, theme: Theme, window=None, smooth: int = 0,
                          exclude=None, connect: bool = True, points: bool = True, slots: dict | None = None) -> go.Figure:
    """Ausgewaehlte VCG-Parameter ueber die Aufnahme (ein Panel je Parameter, gemeinsame Zeitachse).

    ``connect``: Verbindungslinie zwischen aufeinanderfolgenden Schlaegen = lineare Interpolation *ohne* Glaettung
    (fehlende Werte werden linear ueberbrueckt). ``points``: einzelne Schlaege als Punkte. ``smooth``: zusaetzlich
    gleitender Median ueber so viele Schlaege (0/1 = aus). ``exclude`` markiert Beats (Artefakte). ``slots``: Farbplaetze je
    Parameter (siehe ``assign_slots``); ohne Angabe nach Auswahlreihenfolge.
    """
    keys = list(keys)
    slots = assign_slots(keys, slots)
    if not keys:
        raise PlotError(tr("plot.vcg.ts.none"))
    bad = [k for k in keys if k not in table.columns or k not in PARAM_BY_KEY]
    if bad:
        raise PlotError(tr("plot.vcg.ts.unknown", keys=", ".join(bad)))
    t = table["t_R_peak"].to_numpy(float)
    ex = np.zeros(len(table), bool) if exclude is None else np.asarray(exclude, bool)
    titles = [tr(f"vcg.{k}") + (f"  [{PARAM_BY_KEY[k].unit}]" if PARAM_BY_KEY[k].unit != "–" else "") for k in keys]
    fig = make_subplots(rows=len(keys), cols=1, shared_xaxes=True, vertical_spacing=min(0.07, 0.5 / len(keys)),
                        subplot_titles=titles)
    for ann, k in zip(fig.layout.annotations, keys):               # Panel-Titel links ueber dem Plot, in der Farbe der Linie
        ann.update(x=0, xanchor="left", font=dict(size=12, color=theme.series_color(slots[k])))
    for r, k in enumerate(keys, start=1):
        p = PARAM_BY_KEY[k]
        y = table[k].to_numpy(float)
        col, dash = theme.series_color(slots[k]), theme.series_dash(slots[k])
        label = tr(f"vcg.{k}") + (f" [{p.unit}]" if p.unit != "–" else "")
        good = np.isfinite(y) & ~ex
        hover = f"{tr(f'vcg.{k}')}<br>t=%{{x:.1f}} s | %{{y:.4g}}<extra></extra>"
        if connect and good.sum() >= 2:
            fig.add_trace(go.Scatter(x=t[good], y=y[good], mode="lines", showlegend=False, hoverinfo="skip",
                                     line=dict(color=col, width=1.4 if (points or smooth > 1) else 2, dash=dash)), row=r, col=1)
        if points or not connect:
            fig.add_trace(go.Scatter(x=t[~ex], y=y[~ex], mode="markers", name=label, showlegend=False,
                                     marker=dict(size=4, color=col, opacity=0.8 if connect else 1.0), hovertemplate=hover), row=r, col=1)
        if ex.any():
            fig.add_trace(go.Scatter(x=t[ex], y=y[ex], mode="markers", showlegend=False,
                                     marker=dict(size=7, color=theme.artifact, symbol="x")), row=r, col=1)
        if smooth > 1:
            ys = pd.Series(np.where(ex, np.nan, y)).rolling(int(smooth), center=True, min_periods=max(2, int(smooth) // 2)).median()
            fig.add_trace(go.Scatter(x=t, y=ys.to_numpy(), mode="lines", showlegend=False, hoverinfo="skip",
                                     line=dict(color=theme.text, width=2.5)), row=r, col=1)
        fig.update_yaxes(title_text="", row=r, col=1)
        fin = y[np.isfinite(y) & ~ex]
        if len(fin) >= 20:                       # robuste Skala: einzelne Ausreisser stauchen sonst das ganze Panel
            med = float(np.median(fin))
            mad = 1.4826 * float(np.median(np.abs(fin - med)))
            p2, p98 = np.percentile(fin, [2, 98])
            lo, hi = (max(fin.min(), med - 8 * mad), min(fin.max(), med + 8 * mad)) if mad > 0 else (p2, p98)
            lo, hi = min(lo, p2), max(hi, p98)                 # mindestens die mittleren 96 % zeigen
            pad = (hi - lo) * 0.1 if hi > lo else abs(lo) * 0.1 + 1e-9
            fig.update_yaxes(range=[lo - pad, hi + pad], row=r, col=1)
    shade_window(fig, window, theme, rows=list(range(1, len(keys) + 1)))
    fig.update_xaxes(title_text=tr("plot.axis.time"), row=len(keys), col=1)
    fig.update_layout(height=max(320, 210 * len(keys)), margin=dict(l=55, r=20, t=40, b=50))
    make_time_selectable(fig, ["x"] + [f"x{i}" for i in range(2, len(keys) + 1)])
    return apply_theme(fig, theme)
