from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from vcgsuite.viz.vcg_annotated import GT_MARKERS, MARKER_SEGMENT, SEGMENT_EDGES

from ..core.artifacts import KIND_NAMES
from ..core.loading import sample_range
from ..core.long_recording import MAX_SIGNAL_S
from ..core.pipeline import AnalysisResult
from ..i18n import tr
from ..themes import Theme, apply_theme
from ._common import PlotError, make_time_selectable, shade_window, window_or_all
from .thin import add_line, add_points

SIGNALS = ("X", "Y", "Z", "V_abs", "A_abs")
RAW_LEADS = ("ECG", "V_IS", "V_ES", "V_AS", "I", "II", "V1", "V2", "V3", "V4", "V5", "V6")   # ECG: Einkanal


def available_signals(res: AnalysisResult) -> list:
    """Gefilterte Rohkanaele (EASI: V_IS/V_ES/V_AS, 12-Kanal: I, II, V1-V6), dann VCG-Kanaele."""
    cols = set(res.signal_columns)
    return [c for c in RAW_LEADS if c in cols] + [c for c in SIGNALS if c in cols]


def _nan_joined(t, y, spans):
    """Ein Linienzug aus mehreren Zeitspannen, durch NaN getrennt (ein Trace statt hunderter)."""
    xs, ys = [], []
    for a, b in spans:
        i, j = sample_range(t, a, b)
        if j - i >= 2:
            xs += [t[i:j], [np.nan]]
            ys += [y[i:j], [np.nan]]
    if not xs:
        return np.array([]), np.array([])
    return np.concatenate(xs), np.concatenate(ys)


def signal_figure(res: AnalysisResult, theme: Theme, signal_col: str = "X", t0=None, t1=None,
                  beat_id: int | None = None, waves=("P", "QRS", "T", "PQ", "ST"),
                  show_markers: bool = True) -> go.Figure:
    """Signal mit farbig markierten Wellen (P, QRS, T, PQ-, ST-Strecke) und Fiducial-Punkten."""
    ann = res.df_annotations
    if signal_col not in res.signal_columns:
        raise PlotError(f"Signal {signal_col!r} nicht vorhanden (verfuegbar: {', '.join(available_signals(res))}).")
    if beat_id is not None:
        row = ann[ann["beat_id"] == beat_id]
        if row.empty:
            raise PlotError(f"Schlag {beat_id} nicht vorhanden (0..{int(ann['beat_id'].max())}).")
        r = row.iloc[0]
        lo = np.nanmin([r.get("t_P_on", np.nan), r.get("t_Q_on", np.nan)]) - 0.15
        hi = np.nanmax([r.get("t_T_off", np.nan), r.get("t_S_off", np.nan)]) + 0.15
        if not np.isfinite(lo) or not np.isfinite(hi):
            raise PlotError(f"Schlag {beat_id} hat keine vollstaendige Annotation.")
        t0, t1 = lo, hi
    lo, hi = window_or_all(res.signal_span, t0, t1)
    df = res.signal_between(lo, hi)
    t_all = df["Time"].to_numpy(float)
    m = (t_all >= lo) & (t_all <= hi)
    if m.sum() < 2:
        raise PlotError("Im Zeitfenster liegen keine Messwerte.")
    t, y = t_all[m], df[signal_col].to_numpy(float)[m]
    a = ann[(ann["t_R_peak+"] >= lo - 1) & (ann["t_R_peak+"] <= hi + 1)] if "t_R_peak+" in ann else ann
    if beat_id is not None:
        a = a[a["beat_id"] == beat_id]

    fig = go.Figure()
    add_line(fig, t, y, mode="lines", line=dict(color=theme.neutral, width=2), name=signal_col, showlegend=False, hoverinfo="skip")
    for wave in waves:
        s_col, e_col = (f"t_{c}" for c in SEGMENT_EDGES[wave])
        if s_col not in a or e_col not in a:
            continue
        spans = [(s, e) for s, e in zip(a[s_col], a[e_col]) if np.isfinite(s) and np.isfinite(e) and e > s]
        x, yy = _nan_joined(t, y, spans)
        if len(x):
            add_line(fig, x, yy, mode="lines", name=tr(f"wave.{wave}"), line=dict(color=theme.wave_color(wave), width=4),
                     hovertemplate=f"{wave}<br>%{{x:.3f}} s<extra></extra>")
    if show_markers:
        for wave in ("P", "QRS", "T"):
            if wave not in waves:
                continue
            tt, lab = [], []
            for mk in GT_MARKERS:
                if MARKER_SEGMENT.get(mk) == wave and f"t_{mk}" in a:
                    for v in a[f"t_{mk}"].dropna():
                        if lo <= v <= hi:
                            tt.append(v); lab.append(mk)
            if tt:
                o = np.argsort(tt, kind="stable")          # nach Zeit statt je Marker: Voraussetzung fuers Ausduennen
                tt, lab = np.array(tt)[o], np.array(lab)[o]
                add_points(fig, tt, np.interp(tt, t, y), extra=lambda i, lab=lab: dict(text=lab[i]), limit=1500, showlegend=False,
                           marker=dict(size=8, color=theme.wave_color(wave), line=dict(width=1.2, color=theme.text)),
                           hovertemplate="%{text}<br>%{x:.3f} s<extra></extra>")
    fig.update_layout(title=tr("plot.signal.title", signal=signal_col, t0=f"{lo:.1f}", t1=f"{hi:.1f}"),
                      xaxis_title=tr("plot.axis.time"), yaxis_title=signal_col, height=420,
                      hovermode="closest", margin=dict(l=60, r=20, t=60, b=50))
    make_time_selectable(fig, ["x"])
    return apply_theme(fig, theme)


def rpeak_figure(res: AnalysisResult, theme: Theme, t0=None, t1=None, window: tuple | None = None) -> go.Figure:
    """R-Peak-Kontrolle: |A| mit erkannten Peaks, darunter das RR-Tachogramm mit Artefaktmarkierung.

    Alle Schlag-Punkte tragen ``meta='beat_click'``: ein Klick markiert/gibt frei (siehe GUI). Symbole:
    ✕ automatisch markiert, ◆ manuell markiert, ○ manuell freigegeben. Gepunktet: Erwartung des Atemphasen-Vergleichs.
    """
    rr_raw, rr = res.df_rr_raw, res.df_rr
    cols = res.signal_columns
    # Erkennungssignal: |A| des Herzvektors; Einkanal: das gefilterte EKG selbst
    sig = "A_abs" if "A_abs" in cols else ("ECG" if "ECG" in cols else None)
    if sig is None:
        raise PlotError("A_abs fehlt (Kinematik nicht berechnet).")
    sig_name = "|A|" if sig == "A_abs" else tr("plot.rpeak.ecg")
    lo, hi = window_or_all(res.signal_span, t0, t1)
    only_rr = res.long is not None and hi - lo > MAX_SIGNAL_S      # 24-h-Uebersicht: nur das Tachogramm, das Signal waere zu gross
    if only_rr:
        t = y = np.empty(0)
    else:
        df = res.signal_between(lo, hi)
        t = df["Time"].to_numpy(float)
        m = slice(*sample_range(t, lo, hi))        # Ausschnitt ohne Kopie
        if m.stop - m.start < 2:
            raise PlotError("Im Zeitfenster liegen keine Messwerte.")
        t, y = t[m], df[sig].to_numpy(float)[m]
    art = res.artifacts
    n = len(rr_raw)
    final = art.mask if art is not None else np.zeros(n, bool)
    added = np.zeros(n, bool); removed = np.zeros(n, bool)
    partner = np.zeros(n, bool)                    # nicht markiert, aber als Ausgleich mitkorrigiert
    if art is not None:
        added[list(art.manual_add)] = True
        removed[list(art.manual_remove)] = True
        if art.partner is not None and len(art.partner) == n:
            partner = np.asarray(art.partner, bool)
    auto_only = final & ~added                     # automatisch markiert und nicht freigegeben
    tb = rr_raw["Time"].to_numpy(float)
    rrms = rr_raw["RR_interval"].to_numpy(float) * 1000
    inb = (tb >= lo) & (tb <= hi)
    amp = np.full(n, np.nan) if only_rr else np.interp(tb, t, y)
    kinds = art.kind if (art is not None and art.kind is not None) else None
    label = lambda i: (tr(f"kind.{KIND_NAMES[kinds[i]]}") if (kinds is not None and kinds[i])
                       else tr("plot.rr.partner_hover") if partner[i] else "")

    def hover(idx):
        return [f"{tr('plot.rpeak.beat', n=int(i))}<br>t={tb[i]:.1f} s<br>RR={rrms[i]:.0f} ms" + (f"<br>{label(i)}" if label(i) else "")
                for i in idx]

    fig = make_subplots(rows=2, cols=1, shared_xaxes=False, vertical_spacing=0.16, row_heights=[0.5, 0.5],
                        subplot_titles=[tr("plot.rpeak.signal_hidden" if only_rr else "plot.rpeak.signal"), tr("plot.rpeak.tacho")])
    top, low = dict(row=1, col=1), dict(row=2, col=1)
    text = lambda which: (lambda i: dict(text=hover(which[i])))     # Hovertexte nur fuer gezeigte Schlaege bauen
    add_line(fig, t, y, top, mode="lines", name=sig_name,
             line=dict(color=theme.primary, width=1), showlegend=False)
    ok1 = inb & ~final
    idx = np.flatnonzero(ok1)
    add_points(fig, tb[idx], amp[idx], top, extra=lambda i: dict(customdata=idx[i], text=hover(idx[i])),
               name=tr("plot.rpeak.detected", n=int(ok1.sum())), meta="beat_click", hovertemplate="%{text}<extra></extra>",
               marker=dict(color=theme.wave_qrs, size=8, symbol="triangle-down"))
    bad = np.flatnonzero(inb & final)
    if len(bad):
        add_points(fig, tb[bad], amp[bad], top, extra=text(bad), name=tr("plot.artifact", n=int((inb & final).sum())), meta="beat_click",
                   hovertemplate="%{text}<extra></extra>", marker=dict(color=theme.artifact, size=11, symbol="x", line=dict(width=2)))

    corrected = res.settings.artifacts.enabled and res.settings.artifacts.correct
    add_line(fig, tb[inb], rrms[inb], low, mode="lines", name=tr("plot.rr.raw"), hoverinfo="skip",
             line=dict(color=theme.neutral if corrected else theme.primary, width=1.5))
    if art is not None and art.pred is not None:
        e = inb & np.isfinite(art.pred)
        add_line(fig, tb[e], art.pred[e] * 1000, low, mode="lines", name=tr("plot.rr.expected"), hoverinfo="skip",
                 line=dict(color=theme.ch_rr, width=1.5, dash="dot"))
    if corrected:
        add_line(fig, tb[inb], rr["RR_interval"].to_numpy(float)[inb] * 1000, low, mode="lines", hoverinfo="skip",
                 name=tr("plot.rr.corrected"), line=dict(color=theme.ch_rr, width=2))
    good = np.flatnonzero(inb & ~final & ~removed)
    add_points(fig, tb[good], rrms[good], low, extra=text(good), name=tr("plot.rr.beats"), meta="beat_click",
               hovertemplate="%{text}<extra></extra>", marker=dict(size=5, color=theme.primary))
    for sel, sym, nm, size, col, lw in (
            (inb & auto_only, "x", tr("plot.rr.auto", n=int((inb & auto_only).sum())), 11, theme.artifact, 2),
            (inb & added, "diamond", tr("plot.rr.manual_add", n=int((inb & added).sum())), 10, theme.artifact, 1),
            (inb & removed, "circle-open", tr("plot.rr.manual_remove", n=int((inb & removed).sum())), 11, theme.primary, 2),
            (inb & partner, "square-open", tr("plot.rr.partner", n=int((inb & partner).sum())), 10, theme.artifact, 1.5)):
        ix = np.flatnonzero(sel)
        if len(ix):
            add_points(fig, tb[ix], rrms[ix], low, extra=text(ix), name=nm, meta="beat_click", hovertemplate="%{text}<extra></extra>",
                       marker=dict(size=size, color=col, symbol=sym, line=dict(width=lw, color=col)))
    fig.update_xaxes(range=[lo, hi])
    fig.update_xaxes(title_text=tr("plot.axis.time"), row=2, col=1)    # oben gleiche Zeitachse; Titel stiess an den Untertitel
    fig.update_yaxes(title_text=sig_name, row=1, col=1)
    fig.update_yaxes(title_text=tr("plot.axis.rr_ms"), row=2, col=1)
    shade_window(fig, window, theme, rows=[1, 2])
    fig.update_layout(height=620, margin=dict(l=60, r=20, t=60, b=50), legend=dict(orientation="h", y=-0.12), hovermode="closest")
    make_time_selectable(fig, ["x", "x2"])
    return apply_theme(fig, theme)
