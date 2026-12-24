from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.stats import norm

from ..core.hrv import BANDS_HZ, HrvResult
from ..i18n import tr
from ..themes import Theme, apply_theme
from .thin import add_cloud


# ── Bausteine (fuer eigenstaendige Figuren und fuers Dashboard) ───────────

def add_psd(fig: go.Figure, hrv: HrvResult, theme: Theme, row=None, col=None) -> None:
    kw = dict(row=row, col=col) if row else {}
    if not len(hrv.psd_f):
        return
    fills = {"vlf": theme.band_vlf, "lf": theme.band_lf, "hf": theme.band_hf}
    f, p = hrv.psd_f, hrv.psd
    for name, (lo, hi) in BANDS_HZ.items():
        bm = (f >= lo) & (f <= hi)
        if bm.sum() < 2:
            continue
        fig.add_trace(go.Scatter(x=np.r_[lo, f[bm], hi], y=np.r_[0, p[bm], 0], fill="tozeroy", mode="lines",
                                 fillcolor=fills[name], line=dict(width=0), name=name.upper()), **kw)
    if hrv.resp_band_hz is not None:
        lo, hi = hrv.resp_band_hz
        bm = (f >= lo) & (f <= hi)
        fig.add_trace(go.Scatter(x=np.r_[lo, f[bm], hi], y=np.r_[0, p[bm], 0], fill="tozeroy", mode="lines",
                                 fillcolor=theme.band_resp, line=dict(color=theme.ridge, width=1, dash="dot"),
                                 name=tr("plot.psd.resp_band")), **kw)
    fig.add_trace(go.Scatter(x=f, y=p, mode="lines", name="PSD", line=dict(color=theme.text, width=1.5)), **kw)


def add_poincare(fig: go.Figure, hrv: HrvResult, theme: Theme, row=None, col=None) -> None:
    kw = dict(row=row, col=col) if row else {}
    rr = hrv.rr_ms[hrv.valid] if len(hrv.valid) else hrv.rr_ms
    # nur aufeinanderfolgende gueltige Paare
    pairs = hrv.valid[1:] & hrv.valid[:-1]
    x_all, y_all = hrv.rr_ms[:-1][pairs], hrv.rr_ms[1:][pairs]
    mean = float(np.mean(rr))
    x, y = x_all - mean, y_all - mean
    add_cloud(fig, x, y, kw, name=tr("plot.poincare"), marker=dict(color=theme.primary, size=6, opacity=0.55),
              hovertemplate="RRn=%{x:.0f}<br>RRn+1=%{y:.0f}<extra></extra>")
    lim = float(np.max(np.abs(np.r_[x, y]))) * 1.15
    fig.add_trace(go.Scatter(x=[-lim, lim], y=[-lim, lim], mode="lines", showlegend=False,
                             line=dict(color=theme.neutral, dash="dash", width=1)), **kw)
    sd1, sd2 = hrv.sd1_ms, hrv.sd2_ms
    if np.isfinite(sd2):
        th = np.linspace(0, 2 * np.pi, 200)
        ex = (sd2 * np.cos(th) - sd1 * np.sin(th)) / np.sqrt(2)
        ey = (sd2 * np.cos(th) + sd1 * np.sin(th)) / np.sqrt(2)
        fig.add_trace(go.Scatter(x=ex, y=ey, mode="lines", showlegend=False, line=dict(color=theme.text, width=2.5)), **kw)
        for (px, py, lab) in ((-sd1 / np.sqrt(2), sd1 / np.sqrt(2), f"SD1 {sd1:.1f} ms"),
                              (sd2 / np.sqrt(2), sd2 / np.sqrt(2), f"SD2 {sd2:.1f} ms")):
            fig.add_trace(go.Scatter(x=[0, px], y=[0, py], mode="lines+text", text=["", lab], textposition="top center",
                                     showlegend=False, line=dict(color=theme.ridge if "SD2" in lab else theme.ch_rpeak_ca, width=3),
                                     textfont=dict(color=theme.text)), **kw)


# ── Eigenstaendige Figuren ────────────────────────────────────────────────

def psd_figure(hrv: HrvResult, theme: Theme) -> go.Figure:
    fig = go.Figure()
    add_psd(fig, hrv, theme)
    fig.update_xaxes(title_text=tr("plot.axis.freq_hz"), range=[0, 0.5])
    fig.update_yaxes(title_text=tr("plot.axis.psd"))
    # Legende waagerecht ueber der Flaeche: rechts kostete sie ein Fuenftel der Breite
    fig.update_layout(title=tr("plot.psd.title"), height=380, margin=dict(l=60, r=20, t=64, b=50),
                      legend=dict(orientation="h", x=0, xanchor="left", y=1.0, yanchor="bottom"))
    return apply_theme(fig, theme)


def poincare_figure(hrv: HrvResult, theme: Theme) -> go.Figure:
    fig = go.Figure()
    add_poincare(fig, hrv, theme)
    fig.update_xaxes(title_text=tr("plot.poincare.x"))
    fig.update_yaxes(title_text=tr("plot.poincare.y"), scaleanchor="x", scaleratio=1)
    fig.update_layout(title=tr("plot.poincare.title"), height=420, margin=dict(l=60, r=20, t=60, b=50), showlegend=False)
    return apply_theme(fig, theme)


def ans_balance_figure(hrv: HrvResult, theme: Theme, stacked: bool = False) -> go.Figure:
    """PNS-/SNS-Index als z-Scores gegen die Normalverteilung.

    Normwerte sind an Kubios *orientiert* (vcgsuite.hrv.helpers), nicht die Kubios-Werte. ``stacked``: PNS ueber SNS
    (gemeinsame z-Achse, schmal und kompakt -- vierte Spalte neben den Kennwert-Tabellen im HRV-Bereich), sonst
    nebeneinander mit Titel (Export).
    """
    zmin, zmax = -5, 5
    x = np.linspace(zmin, zmax, 400)
    y_norm = norm.pdf(x)
    y_max = y_norm.max() * (1.05 if stacked else 1.25)      # gestapelt: ohne Platz fuer die Index-Beschriftung
    titles = [tr("plot.ans.pns"), tr("plot.ans.sns")]
    if stacked:                                   # Index im Teilplot-Titel statt im Plot: mehr Hoehe fuer die Balken
        titles = [f"{titles[0]}  <b>{hrv.pns_index:+.2f}</b>", f"{titles[1]}  <b>{hrv.sns_index:+.2f}</b>"]
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.15, subplot_titles=titles)
        fig.update_annotations(font_size=13)
        cells = ((1, 1), (2, 1))
    else:
        fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.10, subplot_titles=titles)
        cells = ((1, 1), (1, 2))
    fs = 11 if stacked else 12
    cfg = [(cells[0], "PNS", hrv.pns_index, hrv.pns_zs, ["Mean RR", "RMSSD", "SD1"], theme.pns),
           (cells[1], "SNS", hrv.sns_index, hrv.sns_zs, ["Mean HR", "Stress Index", "SD2"], theme.sns)]
    for (row, col), name, idx, zs, labels, color in cfg:
        grad = [[0, theme.sns], [0.5, theme.background], [1, theme.pns]]
        # eine Zeile, y als Kanten (Verlauf nur in x); 60 gleiche Zeilen machten die Seite 25-mal so gross
        edge = y_max / 118
        fig.add_trace(go.Heatmap(x=x, y=[-edge, y_max + edge], z=x[None].astype(np.float32), colorscale=grad, opacity=0.28,
                                 showscale=False, zmin=zmin, zmax=zmax, hoverinfo="skip"), row=row, col=col)
        fig.add_trace(go.Scatter(x=x, y=y_norm, mode="lines", line=dict(color=theme.neutral, width=2),
                                 showlegend=False, hoverinfo="skip"), row=row, col=col)
        heights, bh = (y_max * np.array([0.17, 0.50, 0.83]), y_max * 0.27) if stacked else \
            (y_max * np.array([0.10, 0.38, 0.66]), y_max * 0.19)
        for i, (z, lab) in enumerate(zip(zs, labels)):
            zc = float(np.clip(z, zmin, zmax))
            fig.add_trace(go.Scatter(x=[zmin, zc, zc, zmin, zmin],
                                     y=[heights[i] - bh / 2, heights[i] - bh / 2, heights[i] + bh / 2, heights[i] + bh / 2, heights[i] - bh / 2],
                                     fill="toself", fillcolor=color, opacity=0.9 - 0.2 * i, mode="lines",
                                     line=dict(color=theme.text, width=1.5), showlegend=False,
                                     hovertemplate=f"{lab}: z={z:+.2f}<extra></extra>"), row=row, col=col)
            fig.add_annotation(x=(zmin + zc) / 2, y=heights[i], text=f"<b>{lab}</b>", showarrow=False,
                               font=dict(color=theme.text, size=fs), row=row, col=col)
        for xv, lw, ld in ((idx, 3.5, "solid"), (-1, 1, "dash"), (1, 1, "dash"), (-2, 1, "dot"), (2, 1, "dot")):
            fig.add_trace(go.Scatter(x=[xv, xv], y=[0, y_max], mode="lines", showlegend=False, hoverinfo="skip",
                                     line=dict(color=color if lw > 2 else theme.neutral, width=lw, dash=ld)), row=row, col=col)
        if stacked:
            continue
        fig.add_annotation(x=float(np.clip(idx, zmin + 0.6, zmax - 0.6)), y=y_max * 0.92, text=f"<b>{name} = {idx:+.2f}</b>",
                           showarrow=False, font=dict(color=theme.text, size=fs), bgcolor=theme.background,
                           opacity=0.9, row=row, col=col)
    fig.update_xaxes(range=[zmin, zmax])
    fig.update_yaxes(showticklabels=False, showgrid=False)
    if stacked:
        fig.update_xaxes(title_text="z-score", title_standoff=2, row=2, col=1)
        fig.update_layout(title=tr("plot.ans.title"), height=270, margin=dict(t=60, b=34, l=8, r=8))
    else:
        fig.update_xaxes(title_text="z-score")
        fig.update_layout(title=tr("plot.ans.title"), height=320, margin=dict(t=70, b=40, l=20, r=20))
    return apply_theme(fig, theme)


# ── Tabelle ───────────────────────────────────────────────────────────────

_UNITS = {"mean_rr_ms": "ms", "mean_hr_bpm": "1/min", "sdnn_ms": "ms", "rmssd_ms": "ms", "pnn50_pct": "%",
          "vlf_ms2": "ms²", "lf_ms2": "ms²", "hf_ms2": "ms²", "total_ms2": "ms²", "resp_band_ms2": "ms²",
          "lf_nu": "n.u.", "hf_nu": "n.u.", "sd1_ms": "ms", "sd2_ms": "ms"}


def _fmt(v) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "–"
    return f"{v:.2f}" if abs(v) < 10 else f"{v:.1f}"


def hrv_table_rows(hrv: HrvResult) -> list:
    """[(Gruppe, Name, Wert, Einheit)] mit Beschriftungen aus der Uebersetzung."""
    return [(tr(f"hrv.group.{g}"), tr(f"hrv.{k}"), _fmt(v), _UNITS.get(k, "")) for g, k, v in hrv.table_rows()]


def hrv_table_groups(hrv: HrvResult) -> dict:
    """{Gruppe: [(Schluessel, Name, Wert, Einheit)]} -- je Gruppe eine kompakte Tabelle (HRV-Bereich)."""
    out: dict = {}
    for g, k, v in hrv.table_rows():
        out.setdefault(g, []).append((k, tr(f"hrv.{k}"), _fmt(v), _UNITS.get(k, "")))
    return out
