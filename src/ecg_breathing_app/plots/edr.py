from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from ..core.comparison import Comparison
from ..core.edr import EdrSignal, Scalogram, WindowSummary
from ..core.hrv import HrvResult
from ..core.protocol import Protocol
from ..i18n import tr
from ..themes import Theme, apply_theme
from ._common import freq_factor, kubios_xy, make_time_selectable, shade_window
from .hrv import add_poincare, add_psd

CHANNEL_KEYS = ("RR_derived", "Rpeak_r", "Rpeak_ca", "QRS_amp")      # Zeichenreihenfolge; gezeigt wird, was da ist


def _heat(P: np.ndarray, power_scale: str):
    if power_scale == "log":
        z = 10 * np.log10(np.maximum(P / P.max(), 1e-6))
        return np.maximum(z, -30), -30, 0
    z = P / P.max()
    return z, 0, 1


def _overlay_protocol_and_kubios(fig, row, col, protocol, kubios, theme, factor_bpm):
    """Soll-Protokoll und Kubios-Kurve in 1/min einzeichnen; ``factor_bpm`` rechnet in die Achseneinheit um."""
    if protocol is not None:
        t, r = protocol.polyline()
        fig.add_trace(go.Scatter(x=t, y=r * factor_bpm, mode="lines", name=tr("plot.protocol"),
                                 line=dict(color=theme.protocol, width=2, dash="dash"), connectgaps=False),
                      row=row, col=col)
    kx = kubios_xy(kubios)
    if kx is not None:
        fig.add_trace(go.Scatter(x=kx[0], y=kx[1] * factor_bpm, mode="lines", name=tr("plot.kubios"),
                                 line=dict(color=theme.kubios, width=2)), row=row, col=col)


def comparison_figure(comp: Comparison, theme: Theme, protocol: Protocol | None = None,
                      kubios: pd.DataFrame | None = None, power_scale: str = "linear",
                      title: str | None = None, window: tuple | None = None) -> go.Figure:
    """RSA (RR) gegen EDR: Spektrogramme, Atemraten je Kanal gegen Soll, RSA-Amplitude bei f_Atem."""
    ref = comp.channels[comp.ref_channel]
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.05,
                        row_heights=[0.22, 0.22, 0.32, 0.24],
                        subplot_titles=[tr("plot.cmp.a"), tr("plot.cmp.b", ch=comp.ref_channel),
                                        tr("plot.cmp.c"), tr("plot.cmp.d")])
    for row, ch in ((1, "RR_derived"), (2, comp.ref_channel)):
        s = comp.channels[ch]
        m = s.f <= 0.5
        z, zmin, zmax = _heat(s.P[m], power_scale)
        fig.add_trace(go.Heatmap(x=s.t, y=s.f[m] * 60, z=z, zmin=zmin, zmax=zmax, colorscale=theme.colorscale,
                                 showscale=False, hovertemplate="t=%{x:.0f} s<br>%{y:.1f}/min<extra></extra>"),
                      row=row, col=1)
        fig.add_trace(go.Scatter(x=s.t, y=s.ridge * 60, mode="markers", showlegend=False,
                                 marker=dict(size=3, color=theme.ridge), hoverinfo="skip"), row=row, col=1)
        fig.update_yaxes(title_text=tr("plot.axis.rate"), range=[0, 30], row=row, col=1)
    if protocol is not None:
        t, r = protocol.polyline()
        for row in (1, 2):
            fig.add_trace(go.Scatter(x=t, y=r, mode="lines", showlegend=False, hoverinfo="skip",
                                     line=dict(color=theme.scalo_text, width=1, dash="dot")), row=row, col=1)
    # c) Raten je Kanal
    _overlay_protocol_and_kubios(fig, 3, 1, protocol, kubios, theme, 1.0)
    for ch in (c for c in CHANNEL_KEYS if c in comp.channels):
        s = comp.channels[ch]
        fig.add_trace(go.Scatter(x=s.t, y=s.ridge * 60, mode="markers", name=tr(f"ch.{ch}"),
                                 marker=dict(size=4, color=theme.channel_color(ch),
                                             symbol={"solid": "circle", "dash": "square", "dot": "diamond"}[theme.channel_dash(ch)]),
                                 hovertemplate="t=%{x:.0f} s<br>%{y:.1f}/min<extra></extra>"), row=3, col=1)
    fig.update_yaxes(title_text=tr("plot.axis.rate"), range=[0, 30], row=3, col=1)
    # d) Schmalband
    nb = comp.narrowband_rr
    fig.add_trace(go.Scatter(x=nb.t, y=nb.amp, mode="lines", name=tr("plot.cmp.amp"), customdata=nb.snr,
                             line=dict(color=theme.channel_color("RR_derived"), width=2.5),
                             hovertemplate="t=%{x:.0f} s<br>%{y:.1f} ms<br>SNR %{customdata:.1f}<extra></extra>"), row=4, col=1)
    fig.add_trace(go.Scatter(x=nb.t, y=nb.noise, mode="lines", name=tr("plot.cmp.noise"),
                             line=dict(color=theme.channel_color("RR_derived"), width=1.5, dash="dot")), row=4, col=1)
    fig.update_yaxes(title_text=tr("plot.axis.rr_amp_ms"), rangemode="tozero", row=4, col=1)
    fig.update_xaxes(title_text=tr("plot.axis.time"), row=4, col=1)
    shade_window(fig, window, theme, rows=[1, 2, 3, 4])
    fig.update_layout(title=title or tr("plot.cmp.title"), height=1000, margin=dict(l=70, r=230, t=80, b=50),
                      legend=dict(orientation="v", x=1.01, y=0.5, yanchor="middle"))
    make_time_selectable(fig, ["x", "x2", "x3", "x4"])
    return apply_theme(fig, theme)


def _filter_label(es, scalo: Scalogram) -> str:
    f = f"{es.filter_type.upper()} {es.f_low:g} Hz"
    if scalo.band is not None:
        f += " · " + tr("plot.dash.band_title", lo=f"{es.prq_max:g}", hi=f"{es.prq_min:g}")
    return f


def edr_dashboard(df_rr: pd.DataFrame, edr: EdrSignal, scalo: Scalogram, window: tuple, hrv: HrvResult,
                  summary: WindowSummary, theme: Theme, protocol: Protocol | None = None,
                  artifact_mask: np.ndarray | None = None, kubios: pd.DataFrame | None = None,
                  freq_unit: str = "Hz", title: str | None = None, rate=None) -> go.Figure:
    """Tachogramm + EDR, Scalogramm mit Ridge/Protokoll, PSD, Poincare -- fuer ein Analysefenster. ``rate``
    (core/fusion.RateChoice): CCA-Schaetzung als Strecke ueber dem Fenster, Quelle an der Atemfrequenz-Linie."""
    k = freq_factor(freq_unit)
    t0, t1 = window
    ch = edr.channel
    fig = make_subplots(rows=3, cols=2, specs=[[{"colspan": 2, "secondary_y": True}, None], [{"colspan": 2}, None], [{}, {}]],
                        subplot_titles=[tr("plot.dash.tacho"), tr("plot.dash.scalo"), tr("plot.dash.psd"), tr("plot.dash.poincare")],
                        row_heights=[0.25, 0.42, 0.33], vertical_spacing=0.13, horizontal_spacing=0.22)
    tt = df_rr["Time"].to_numpy(float)
    rr_ms = df_rr["RR_interval"].to_numpy(float) * 1000
    fig.add_trace(go.Scatter(x=tt, y=rr_ms, mode="lines", line=dict(color=theme.neutral, width=1), showlegend=False,
                             hoverinfo="skip"), row=1, col=1, secondary_y=False)
    w = (tt >= t0) & (tt <= t1)
    fig.add_trace(go.Scatter(x=tt[w], y=rr_ms[w], mode="lines+markers", name=tr("plot.dash.rr_window"),
                             line=dict(color=theme.primary, width=2), marker=dict(size=5),
                             hovertemplate="t=%{x:.1f} s | RR=%{y:.0f} ms<extra></extra>"), row=1, col=1, secondary_y=False)
    if artifact_mask is not None and artifact_mask.any():
        a = np.asarray(artifact_mask, bool)
        fig.add_trace(go.Scatter(x=tt[a], y=rr_ms[a], mode="markers", name=tr("plot.artifact", n=int(a.sum())),
                                 marker=dict(color=theme.artifact, size=10, symbol="x", line=dict(width=2))),
                      row=1, col=1, secondary_y=False)
    fig.add_trace(go.Scatter(x=edr.t, y=edr.signal, mode="lines", name=f"EDR ({tr(f'ch.{ch}')})", opacity=0.75,
                             line=dict(color=theme.channel_color(ch), width=1.3, dash="dot")), row=1, col=1, secondary_y=True)
    fig.add_vrect(x0=t0, x1=t1, fillcolor=theme.window_fill, line=dict(color=theme.window_line, dash="dot", width=1.5),
                  row=1, col=1)
    # Scalogramm
    P = scalo.power
    fig.add_trace(go.Heatmap(x=scalo.t, y=scalo.freqs * k, z=P, colorscale=theme.colorscale,
                             zmin=float(np.percentile(P, 2)), zmax=float(np.percentile(P, 98)),
                             colorbar=dict(title=tr("plot.dash.power"), len=0.38, y=0.555, x=1.01, tickfont=dict(size=10)),
                             hovertemplate=f"t=%{{x:.1f}} s | f=%{{y:.3f}} {freq_unit}<extra></extra>"), row=2, col=1)
    if scalo.band is not None:                     # HF-angepasstes Atemband: Grenzen, ausserhalb gedaempft
        for i, (yb, lab) in enumerate(zip(scalo.band, (tr("plot.dash.band"), None))):
            fig.add_trace(go.Scatter(x=scalo.t, y=yb * k, mode="lines", name=lab, showlegend=i == 0,
                                     legendgroup="hr_band", line=dict(color=theme.scalo_text, width=1.2, dash="dot"),
                                     hovertemplate=f"t=%{{x:.1f}} s | %{{y:.3f}} {freq_unit}<extra>{tr('plot.dash.band')}</extra>"),
                          row=2, col=1)
    fig.add_trace(go.Scatter(x=scalo.t, y=scalo.ridge * k, mode="lines", name=tr("plot.dash.ridge"),
                             line=dict(color=theme.ridge, width=2)), row=2, col=1)
    _overlay_protocol_and_kubios(fig, 2, 1, protocol, kubios, theme, 1.0 if freq_unit == "bpm" else 1 / 60.0)
    fig.add_vrect(x0=t0, x1=t1, fillcolor="rgba(255,255,255,0.10)", line=dict(color=theme.scalo_text, dash="dot", width=1.2),
                  row=2, col=1)
    for f_mark, lab in ((0.05, "0.05 Hz"), (0.15, "LF | HF"), (0.40, "0.4 Hz")):
        fig.add_hline(y=f_mark * k, line_dash="dash", line_color=theme.scalo_text, line_width=0.8, annotation_text=lab,
                      annotation_font=dict(color=theme.scalo_text, size=9), annotation_position="right", row=2, col=1)
    if rate is not None and rate.cca is not None:   # Kombination (CCA) ueber dem Analysefenster
        y = rate.cca.rpm / 60.0 * k
        fig.add_trace(go.Scatter(x=[t0, t1], y=[y, y], mode="lines", name=tr("plot.dash.cca"),
                                 line=dict(color=theme.scalo_text, width=2, dash="dash"),
                                 hovertemplate=f"{tr('plot.dash.cca')} {rate.cca.rpm:.1f}/min "
                                               f"(ρ {rate.cca.rho1:.2f}/{rate.cca.rho2:.2f})<extra></extra>"), row=2, col=1)
    if summary.f_resp:
        src = ""
        if rate is not None and rate.used is not None:
            ok = tr("plot.dash.confirmed") if rate.agree and rate.used in ("cca", "ridge") else ""
            src = f" ({tr(f'plot.dash.src.{rate.used}')}{ok})"
        fig.add_hline(y=summary.f_resp * k, line_color=theme.ridge, line_width=1.5,
                      annotation_text=f"⌀ {summary.rpm:.1f}/min{src}", annotation_font=dict(color=theme.ridge, size=10),
                      annotation_position="top left", row=2, col=1)        # in der Flaeche: links lag sie auf den Achsenziffern
    # PSD | Poincare
    add_psd(fig, hrv, theme, row=3, col=1)
    if summary.f_resp:
        fig.add_vline(x=summary.f_resp, line_dash="dash", line_color=theme.ridge, row=3, col=1)
    add_poincare(fig, hrv, theme, row=3, col=2)
    fig.update_yaxes(title_text=tr("plot.axis.rr_ms"), row=1, col=1, secondary_y=False)
    fig.update_yaxes(title_text=tr("plot.axis.edr"), showgrid=False, row=1, col=1, secondary_y=True)
    fig.update_yaxes(title_text=tr(f"plot.axis.freq_{freq_unit.lower()}"), range=[0.01 * k, max(0.5, float(scalo.freqs[-1])) * k],
                     row=2, col=1)
    fig.update_xaxes(title_text=tr("plot.axis.time"), row=2, col=1)      # Tachogramm teilt die Zeitachse sinngemaess
    fig.update_xaxes(title_text=tr("plot.axis.freq_hz"), range=[0, 0.5], row=3, col=1)
    fig.update_yaxes(title_text=tr("plot.axis.psd"), row=3, col=1)
    fig.update_xaxes(title_text=tr("plot.poincare.x"), row=3, col=2)
    fig.update_yaxes(title_text=tr("plot.poincare.y"), row=3, col=2)
    rsa = "–" if summary.rsa_narrowband_ms is None else f"{summary.rsa_narrowband_ms:.1f} ms (SNR {summary.rsa_snr:.1f})"
    fig.update_layout(height=960, hovermode="closest", margin=dict(t=100, b=130, r=100),
                      legend=dict(orientation="h", y=-0.13, x=0),
                      title=title or tr("plot.dash.title", t0=f"{t0:.0f}", t1=f"{t1:.0f}", n=hrv.n_beats,
                                        hr=f"{hrv.mean_hr_bpm:.0f}", rsa=rsa, ch=tr(f"ch.{ch}"),
                                        f=_filter_label(edr.settings, scalo)))
    make_time_selectable(fig, ["x", "x2"])
    return apply_theme(fig, theme)
