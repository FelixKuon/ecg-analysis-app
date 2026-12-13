"""Herzvektor-Ansichten aus einer Praesentation (Folien 4 und 5) als Plotly-Figuren.

* ``projection_figure``  ein Schlag als 3D-Schleife (P/QRS/T farbig), Achse der gewaehlten Ableitung, darunter die Ableitung
  ueber der Zeit (= Projektion der Schleife auf die Achse). Play: Punkt laeuft ueber Schleife und Ableitung zugleich.
* ``heartvector_figure`` R-Vektor ueber das Analysefenster, drei Ansichten (``VIEWS``): Zeitraffer der Schleifen, Spitze des
  Einheits-R-Vektors auf der Kugel (Kamera im Kugelmittelpunkt), komplexer Zeiger θ/φ ueber der Zeit. Rechts daneben RR, |R|
  und Heartmovement je Schlag mit einer Cursorlinie, die der Animation folgt.

Die Animationsdaten liegen in ``layout.meta["anim"]``; das JavaScript dazu kommt aus ``plots.anim``. Spurindizes, die das
Skript veraendert, stehen in ``anim["idx"]`` -- Reihenfolge der Traces hier nicht ohne das Skript aendern.
"""

from __future__ import annotations

import math

import numpy as np
import plotly.graph_objects as go

from ..core.heartvector import (BeatLoop, HeartVectorSeries, SEG_CODES, project_point, rise_fall_segments)
from ..i18n import tr
from ..themes import Theme, apply_theme
from ._common import PlotError

VIEWS = ("lapse", "sphere", "pointer")
POINTER_VIEWS = ("time", "side")
POINTER_HIDDEN_AXIS = {"time": "z", "side": "x"}   # Achse in Blickrichtung (ohne Beschriftung)
LAPSE_SPEED = 4.0                   # Zeitraffer: 4 x Echtzeit
SPHERE_SPEED = 6.0                  # Kugel-Wiedergabe: 6 x Echtzeit
HOME_CAM = dict(eye=dict(x=1.35, y=-1.35, z=0.9), up=dict(x=0, y=0, z=1), center=dict(x=0, y=0, z=0))
CAM_R = 2.2                         # Abstand der Kamera beim komplexen Zeiger


def _r(a, k: int = 4) -> list:
    """Gerundete Liste fuer die Animationsdaten (NaN -> None)."""
    out = np.round(np.asarray(a, dtype=float), k)
    return [None if not np.isfinite(v) else float(v) for v in out.ravel()] if out.ndim == 1 else \
        [[None if not np.isfinite(v) else float(v) for v in row] for row in out]


def _cols(p: np.ndarray, k: int = 4) -> list:
    """(n, 3) -> [[x...], [y...], [z...]]."""
    p = np.asarray(p, float).reshape(-1, 3)
    return [_r(p[:, j], k) for j in range(3)]


def _by_seg(seg, cols, code):
    """Kurve je Wellencode zerlegen; Luecken als None, der erste Punkt nach einem Abschnitt schliesst ihn an."""
    out = [[] for _ in cols]
    for i in range(len(seg)):
        on = seg[i] == code or (i > 0 and seg[i - 1] == code and seg[i] != code)
        if on:
            for o, c in zip(out, cols):
                o.append(float(c[i]))
        elif out[0] and out[0][-1] is not None:
            for o in out:
                o.append(None)
    return out


def _axis3d(theme: Theme, title: str, **extra) -> dict:
    d = dict(title=dict(text=title), gridcolor=theme.grid, zerolinecolor=theme.neutral, showbackground=False,
             color=theme.text, showspikes=False)
    d.update(extra)
    return d


def _line3(x, y, z, color, width, name="", show=False, dash="solid", **extra):
    return go.Scatter3d(x=x, y=y, z=z, mode="lines", line=dict(color=color, width=width, dash=dash), name=name, showlegend=show,
                        hoverinfo="skip", **extra)


def _pt3(p, color, size, name="", show=False, symbol="circle", **extra):
    return go.Scatter3d(x=[p[0]], y=[p[1]], z=[p[2]], mode="markers", marker=dict(size=size, color=color, symbol=symbol),
                        name=name, showlegend=show, hoverinfo="skip", **extra)


def _labels(**extra) -> dict:
    d = dict(play=tr("gui.hv.play"), stop=tr("gui.hv.stop"), home=tr("gui.hv.home"),
             view_time=tr("gui.hv.view.time"), view_side=tr("gui.hv.view.side"))
    d.update(extra)
    return d


def _readout(text: str, x: float = 0.0, y: float = 1.0) -> dict:
    return dict(text=text, xref="paper", yref="paper", x=x, y=y, xanchor="left", yanchor="top", showarrow=False,
                font=dict(size=13))


# ── Folie 4: Ableitung als Projektion ─────────────────────────────────────

def projection_figure(beat: BeatLoop, theme: Theme, lead: str) -> go.Figure:
    if lead not in beat.leads:
        raise PlotError(tr("plot.hv.no_lead", lead=lead, leads=", ".join(beat.leads)))
    L = beat.leads[lead]
    a = np.asarray(L.axis, float)
    xyz, t, seg = beat.xyz, beat.t_ms, beat.seg
    R = float(np.linalg.norm(xyz, axis=1).max()) * 1.02 or 1.0
    k0 = int(np.argmin(np.abs(t)))                                  # Startpunkt: R-Zacke
    p0 = xyz[k0]
    f0 = project_point(p0, a)
    seg_color = {0: theme.neutral, 1: theme.wave_p, 2: theme.wave_qrs, 3: theme.wave_t}
    names = {0: "", 1: tr("wave.P"), 2: tr("wave.QRS"), 3: tr("wave.T")}
    fig = go.Figure()
    # 0-3: Schleife je Welle
    for c in range(4):
        x, y, z = _by_seg(seg, [xyz[:, 0], xyz[:, 1], xyz[:, 2]], c)
        fig.add_trace(_line3(x, y, z, seg_color[c], 7 if c else 4, name=names[c], show=bool(c), legendgroup=str(c)))
    # 4-5: Ableitungsachse mit Beschriftung. Textfarbe statt Akzent: ``primary`` gleicht in jedem Farbschema einer Wellenfarbe.
    # Druck (alles grau/schwarz) unterscheidet die Achse zusaetzlich am Linienmuster (Lot = "dash").
    axis_dash = "longdashdot" if theme.use_dashes else "solid"
    fig.add_trace(_line3([-R * a[0], R * a[0]], [-R * a[1], R * a[1]], [-R * a[2], R * a[2]], theme.text, 5,
                         name=tr("plot.hv.lead_axis", lead=lead), show=True, dash=axis_dash))
    fig.add_trace(go.Scatter3d(x=[1.1 * R * a[0]], y=[1.1 * R * a[1]], z=[1.1 * R * a[2]], mode="text", text=[f"<b>{lead}</b>"],
                               textfont=dict(color=theme.text, size=15), showlegend=False, hoverinfo="skip"))
    # 6-8: Lot vom Punkt auf die Achse, Punkt, Fusspunkt (animiert); 9: Ursprung
    fig.add_trace(_line3([p0[0], f0[0]], [p0[1], f0[1]], [p0[2], f0[2]], theme.text, 3, dash="dash"))
    fig.add_trace(_pt3(p0, theme.text, 6))
    fig.add_trace(_pt3(f0, theme.primary, 6, symbol="diamond"))
    fig.add_trace(_pt3([0, 0, 0], theme.neutral, 3))
    # 2D: gemessene Ableitung (12-Kanal), Projektion je Welle, Marker (animiert)
    if L.recorded is not None:
        fig.add_trace(go.Scatter(x=t, y=L.recorded, mode="lines", line=dict(color=theme.neutral, width=6), opacity=0.7,
                                 name=tr("plot.hv.recorded"), showlegend=True, hoverinfo="skip", xaxis="x", yaxis="y"))
    for c in range(4):
        x, y = _by_seg(seg, [t, L.values], c)
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines", line=dict(color=seg_color[c] if c else theme.text, width=2.5),
                                 showlegend=False, hoverinfo="skip", xaxis="x", yaxis="y", opacity=1 if c else 0.6))
    fig.add_trace(go.Scatter(x=[t[k0]], y=[L.values[k0]], mode="markers", showlegend=False, hoverinfo="skip",
                             marker=dict(size=11, color=theme.primary, symbol="diamond", line=dict(color=theme.paper, width=1)),
                             xaxis="x", yaxis="y"))
    i_mark = len(fig.data) - 1
    rg = [-1.06 * R, 1.06 * R]
    if beat.method == "easi_lstsq":
        how = tr("plot.hv.proj.method_easi", r2=f"{L.fit_r2:.4f}" if L.fit_r2 is not None and np.isfinite(L.fit_r2) else "–")
    else:
        how = tr("plot.hv.proj.method_pinv", tf=beat.method.split(":", 1)[1])
    title = tr("plot.hv.proj.title", lead=lead, beat=beat.beat_id, t=f"{beat.t_r:.1f}") + f"<br><sup>{how}</sup>"
    fig.update_layout(
        title=title, height=760, margin=dict(l=10, r=10, t=64, b=10), hovermode=False,
        scene=dict(domain=dict(x=[0, 1], y=[0.32, 1.0]), aspectmode="cube", camera=HOME_CAM, bgcolor=theme.background,
                   xaxis=_axis3d(theme, "X", range=rg), yaxis=_axis3d(theme, "Y", range=rg), zaxis=_axis3d(theme, "Z", range=rg)),
        xaxis=dict(domain=[0.06, 0.98], anchor="y", title=tr("plot.hv.t_rel_ms"), zeroline=False),
        yaxis=dict(domain=[0.0, 0.24], anchor="x", title=tr("plot.hv.lead_au", lead=lead), zeroline=True),
        shapes=[dict(type="line", xref="x", yref="y domain", x0=t[k0], x1=t[k0], y0=0, y1=1,
                     line=dict(color=theme.text, width=1.2, dash="dot"))],
        annotations=[_readout(tr("plot.hv.proj.readout", t=f"{t[k0]:.0f}"), 0.0, 0.995)],
        legend=dict(orientation="h", x=1.0, xanchor="right", y=1.0, yanchor="top"),
        meta=dict(gui_title=f"<sup>{how}</sup>", anim=dict(kind="projection", playable=True, step_ms=40, k0=k0, t=_r(t, 1), v=_r(L.values),
                            x=_r(xyz[:, 0]), y=_r(xyz[:, 1]), z=_r(xyz[:, 2]), axis=_r(a, 6), idx=[6, 7, 8, i_mark],
                            cursor=0, readout=0, labels=_labels(readout=tr("plot.hv.proj.readout", t="{t}")))),
    )
    apply_theme(fig, theme)
    fig.update_layout(scene=dict(bgcolor=theme.background))
    return fig


# ── Folie 5: Herzvektor und Atmung ────────────────────────────────────────

_SURR_DOMAINS = ([0.71, 1.0], [0.37, 0.65], [0.0, 0.31])
_SCENE_X = [0.0, 0.60]
_SURR_X = [0.68, 1.0]


def _surrogates(fig: go.Figure, s: HeartVectorSeries, theme: Theme) -> None:
    """RR, |R| und Heartmovement je Schlag rechts neben der 3D-Szene; Cursor = shapes[0]."""
    rows = ((s.rr_ms, "RR_derived", tr("plot.hv.surr.rr"), "y"), (s.r_mag, "Rpeak_r", tr("plot.hv.surr.r"), "y2"),
            (np.degrees(s.hm), "Rpeak_ca", tr("plot.hv.surr.hm"), "y3"))
    for y, ch, _, ax in rows:
        c = theme.channel_color(ch)
        fig.add_trace(go.Scatter(x=s.t, y=y, mode="lines+markers", line=dict(color=c, width=2, dash=theme.channel_dash(ch)),
                                 marker=dict(size=4, color=c), showlegend=False, xaxis="x", yaxis=ax,
                                 hovertemplate="t=%{x:.1f} s<br>%{y:.4g}<extra></extra>"))
    lay = dict(xaxis=dict(domain=_SURR_X, anchor="y3", range=list(s.window), title=tr("plot.hv.time_s")))
    for (_, _, title, ax), dom in zip(rows, _SURR_DOMAINS):
        key = "yaxis" if ax == "y" else "yaxis" + ax[1:]
        lay[key] = dict(domain=dom, anchor="x", title=dict(text=title, font=dict(size=12)), nticks=4, zeroline=False)
    fig.update_layout(**lay, shapes=[dict(type="line", xref="x", yref="paper", x0=s.t[0], x1=s.t[0], y0=0, y1=1,
                                          line=dict(color=theme.text, width=1.2, dash="dot"))])


def _lapse(fig: go.Figure, s: HeartVectorSeries, theme: Theme) -> dict:
    allp = np.vstack([lp for lp in s.loops if len(lp)] + [s.r_vec])
    rg = []
    for k in range(3):
        lo, hi = min(allp[:, k].min(), 0.0), max(allp[:, k].max(), 0.0)
        pad = 0.08 * (hi - lo or 1.0)
        rg.append([float(lo - pad), float(hi + pad)])
    span = [r[1] - r[0] for r in rg]
    mx = max(span)
    beats = []
    for i in range(s.n):
        b = {"t": round(float(s.t[i]), 3), "r": _r(s.r_vec[i], 4), "loop": _cols(s.loops[i], 3)}
        for w in ("P", "QRS", "T"):
            if w in s.waves[i]:
                b[w] = _cols(s.waves[i][w], 3)
        beats.append(b)
    b0 = beats[0]
    e = [[], [], []]
    traces = [_line3(e[0], e[1], e[2], theme.neutral, 4, name=tr("plot.hv.lapse.prev2"), show=True, opacity=0.35),
              _line3(e[0], e[1], e[2], theme.neutral, 5, name=tr("plot.hv.lapse.prev1"), show=True, opacity=0.7)]
    for w, c in (("P", theme.wave_p), ("QRS", theme.wave_qrs), ("T", theme.wave_t)):
        x, y, z = b0.get(w, e)
        traces.append(_line3(x, y, z, c, 7, name=tr(f"wave.{w}"), show=True))
    r = b0["r"]
    traces.append(_line3([0, r[0]], [0, r[1]], [0, r[2]], theme.text, 5, name=tr("plot.hv.r_vector"), show=True))
    traces.append(_pt3(r, theme.text, 5))
    traces.append(_pt3([0, 0, 0], theme.neutral, 3))
    for tr_ in traces:
        fig.add_trace(tr_)
    fig.update_layout(scene=dict(aspectmode="manual", aspectratio=dict(x=span[0] / mx * 1.1, y=span[1] / mx * 1.1, z=span[2] / mx * 1.1),
                                 camera=HOME_CAM, xaxis=_axis3d(theme, "X", range=rg[0]), yaxis=_axis3d(theme, "Y", range=rg[1]),
                                 zaxis=_axis3d(theme, "Z", range=rg[2])))
    return dict(kind="lapse", playable=True, speed=LAPSE_SPEED, step_ms=40, k0=0, beats=beats, idx=[0, 1, 2, 3, 4, 5, 6],
                labels=_labels(readout=tr("plot.hv.lapse.readout", t="{t}", k="{k}", n="{n}")),
                readout_text=tr("plot.hv.lapse.readout", t=f"{s.t[0]:.1f}", k=1, n=s.n))


def _nice_step(amax: float) -> float:
    """Ringabstand (Grad), so dass hoechstens 10 Ringe die groesste Abweichung umschliessen."""
    for st in (0.1, 0.2, 0.5, 1, 2, 5, 10, 15, 30):
        if amax / st <= 10:
            return st
    return 45


def _sphere(fig: go.Figure, s: HeartVectorSeries, theme: Theme) -> dict:
    U = s.unit()
    m = s.mean_direction()
    ref = np.array([0, 0, 1.0]) if abs(m[2]) < 0.9 else np.array([1.0, 0, 0])
    u = np.cross(m, ref); u /= np.linalg.norm(u)
    v = np.cross(m, u)

    def pt(al, be):
        return math.cos(al) * m + math.sin(al) * (math.cos(be) * u + math.sin(be) * v)

    amax = s.max_angle_deg()
    step = _nice_step(amax)
    rmax = step * math.ceil((amax + 0.5 * step) / step)
    amax_rad = math.radians(rmax)
    grid = np.array([[pt(amax_rad * i / 16, 2 * math.pi * j / 48) for j in range(49)] for i in range(17)])
    fig.add_trace(go.Surface(x=grid[..., 0], y=grid[..., 1], z=grid[..., 2], opacity=0.3, showscale=False, hoverinfo="skip",
                             colorscale=[[0, theme.grid], [1, theme.grid]], lighting=dict(ambient=1, diffuse=0, specular=0)))
    deg = step
    while deg <= rmax + 1e-9:
        ring = np.array([pt(math.radians(deg), 2 * math.pi * j / 96) for j in range(97)])
        fig.add_trace(_line3(ring[:, 0], ring[:, 1], ring[:, 2], theme.neutral, 2))
        deg += step
    fig.add_trace(go.Scatter3d(x=U[:, 0], y=U[:, 1], z=U[:, 2], mode="lines+markers", hoverinfo="skip", showlegend=False,
                               line=dict(color=theme.neutral, width=2),
                               marker=dict(size=4, color=s.t, colorscale=theme.seq_scale, cmin=float(s.window[0]),
                                           cmax=float(s.window[1]), showscale=True,
                                           colorbar=dict(title=dict(text=tr("plot.hv.time_s")), thickness=12, len=0.55,
                                                         x=_SCENE_X[1] - 0.02, xanchor="right"))))
    fig.add_trace(_pt3(m, theme.text, 5, symbol="cross", name=tr("plot.hv.sphere.mean"), show=True))
    hm_c = theme.channel_color("Rpeak_ca")
    fig.add_trace(_line3([], [], [], hm_c, 8))
    fig.add_trace(go.Scatter3d(x=[], y=[], z=[], mode="markers", marker=dict(size=8, color=hm_c, line=dict(color=theme.paper, width=1)),
                               hoverinfo="skip", showlegend=False))
    n_tr = len(fig.data)
    hide = dict(showticklabels=False, showgrid=False, zeroline=False, showline=False)
    eye = -(m * 1.6 + u * 0.15)                                 # aus dem Kugelmittelpunkt nach aussen
    fig.update_layout(scene=dict(aspectmode="data", xaxis=_axis3d(theme, "", **hide), yaxis=_axis3d(theme, "", **hide),
                                 zaxis=_axis3d(theme, "", **hide),
                                 camera=dict(eye=dict(x=float(eye[0]), y=float(eye[1]), z=float(eye[2])),
                                             up=dict(x=float(v[0]), y=float(v[1]), z=float(v[2])), center=dict(x=0, y=0, z=0))))
    return dict(kind="sphere", playable=True, speed=SPHERE_SPEED, step_ms=80, unit=_r(U, 5), t=_r(s.t, 3), idx=[n_tr - 2, n_tr - 1],
                labels=_labels(readout=tr("plot.hv.sphere.readout", t="{t}")), readout_text="",
                note=tr("plot.hv.sphere.note", n=s.n, step=f"{step:g}", amax=f"{amax:.1f}"))


def _pointer(fig: go.Figure, s: HeartVectorSeries, theme: Theme, view: str) -> dict:
    # θ stetig fortgesetzt: sonst springt die Kurve bei ±180° ueber die ganze Achse und die Atembewegung wird zur Linie
    th = np.degrees(s.theta_cont if s.theta_cont is not None else s.theta)
    ph, t = np.degrees(s.phi), s.t
    fig.add_trace(_line3(th, ph, t, theme.neutral, 3, name=tr("plot.hv.pointer.path"), show=True))
    shown = set()
    for i0, i1, kind in rise_fall_segments(s):
        c = theme.rise if kind == "rise" else theme.fall
        fig.add_trace(_line3(th[i0:i1 + 1], ph[i0:i1 + 1], t[i0:i1 + 1], c, 7, name=tr(f"plot.hv.pointer.{kind}"),
                             show=kind not in shown, legendgroup=kind,
                             dash="solid" if (kind == "rise" or not theme.use_dashes) else "dash"))
        shown.add(kind)
    for idx, sym, name, c in ((s.peaks, "diamond", "plot.hv.pointer.peaks", theme.channel_color("Rpeak_ca")),
                              (s.valleys, "square", "plot.hv.pointer.valleys", theme.primary)):
        if len(idx):
            fig.add_trace(go.Scatter3d(x=th[idx], y=ph[idx], z=t[idx], mode="markers", marker=dict(size=4, color=c, symbol=sym),
                                       name=tr(name), showlegend=True, hoverinfo="skip"))
    cx, cy = 0.5 * (th.min() + th.max()), 0.5 * (ph.min() + ph.max())
    half = max(th.max() - th.min(), ph.max() - ph.min(), 1e-3) / 2 * 1.1
    a = 0.0 if view == "time" else math.pi / 2
    cam = dict(eye=dict(x=-CAM_R * math.sin(a), y=0, z=CAM_R * math.cos(a)), up=dict(x=0, y=1, z=0), center=dict(x=0, y=0, z=0),
               projection=dict(type="orthographic"))
    # Die Achse in Blickrichtung (entlang der Zeit: Zeit; Seitenansicht: θ) faellt auf einen Punkt: ohne Beschriftung, sonst
    # liegen ihre Ziffern uebereinander. plots/anim.py blendet beim Drehen der Kamera entsprechend um (``titles``).
    titles = dict(x=tr("plot.hv.pointer.theta"), z=tr("plot.hv.time_s"))
    hide = POINTER_HIDDEN_AXIS[view]
    fig.update_layout(scene=dict(aspectmode="manual", aspectratio=dict(x=1.5, y=1.5, z=2.6), camera=cam,
                                 xaxis=_axis3d(theme, "" if hide == "x" else titles["x"], range=[cx - half, cx + half],
                                               showticklabels=hide != "x"),
                                 yaxis=_axis3d(theme, tr("plot.hv.pointer.phi"), range=[cy - half, cy + half]),
                                 zaxis=_axis3d(theme, "" if hide == "z" else titles["z"], range=list(s.window),
                                               showticklabels=hide != "z")))
    note = tr("plot.hv.pointer.note", d=s.peak_distance)
    if s.theta_wrapped:
        note += " · " + tr("plot.hv.pointer.unwrapped")
    return dict(kind="pointer", playable=False, view=view, cam_r=CAM_R, labels=_labels(), readout_text="", note=note,
                titles=titles)


def heartvector_figure(s: HeartVectorSeries, theme: Theme, view: str = "lapse", pointer_view: str = "time") -> go.Figure:
    if view not in VIEWS:
        raise PlotError(f"Unbekannte Ansicht {view!r} ({', '.join(VIEWS)}).")
    if pointer_view not in POINTER_VIEWS:
        raise PlotError(f"Unbekannte Zeiger-Ansicht {pointer_view!r} ({', '.join(POINTER_VIEWS)}).")
    fig = go.Figure()
    anim = {"lapse": _lapse, "sphere": _sphere}.get(view, None)
    anim = anim(fig, s, theme) if anim else _pointer(fig, s, theme, pointer_view)
    _surrogates(fig, s, theme)
    readout_text = anim.pop("readout_text", "")
    note = anim.pop("note", "")
    anim.update(cursor=0, readout=0)
    title = tr(f"plot.hv.title.{view}", t0=f"{s.window[0]:.0f}", t1=f"{s.window[1]:.0f}", n=s.n)
    # Legende ueber der Plotflaeche (unter dem Titel): unten lag sie auf den Achsentiteln der 3D-Szene und ragte in die
    # Diagramme rechts hinein
    # (Titelposition automatisch: mit yanchor="top" schneidet Plotly die erste Zeile eines zweizeiligen Titels an)
    fig.update_layout(title=title + (f"<br><sup>{note}</sup>" if note else ""), height=720, margin=dict(l=10, r=10, t=92, b=10),
                      hovermode="closest", scene=dict(domain=dict(x=_SCENE_X, y=[0.0, 1.0]), bgcolor=theme.background),
                      annotations=[_readout(readout_text, 0.0, 0.995)],
                      legend=dict(orientation="h", x=0.0, xanchor="left", y=1.0, yanchor="bottom", bgcolor="rgba(0,0,0,0)"),
                      meta=dict(anim=anim, gui_title=f"<sup>{note}</sup>" if note else ""))   # Hinweis bleibt in der GUI
    apply_theme(fig, theme)
    fig.update_layout(scene=dict(bgcolor=theme.background))
    return fig
