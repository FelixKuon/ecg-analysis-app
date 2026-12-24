"""3D-Vektorschleife (X, Y, Z) mit farbigen Wellen: einzelner Schlag, mittlerer Schlag oder Überlagerung.

Achsen heissen nur X, Y, Z (Orientierung wie im Datensatz); anatomische Richtungsnamen werden bewusst
nicht behauptet. Die Seitenverhaeltnisse sind gleich (``aspectmode="data"``), sonst waeren Schleifen verzerrt.
"""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from vcgsuite.viz.vcg_annotated import GT_MARKERS, MARKER_SEGMENT, SEGMENT_EDGES

from ..core.loading import sample_range
from ..core.pipeline import AnalysisResult
from ..core.vcg import beat_baselines, geo_xyz
from ..i18n import tr
from ..themes import Theme, apply_theme
from ._common import PlotError, window_or_all

MODES = ("single", "mean", "overlay")
COLOR_BY = ("wave", "time")
VECTORS = ("peak", "mean_bc", "mean", "peak+mean_bc")
CAMERAS = {
    "persp": dict(eye=dict(x=1.6, y=1.6, z=1.05), up=dict(x=0, y=0, z=1)),      # etwas Abstand: Achsenzahlen nicht am Rand
    "xy": dict(eye=dict(x=0, y=0, z=2.6), up=dict(x=0, y=1, z=0)),
    "xz": dict(eye=dict(x=0, y=-2.6, z=0), up=dict(x=0, y=0, z=1)),
    "yz": dict(eye=dict(x=2.6, y=0, z=0), up=dict(x=0, y=0, z=1)),
}
WAVES = ("P", "QRS", "T", "PQ", "ST")
_trapz = getattr(np, "trapezoid", None) or np.trapz


def _col(ann, name):
    return ann[f"t_{name}"].to_numpy(float) if f"t_{name}" in ann else np.full(len(ann), np.nan)


def _xyz(res: AnalysisResult, rows=None):
    """Geometriesignal (0,5 Hz, vcgsuite 0.2.0), dasselbe wie fuer die Grundlinie D und die VCG-Kennzahlen."""
    t = [r["t_R_peak+"] for r in rows or [] if np.isfinite(r["t_R_peak+"])]
    return geo_xyz(res.signal_between(min(t) - 1.0, max(t) + 1.0) if t else res.signal_between(*res.signal_span))


def _slice(t, xyz, a, b):
    i, j = sample_range(t, a, b)
    return xyz[i:j] if j - i >= 2 else np.empty((0, 3))


def _beat_curves(t, xyz, row) -> dict:
    """Wellensegmente (Name -> (n,3)) und Gesamtausdehnung eines Schlages."""
    out = {}
    for wave, (s_name, e_name) in SEGMENT_EDGES.items():
        a, b = row.get(f"t_{s_name}", np.nan), row.get(f"t_{e_name}", np.nan)
        if np.isfinite(a) and np.isfinite(b) and b > a:
            seg = _slice(t, xyz, a, b)
            if len(seg):
                out[wave] = (seg, np.linspace(a, b, len(seg)) - row.get("t_R_peak+", a))
    return out


def _beat_rows(res, mode, beat_id, window, max_beats):
    ann = res.df_annotations
    if mode == "single":
        r = ann[ann["beat_id"] == beat_id]
        if r.empty:
            raise PlotError(tr("plot.vcg.no_beat", n=beat_id, max=int(ann["beat_id"].max())))
        return [r.iloc[0]]
    lo, hi = window_or_all(res.signal_span, *(window or (None, None)))
    sel = ann[(ann["t_R_peak+"] >= lo) & (ann["t_R_peak+"] <= hi)]
    if sel.empty:
        raise PlotError(tr("plot.vcg.no_beats_in_window"))
    rows = [r for _, r in sel.iterrows()]
    if mode == "overlay" and len(rows) > max_beats:
        rows = [rows[i] for i in np.linspace(0, len(rows) - 1, max_beats).astype(int)]
    return rows


def _median_beat(res, rows) -> dict:
    """Median ueber alle Schlaege, auf die R-Zacke ausgerichtet; Fiducials = Median der Abstaende zur R-Zacke."""
    t, xyz = _xyz(res, rows)
    fs = 1.0 / float(np.median(np.diff(t)))
    grid = np.arange(-0.30, 0.60, 1.0 / fs)
    stack = []
    for r in rows:
        tr_ = r["t_R_peak+"]
        if not np.isfinite(tr_) or tr_ + grid[0] < t[0] or tr_ + grid[-1] > t[-1]:
            continue
        stack.append(np.column_stack([np.interp(tr_ + grid, t, xyz[:, k]) for k in range(3)]))
    if not stack:
        raise PlotError(tr("plot.vcg.no_beats_in_window"))
    med = np.median(np.stack(stack), axis=0)
    off = {}
    cols = {m: np.array([r.get(f"t_{m}", np.nan) - r["t_R_peak+"] for r in rows], float) for m in GT_MARKERS}
    for m, v in cols.items():
        if np.isfinite(v).any():
            off[m] = float(np.nanmedian(v))
    return {"grid": grid, "xyz": med, "off": off, "n": len(stack)}


def _mean_beat_curves(mb) -> dict:
    out = {}
    for wave, (s, e) in SEGMENT_EDGES.items():
        if s in mb["off"] and e in mb["off"] and mb["off"][e] > mb["off"][s]:
            i, j = sample_range(mb["grid"], mb["off"][s], mb["off"][e])
            if j - i >= 2:
                out[wave] = (mb["xyz"][i:j], mb["grid"][i:j])
    return out


def _joined(curves_list, wave):
    xs, ts = [], []
    for c in curves_list:
        if wave in c:
            xs += [c[wave][0], np.full((1, 3), np.nan)]
            ts += [c[wave][1], [np.nan]]
    return (np.vstack(xs), np.concatenate(ts)) if xs else (np.empty((0, 3)), np.array([]))


def _area_vector(seg, t_rel):
    if len(seg) < 3:
        return None
    return np.array([_trapz(seg[:, k], t_rel) for k in range(3)])


def _baseline_single(res, row):
    """Grundlinie D des Schlags (eigene oder aus Nachbarn aufgefuellt); None, wenn es keine gibt."""
    bl = beat_baselines(res)
    b = bl.loc[int(row["beat_id"])]
    return None if b["src"] < 0 else b[["bx", "by", "bz"]].to_numpy(float)


def _baseline_mean(res, rows):
    """Median der Grundlinien D der Schlaege im Fenster; None, wenn keiner eine hat."""
    bl = beat_baselines(res).reindex([int(r["beat_id"]) for r in rows])
    ok = bl[bl["src"] >= 0]
    return None if ok.empty else ok[["bx", "by", "bz"]].median().to_numpy(float)


def _nearest(grid, x) -> int:
    """Naechster Rasterpunkt, bei Gleichstand (bis auf 1 µs) der fruehere."""
    d = np.abs(grid - x)
    return int(np.flatnonzero(d <= d.min() + 1e-6)[0])


def _peak_point(seg):
    return seg[int(np.argmax(np.linalg.norm(seg, axis=1)))]


def _angle_deg(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(np.degrees(np.arccos(np.clip(np.dot(a, b) / (na * nb), -1, 1)))) if na > 0 and nb > 0 else None


def vcg_loop_figure(res: AnalysisResult, theme: Theme, mode: str = "single", beat_id: int = 0, window=None,
                    waves=WAVES, color_by: str = "wave", show_markers: bool = True, projections: bool = False,
                    show_axes: bool = False, camera: str = "persp", max_beats: int = 30, vectors: str = "mean") -> go.Figure:
    if mode not in MODES:
        raise PlotError(f"Unbekannter Modus {mode!r} ({', '.join(MODES)}).")
    if color_by not in COLOR_BY:
        raise PlotError(f"Unbekannte Farbgebung {color_by!r} ({', '.join(COLOR_BY)}).")
    if camera not in CAMERAS:
        raise PlotError(f"Unbekannte Kamera {camera!r} ({', '.join(CAMERAS)}).")
    if vectors not in VECTORS:
        raise PlotError(f"Unbekannter Vektortyp {vectors!r} ({', '.join(VECTORS)}).")
    rows = _beat_rows(res, mode, beat_id, window, max_beats)
    t, xyz = _xyz(res, rows)
    note = ""
    base = None
    if mode == "mean":
        mb = _median_beat(res, rows)
        base = _baseline_mean(res, rows)
        curves = [_mean_beat_curves(mb)]
        note = tr("plot.vcg.mean_note", n=mb["n"])
        marker_pts = {m: (mb["xyz"][_nearest(mb["grid"], o)], MARKER_SEGMENT[m]) for m, o in mb["off"].items()
                      if m in MARKER_SEGMENT and mb["grid"][0] <= o <= mb["grid"][-1]}
    else:
        if mode == "single":
            base = _baseline_single(res, rows[0])
        elif mode == "overlay":
            base = None
        curves = [_beat_curves(t, xyz, r) for r in rows]
        curves = [c for c in curves if c]
        if not curves:
            raise PlotError(tr("plot.vcg.no_annotation"))
        marker_pts = {}
        if show_markers:
            for r in (rows if mode == "single" else rows):
                for m in (GT_MARKERS if mode == "single" else ("R_peak+",)):
                    v = r.get(f"t_{m}", np.nan)
                    if m in MARKER_SEGMENT and np.isfinite(v) and t[0] <= v <= t[-1]:
                        marker_pts.setdefault(m + (f"#{r['beat_id']}" if mode == "overlay" else ""),
                                              (np.array([np.interp(v, t, xyz[:, k]) for k in range(3)]), MARKER_SEGMENT[m]))
        note = tr("plot.vcg.overlay_note", n=len(curves)) if mode == "overlay" else tr("plot.vcg.beat_note", n=int(rows[0]["beat_id"]))

    fig = go.Figure()
    alpha = 0.55 if mode == "overlay" else 1.0
    # Kontext: gesamte Schleife (inkl. Luecken zwischen den Wellen) hellgrau
    allpts = [np.vstack([c[w][0] for w in c]) for c in curves if c]
    ctx = np.vstack(allpts)
    lo, hi = ctx.min(axis=0), ctx.max(axis=0)
    pad = (hi - lo).max() * 0.12 + 1e-9
    lo, hi = lo - pad, hi + pad
    tmin = min((c[w][1].min() for c in curves for w in c), default=0.0)
    tmax = max((c[w][1].max() for c in curves for w in c), default=1.0)
    first_colorbar = True
    for wave in waves:
        pts, tt = _joined(curves, wave)
        if not len(pts):
            continue
        if color_by == "time":
            line = dict(color=tt * 1000, colorscale=theme.colorscale, width=6, cmin=tmin * 1000, cmax=tmax * 1000,
                        colorbar=dict(title=tr("plot.vcg.time_ms"), len=0.6) if first_colorbar else None,
                        showscale=first_colorbar)
            first_colorbar = False
        else:
            line = dict(color=theme.wave_color(wave), width=6 if mode != "overlay" else 3)
        fig.add_trace(go.Scatter3d(x=pts[:, 0], y=pts[:, 1], z=pts[:, 2], mode="lines", line=line, opacity=alpha,
                                   name=tr(f"wave.{wave}"), showlegend=(color_by == "wave"),
                                   hovertemplate=f"{wave}<br>X=%{{x:.3g}} Y=%{{y:.3g}} Z=%{{z:.3g}}<extra></extra>"))
    if show_markers and marker_pts:
        by_wave = {}
        for name, (p, wave) in marker_pts.items():
            by_wave.setdefault(wave, []).append((name.split("#")[0], p))
        for wave, items in by_wave.items():
            if wave not in waves:
                continue
            P = np.array([p for _, p in items])
            fig.add_trace(go.Scatter3d(x=P[:, 0], y=P[:, 1], z=P[:, 2], mode="markers", showlegend=False,
                                       text=[n for n, _ in items], hovertemplate="%{text}<extra></extra>",
                                       marker=dict(size=4 if mode == "overlay" else 6, color=theme.wave_color(wave),
                                                   line=dict(width=1, color=theme.text))))
    if projections:
        walls = ((2, lo[2]), (1, hi[1]), (0, lo[0]))               # XY-Boden, XZ-Rueckwand, YZ-Seitenwand
        for fixed, value in walls:
            for c in curves:
                if not c:
                    continue
                P = np.vstack([c[w][0] for w in waves if w in c]) if any(w in c for w in waves) else None
                if P is None:
                    continue
                Q = P.copy(); Q[:, fixed] = value
                fig.add_trace(go.Scatter3d(x=Q[:, 0], y=Q[:, 1], z=Q[:, 2], mode="lines", showlegend=False, hoverinfo="skip",
                                           line=dict(color=theme.neutral, width=2), opacity=0.5))
    thetas = []
    if show_axes and mode != "overlay":
        c = curves[0]
        kinds = {"peak": ("peak",), "mean_bc": ("mean_bc",), "mean": ("mean",), "peak+mean_bc": ("peak", "mean_bc")}[vectors]
        if base is None:                                   # keine Grundlinie D: nur der Typ "ohne Grundlinie" ist moeglich
            if any(k != "mean" for k in kinds):
                thetas.append(tr("plot.vcg.no_baseline"))
            kinds = tuple(k for k in kinds if k == "mean")
        q_ref = c.get("QRS")
        ref0 = base if base is not None else np.zeros(3)
        length = float(np.linalg.norm(_peak_point(q_ref[0] - ref0))) if q_ref is not None else 1.0   # alle Pfeile gleich lang
        for kind in kinds:
            anchor = np.zeros(3) if kind == "mean" else base
            vec = {}
            for name in ("P", "QRS", "T"):
                if name not in c or name not in waves:
                    continue
                seg, trel = c[name]
                rel = seg - anchor
                vec[name] = rel[int(np.argmax(np.linalg.norm(rel, axis=1)))] if kind == "peak" else \
                    np.array([_trapz(rel[:, k], trel) for k in range(3)])
            for name, v in vec.items():
                n = np.linalg.norm(v)
                if n == 0:
                    continue
                tip = anchor + v / n * length
                fig.add_trace(go.Scatter3d(x=[anchor[0], tip[0]], y=[anchor[1], tip[1]], z=[anchor[2], tip[2]], mode="lines+text",
                                           text=["", tr(f"plot.vcg.vec_{kind}_{name}")],
                                           textposition="top center" if kind == "peak" else "bottom center", showlegend=False,
                                           textfont=dict(color=theme.text, size=11), hoverinfo="skip",
                                           line=dict(color=theme.wave_color(name), width=5 if kind == "peak" else 4,
                                                     dash="solid" if kind == "peak" else "dash")))
            parts = []
            for a, b, lab in (("P", "QRS", "P–QRS"), ("QRS", "T", "QRS–T"), ("P", "T", "P–T")):
                if a in vec and b in vec:
                    ang = _angle_deg(vec[a], vec[b])
                    if ang is not None:
                        parts.append(f"∠{lab} = {ang:.0f}°")
            if parts:
                thetas.append(f"{'  '.join(parts)} ({tr(f'plot.vcg.kind_{kind}')})")
    # Winkel als zweite Zeile (eine Zeile wurde in schmalen Ansichten abgeschnitten); Legende unter der Szene mit eigenem
    # Rand, sonst lag sie auf den unteren Achsenzahlen. Titelrand nur so hoch wie noetig: die Szene braucht jede Zeile.
    title = tr("plot.vcg.title") + "  |  " + note + (("<br><sup>" + "   ".join(thetas) + "</sup>") if thetas else "")
    ax = dict(backgroundcolor=theme.background, gridcolor=theme.grid, zerolinecolor=theme.grid, color=theme.text, showspikes=False)
    fig.update_layout(title=title, height=620, margin=dict(l=0, r=0, t=62 if thetas else 40, b=42),
                      scene=dict(xaxis=dict(title="X", **ax), yaxis=dict(title="Y", **ax), zaxis=dict(title="Z", **ax),
                                 aspectmode="data", camera=CAMERAS[camera]),
                      legend=dict(orientation="h", x=0.0, xanchor="left", y=0.0, yanchor="top"),
                      meta=dict(gui_title=("<sup>" + "   ".join(thetas) + "</sup>") if thetas else ""))   # Winkel bleiben in der GUI
    apply_theme(fig, theme)
    fig.update_layout(scene=dict(bgcolor=theme.background))
    return fig
