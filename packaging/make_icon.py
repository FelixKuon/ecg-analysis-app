"""App-Symbol erzeugen: „Atemfaecher“ -- Herzschleifen aufeinanderfolgender Schlaege, die mit der Atmung kippen.

Die Schleifen entstehen wie in ``tests/synth.py`` aus zeitversetzten Gauss-Anteilen mit eigener Richtung (Q, R, R', S;
T und P je zwei Anteile). Dadurch sind Hin- und Rueckweg verschieden und die Schleife asymmetrisch wie in echt.
Sechs QRS-Schleifen vom gemeinsamen Ursprung, jede ein wenig gedreht; die aelteren duenn und blass, die juengste kraeftig
mit Farbverlauf. Nur die juengste traegt P und T: T zeigt (kleiner QRS-T-Winkel) fast in QRS-Richtung und liegt in der
Schleife, P ist klein am Ursprung -- so waechst der Umriss nicht.

Aufruf:
    python packaging/make_icon.py                          # Standard: --hintergrund nacht --pt ton
    python packaging/make_icon.py --hintergrund blau --pt ton
Ergebnis: src/ecg_breathing_app/assets/icon.png (1024 x 1024). PyInstaller wandelt das PNG beim Bauen in .icns (macOS)
bzw. .ico (Windows) um (braucht Pillow, Extra "build").
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent
MARGIN, SIZE, RADIUS = 100 / 1024, 824 / 1024, 0.185          # macOS-Raster: Flaeche 824/1024, Eckenradius

# Schleifen: (Amplitude, Lage [ms], Breite [ms], Winkel zur Hauptrichtung [Grad]); Zeitbereich je Welle [ms]
QRS = ((0.08, -24, 8, -70), (0.85, -2, 12, -6), (0.75, 14, 12, 42), (0.25, 32, 12, 112))
T = ((0.30, 230, 44, -14), (0.24, 292, 48, 24))
P = ((0.085, -190, 20, -50), (0.07, -150, 20, 10))
SPANS = {"QRS": (-62, 72), "T": (105, 480), "P": (-260, -95)}
N_LOOPS, SPREAD, DIRECTION, EXTENT = 6, 36.0, 48.0, 0.62      # Anzahl, Faecherwinkel, Mittelrichtung, groesste Ausdehnung

# Hintergruende. ghost/hero: Verlauf entlang der Schleife; p/t: (farbig, Ton in Ton)
STYLES = {
    "nacht": dict(bg=("#15427a", "#06142a"), glow=("#2a7de8", 0.45), edge=None, ghost=("#2f62b0", "#5cc8ff", "#2f62b0"),
                  hero=("#3b8cff", "#a8ecff", "#3b8cff"), fill="#5cc8ff", dot="#ffffff",
                  p=("#ff8a4c", "#ffd2b8"), t=("#34d399", "#c5f1ff")),
    "hell": dict(bg=("#ffffff", "#e7edf6"), glow=("#d6e6ff", 0.9), edge="#d2d2d7", ghost=("#9dbde9", "#4f8fe0", "#9dbde9"),
                 hero=("#0a58c2", "#2ea7f7", "#0a58c2"), fill="#2ea7f7", dot="#1d1d1f",
                 p=("#eb6834", "#7fa7dc"), t=("#199e70", "#1f5fb8")),
    "blau": dict(bg=("#3b8eff", "#0b3c9e"), glow=("#8ec5ff", 0.40), edge=None, ghost=("#9fd0ff", "#ffffff", "#9fd0ff"),
                 hero=("#d8f0ff", "#ffffff", "#d8f0ff"), fill="#ffffff", dot="#ffffff",
                 p=("#ffb37f", "#ffffff"), t=("#6ff0bd", "#e6f6ff")),
    "graphit": dict(bg=("#3a3a3e", "#121214"), glow=("#2a6fd6", 0.35), edge=None, ghost=("#2f62b0", "#5cc8ff", "#2f62b0"),
                    hero=("#3b8cff", "#a8ecff", "#3b8cff"), fill="#5cc8ff", dot="#ffffff",
                    p=("#ff8a4c", "#ffd2b8"), t=("#34d399", "#c5f1ff")),
}
PT_MODES = ("farbig", "ton")


def wave(comps, span, direction, n=700):
    """Schleife einer Welle in 2D: Summe der Gauss-Anteile, jeder in seine Richtung (Hauptrichtung + Winkel)."""
    t = np.linspace(*span, n)
    x, y = np.zeros(n), np.zeros(n)
    for a, mu, sg, ang in comps:
        g = a * np.exp(-0.5 * ((t - mu) / sg) ** 2)
        x += g * np.cos(np.radians(direction + ang))
        y += g * np.sin(np.radians(direction + ang))
    return x, y


def _gradient_line(ax, x, y, colors, width, z, profile=None):
    """Deckende Linie mit Farbverlauf (Segmente; nur deckend, sonst zeichnen sich die Segmentenden als Perlen ab)."""
    pts = np.column_stack([x, y]).reshape(-1, 1, 2)
    segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
    s = np.linspace(0, 1, len(segs))
    lc = LineCollection(segs, colors=LinearSegmentedColormap.from_list("c", colors)(s),
                        linewidths=width if profile is None else width * profile(s), capstyle="round", joinstyle="round",
                        zorder=z)
    ax.add_collection(lc)
    return lc


def _background(ax, st):
    shape = FancyBboxPatch((MARGIN, MARGIN), SIZE, SIZE, boxstyle=f"round,pad=0,rounding_size={RADIUS}", fc="none",
                           ec=st["edge"] or "none", lw=3 if st["edge"] else 0, zorder=7)
    ax.add_patch(shape)
    ext = (MARGIN, MARGIN + SIZE, MARGIN, MARGIN + SIZE)
    g = np.linspace(0, 1, 600)[:, None, None]
    grad = np.asarray(to_rgb(st["bg"][0])) * (1 - g) + np.asarray(to_rgb(st["bg"][1])) * g
    ax.imshow(grad, extent=ext, origin="upper", aspect="auto", zorder=0).set_clip_path(shape)
    yy, xx = np.mgrid[0:600, 0:600] / 600.0
    d = np.hypot(MARGIN + xx * SIZE - 0.5, MARGIN + (1 - yy) * SIZE - 0.52)
    light = np.zeros((600, 600, 4))
    light[..., :3] = to_rgb(st["glow"][0])
    light[..., 3] = np.clip(1 - d / 0.55, 0, 1) ** 2 * st["glow"][1]
    ax.imshow(light, extent=ext, origin="upper", aspect="auto", zorder=1).set_clip_path(shape)
    return shape


def render(out: Path, background: str = "nacht", pt: str = "ton") -> Path:
    st = STYLES[background]
    fig = plt.figure(figsize=(10.24, 10.24), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    fig.patch.set_alpha(0)
    shape = _background(ax, st)
    dirs = np.linspace(DIRECTION - SPREAD / 2, DIRECTION + SPREAD / 2, N_LOOPS)
    # Groesse und Lage aus dem Umriss aller Schleifen: groesste Ausdehnung = EXTENT, Umriss mittig
    pts = np.vstack([np.column_stack(wave(QRS, SPANS["QRS"], d)) for d in dirs]
                    + [np.column_stack(wave(c, SPANS[k], dirs[-1])) for c, k in ((T, "T"), (P, "P"))])
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    k = EXTENT / float((hi - lo).max())
    ox, oy = 0.5 - k * (lo[0] + hi[0]) / 2, 0.5 - k * (lo[1] + hi[1]) / 2
    drawn = []
    ghost = LinearSegmentedColormap.from_list("ghost", st["ghost"])(0.5)
    for i, d in enumerate(dirs[:-1]):                              # aeltere Schlaege: duenn, zunehmend deutlicher
        x, y = wave(QRS, SPANS["QRS"], d)
        sc = k * (0.93 + 0.01 * i)
        drawn += ax.plot(ox + sc * x, oy + sc * y, color=ghost, lw=5, alpha=0.22 + 0.11 * i, zorder=3,
                         solid_capstyle="round", solid_joinstyle="round")
    x, y = wave(QRS, SPANS["QRS"], dirs[-1])                        # juengster Schlag
    drawn += ax.fill(ox + k * x, oy + k * y, color=to_rgb(st["fill"]), alpha=0.13, zorder=3, lw=0)
    drawn.append(_gradient_line(ax, ox + k * x, oy + k * y, st["hero"], 21, z=4,
                                profile=lambda s: 0.8 + 0.2 * np.sin(np.pi * s)))
    j = PT_MODES.index(pt)
    for comps, key, width in ((T, "T", 10), (P, "P", 7)):
        x, y = wave(comps, SPANS[key], dirs[-1])
        drawn += ax.plot(ox + k * x, oy + k * y, color=st[key.lower()][j], lw=width, alpha=1.0 if j == 0 else 0.8, zorder=5,
                         solid_capstyle="round", solid_joinstyle="round")
    drawn += ax.plot([ox], [oy], "o", color=st["dot"], ms=14, zorder=6)
    for artist in drawn:
        artist.set_clip_path(shape)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=100, transparent=True)
    plt.close(fig)
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="App-Symbol erzeugen (Atemfaecher)")
    ap.add_argument("--hintergrund", choices=list(STYLES), default="nacht")
    ap.add_argument("--pt", choices=PT_MODES, default="ton", help="P- und T-Schleife Ton in Ton oder farbig")
    ap.add_argument("--out", type=Path, default=ROOT / "src/ecg_breathing_app/assets/icon.png")
    args = ap.parse_args(argv)
    print(render(args.out, args.hintergrund, args.pt))


if __name__ == "__main__":
    main()
