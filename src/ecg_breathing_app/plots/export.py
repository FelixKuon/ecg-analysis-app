from __future__ import annotations

from pathlib import Path

import plotly.graph_objects as go

from ._common import PlotError
from .anim import script_for


def to_html(fig: go.Figure, path) -> None:
    """Eigenstaendige HTML-Datei (Plotly-Bibliothek eingebettet, funktioniert offline).

    Animierte Figuren (Herzvektor-Ansichten) bekommen ihr Skript mit; ohne die App erscheinen dann eigene Knoepfe
    (Abspielen, Ansicht zuruecksetzen) in der Seite.
    """
    fig.write_html(str(path), include_plotlyjs=True, full_html=True, post_script=script_for(fig))


def to_png(fig: go.Figure, path, width: int = 1600, height: int | None = None, scale: float = 2.0) -> None:
    """PNG ueber kaleido (braucht Chrome/Chromium). In der verpackten App stattdessen Qt nutzen."""
    try:
        fig.write_image(str(Path(path)), format="png", width=width, height=height, scale=scale)
    except Exception as e:      # kaleido wirft je nach Version unterschiedliche Typen
        raise PlotError(
            "PNG-Export nicht moeglich (kaleido >= 1 und Google Chrome werden benoetigt). "
            f"Alternative: HTML exportieren und im Browser speichern. ({type(e).__name__})"
        ) from e
