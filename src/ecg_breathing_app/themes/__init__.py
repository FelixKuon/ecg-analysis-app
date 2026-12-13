"""Farbschemata. Ein Theme legt *alle* Farben fest, die Plots verwenden.

Eingebaut: ``standard`` (hell, ruhig, Designsystem in ``docs/DESIGN.md``: Weiss, Systemschrift, Haarlinien, geprueft
farbfehlsichtigen-taugliche Kanal- und Wellenfarben, einfarbiges Scalogramm), ``klassisch`` (Farben des bisherigen Dashboards,
Jet-Scalogramm), ``dunkel``, ``farbenblind`` (Okabe-Ito + Cividis, ohne Rot/Gruen-Abhaengigkeit), ``druck`` (hell,
Graustufen-tauglich, Kanaele zusaetzlich ueber Linienmuster). Eigene Schemata: JSON mit optionalem ``"base"`` (Name eines
eingebauten Themes) und beliebig vielen der Felder unten; alles andere kommt aus ``base``. Die Oberflaeche (Qt) folgt dem
Theme ueber ``themes.ui.tokens_for`` (hell/dunkel).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

import plotly.colors as pc
import plotly.graph_objects as go


# Systemschrift je Plattform: SF Pro (macOS, ueber -apple-system), Segoe UI Variable (Windows 11), sonst Segoe UI / system-ui.
FONT_STACK = ('-apple-system, BlinkMacSystemFont, "SF Pro Text", "Segoe UI Variable Text", "Segoe UI", '
              'system-ui, "Helvetica Neue", Arial, sans-serif')


class ThemeError(Exception):
    """Unbekanntes/ungueltiges Theme. Meldung ist fuer Anwender gedacht."""


@dataclass(frozen=True)
class Theme:
    name: str
    # Flaechen und Text
    paper: str = "#ffffff"
    background: str = "#ffffff"
    text: str = "#222222"
    grid: str = "#e6e6e6"
    font_family: str = "Arial"
    # Akzente
    primary: str = "#2596be"          # Tachogramm im Analysefenster, Poincare-Punkte
    neutral: str = "#c8c8c8"          # Gesamtsignal im Hintergrund
    window_fill: str = "rgba(37,150,190,0.10)"
    window_line: str = "#2596be"
    # Kanaele
    ch_rr: str = "#00cc96"
    ch_rpeak_r: str = "#ab63fa"
    ch_rpeak_ca: str = "#e07030"
    # Scalogramm
    colorscale: str = "Jet"
    ridge: str = "#00ff88"
    scalo_text: str = "#ffffff"       # Beschriftung auf dem Scalogramm
    # Overlays
    protocol: str = "#555555"         # Soll-Atemprotokoll
    kubios: str = "#000000"
    artifact: str = "#d62728"
    # Wellen im annotierten Signal
    wave_p: str = "#1f77b4"
    wave_qrs: str = "#d62728"
    wave_t: str = "#2ca02c"
    wave_pq: str = "#a86fdf"
    wave_st: str = "#ff7f0e"
    # HRV-Baender (PSD)
    band_vlf: str = "rgba(180,180,255,0.35)"
    band_lf: str = "rgba(255,200,100,0.35)"
    band_hf: str = "rgba(100,220,180,0.35)"
    band_resp: str = "rgba(0,204,102,0.25)"
    # ANS-Balance
    pns: str = "#45CDFF"
    sns: str = "#FF8E43"
    # Herzvektor-Ansichten: Anstieg/Abfall des Heartmovement (komplexer Zeiger), Zeit-Farbskala (Kugel)
    rise: str = "#2ca02c"
    fall: str = "#d62728"
    seq_scale: str = "Viridis"
    use_dashes: bool = False          # Kanaele/Serien zusaetzlich ueber Linienmuster unterscheiden (Druck)
    # Farben fuer beliebig viele gleichzeitig gezeigte Parameter (VCG-Zeitverlauf); stabil je Parameter
    series: tuple = ("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#17becf")

    def channel_color(self, channel: str) -> str:
        # QRS_amp (Einkanal) wie Rpeak_r: beide sind die mechanische Amplituden-EDR und kommen nie zusammen vor
        return {"RR_derived": self.ch_rr, "Rpeak_r": self.ch_rpeak_r, "Rpeak_ca": self.ch_rpeak_ca,
                "QRS_amp": self.ch_rpeak_r}[channel]

    def channel_dash(self, channel: str) -> str:
        if not self.use_dashes:
            return "solid"
        return {"RR_derived": "solid", "Rpeak_r": "dash", "Rpeak_ca": "dot", "QRS_amp": "dash"}[channel]

    def series_color(self, i: int) -> str:
        return self.series[i % len(self.series)]

    def series_dash(self, i: int) -> str:
        return ("solid", "dash", "dot", "dashdot")[(i // len(self.series)) % 4 if not self.use_dashes else i % 4]

    def wave_color(self, wave: str) -> str:
        return {"P": self.wave_p, "QRS": self.wave_qrs, "T": self.wave_t, "PQ": self.wave_pq, "ST": self.wave_st}[wave]

    def to_dict(self) -> dict:
        return asdict(self)


_COLOR_FIELDS = {f.name for f in fields(Theme)} - {"name", "font_family", "colorscale", "seq_scale", "use_dashes", "series"}

CLASSIC = Theme(name="klassisch")                  # bisheriges Standard-Theme, unveraendert

# Neues Standard-Theme (docs/DESIGN.md). Kanal-, Wellen- und Serienfarben mit dem dataviz-Validator geprueft (Farbfehlsicht,
# Normalsicht, Kontrast auf Weiss): RR blau, |R| (Rpeak_r) gruen, Heartmovement (Rpeak_ca) orange wie in unseren Abbildungen;
# P/QRS/T orange/blau/gruen bestehen auch alle Paare gleichzeitig (3D-Schleife); PQ/ST sind Strecken und bleiben neutral grau.
STANDARD = replace(
    CLASSIC, name="standard", paper="#ffffff", background="#ffffff", text="#1d1d1f", grid="#ececf0", font_family=FONT_STACK,
    primary="#0071e3", neutral="#c7c7cc", window_fill="rgba(0,113,227,0.07)", window_line="#0071e3",
    ch_rr="#2a78d6", ch_rpeak_r="#199e70", ch_rpeak_ca="#eb6834",
    colorscale="Blues", ridge="#eb6834", scalo_text="#3a3a3c",
    protocol="#3a3a3c", kubios="#1d1d1f", artifact="#d03b3b",
    wave_p="#eb6834", wave_qrs="#2a78d6", wave_t="#199e70", wave_pq="#a1a1a6", wave_st="#7c7c80",
    band_vlf="rgba(98,80,214,0.10)", band_lf="rgba(237,161,0,0.14)", band_hf="rgba(25,158,112,0.13)",
    band_resp="rgba(235,104,52,0.16)", pns="#2a78d6", sns="#eb6834",
    rise="#199e70", fall="#eb6834", seq_scale="Viridis",
    series=("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"),
)

DARK = replace(
    CLASSIC, name="dunkel", font_family=FONT_STACK, paper="#0f0f11", background="#0f0f11", text="#e2e2e6", grid="#26262c",
    neutral="#4a4a55", colorscale="Turbo", window_fill="rgba(37,150,190,0.18)",
    protocol="#cfcfd6", kubios="#ffffff", scalo_text="#ffffff",
    series=("#4fa3ff", "#ffa94d", "#5fd068", "#ff6b6b", "#b794f6", "#c8956d", "#f783c5", "#3dd6e0"),
)

OKABE_ITO = dict(blue="#0072B2", vermillion="#D55E00", green="#009E73", orange="#E69F00",
                 sky="#56B4E9", yellow="#F0E442", purple="#CC79A7")
COLORBLIND = replace(
    CLASSIC, name="farbenblind", font_family=FONT_STACK, primary=OKABE_ITO["blue"], window_fill="rgba(0,114,178,0.12)",
    window_line=OKABE_ITO["blue"], ch_rr=OKABE_ITO["green"], ch_rpeak_r=OKABE_ITO["blue"],
    ch_rpeak_ca=OKABE_ITO["orange"], colorscale="Cividis", ridge=OKABE_ITO["purple"],
    artifact=OKABE_ITO["vermillion"], wave_p=OKABE_ITO["blue"], wave_qrs=OKABE_ITO["vermillion"],
    wave_t=OKABE_ITO["green"], wave_pq=OKABE_ITO["purple"], wave_st=OKABE_ITO["orange"],
    band_vlf="rgba(86,180,233,0.30)", band_lf="rgba(230,159,0,0.30)", band_hf="rgba(0,158,115,0.30)",
    band_resp="rgba(204,121,167,0.30)", pns=OKABE_ITO["sky"], sns=OKABE_ITO["orange"],
    rise=OKABE_ITO["green"], fall=OKABE_ITO["vermillion"], seq_scale="Cividis",
    series=(OKABE_ITO["blue"], OKABE_ITO["orange"], OKABE_ITO["green"], OKABE_ITO["vermillion"], OKABE_ITO["purple"],
            OKABE_ITO["sky"], "#7a7a00", "#000000"),
)

PRINT = replace(
    CLASSIC, name="druck", font_family=FONT_STACK, primary="#000000", neutral="#cccccc", window_fill="rgba(0,0,0,0.06)",
    window_line="#000000", ch_rr="#000000", ch_rpeak_r="#555555", ch_rpeak_ca="#999999",
    colorscale="Greys", ridge="#e60000", scalo_text="#000000", protocol="#000000", kubios="#000000",
    artifact="#e60000", wave_p="#444444", wave_qrs="#000000", wave_t="#777777", wave_pq="#aaaaaa",
    wave_st="#222222", band_vlf="rgba(120,120,120,0.25)", band_lf="rgba(80,80,80,0.30)",
    band_hf="rgba(160,160,160,0.35)", band_resp="rgba(0,0,0,0.20)", pns="#888888", sns="#333333",
    rise="#000000", fall="#999999", seq_scale="Greys",
    use_dashes=True, series=("#000000", "#444444", "#777777", "#222222", "#999999", "#333333", "#666666", "#aaaaaa"),
)

BUILTIN = {t.name: t for t in (STANDARD, CLASSIC, DARK, COLORBLIND, PRINT)}


def _validate(t: Theme) -> Theme:
    for name in _COLOR_FIELDS:
        v = getattr(t, name)
        try:
            pc.validate_colors(v)
        except Exception as e:
            raise ThemeError(f"Theme '{t.name}': ungueltige Farbe fuer '{name}': {v!r}") from e
    if not isinstance(t.series, (tuple, list)) or len(t.series) < 2:
        raise ThemeError(f"Theme '{t.name}': 'series' braucht mindestens 2 Farben.")
    for c in t.series:
        try:
            pc.validate_colors(c)
        except Exception as e:
            raise ThemeError(f"Theme '{t.name}': ungueltige Farbe in 'series': {c!r}") from e
    for scale in (t.colorscale, t.seq_scale):
        if str(scale).lower() not in pc.named_colorscales():
            raise ThemeError(f"Theme '{t.name}': unbekannte Farbskala {scale!r} "
                             f"(z. B. {', '.join(sorted(pc.named_colorscales())[:6])}, ...)")
    return t


for _t in BUILTIN.values():
    _validate(_t)


def theme_from_dict(d: dict) -> Theme:
    d = dict(d)
    base_name = d.pop("base", "standard")
    if base_name not in BUILTIN:
        raise ThemeError(f"Unbekanntes Basis-Theme {base_name!r} (verfuegbar: {', '.join(BUILTIN)}).")
    unknown = set(d) - {f.name for f in fields(Theme)}
    if unknown:
        raise ThemeError(f"Unbekannte Theme-Felder: {', '.join(sorted(unknown))}.")
    d.setdefault("name", "eigenes")
    if "series" in d:
        d["series"] = tuple(d["series"])
    return _validate(replace(BUILTIN[base_name], **d))


def load_theme(path) -> Theme:
    p = Path(path)
    if not p.is_file():
        raise ThemeError(f"Theme-Datei nicht gefunden: {p}")
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        raise ThemeError(f"Theme-Datei ist kein gueltiges JSON: {e}") from e
    if not isinstance(data, dict):
        raise ThemeError("Theme-Datei muss ein JSON-Objekt enthalten.")
    data.setdefault("name", p.stem)
    return theme_from_dict(data)


def save_theme(theme: Theme, path) -> None:
    Path(path).write_text(json.dumps(theme.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")


def resolve_theme(name_or_path) -> Theme:
    """Eingebauter Name (``standard``, ...) oder Pfad zu einer Theme-JSON."""
    if isinstance(name_or_path, Theme):
        return name_or_path
    if str(name_or_path) in BUILTIN:
        return BUILTIN[str(name_or_path)]
    return load_theme(name_or_path)


def apply_theme(fig: go.Figure, theme: Theme) -> go.Figure:
    """Hintergrund, Schrift, Gitter und Legende nach Theme setzen (ueberschreibt Voreinstellungen)."""
    fig.update_layout(
        paper_bgcolor=theme.paper, plot_bgcolor=theme.background,
        font=dict(family=theme.font_family, color=theme.text),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=theme.text)),
        title=dict(font=dict(color=theme.text)),
    )
    fig.update_xaxes(gridcolor=theme.grid, zerolinecolor=theme.grid, linecolor=theme.grid, color=theme.text)
    fig.update_yaxes(gridcolor=theme.grid, zerolinecolor=theme.grid, linecolor=theme.grid, color=theme.text)
    return fig
