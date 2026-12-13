import json

import pytest

from ecg_breathing_app.core.settings import Settings
from ecg_breathing_app.themes import (BUILTIN, Theme, ThemeError, apply_theme, load_theme, resolve_theme, save_theme,
                                      theme_from_dict)


def test_builtin_set():
    assert set(BUILTIN) == {"standard", "klassisch", "dunkel", "farbenblind", "druck"}


def test_wave_and_channel_colors_distinct_in_each_theme():
    for t in BUILTIN.values():
        waves = {t.wave_color(w) for w in ("P", "QRS", "T", "PQ", "ST")}
        chans = {t.channel_color(c) for c in ("RR_derived", "Rpeak_r", "Rpeak_ca")}
        assert len(waves) == 5 and len(chans) == 3, t.name


def test_colorblind_avoids_red_green_pairs():
    t = BUILTIN["farbenblind"]
    assert t.colorscale == "Cividis"
    assert t.wave_color("QRS") == "#D55E00" and t.wave_color("T") == "#009E73"     # Okabe-Ito


def test_print_theme_uses_dashes():
    t = BUILTIN["druck"]
    assert t.use_dashes and {t.channel_dash(c) for c in ("RR_derived", "Rpeak_r", "Rpeak_ca")} == {"solid", "dash", "dot"}
    assert BUILTIN["standard"].channel_dash("Rpeak_r") == "solid"


def test_custom_theme_overrides_base(tmp_path):
    p = tmp_path / "mein.json"
    p.write_text(json.dumps({"base": "dunkel", "ridge": "#ff00ff", "colorscale": "Viridis"}))
    t = load_theme(p)
    assert t.ridge == "#ff00ff" and t.colorscale == "Viridis" and t.paper == BUILTIN["dunkel"].paper and t.name == "mein"


def test_save_load_roundtrip(tmp_path):
    save_theme(BUILTIN["farbenblind"], tmp_path / "t.json")
    t = load_theme(tmp_path / "t.json")
    assert {k: v for k, v in t.to_dict().items() if k != "name"} == {k: v for k, v in BUILTIN["farbenblind"].to_dict().items() if k != "name"}


@pytest.mark.parametrize("d, msg", [
    ({"ridge": "keinefarbe"}, "ungueltige Farbe"),
    ({"colorscale": "gibtsnicht"}, "Farbskala"),
    ({"ridg": "#fff"}, "Unbekannte Theme-Felder"),
    ({"base": "x"}, "Basis-Theme"),
])
def test_invalid_theme(d, msg):
    with pytest.raises(ThemeError, match=msg):
        theme_from_dict(d)


def test_load_errors(tmp_path):
    with pytest.raises(ThemeError, match="nicht gefunden"):
        load_theme(tmp_path / "nix.json")
    (tmp_path / "k.json").write_text("{kaputt")
    with pytest.raises(ThemeError, match="JSON"):
        load_theme(tmp_path / "k.json")
    (tmp_path / "l.json").write_text("[1,2]")
    with pytest.raises(ThemeError, match="Objekt"):
        load_theme(tmp_path / "l.json")


def test_resolve_theme(tmp_path):
    assert resolve_theme("dunkel") is BUILTIN["dunkel"]
    assert resolve_theme(BUILTIN["druck"]) is BUILTIN["druck"]
    with pytest.raises(ThemeError):
        resolve_theme("unbekannt")


def test_apply_theme_sets_layout():
    import plotly.graph_objects as go
    fig = apply_theme(go.Figure(go.Scatter(x=[1], y=[1])), BUILTIN["dunkel"])
    assert fig.layout.paper_bgcolor == "#0f0f11" and fig.layout.xaxis.gridcolor == "#26262c"


def test_settings_theme_field(tmp_path):
    s = Settings(); s.theme = "farbenblind"
    s.save(tmp_path / "p.json")
    assert Settings.load_file(tmp_path / "p.json").theme == "farbenblind"
    with pytest.raises(ValueError):
        Settings.from_dict({"theme": ""})


def test_series_palettes_are_distinct_and_validated():
    for t in BUILTIN.values():
        assert len(t.series) >= 8 and len(set(t.series)) == len(t.series), t.name
        assert t.series_color(0) != t.series_color(1) and t.series_color(len(t.series)) == t.series_color(0)
    assert BUILTIN["druck"].series_dash(0) != BUILTIN["druck"].series_dash(1)             # Druck: zusaetzlich Linienmuster
    assert BUILTIN["standard"].series_dash(1) == "solid"


def test_custom_series_roundtrip_and_validation(tmp_path):
    t = theme_from_dict({"series": ["#111111", "#222222", "#333333"]})
    assert t.series == ("#111111", "#222222", "#333333")
    save_theme(t, tmp_path / "s.json")
    assert load_theme(tmp_path / "s.json").series == t.series
    for bad in (["#111111"], ["#111111", "keinefarbe"]):
        with pytest.raises(ThemeError, match="series"):
            theme_from_dict({"series": bad})


# ── Design (docs/DESIGN.md) ───────────────────────────────────────────────

def test_classic_keeps_previous_standard_look():
    from ecg_breathing_app.themes import Theme
    c = BUILTIN["klassisch"]
    assert {k: v for k, v in c.to_dict().items() if k != "name"} == {k: v for k, v in Theme(name="x").to_dict().items() if k != "name"}
    assert c.colorscale == "Jet" and c.font_family == "Arial"


def test_new_standard_is_white_with_system_font_and_single_hue_scalogram():
    from ecg_breathing_app.themes import FONT_STACK
    t = BUILTIN["standard"]
    assert t.paper == t.background == "#ffffff" and t.font_family == FONT_STACK
    assert "-apple-system" in FONT_STACK and "Segoe UI Variable" in FONT_STACK
    assert t.colorscale == "Blues"                                   # sequenziell, kein Regenbogen
    assert (t.ch_rr, t.ch_rpeak_r, t.ch_rpeak_ca) == ("#2a78d6", "#199e70", "#eb6834")


def test_ui_tokens_follow_theme_and_meet_contrast():
    from ecg_breathing_app.themes.ui import DARK, LIGHT, contrast, tokens_for
    assert tokens_for(BUILTIN["standard"]) is LIGHT and tokens_for(BUILTIN["druck"]) is LIGHT
    d = tokens_for(BUILTIN["dunkel"])
    assert d.dark and d.window == BUILTIN["dunkel"].paper
    for t in (LIGHT, DARK):
        for role in ("text", "text_secondary", "warning", "success", "error", "accent"):
            assert contrast(getattr(t, role), t.window) >= 4.5, (t.name, role)
        assert contrast(t.text_secondary, t.sidebar) >= 4.5 and contrast(t.text_secondary, t.card) >= 4.5
        for fill in ("accent_fill", "accent_hover", "accent_pressed"):
            assert contrast(t.on_accent, getattr(t, fill)) >= 4.5, (t.name, fill)


def test_qss_uses_tokens_and_rounded_matte_controls():
    from ecg_breathing_app.themes.ui import LIGHT, qss
    css = qss(LIGHT, chevron="/x/chevron.svg")
    assert LIGHT.accent_fill in css and LIGHT.sidebar in css and "url(/x/chevron.svg)" in css
    assert "border-radius: 8px" in css and "gradient" not in css         # matt, ohne Verlauf
    assert css.count("{") == css.count("}")
