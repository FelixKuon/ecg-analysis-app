"""Design der Oberflaeche anwenden: Systemschrift, Palette und Stylesheet aus ``themes.ui`` (Designsystem: docs/DESIGN.md).

Plattform: macOS nutzt die Systemschrift (SF Pro), Windows „Segoe UI Variable“ (Windows 11) bzw. „Segoe UI“, sonst die
Qt-Voreinstellung. Grundstil ist ``Fusion`` -- auf allen Plattformen gleich und vollstaendig per QSS gestaltbar.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

from PySide6.QtGui import QColor, QFont, QFontDatabase, QPalette
from PySide6.QtWidgets import QApplication

from ..themes import Theme
from ..themes.ui import UiTokens, qss, tokens_for

_ICON_DIR = Path(tempfile.mkdtemp(prefix="ecgapp_ui_"))

_CHEVRON = ("<svg xmlns='http://www.w3.org/2000/svg' width='10' height='10' viewBox='0 0 10 10'>"
            "<path d='M2 3.5 L5 6.5 L8 3.5' fill='none' stroke='{c}' stroke-width='1.6' stroke-linecap='round' "
            "stroke-linejoin='round'/></svg>")
_CHECK = ("<svg xmlns='http://www.w3.org/2000/svg' width='16' height='16' viewBox='0 0 16 16'>"
          "<path d='M4 8.2 L6.8 11 L12 5.2' fill='none' stroke='{c}' stroke-width='2' stroke-linecap='round' "
          "stroke-linejoin='round'/></svg>")


def system_font(point_size: float | None = None) -> QFont:
    """Systemschrift der Plattform (SF Pro auf macOS, Segoe UI Variable/Segoe UI auf Windows)."""
    if sys.platform == "win32":
        families = set(QFontDatabase.families())
        name = next((f for f in ("Segoe UI Variable Text", "Segoe UI Variable", "Segoe UI") if f in families), None)
        f = QFont(name) if name else QFontDatabase.systemFont(QFontDatabase.GeneralFont)
        f.setPointSizeF(point_size or 9.75)              # 13 px bei 96 dpi
    else:
        f = QFontDatabase.systemFont(QFontDatabase.GeneralFont)   # macOS: SF Pro (.AppleSystemUIFont)
        if point_size:
            f.setPointSizeF(point_size)
    f.setStyleStrategy(QFont.PreferAntialias)
    return f


def _icon(name: str, template: str, color: str) -> str:
    p = _ICON_DIR / f"{name}_{color.lstrip('#')}.svg"
    if not p.exists():
        p.write_text(template.format(c=color), encoding="utf-8")
    return p.as_posix()                                 # QSS braucht Schraegstriche, auch unter Windows


def palette(t: UiTokens) -> QPalette:
    """Palette fuer alles, was das Stylesheet nicht erfasst (Dialoge, Kontextmenues, Standardsymbole)."""
    p = QPalette()
    c = QColor
    for role, col in ((QPalette.Window, t.window), (QPalette.WindowText, t.text), (QPalette.Base, t.raised),
                      (QPalette.AlternateBase, t.card), (QPalette.Text, t.text), (QPalette.Button, t.raised),
                      (QPalette.ButtonText, t.text), (QPalette.ToolTipBase, t.raised), (QPalette.ToolTipText, t.text),
                      (QPalette.Highlight, t.accent_fill), (QPalette.HighlightedText, t.on_accent), (QPalette.Link, t.accent),
                      (QPalette.PlaceholderText, t.text_tertiary), (QPalette.Mid, t.border), (QPalette.Midlight, t.separator),
                      (QPalette.Dark, t.border), (QPalette.Light, t.raised), (QPalette.Shadow, t.border)):
        p.setColor(role, c(col))
    for role in (QPalette.WindowText, QPalette.Text, QPalette.ButtonText):
        p.setColor(QPalette.Disabled, role, c(t.text_tertiary))
    return p


def apply_style(app: QApplication, theme: Theme) -> UiTokens:
    """Stil, Schrift, Palette und Stylesheet fuer ``theme`` setzen; liefert die verwendeten Tokens."""
    t = tokens_for(theme)
    if app.property("ui_base_style") != "fusion":       # mit Stylesheet meldet app.style() einen Proxy ohne Namen
        app.setStyle("Fusion")
        app.setProperty("ui_base_style", "fusion")
    app.setFont(system_font())
    app.setPalette(palette(t))
    app.setStyleSheet(qss(t, chevron=_icon("chevron", _CHEVRON, t.text_secondary), check=_icon("check", _CHECK, t.on_accent)))
    app.setProperty("ui_tokens", t.name)
    return t
