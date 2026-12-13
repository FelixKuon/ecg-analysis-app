"""Design-Tokens der Oberflaeche und das daraus erzeugte Qt-Stylesheet (QSS) -- ohne Qt-Import.

Designsystem siehe ``docs/DESIGN.md``: Weiss als Grundflaeche, eine Akzentfarbe, Systemschrift, matte Flaechen ohne Verlauf,
abgerundete Ecken (Steuerelemente 8 px, Karten 12 px), Haarlinien statt Rahmen. Zwei Token-Saetze: hell und dunkel; welcher
gilt, folgt aus dem Plot-Theme (``tokens_for``), damit Oberflaeche und Plots zusammenpassen.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from . import FONT_STACK, Theme  # noqa: F401  (FONT_STACK hier mit exportiert)


@dataclass(frozen=True)
class UiTokens:
    name: str
    dark: bool
    # Flaechen
    window: str              # Inhaltsflaeche
    sidebar: str             # Seitenleiste, Einstellungsleiste
    card: str                # Kacheln, Gruppen
    raised: str              # Steuerelemente (Buttons, Felder)
    # Text
    text: str
    text_secondary: str
    text_tertiary: str
    # Linien
    separator: str           # Haarlinien
    border: str              # Rand von Steuerelementen
    # Interaktion
    hover: str
    pressed: str
    selected: str            # Auswahl in der Seitenleiste
    accent: str              # Akzent fuer Linien, Fokus, Text (Kontrast >= 4.5:1 auf ``window``)
    accent_fill: str         # Akzent als Flaeche mit ``on_accent``-Text (Kontrast >= 4.5:1)
    accent_hover: str
    accent_pressed: str
    on_accent: str
    focus: str
    segment_track: str       # Hintergrund der Segmented Controls
    # Status (Text, Kontrast >= 4.5:1 auf ``window``)
    warning: str
    success: str
    error: str
    # Form
    radius: int = 8
    radius_card: int = 12
    font_px: int = 13


LIGHT = UiTokens(
    name="hell", dark=False,
    window="#ffffff", sidebar="#f5f5f7", card="#f5f5f7", raised="#ffffff",
    text="#1d1d1f", text_secondary="#6e6e73", text_tertiary="#86868b",
    separator="#e5e5ea", border="#d2d2d7",
    hover="#f0f0f2", pressed="#e5e5ea", selected="#e3e3e8",
    accent="#0071e3", accent_fill="#0071e3", accent_hover="#0068d1", accent_pressed="#0058b0", on_accent="#ffffff",
    focus="#0071e3",
    segment_track="#ebebf0",
    warning="#a05a00", success="#1b7f3b", error="#c4001a",
)

DARK = UiTokens(
    name="dunkel", dark=True,
    window="#0f0f11", sidebar="#17171a", card="#1c1c1f", raised="#232327",
    text="#f5f5f7", text_secondary="#a1a1a6", text_tertiary="#8e8e93",
    separator="#2a2a2e", border="#3a3a3f",
    hover="#2a2a2e", pressed="#333338", selected="#2c2c31",
    accent="#0a84ff", accent_fill="#0a6fd6", accent_hover="#0a64c2", accent_pressed="#0a56a8", on_accent="#ffffff",
    focus="#0a84ff",
    segment_track="#232327",
    warning="#ffb340", success="#30d158", error="#ff6961",
)


def _luminance(hex_color: str) -> float:
    h = hex_color.lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    try:
        r, g, b = (int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))
    except ValueError:
        return 1.0                                     # z. B. rgba(...) -> hell annehmen
    lin = lambda c: c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
    return 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b)


def tokens_for(theme: Theme) -> UiTokens:
    """Dunkle Plotflaeche -> dunkle Oberflaeche (Flaeche = Plotflaeche), sonst hell. Gilt auch fuer eigene Theme-Dateien."""
    if _luminance(theme.paper) < 0.2:
        return replace(DARK, window=theme.paper)
    return LIGHT


def contrast(fg: str, bg: str) -> float:
    """WCAG-Kontrastverhaeltnis zweier Hex-Farben."""
    a, b = _luminance(fg), _luminance(bg)
    hi, lo = max(a, b), min(a, b)
    return (hi + 0.05) / (lo + 0.05)


def qss(t: UiTokens, chevron: str = "", check: str = "") -> str:
    """Qt-Stylesheet fuer die ganze App. ``chevron``/``check``: Pfade zu SVG-Bildern (Combo-Pfeil, Haekchen), optional.

    Rollen ueber ``objectName`` bzw. Properties: ``#sidebar``, ``#pageTitle``, ``#pageSubtitle``, ``#secondary``, ``#warning``,
    ``#card``, ``#kpi``/``#kpiValue``/``#kpiLabel``/``#kpiUnit``, ``#segmented`` (Buttons mit ``segment=first|middle|last``),
    ``QPushButton#primary``, ``QPushButton#plain``, ``QPushButton#disclosure`` (Auf-/Zuklappen).
    """
    r, rc = t.radius, t.radius_card
    arrow = f"image: url({chevron});" if chevron else ""
    tick = f"image: url({check});" if check else ""
    return f"""
* {{ outline: 0; }}
QMainWindow, QWidget#central, QStackedWidget, QStackedWidget > QWidget {{ background: {t.window}; color: {t.text}; }}
QWidget {{ color: {t.text}; selection-background-color: {t.accent_fill}; selection-color: {t.on_accent}; }}
QToolTip {{ background: {t.raised}; color: {t.text}; border: 1px solid {t.border}; border-radius: 6px; padding: 6px 8px; }}

/* Seitenleiste */
QWidget#sidebar {{ background: {t.sidebar}; border-right: 1px solid {t.separator}; }}
QLabel#appName {{ font-size: {t.font_px + 2}px; font-weight: 600; color: {t.text}; padding: 2px 4px; }}
QListWidget#nav {{ background: transparent; border: none; padding: 0; }}
QListWidget#nav::item {{ padding: 7px 10px; margin: 1px 0; border-radius: {r}px; color: {t.text}; }}
QListWidget#nav::item:hover {{ background: {t.hover}; }}
QListWidget#nav::item:selected {{ background: {t.selected}; color: {t.text}; font-weight: 600; }}
QListWidget#nav::item:disabled {{ color: {t.text_secondary}; font-size: {t.font_px - 2}px; font-weight: 600; padding: 14px 10px 4px; }}

/* Kopfzeile und Typografie */
QLabel#pageTitle {{ font-size: {t.font_px + 13}px; font-weight: 700; color: {t.text}; }}
QLabel#pageSubtitle, QLabel#secondary {{ color: {t.text_secondary}; }}
QLabel#warning {{ color: {t.warning}; }}
QLabel#success {{ color: {t.success}; }}
QLabel#error {{ color: {t.error}; }}
QLabel#sectionTitle {{ font-weight: 600; color: {t.text}; }}
QLabel#card {{ background: {t.card}; border-radius: {rc}px; padding: 16px; color: {t.text}; }}

/* Kennwert-Kacheln */
QFrame#kpi {{ background: {t.card}; border-radius: {rc}px; border: 1px solid transparent; }}
QFrame#kpi:focus {{ border: 1px solid {t.accent}; }}
QLabel#kpiLabel {{ color: {t.text_secondary}; font-size: {t.font_px - 1}px; }}
QLabel#kpiValue {{ color: {t.text}; font-size: {t.font_px + 11}px; font-weight: 600; }}
QLabel#kpiUnit {{ color: {t.text_secondary}; font-size: {t.font_px - 1}px; }}
QFrame#windowBar {{ background: transparent; border-bottom: 1px solid {t.separator}; }}

/* Buttons: matt, ohne Verlauf, abgerundet */
QPushButton, QToolButton {{ background: {t.raised}; color: {t.text}; border: 1px solid {t.border}; border-radius: {r}px;
    padding: 5px 14px; min-height: 20px; }}
QPushButton:hover, QToolButton:hover {{ background: {t.hover}; }}
QPushButton:pressed, QToolButton:pressed, QToolButton:checked {{ background: {t.pressed}; }}
QPushButton:focus, QToolButton:focus {{ border: 1px solid {t.focus}; }}
QPushButton:disabled, QToolButton:disabled {{ color: {t.text_tertiary}; background: {t.window}; border-color: {t.separator}; }}
QPushButton#primary {{ background: {t.accent_fill}; color: {t.on_accent}; border: 1px solid {t.accent_fill}; font-weight: 600; }}
QPushButton#primary:hover {{ background: {t.accent_hover}; border-color: {t.accent_hover}; }}
QPushButton#primary:pressed {{ background: {t.accent_pressed}; border-color: {t.accent_pressed}; }}
QPushButton#primary:disabled {{ background: {t.separator}; border-color: {t.separator}; color: {t.text_tertiary}; }}
QPushButton#plain {{ background: transparent; border: 1px solid transparent; color: {t.accent}; }}
QPushButton#plain:hover {{ background: {t.hover}; }}
QPushButton#plain:checked {{ background: {t.selected}; color: {t.text}; }}
QPushButton#disclosure {{ background: transparent; border: 1px solid transparent; color: {t.accent}; padding: 3px 6px;
    text-align: left; }}
QPushButton#disclosure:hover {{ background: {t.hover}; }}
QPushButton#disclosure:checked {{ background: transparent; color: {t.accent}; }}
QPushButton#disclosure:checked:hover {{ background: {t.hover}; }}

/* Segmented Control */
QWidget#segmented {{ background: {t.segment_track}; border-radius: {r}px; }}
QWidget#segmented QPushButton {{ background: transparent; border: 1px solid transparent; border-radius: {r - 2}px;
    padding: 4px 14px; margin: 2px; color: {t.text}; }}
QWidget#segmented QPushButton:hover {{ background: {t.hover}; }}
QWidget#segmented QPushButton:checked {{ background: {t.raised}; border: 1px solid {t.border}; font-weight: 600; }}

/* Eingabefelder */
QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit {{ background: {t.raised}; color: {t.text}; border: 1px solid {t.border};
    border-radius: {r - 2}px; padding: 3px 8px; min-height: 20px; }}
QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover {{ border-color: {t.text_tertiary}; }}
QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QLineEdit:focus {{ border: 1px solid {t.focus}; }}
QComboBox:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled {{ color: {t.text_tertiary}; background: {t.window};
    border-color: {t.separator}; }}
QComboBox::drop-down {{ border: none; width: 22px; }}
QComboBox::down-arrow {{ {arrow} width: 10px; height: 10px; }}
QComboBox QAbstractItemView {{ background: {t.raised}; color: {t.text}; border: 1px solid {t.border}; border-radius: {r - 2}px;
    padding: 4px; selection-background-color: {t.accent_fill}; selection-color: {t.on_accent}; outline: 0; }}
QSpinBox::up-button, QDoubleSpinBox::up-button, QSpinBox::down-button, QDoubleSpinBox::down-button {{ width: 16px;
    border: none; background: transparent; }}
QCheckBox {{ spacing: 8px; color: {t.text}; }}
QCheckBox::indicator {{ width: 16px; height: 16px; border-radius: 4px; border: 1px solid {t.border}; background: {t.raised}; }}
QCheckBox::indicator:hover {{ border-color: {t.text_tertiary}; }}
QCheckBox::indicator:checked {{ background: {t.accent}; border-color: {t.accent}; {tick} }}
QCheckBox::indicator:disabled {{ background: {t.window}; border-color: {t.separator}; }}
QCheckBox:disabled {{ color: {t.text_tertiary}; }}

/* Schieberegler */
QSlider::groove:horizontal {{ height: 4px; background: {t.separator}; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {t.accent}; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: {t.raised}; border: 1px solid {t.border}; width: 16px; height: 16px;
    margin: -7px 0; border-radius: 8px; }}
QSlider::handle:horizontal:hover {{ border-color: {t.text_tertiary}; }}

/* Gruppen in der Einstellungsleiste */
QScrollArea#inspector, QScrollArea#inspector > QWidget > QWidget {{ background: {t.sidebar}; border: none; }}
QWidget#inspectorPane {{ background: {t.sidebar}; border-left: 1px solid {t.separator}; }}
QGroupBox {{ background: {t.raised}; border: 1px solid {t.separator}; border-radius: {rc - 2}px; margin-top: 26px;
    padding: 10px 10px 8px 10px; }}
QGroupBox::title {{ subcontrol-origin: margin; subcontrol-position: top left; left: 4px; top: 4px; padding: 0 2px;
    color: {t.text_secondary}; font-weight: 600; }}

/* Tabellen */
QTableWidget, QTableView {{ background: {t.window}; alternate-background-color: {t.card}; color: {t.text};
    border: 1px solid {t.separator}; border-radius: {r}px; gridline-color: {t.separator}; }}
QTableWidget::item, QTableView::item {{ padding: 3px 6px; }}
QTableWidget::item:selected, QTableView::item:selected {{ background: {t.selected}; color: {t.text}; }}
QHeaderView::section {{ background: {t.window}; color: {t.text_secondary}; border: none; border-bottom: 1px solid {t.separator};
    padding: 6px 6px; font-weight: 600; }}
QTableCornerButton::section {{ background: {t.window}; border: none; }}

/* Trenner, Bildlauf, Statuszeile, Menues */
QSplitter::handle {{ background: {t.window}; }}
QSplitter::handle:horizontal {{ width: 6px; }}
QSplitter::handle:vertical {{ height: 6px; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: {t.border}; border-radius: 3px; min-height: 30px; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 2px; }}
QScrollBar::handle:horizontal {{ background: {t.border}; border-radius: 3px; min-width: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}
QStatusBar {{ background: {t.window}; color: {t.text_secondary}; border-top: 1px solid {t.separator}; }}
QStatusBar QLabel {{ color: {t.text_secondary}; }}
QProgressBar {{ background: {t.separator}; border: none; border-radius: 3px; max-height: 6px; text-align: center; color: transparent; }}
QProgressBar::chunk {{ background: {t.accent}; border-radius: 3px; }}
QMenuBar {{ background: {t.window}; color: {t.text}; }}
QMenuBar::item:selected {{ background: {t.hover}; border-radius: 4px; }}
QMenu {{ background: {t.raised}; color: {t.text}; border: 1px solid {t.border}; border-radius: {r}px; padding: 4px; }}
QMenu::item {{ padding: 5px 18px; border-radius: 5px; }}
QMenu::item:selected {{ background: {t.accent_fill}; color: {t.on_accent}; }}
QMessageBox, QDialog {{ background: {t.window}; }}
"""
