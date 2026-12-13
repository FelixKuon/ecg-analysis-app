"""Kennwerte kopieren: Rechtsklick „Wert kopieren“ / „Mit Bezeichnung kopieren“, ⌘C (Strg+C) auf einem gewaehlten Wert.

Was ⌘C kopiert, ist einstellbar (Untermenue im Rechtsklick, gemerkt in den App-Einstellungen): nur den Wert
(Voreinstellung), Wert und Einheit, Bezeichnung mit Wert und Einheit oder eine Tabellenzeile (Tabulatoren: in Excel und
Numbers drei Spalten). Mehrere gewaehlte Zeilen kommen zeilenweise. Optional mit Dezimalkomma (Voreinstellung nach der
Systemsprache), damit eine deutsche Tabellenkalkulation „22,4“ als Zahl liest statt als Datum. Kopiert wird der Wert
so, wie er angezeigt wird (gerundet).
"""

from __future__ import annotations

import re
from typing import Callable, Optional, Sequence

from PySide6.QtCore import QEvent, QLocale, QObject
from PySide6.QtGui import QActionGroup, QGuiApplication, QKeySequence
from PySide6.QtWidgets import QAbstractItemView, QMenu

from ..i18n import tr
from .widgets import app_settings

FORMATS = ("value", "value_unit", "label", "tabs")
DEFAULT_FORMAT = "value"
_NUMBER = re.compile(r"[+\-−]?\d+(\.\d+)?([eE][+\-]?\d+)?")

Row = tuple                 # (Bezeichnung, Wert als angezeigter Text, Einheit)


# ── Einstellungen ─────────────────────────────────────────────────────────

def copy_format() -> str:
    v = app_settings().value("copy/format")
    return v if v in FORMATS else DEFAULT_FORMAT


def set_copy_format(fmt: str) -> None:
    if fmt not in FORMATS:
        raise ValueError(f"Unbekanntes Kopierformat: {fmt}")
    app_settings().setValue("copy/format", fmt)


def decimal_comma() -> bool:
    """Dezimalkomma beim Kopieren; ohne gespeicherte Wahl wie die Systemsprache (Deutsch: Komma)."""
    v = app_settings().value("copy/decimal_comma")
    if v is None:
        return QLocale().decimalPoint() == ","
    return v in (True, "true", "1", 1)


def set_decimal_comma(on: bool) -> None:
    app_settings().setValue("copy/decimal_comma", bool(on))


# ── Text ──────────────────────────────────────────────────────────────────

def _num(v: str, comma: bool) -> str:
    v = (v or "").strip()
    return v.replace(".", ",") if comma and _NUMBER.fullmatch(v) else v


def format_rows(rows: Sequence[Row], fmt: str, comma: bool = False) -> str:
    """Zeilen (Bezeichnung, Wert, Einheit) als Text im Format ``fmt`` (siehe Moduldoku), eine Zeile je Wert."""
    out = []
    for name, val, unit in rows:
        v, u = _num(val, comma), (unit or "").strip()
        if fmt == "value":
            out.append(v)
        elif fmt == "value_unit":
            out.append(f"{v} {u}".strip())
        elif fmt == "label":
            out.append(f"{name}: {v} {u}".strip())
        elif fmt == "tabs":
            out.append(f"{name}\t{v}\t{u}")
        else:
            raise ValueError(f"Unbekanntes Kopierformat: {fmt}")
    return "\n".join(out)


def copy_rows(rows: Sequence[Row], fmt: Optional[str] = None, notify: Optional[Callable[[str], None]] = None) -> str:
    """In die Zwischenablage (Format ``fmt`` oder das fuer ⌘C eingestellte); ``notify`` bekommt die Statusmeldung."""
    if not rows:
        return ""
    text = format_rows(rows, fmt or copy_format(), decimal_comma())
    QGuiApplication.clipboard().setText(text)
    if notify is not None:
        notify(tr("gui.copy.done", text=text.replace("\t", " ").replace("\n", " · ")))
    return text


# ── Menue und Tastenkuerzel ───────────────────────────────────────────────

def _menu_text(s: str) -> str:
    return s.replace("&", "&&").replace("\t", " ⇥ ")


def add_copy_actions(menu: QMenu, rows: Sequence[Row], notify: Optional[Callable[[str], None]] = None) -> None:
    """„Wert kopieren“, „Mit Bezeichnung kopieren“ und das Untermenue „⌘C kopiert …“ (Format, Dezimalkomma)."""
    if not rows:
        return
    comma = decimal_comma()
    n = len(rows)
    for fmt, one, many in (("value", "gui.copy.value", "gui.copy.values"), ("label", "gui.copy.label", "gui.copy.labels")):
        text = tr(one, text=_menu_text(format_rows(rows, fmt, comma))) if n == 1 else tr(many, n=n)
        a = menu.addAction(text)
        a.setData(fmt)
        a.triggered.connect(lambda _=False, fmt=fmt: copy_rows(rows, fmt, notify))
    key = QKeySequence(QKeySequence.Copy).toString(QKeySequence.NativeText)
    sub = menu.addMenu(tr("gui.copy.shortcut", shortcut=key))
    group = QActionGroup(sub); group.setExclusive(True)
    current = copy_format()
    for fmt in FORMATS:
        a = sub.addAction(tr(f"gui.copy.fmt.{fmt}", ex=_menu_text(format_rows(rows[:1], fmt, comma))))
        a.setCheckable(True); a.setChecked(fmt == current); a.setData(fmt)
        group.addAction(a)
        a.triggered.connect(lambda _=False, fmt=fmt: set_copy_format(fmt))
    sub.addSeparator()
    dc = sub.addAction(tr("gui.copy.decimal_comma"))
    dc.setCheckable(True); dc.setChecked(comma); dc.setData("decimal_comma")
    dc.toggled.connect(set_decimal_comma)


def table_rows(view: QAbstractItemView) -> list:
    """Gewaehlte Zeilen einer Tabelle (sortiert), sonst die aktuelle."""
    sel = view.selectionModel()
    rows = sorted({i.row() for i in sel.selectedIndexes()}) if sel is not None else []
    if not rows and view.currentIndex().isValid():
        rows = [view.currentIndex().row()]
    return rows


class CopyShortcut(QObject):
    """⌘C (Strg+C) auf ``widget`` kopiert ``rows_fn()`` im eingestellten Format (statt des Qt-Standards, der in
    Tabellen nur die aktuelle Zelle kopiert). Als Ereignisfilter, damit es auch fuer fertige Qt-Widgets geht."""

    def __init__(self, widget, rows_fn: Callable[[], Sequence[Row]], notify: Optional[Callable[[str], None]] = None):
        super().__init__(widget)
        self.rows_fn, self.notify = rows_fn, notify
        widget.installEventFilter(self)

    def eventFilter(self, obj, ev) -> bool:                       # noqa: N802 (Qt-API)
        t = ev.type()
        if t in (QEvent.ShortcutOverride, QEvent.KeyPress) and ev.matches(QKeySequence.Copy):
            ev.accept()                                           # ShortcutOverride: als Tastendruck hierher
            if t == QEvent.KeyPress:
                copy_rows(self.rows_fn(), notify=self.notify)
                return True
        return False
