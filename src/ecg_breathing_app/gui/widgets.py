from __future__ import annotations

from typing import Callable, Iterable, Optional

from PySide6.QtCore import QPoint, QRect, QSettings, QSize, Qt, QTimer
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QGroupBox, QHBoxLayout, QLabel, QLayout,
                               QPushButton, QSpinBox, QVBoxLayout, QWidget)

from ..i18n import tr


def app_settings() -> QSettings:
    """Einstellungen der App als INI-Datei im Benutzerordner (Ort fuer Tests per ``QSettings.setPath`` umlenkbar)."""
    return QSettings(QSettings.IniFormat, QSettings.UserScope, "ecg-breathing-app", "ecg-breathing-app")


def dspin(lo: float, hi: float, value: float, step: float = 0.1, decimals: int = 2, suffix: str = "") -> QDoubleSpinBox:
    w = QDoubleSpinBox()
    w.setRange(lo, hi); w.setDecimals(decimals); w.setSingleStep(step); w.setValue(value)
    if suffix:
        w.setSuffix(suffix)
    w.setKeyboardTracking(False)
    return w


def ispin(lo: int, hi: int, value: int, step: int = 1, suffix: str = "") -> QSpinBox:
    w = QSpinBox()
    w.setRange(lo, hi); w.setSingleStep(step); w.setValue(value)
    if suffix:
        w.setSuffix(suffix)
    w.setKeyboardTracking(False)
    return w


def combo(items: Iterable[tuple], current=None) -> QComboBox:
    """items = [(label, data), ...]"""
    w = QComboBox()
    for label, data in items:
        w.addItem(label, data)
    if current is not None:
        set_combo(w, current)
    return w


def set_combo(w: QComboBox, data) -> None:
    i = w.findData(data)
    if i >= 0:
        w.setCurrentIndex(i)


def group(title: str, rows: Iterable[tuple]) -> tuple:
    """rows = [(label | None, widget), ...] -> (QGroupBox, QFormLayout)"""
    box = QGroupBox(title)
    form = QFormLayout(box)
    form.setLabelAlignment(form.labelAlignment())
    form.setRowWrapPolicy(QFormLayout.WrapLongRows)          # schmale Einstellungsleiste: Feld unter langes Label
    form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
    form.setHorizontalSpacing(10); form.setVerticalSpacing(6)
    for label, w in rows:
        if label is None:
            form.addRow(w)
        else:
            form.addRow(label, w)
    return box, form


def check(text: str, value: bool = False) -> QCheckBox:
    c = QCheckBox(text)
    c.setChecked(value)
    return c


def wait_until(cond: Callable[[], bool], timeout_s: float = 10.0) -> bool:
    """Ereignisse verarbeiten, bis ``cond()`` wahr ist oder die Zeit ablaeuft (fuer Export: Plot fertig?)."""
    import time
    from PySide6.QtCore import QCoreApplication, QEventLoop
    t_end = time.monotonic() + timeout_s
    while not cond() and time.monotonic() < t_end:
        QCoreApplication.processEvents(QEventLoop.AllEvents, 50)
        time.sleep(0.01)
    return cond()


class Debouncer:
    """Fuehrt ``fn`` erst aus, wenn ``ms`` lang nichts mehr angestossen wurde."""

    def __init__(self, fn: Callable, ms: int = 250, parent: Optional[QWidget] = None):
        self._t = QTimer(parent)
        self._t.setSingleShot(True)
        self._t.setInterval(ms)
        self._t.timeout.connect(fn)

    def __call__(self, *_):
        self._t.start()


class Collapsible(QWidget):
    """Einklappbare Steuerleiste ueber einem Plot (mehr Platz fuer den Plot).

    Kopf: Knopf „▾ Titel“ (Rolle ``disclosure``); eingeklappt steht daneben eine Kurzfassung (``summary_fn``), damit die
    wichtigsten Einstellungen sichtbar bleiben. Der Zustand gilt je ``key`` und wird in den App-Einstellungen gemerkt.
    Inhalt mit ``add_layout``/``add_widget``.
    """

    def __init__(self, key: str, title: str = "", summary_fn: Optional[Callable[[], str]] = None, expanded: bool = True):
        super().__init__()
        self.key, self.title = key, title or tr("gui.controls")
        self.summary_fn = summary_fn
        self.btn = QPushButton(); self.btn.setObjectName("disclosure"); self.btn.setCheckable(True)
        self.btn.setToolTip(tr("gui.controls.tip"))
        self.summary = QLabel(""); self.summary.setObjectName("secondary")
        self.body = QWidget()
        self.body_lay = QVBoxLayout(self.body); self.body_lay.setContentsMargins(0, 0, 0, 0); self.body_lay.setSpacing(6)
        head = QHBoxLayout(); head.setContentsMargins(0, 0, 0, 0); head.setSpacing(8)
        head.addWidget(self.btn); head.addWidget(self.summary); head.addStretch(1)
        lay = QVBoxLayout(self); lay.setContentsMargins(0, 0, 0, 0); lay.setSpacing(4)
        lay.addLayout(head); lay.addWidget(self.body)
        saved = app_settings().value(f"collapsed/{key}")
        on = expanded if saved is None else saved in (False, "false", "0", 0)
        self.btn.setChecked(on)
        self.btn.toggled.connect(self.set_expanded)
        self._apply(on)

    def add_layout(self, layout) -> None:
        self.body_lay.addLayout(layout)

    def add_widget(self, w: QWidget) -> None:
        self.body_lay.addWidget(w)

    @property
    def expanded(self) -> bool:
        return self.btn.isChecked()

    def set_expanded(self, on: bool) -> None:
        if self.btn.isChecked() != on:
            self.btn.setChecked(on)                    # ruft set_expanded erneut ueber toggled
            return
        self._apply(on)
        app_settings().setValue(f"collapsed/{self.key}", not on)

    def _apply(self, on: bool) -> None:
        self.body.setVisible(on)
        self.btn.setText(("▾ " if on else "▸ ") + self.title)
        self.refresh_summary()

    def refresh_summary(self, *_) -> None:
        """Kurzfassung neu (nur eingeklappt sichtbar)."""
        on = self.btn.isChecked()
        self.summary.setVisible(not on)
        if not on and self.summary_fn is not None:
            try:
                self.summary.setText(self.summary_fn())
            except Exception:                          # noqa: BLE001 - Kurzfassung darf nie stoeren
                self.summary.setText("")


class FlowLayout(QLayout):
    """Steuerleiste, die bei schmalem Fenster in die naechste Zeile umbricht (statt das Fenster zu verbreitern).

    Nach dem Qt-Beispiel „Flow Layout“. ``addStretch`` gibt es hier nicht; Label und Feld eines Paares mit ``add_pair`` als
    Einheit einfuegen, damit sie nicht getrennt umbrechen.
    """

    def __init__(self, parent=None, spacing: int = 8, line_spacing: int = 6):
        super().__init__(parent)
        self._items = []
        self._h, self._v = spacing, line_spacing
        self.setContentsMargins(0, 0, 0, 0)

    def addItem(self, item):                       # noqa: N802 (Qt-API)
        self._items.append(item)

    def add_pair(self, label: str, w: QWidget) -> QWidget:
        box = QWidget()
        h = QHBoxLayout(box); h.setContentsMargins(0, 0, 0, 0); h.setSpacing(6)
        h.addWidget(QLabel(label)); h.addWidget(w)
        self.addWidget(box)
        return box

    def count(self):
        return len(self._items)

    def itemAt(self, i):                           # noqa: N802
        return self._items[i] if 0 <= i < len(self._items) else None

    def takeAt(self, i):                           # noqa: N802
        return self._items.pop(i) if 0 <= i < len(self._items) else None

    def expandingDirections(self):                 # noqa: N802
        return Qt.Orientations(0)

    def hasHeightForWidth(self):                   # noqa: N802
        return True

    def heightForWidth(self, width):               # noqa: N802
        return self._layout(QRect(0, 0, width, 0), dry=True)

    def setGeometry(self, rect):                   # noqa: N802
        super().setGeometry(rect)
        self._layout(rect, dry=False)

    def sizeHint(self):                            # noqa: N802
        return self.minimumSize()

    def minimumSize(self):                         # noqa: N802
        s = QSize()
        for it in self._items:
            s = s.expandedTo(it.minimumSize())
        m = self.contentsMargins()
        return s + QSize(m.left() + m.right(), m.top() + m.bottom())

    def _layout(self, rect, dry: bool) -> int:
        m = self.contentsMargins()
        r = rect.adjusted(m.left(), m.top(), -m.right(), -m.bottom())
        x, y, line_h = r.x(), r.y(), 0
        for it in self._items:
            w = it.widget()
            if w is not None and w.isHidden():
                continue
            hint = it.sizeHint()
            if x + hint.width() > r.right() + 1 and line_h > 0:
                x, y = r.x(), y + line_h + self._v
                line_h = 0
            if not dry:
                it.setGeometry(QRect(QPoint(x, y), hint))
            x += hint.width() + self._h
            line_h = max(line_h, hint.height())
        return y + line_h - rect.y() + m.bottom()
