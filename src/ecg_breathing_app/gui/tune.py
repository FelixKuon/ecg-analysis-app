"""Vorschlag „An Markierungen anpassen“: Ergebnis der Parametersuche (``core.artifact_tune``) zeigen, uebernehmen oder
verwerfen. Uebernehmen setzt die Parameter (auch in der Einstellungsleiste) und erkennt neu; die Klicks bleiben."""

from __future__ import annotations

from typing import Optional

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from ..core.artifact_tune import W_EXTRA, TuneResult
from ..i18n import tr
from .state import TUNE_LABELS

MAX_TIMES = 12                     # so viele Zeitpunkte zusaetzlich erkannter Schlaege werden aufgezaehlt


def _value(key: str, v) -> str:
    unit = {"min_dev_ms": " ms", "width_beats": " " + tr("gui.art.beats")}.get(key, "")
    return f"{float(v):g}{unit}"


def _times(idx, times: np.ndarray) -> str:
    idx = [i for i in idx if 0 <= i < len(times)]
    shown = ", ".join(f"{times[i]:.1f}" for i in idx[:MAX_TIMES])
    return shown + (" …" if len(idx) > MAX_TIMES else "")


def tune_html(r: TuneResult, times: np.ndarray) -> str:
    method = tr("gui.art.method.resp" if r.method == "resp_model" else "gui.art.method.maha")
    b, a = r.before, r.after
    head = (tr("gui.art.tune_proposal", method=method) + "<br>"
            + "<br>".join(f"{tr(TUNE_LABELS[k])}: {_value(k, old)} → <b>{_value(k, new)}</b>"
                          for k, (old, new) in r.changes.items())) if r.improved else tr("gui.art.tune_none")
    rows = []
    # mit Vorschlag „vorher → nachher“, ohne nur der Stand
    ba = (lambda x, y: f"{x} → <b>{y}</b>") if r.improved else (lambda x, y: f"<b>{x}</b>")
    if r.n_add:
        rows.append(tr("gui.art.tune_hits", hits=ba(b.hits, a.hits), n=r.n_add))
    if r.n_remove:
        rows.append(tr("gui.art.tune_viol", viol=ba(b.viol, a.viol), n=r.n_remove))
    if r.improved:
        rows.append(tr("gui.art.tune_auto", before=b.n_auto, after=a.n_auto))
        if r.new_beats:
            rows.append(tr("gui.art.tune_new", n=len(r.new_beats), times=_times(r.new_beats, times)))
        if r.lost_beats:
            rows.append(tr("gui.art.tune_lost", n=len(r.lost_beats), times=_times(r.lost_beats, times)))
    items = "".join(f"<li>{x}</li>" for x in rows)
    note = tr("gui.art.tune_note", n=r.n_tried, k=f"{1 / W_EXTRA:g}")
    return f"<p>{head}</p><ul>{items}</ul><p><i>{note}</i></p>"


class TuneDialog(QDialog):
    def __init__(self, parent: Optional[QWidget], r: TuneResult, times: np.ndarray, state):
        super().__init__(parent)
        self.result = r
        self.setWindowTitle(tr("gui.art.tune_title"))
        self.setAttribute(Qt.WA_DeleteOnClose)
        self.text = QLabel(tune_html(r, times))
        self.text.setTextFormat(Qt.RichText); self.text.setWordWrap(True)
        self.text.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.text.setMinimumWidth(520)
        head = QLabel(f"<b>{tr('gui.art.tune_title')}</b>"); head.setObjectName("sectionTitle")
        row = QHBoxLayout(); row.addStretch(1)
        if r.improved:
            discard = QPushButton(tr("gui.art.tune_discard")); discard.clicked.connect(self.reject)
            self.apply = QPushButton(tr("gui.art.tune_apply")); self.apply.setObjectName("primary")
            self.apply.clicked.connect(self.accept); self.apply.setDefault(True)
            row.addWidget(discard); row.addWidget(self.apply)
            self.accepted.connect(lambda: state.apply_tune(r))
        else:
            self.apply = None
            close = QPushButton(tr("gui.formula.close")); close.clicked.connect(self.reject); close.setDefault(True)
            row.addWidget(close)
        lay = QVBoxLayout(self); lay.addWidget(head); lay.addWidget(self.text); lay.addLayout(row)
