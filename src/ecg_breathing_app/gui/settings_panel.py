"""Linke Einstellungsleiste: Laden, EKG-Filter, Artefakte, Protokoll, Overlay.

Aenderungen an Laden/Filter/Artefakten wirken erst nach „Neu berechnen“ (rechenintensiv). Protokoll und
Kubios-Overlay wirken sofort. EDR-Einstellungen liegen im EDR-Tab, das Theme in der Kopfzeile.
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import pandas as pd
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QFileDialog, QHBoxLayout, QLabel, QMessageBox, QPushButton, QScrollArea, QVBoxLayout,
                               QWidget)

from ..core.protocol import Protocol, ProtocolError, estimate_onset
from ..core.settings import (ANNOTATION_HP_HZ, ANNOTATION_HP_TAPS, DETECTORS_1CH, ArtifactSettings, BeatSettings,
                             EcgFilterSettings, LoadSettings, ProtocolSettings, Settings, TRANSFORMS, VG_DETECTORS,
                             default_detector_1ch, vg_available)
from ..i18n import tr
from .state import AppState, describe_error
from .widgets import check, combo, dspin, group, ispin, set_combo

FEATURES = ("RR_interval", "Rpeak_ca", "Rpeak_r")


class SettingsPanel(QScrollArea):
    recompute_requested = Signal()

    def __init__(self, state: AppState):
        super().__init__()
        self.state = state
        self.setWidgetResizable(True)
        self.setMinimumWidth(300)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)   # Inhalt passt sich der Breite an (Formulare brechen um)
        self.setFrameShape(QScrollArea.NoFrame)
        body = QWidget()
        lay = QVBoxLayout(body)

        # Laden
        self.mode = combo([(tr("gui.load.mode.auto"), "auto"), (tr("gui.mode.easi"), "easi"), (tr("gui.load.mode.12ch"), "12ch"),
                           (tr("gui.load.mode.1ch"), "1ch")])
        self.fs = ispin(50, 2000, 250, suffix=" Hz")
        self.start = dspin(0, 1e5, 0, 1, 1, " s")
        self.duration = dspin(0, 1e5, 0, 10, 1, " s"); self.duration.setSpecialValueText(tr("gui.load.to_end"))
        self.transform = combo([(t, t) for t in TRANSFORMS])
        # R-Zacken nur beim Einkanal waehlbar (EASI/12 Kanaele: immer vcgsuite am Herzvektor)
        self.detector = combo([(tr(f"gui.detector.{d}"), d) for d in DETECTORS_1CH], default_detector_1ch())
        self.detector.setToolTip(tr("gui.load.detector_tip"))
        if not vg_available():                       # GPL-Paket fehlt (z. B. in den App-Builds): nur die Huelle
            for i in range(self.detector.count()):
                if self.detector.itemData(i) in VG_DETECTORS:
                    self.detector.model().item(i).setEnabled(False)
                    self.detector.setItemText(i, tr("gui.detector.unavailable", name=self.detector.itemText(i)))
        self.mode.currentIndexChanged.connect(self._mode_changed)
        box, _ = group(tr("gui.group.load"), [(tr("gui.load.mode"), self.mode), (tr("gui.load.fs"), self.fs),
                                              (tr("gui.load.start"), self.start), (tr("gui.load.duration"), self.duration),
                                              (tr("gui.load.transform"), self.transform),
                                              (tr("gui.load.detector"), self.detector)])
        lay.addWidget(box)

        # EKG-Filter
        self.zap = check(tr("gui.filter.zapline"), True)
        self.fline = dspin(1, 500, 50, 10, 1, " Hz")
        self.nremove = ispin(1, 10, 1)
        # Hochpass nur fuer das Geometriesignal (vcgsuite 0.2.0); Taps 1 = automatisch (Kern 4 s, None in den Einstellungen)
        self.hp = dspin(0.01, 100, 0.5, 0.1, 2, " Hz"); self.hp_taps = ispin(1, 4001, 1, 2)
        self.hp_taps.setSpecialValueText(tr("gui.filter.hp_taps_auto"))
        for w in (self.hp, self.hp_taps):
            w.setToolTip(tr("gui.filter.hp_tip"))
        self.lp = dspin(1, 500, 37.5, 1, 1, " Hz"); self.lp_taps = ispin(3, 2001, 21, 2)
        ann_hp = QLabel(tr("gui.filter.annotation_hp", hz=ANNOTATION_HP_HZ, taps=ANNOTATION_HP_TAPS))
        ann_hp.setObjectName("secondary"); ann_hp.setWordWrap(True)
        box, _ = group(tr("gui.group.filter"), [(None, self.zap), (tr("gui.filter.fline"), self.fline),
                                                (tr("gui.filter.nremove"), self.nremove), (tr("gui.filter.hp"), self.hp),
                                                (tr("gui.filter.hp_taps"), self.hp_taps), (tr("gui.filter.lp"), self.lp),
                                                (tr("gui.filter.lp_taps"), self.lp_taps), (None, ann_hp)])
        lay.addWidget(box)

        # Artefakte
        self.art_on = check(tr("gui.art.enable"))
        self.art_fix = check(tr("gui.art.correct"))
        self.art_excl = check(tr("gui.art.exclude"))
        self.art_method = combo([(tr("gui.art.method.resp"), "resp_model"), (tr("gui.art.method.maha"), "mahalanobis")], "resp_model")
        self.k_sigma = dspin(0.5, 20, 3.0, 0.5, 1); self.min_dev = dspin(0, 1000, 80, 10, 0, " ms")
        self.width_b = dspin(0.5, 5, 1.5, 0.5, 1, " " + tr("gui.art.beats")); self.nb_cyc = ispin(1, 10, 3); self.max_run = ispin(1, 20, 3)
        self.w_drr = ispin(3, 999, 91, 2); self.w_mrr = ispin(3, 999, 11, 2); self.a = dspin(0.1, 50, 5.2, 0.1, 1)
        self.feat = {f: check(f, True) for f in FEATURES}
        self._resp_widgets = (self.k_sigma, self.min_dev, self.width_b, self.nb_cyc, self.max_run)
        self._maha_widgets = (self.w_drr, self.w_mrr, self.a, *self.feat.values())
        hint = QLabel(tr("gui.art.hint")); hint.setWordWrap(True); hint.setObjectName("secondary")
        box, _ = group(tr("gui.group.artifacts"), [(None, self.art_on), (None, self.art_fix), (None, self.art_excl),
                                                   (tr("gui.art.method"), self.art_method),
                                                   (tr("gui.art.k_sigma"), self.k_sigma), (tr("gui.art.min_dev"), self.min_dev),
                                                   (tr("gui.art.width"), self.width_b), (tr("gui.art.neighbors"), self.nb_cyc),
                                                   (tr("gui.art.max_run"), self.max_run),
                                                   (tr("gui.art.w_drr"), self.w_drr), (tr("gui.art.w_mrr"), self.w_mrr),
                                                   (tr("gui.art.a"), self.a), *[(None, c) for c in self.feat.values()],
                                                   (None, hint)])
        self.art_method.currentIndexChanged.connect(self._art_method_changed)
        lay.addWidget(box)
        self._art_method_changed()

        self.btn = QPushButton(tr("gui.recompute"))
        self.btn.setObjectName("primary")
        self.btn.clicked.connect(self.recompute_requested)
        lay.addWidget(self.btn)

        # Protokoll
        self.p_kind = combo([(tr("gui.proto.none"), "none"), (tr("gui.proto.staircase"), "staircase"),
                             (tr("gui.proto.file"), "segments")])
        self.p_start = dspin(1, 60, 6, 1, 1, " /min"); self.p_stop = dspin(1, 60, 16, 1, 1, " /min")
        self.p_step = dspin(0.1, 30, 2, 0.5, 1, " /min"); self.p_dur = dspin(5, 3600, 60, 5, 0, " s")
        self.p_onset = dspin(0, 3600, 0, 1, 1, " s")
        self.p_load = QPushButton(tr("gui.proto.load_csv")); self.p_est = QPushButton(tr("gui.proto.estimate"))
        self.p_info = QLabel(""); self.p_info.setWordWrap(True); self.p_info.setObjectName("secondary")
        self._segments: list = []
        for w in (self.p_start, self.p_stop, self.p_step, self.p_dur, self.p_onset):
            w.valueChanged.connect(self._protocol_edited)
        self.p_kind.currentIndexChanged.connect(self._protocol_edited)
        self.p_load.clicked.connect(self._load_protocol_csv)
        self.p_est.clicked.connect(self._estimate_onset)
        box, _ = group(tr("gui.group.protocol"), [(None, self.p_kind), (tr("gui.proto.start"), self.p_start),
                                                  (tr("gui.proto.stop"), self.p_stop), (tr("gui.proto.step"), self.p_step),
                                                  (tr("gui.proto.dur"), self.p_dur), (tr("gui.proto.onset"), self.p_onset),
                                                  (None, self.p_load), (None, self.p_est), (None, self.p_info)])
        lay.addWidget(box)

        # Kubios
        self.k_load = QPushButton(tr("gui.kubios.load")); self.k_clear = QPushButton(tr("gui.kubios.clear"))
        self.k_info = QLabel(tr("gui.kubios.none")); self.k_info.setObjectName("secondary")
        self.k_load.clicked.connect(self._load_kubios)
        self.k_clear.clicked.connect(lambda: self._set_kubios(None, ""))
        row = QWidget(); h = QHBoxLayout(row); h.setContentsMargins(0, 0, 0, 0); h.addWidget(self.k_load); h.addWidget(self.k_clear)
        box, _ = group(tr("gui.group.kubios"), [(None, row), (None, self.k_info)])
        lay.addWidget(box)
        lay.addStretch(1)
        self.setWidget(body)
        self._mode_changed()
        self._update_protocol_enabled()
        state.busy_changed.connect(lambda b: self.btn.setDisabled(b))
        state.file_changed.connect(self._file_changed)
        state.artifact_settings_changed.connect(lambda: self.write_artifacts(state.settings.artifacts))

    # ── Einstellungen <-> Widgets ─────────────────────────────────────────
    def read_into(self, s: Settings) -> None:
        s.load = LoadSettings(mode=self.mode.currentData(), fs=self.fs.value(), start_sec=self.start.value(),
                              duration=self.duration.value() or None, transform=self.transform.currentData())
        s.beats = BeatSettings(detector_1ch=self.detector.currentData())
        s.ecg_filter = EcgFilterSettings(use_zapline=self.zap.isChecked(), fline=self.fline.value(),
                                         nremove_zap=self.nremove.value(), hp_cutoff=self.hp.value(),
                                         hp_taps=self.hp_taps.value() if self.hp_taps.value() > 1 else None,
                                         lp_cutoff=self.lp.value(), lp_taps=self.lp_taps.value())
        s.artifacts = ArtifactSettings(enabled=self.art_on.isChecked(), correct=self.art_fix.isChecked(),
                                       exclude_from_hrv=self.art_excl.isChecked(), method=self.art_method.currentData(),
                                       k_sigma=self.k_sigma.value(), min_dev_ms=self.min_dev.value(), width_beats=self.width_b.value(),
                                       neighbor_cycles=self.nb_cyc.value(), max_run=self.max_run.value(), window_drr=self.w_drr.value(),
                                       window_mrr=self.w_mrr.value(), a=self.a.value(),
                                       features=[f for f, c in self.feat.items() if c.isChecked()] or list(FEATURES))

    def write_artifacts(self, a) -> None:
        self.art_on.setChecked(a.enabled); self.art_fix.setChecked(a.correct); self.art_excl.setChecked(a.exclude_from_hrv)
        self.w_drr.setValue(a.window_drr); self.w_mrr.setValue(a.window_mrr); self.a.setValue(a.a)
        set_combo(self.art_method, a.method); self.k_sigma.setValue(a.k_sigma); self.min_dev.setValue(a.min_dev_ms)
        self.width_b.setValue(a.width_beats); self.nb_cyc.setValue(a.neighbor_cycles); self.max_run.setValue(a.max_run)
        self._art_method_changed()
        for k, c in self.feat.items():
            c.setChecked(k in a.features)

    def write_from(self, s: Settings) -> None:
        l, f, a, p = s.load, s.ecg_filter, s.artifacts, s.protocol
        set_combo(self.mode, l.mode); self.fs.setValue(l.fs); self.start.setValue(l.start_sec)
        self.duration.setValue(l.duration or 0); set_combo(self.transform, l.transform)
        set_combo(self.detector, s.beats.detector_1ch)
        self.zap.setChecked(f.use_zapline); self.fline.setValue(f.fline); self.nremove.setValue(f.nremove_zap)
        self.hp.setValue(f.hp_cutoff); self.hp_taps.setValue(f.hp_taps or 1); self.lp.setValue(f.lp_cutoff); self.lp_taps.setValue(f.lp_taps)
        self.write_artifacts(a)
        for w in (self.p_start, self.p_stop, self.p_step, self.p_dur, self.p_onset, self.p_kind):
            w.blockSignals(True)
        set_combo(self.p_kind, p.kind); self.p_start.setValue(p.rate_start); self.p_stop.setValue(p.rate_stop)
        self.p_step.setValue(p.rate_step); self.p_dur.setValue(p.step_s); self.p_onset.setValue(p.onset_s)
        self._segments = list(p.segments)
        for w in (self.p_start, self.p_stop, self.p_step, self.p_dur, self.p_onset, self.p_kind):
            w.blockSignals(False)
        self._mode_changed(); self._update_protocol_enabled(); self._protocol_edited()

    def _art_method_changed(self, *_):
        resp = self.art_method.currentData() == "resp_model"
        for w in self._resp_widgets:
            w.setEnabled(resp)
        for w in self._maha_widgets:
            w.setEnabled(not resp)

    def _mode_changed(self, *_):
        self.transform.setEnabled(self.mode.currentData() in ("auto", "12ch"))
        self.detector.setEnabled(self.mode.currentData() in ("auto", "1ch"))
        self._file_changed()

    def _file_changed(self):
        # Transformation nur bei 12-Kanal-, R-Zacken-Wahl nur bei Einkanal-Dateien relevant, sonst ausgegraut
        info = self.state.info
        if info is not None:
            self.transform.setEnabled(info.mode == "12ch" and self.mode.currentData() in ("auto", "12ch"))
            self.detector.setEnabled(info.mode == "1ch" and self.mode.currentData() in ("auto", "1ch"))

    # ── Protokoll ─────────────────────────────────────────────────────────
    def _update_protocol_enabled(self):
        kind = self.p_kind.currentData()
        for w in (self.p_start, self.p_stop, self.p_step, self.p_dur):
            w.setEnabled(kind == "staircase")
        self.p_onset.setEnabled(kind != "none"); self.p_est.setEnabled(kind != "none"); self.p_load.setEnabled(kind in ("segments", "none", "staircase"))

    def _protocol_settings(self) -> ProtocolSettings:
        return ProtocolSettings(kind=self.p_kind.currentData(), rate_start=self.p_start.value(), rate_stop=self.p_stop.value(),
                                rate_step=self.p_step.value(), step_s=self.p_dur.value(), onset_s=self.p_onset.value(),
                                segments=self._segments)

    def _protocol_edited(self, *_):
        self._update_protocol_enabled()
        ps = self._protocol_settings()
        if ps.kind == "segments" and not ps.segments:
            self.p_info.setText(tr("gui.proto.need_csv")); self.state.set_protocol(None, ps); return
        try:
            s = Settings(protocol=ps); s.validate()
            proto = Protocol.from_settings(ps)
        except (ValueError, ProtocolError) as e:
            self.p_info.setText(str(e)); self.state.set_protocol(None, ProtocolSettings()); return
        self.p_info.setText("" if proto is None else tr("gui.proto.info", n=len(proto.segments), t0=f"{proto.t_start:.0f}",
                                                         t1=f"{proto.t_end:.0f}"))
        self.state.set_protocol(proto, ps)

    def _load_protocol_csv(self):
        path, _ = QFileDialog.getOpenFileName(self, tr("gui.proto.load_csv"), "", "CSV (*.csv *.txt);;*")
        if not path:
            return
        try:
            proto = Protocol.from_csv(path)
        except ProtocolError as e:
            QMessageBox.warning(self, tr("gui.proto.load_csv"), str(e)); return
        self._segments = [asdict(sg) for sg in proto.segments]
        self.p_onset.blockSignals(True); self.p_onset.setValue(0); self.p_onset.blockSignals(False)
        self.p_kind.blockSignals(True); set_combo(self.p_kind, "segments"); self.p_kind.blockSignals(False)
        self._protocol_edited()

    def _estimate_onset(self):
        d = self.state.derived
        if d is None:
            self.p_info.setText(tr("gui.proto.no_data")); return
        ps = self._protocol_settings(); ps.onset_s = 0.0
        try:
            base = Protocol.from_settings(ps)
        except (ValueError, ProtocolError) as e:
            self.p_info.setText(str(e)); return
        est = estimate_onset(base, d.scalo.t, d.scalo.ridge)
        if est is None:
            self.p_info.setText(tr("gui.proto.est_none")); return
        self.p_onset.setValue(max(0.0, est.shift_s))
        self.p_info.setText(tr("gui.proto.est", s=f"{est.shift_s:.0f}", lo=f"{est.range_s[0]:.0f}", hi=f"{est.range_s[1]:.0f}",
                               e=f"{est.error_bpm:.2f}"))

    # ── Kubios ────────────────────────────────────────────────────────────
    def _load_kubios(self):
        path, _ = QFileDialog.getOpenFileName(self, tr("gui.kubios.load"), "", "CSV (*.csv *.txt);;*")
        if not path:
            return
        try:
            df = pd.read_csv(path, sep=None, engine="python")
            df.columns = [c.strip() for c in df.columns]
            if not {"time_s", "resp_bpm"} <= set(df.columns):
                raise ValueError(tr("gui.kubios.columns"))
            df = df[["time_s", "resp_bpm"]].astype(float).dropna()
            if len(df) < 2:
                raise ValueError(tr("gui.kubios.few"))
        except Exception as e:                     # noqa: BLE001
            QMessageBox.warning(self, tr("gui.kubios.load"), describe_error(e)); return
        self._set_kubios(df, tr("gui.kubios.loaded", n=len(df), f=Path(path).name))

    def _set_kubios(self, df, text):
        self.k_info.setText(text or tr("gui.kubios.none"))
        self.state.set_kubios(df)
