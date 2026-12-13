"""Gemeinsamer Anwendungszustand + Hintergrundverarbeitung.

Rechenintensive Schritte laufen im Thread-Pool; Ergebnisse veraltete Anfragen werden verworfen
(Generationszaehler). Alle Zustandsaenderungen kommen als Qt-Signale bei den Tabs an.
"""

from __future__ import annotations

import logging
import os
import traceback
from dataclasses import replace
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd
from PySide6.QtCore import QObject, QRunnable, QStandardPaths, QThreadPool, Signal

from .. import __version__
from ..core import labels as core_labels
from ..core.artifact_tune import TuneResult, tune_artifacts
from ..core.artifacts import apply_manual
from ..core.comparison import Comparison, compute_comparison
from ..core.edr import EdrError
from ..core.heartvector import HeartVectorError
from ..core.hrv import HrvError
from ..core.loading import RecordingError, inspect_file
from ..core.pipeline import Analysis, AnalysisResult, has_vcg, usable_features
from ..core.protocol import Protocol, ProtocolError
from ..core.session import Derived, compute_derived, default_window
from ..core.vcg import compute_vcg_table
from ..core.settings import EDR_DEFAULT_FILTER, EdrSettings, ProtocolSettings, Settings, available_channels, default_channel
from ..i18n import tr
from ..plots._common import PlotError
from ..themes import Theme, ThemeError, resolve_theme
from .widgets import app_settings

log = logging.getLogger(__name__)
TUNE_LABELS = {"k_sigma": "gui.art.k_sigma", "min_dev_ms": "gui.art.min_dev", "width_beats": "gui.art.width",
               "neighbor_cycles": "gui.art.neighbors", "max_run": "gui.art.max_run", "a": "gui.art.a",
               "window_drr": "gui.art.w_drr", "window_mrr": "gui.art.w_mrr"}
USER_ERRORS = (RecordingError, EdrError, HrvError, HeartVectorError, ProtocolError, ThemeError, PlotError, ValueError)
LABEL_DIR_ENV = "ECG_APP_LABEL_DIR"         # Markierungen-Ordner umlenken (Tests)


def label_dir() -> Path:
    """Ordner der gespeicherten Markierungen (core/labels.py): lokal im Datenordner des Benutzers, nie im Repository.
    macOS: ~/Library/Application Support/ecg-breathing-app/markierungen; Windows: %LOCALAPPDATA%; Linux: ~/.local/share."""
    env = os.environ.get(LABEL_DIR_ENV)
    if env:
        return Path(env)
    v = app_settings().value("labels/dir")
    if isinstance(v, str) and v:
        return Path(v)
    base = QStandardPaths.writableLocation(QStandardPaths.GenericDataLocation) or str(Path.home())
    return Path(base) / "ecg-breathing-app" / "markierungen"


def labels_enabled() -> bool:
    """Markierungen speichern und beim Oeffnen wiederherstellen (Voreinstellung: an)."""
    v = app_settings().value("labels/enabled")
    return True if v is None else v in (True, "true", "1", 1)


def set_labels_enabled(on: bool) -> None:
    app_settings().setValue("labels/enabled", bool(on))


def describe_error(e: BaseException) -> str:
    """Anwendermeldung; unerwartete Fehler mit Typ, Details im Log."""
    if isinstance(e, USER_ERRORS):
        return str(e)
    log.error("Unerwarteter Fehler:\n%s", "".join(traceback.format_exception(e)))
    return tr("gui.error.unexpected", type=type(e).__name__, msg=str(e))


class _JobSignals(QObject):
    done = Signal(object)
    failed = Signal(object)
    progress = Signal(str, float)


class _Job(QRunnable):
    def __init__(self, fn: Callable, with_progress: bool = False):
        super().__init__()
        self.setAutoDelete(False)          # sonst kann das Python-Objekt vor der Signalzustellung verschwinden
        self.fn, self.with_progress = fn, with_progress
        self.signals = _JobSignals()

    def run(self):
        try:
            r = self.fn(self.signals.progress.emit) if self.with_progress else self.fn()
        except Exception as e:             # noqa: BLE001 -- wird als Anwendermeldung weitergereicht
            self.signals.failed.emit(e)
        else:
            self.signals.done.emit(r)


class AppState(QObject):
    file_changed = Signal()
    result_changed = Signal()
    derived_changed = Signal()
    comparison_changed = Signal()
    protocol_changed = Signal()
    theme_changed = Signal()
    window_changed = Signal()
    busy_changed = Signal(bool)
    progress = Signal(str, float)
    status = Signal(str)
    error = Signal(str)                    # Dialog (Laden/Berechnen)
    derived_error = Signal(str)            # nur Hinweis im Tab
    artifacts_changed = Signal()
    artifact_settings_changed = Signal()   # Parameter von aussen geaendert (An Markierungen anpassen) -> Einstellungsleiste
    tune_busy = Signal(bool)
    tune_done = Signal(object)             # TuneResult
    tune_error = Signal(str)
    vcg_changed = Signal()
    vcg_error = Signal(str)

    def __init__(self):
        super().__init__()
        self.settings = Settings()
        self.path: Optional[Path] = None
        self.info = None
        self.analysis: Optional[Analysis] = None
        self.result: Optional[AnalysisResult] = None
        self.derived: Optional[Derived] = None
        self.comparison: Optional[Comparison] = None
        self.vcg_table = None
        self.protocol: Optional[Protocol] = None
        self.kubios: Optional[pd.DataFrame] = None
        self.theme: Theme = resolve_theme(self.settings.theme)
        self.window: Optional[tuple] = None
        self.pipeline_busy = False
        self._pool = QThreadPool.globalInstance()
        self._jobs: set = set()
        self._gen = {"pipeline": 0, "derived": 0, "comparison": 0, "vcg": 0, "tune": 0}
        self._marks = None                 # manuelle Eingriffe ueber einen Neulauf retten: (Schlagzeiten, add, remove)
        self._labels_pending = False       # gespeicherte Markierungen beim ersten Ergebnis der Datei wiederherstellen
        self._sha = None                   # ((Pfad, Groesse, mtime), SHA-256) der Aufnahme
        self.label_file: Optional[Path] = None
        self.tuning = False
        self.tune_error.connect(self.status)
        self._comp_key = None

    # ── Jobs ──────────────────────────────────────────────────────────────
    def run_job(self, kind: str, fn, on_done, on_fail=None) -> None:
        """Rechenarbeit im Thread-Pool; nur das Ergebnis des zuletzt gestarteten Jobs dieser Art kommt an."""
        self._submit(kind, fn, on_done, on_fail)

    def _submit(self, kind: str, fn, on_done, on_fail=None, with_progress=False):
        self._gen[kind] = self._gen.get(kind, 0) + 1
        gen = self._gen[kind]
        job = _Job(fn, with_progress)
        self._jobs.add(job)

        def _done(r):
            self._jobs.discard(job)
            if gen == self._gen[kind]:
                on_done(r)

        def _fail(e):
            self._jobs.discard(job)
            if gen == self._gen[kind]:
                (on_fail or (lambda x: self.error.emit(describe_error(x))))(e)

        job.signals.done.connect(_done)
        job.signals.failed.connect(_fail)
        if with_progress:
            job.signals.progress.connect(self.progress)
        self._pool.start(job)

    def wait_idle(self, timeout_ms: int = 60000) -> bool:
        return self._pool.waitForDone(timeout_ms)

    def _drop_pending(self) -> None:
        """Noch laufende Jobs verwerfen (neue Datei): ihre Ergebnisse gehoeren zur alten Aufnahme."""
        for k in self._gen:
            self._gen[k] += 1
        self.pipeline_busy = False
        self._marks = None
        if self.tuning:
            self.tuning = False
            self.tune_busy.emit(False)

    # ── Datei und Pipeline ────────────────────────────────────────────────
    def open_file(self, path) -> bool:
        try:
            info = inspect_file(path, fs=self.settings.load.fs)
        except RecordingError as e:
            self.error.emit(str(e))
            return False
        self.path = Path(path)
        self.info = info
        self.analysis = Analysis(self.path)
        self.result = self.derived = self.comparison = self.vcg_table = None
        self._drop_pending()
        self._labels_pending, self._sha, self.label_file = True, None, None
        self.status.emit(tr("gui.status.file", name=self.path.name, mode=tr(f"gui.mode.{info.mode}"),
                            dur=f"{info.duration_s:.0f}", n=info.n_samples))
        self.file_changed.emit()
        self.run_pipeline()
        return True

    def run_pipeline(self) -> None:
        if self.analysis is None or self.pipeline_busy:
            return
        try:
            self.settings.validate()
        except ValueError as e:
            self.error.emit(str(e))
            return
        self.pipeline_busy = True
        self.busy_changed.emit(True)
        self._marks = self._manual_marks()
        s = self.settings
        self._submit("pipeline", lambda prog: self.analysis.run(s, lambda m, f: prog(m, f)),
                     self._pipeline_done, self._pipeline_failed, with_progress=True)

    def _pipeline_done(self, res: AnalysisResult) -> None:
        self.pipeline_busy = False
        self.busy_changed.emit(False)
        self.result = res
        self.comparison = None
        self.derived = None
        self.vcg_table = None
        self._restore_marks(res)
        self._restore_saved_labels(res)
        self._fit_edr_channel(res)
        self.window = default_window(res, self.settings.edr)
        for w in res.warnings:
            self.status.emit(w)
        self.result_changed.emit()
        self.recompute_derived()
        if has_vcg(res):
            self._submit("vcg", lambda: compute_vcg_table(res), self._vcg_done,
                         lambda e: self.vcg_error.emit(describe_error(e)))
        else:                                         # Einkanal: kein Herzvektor, keine VCG-Kennzahlen
            self.vcg_error.emit(tr("gui.needs_vcg"))

    def _fit_edr_channel(self, res: AnalysisResult) -> None:
        """EDR-Kanal an die Beat-Daten anpassen: Einkanal hat QRS_amp statt Rpeak_r/Rpeak_ca und umgekehrt. Die uebrigen
        EDR-Einstellungen (Fenster, CWT, Ridge) bleiben, Filter wie die Voreinstellung des neuen Kanals."""
        es = self.settings.edr
        if es.channel in available_channels(res.df_rr.columns):
            return
        ch = default_channel(res.df_rr.columns)
        ftype, flow = EDR_DEFAULT_FILTER[ch]
        self.settings.edr = replace(es, channel=ch, filter_type=ftype, f_low=flow, f_high=None)

    def _vcg_done(self, table) -> None:
        self.vcg_table = table
        self.vcg_changed.emit()

    def _pipeline_failed(self, e) -> None:
        self.pipeline_busy = False
        self.busy_changed.emit(False)
        self.error.emit(describe_error(e))

    # ── Abgeleitetes ──────────────────────────────────────────────────────
    def recompute_derived(self) -> None:
        if self.result is None or self.window is None:
            return
        res, es, win, proto = self.result, self.settings.edr, self.window, self.protocol
        try:
            es_copy = EdrSettings(**vars(es))
            Settings(edr=es_copy).validate()
        except ValueError as e:
            self.derived_error.emit(str(e))
            return
        self._submit("derived", lambda: compute_derived(res, es_copy, win, proto), self._derived_done,
                     lambda e: (setattr(self, "derived", None), self.derived_error.emit(describe_error(e)),
                                self.derived_changed.emit()))

    def _derived_done(self, d: Derived) -> None:
        self.derived = d
        self.window = d.window
        self.derived_changed.emit()

    def request_comparison(self) -> None:
        if self.result is None:
            return
        win_s = self.settings.edr.window_s
        key = (id(self.result), win_s)
        if self.comparison is not None and self._comp_key == key:
            return
        res = self.result

        def done(c):
            self.comparison, self._comp_key = c, key
            self.comparison_changed.emit()

        self._submit("comparison", lambda: compute_comparison(res.df_rr, win_s=win_s), done,
                     lambda e: (self.derived_error.emit(describe_error(e))))

    # ── Artefakte: Klick im Tachogramm ────────────────────────────────────
    def toggle_beat_at(self, t: float, max_dist_s: float = 1.0) -> bool:
        """Schlag nahe ``t`` umschalten: markierte freigeben, unmarkierte markieren (manuelle Eingriffe)."""
        res = self.result
        if res is None or res.artifacts is None:
            self.status.emit(tr("gui.art.click_needs_detection"))
            return False
        times = res.df_rr_raw["Time"].to_numpy(float)
        i = int(np.argmin(np.abs(times - t)))
        if abs(times[i] - t) > max_dist_s:
            return False
        art = res.artifacts
        add, rem = set(art.manual_add), set(art.manual_remove)
        want = not art.mask[i]                       # Artefakt -> freigeben, gueltig -> markieren
        add.discard(i); rem.discard(i)
        if want != bool(art.auto_mask[i]):           # nur Abweichungen von der Automatik sind manuelle Eingriffe
            (add if want else rem).add(i)
        apply_manual(res, add, rem)
        self.save_labels()
        self.status.emit(tr("gui.art.toggled", n=i, t=f"{times[i]:.1f}", state=tr("gui.art.state_art") if art.mask[i] else tr("gui.art.state_ok")))
        self.artifacts_changed.emit()
        self.recompute_derived()
        return True

    def _manual_marks(self):
        res = self.result
        art = res.artifacts if res is not None else None
        if art is None or not (art.manual_add or art.manual_remove):
            return None
        return res.df_rr_raw["Time"].to_numpy(float).copy(), set(art.manual_add), set(art.manual_remove)

    def _restore_marks(self, res: AnalysisResult) -> None:
        """Manuelle Eingriffe gelten weiter, solange die Schlaege dieselben sind (z. B. nach geaenderten
        Artefakt-Parametern); bei anderen Schlaegen (Filter, Detektor) entfallen sie."""
        marks, self._marks = self._marks, None
        art = res.artifacts
        if marks is None or art is None or art.manual_add or art.manual_remove:
            return
        times, add, rem = marks
        if len(times) == len(res.df_rr_raw) and np.array_equal(times, res.df_rr_raw["Time"].to_numpy(float)):
            apply_manual(res, add, rem)

    # ── Artefakte: an die Markierungen anpassen ───────────────────────────
    def tune_artifacts(self) -> bool:
        """Regelparameter der Erkennung an die manuellen Markierungen anpassen (Hintergrund) -> ``tune_done``."""
        res = self.result
        art = res.artifacts if res is not None else None
        if art is None:
            self.tune_error.emit(tr("gui.art.click_needs_detection"))
            return False
        if not (art.manual_add or art.manual_remove):
            self.tune_error.emit(tr("gui.art.tune_needs_marks"))
            return False
        if self.tuning or self.pipeline_busy:
            return False
        params = art.params or res.settings.artifacts
        df, add, rem = res.df_rr_raw, set(art.manual_add), set(art.manual_remove)
        feats = usable_features(params.features, df.columns)
        self.tuning = True
        self.tune_busy.emit(True)
        self.status.emit(tr("gui.art.tune_running"))

        def done(r: TuneResult):
            self.tuning = False
            self.tune_busy.emit(False)
            if self.result is res and not self.pipeline_busy:    # sonst passt der Vorschlag nicht mehr zum Ergebnis
                self.tune_done.emit(r)

        def failed(e):
            self.tuning = False
            self.tune_busy.emit(False)
            self.tune_error.emit(describe_error(e))

        self._submit("tune", lambda: tune_artifacts(df, params, add, rem, feats), done, failed)
        return True

    def apply_tune(self, r: TuneResult) -> None:
        """Vorschlag uebernehmen: Parameter setzen, neu erkennen; die manuellen Markierungen bleiben."""
        self.settings.artifacts = r.apply_to(self.settings.artifacts)
        self.artifact_settings_changed.emit()
        changes = ", ".join(f"{tr(TUNE_LABELS[k])} {a:g} → {b:g}" for k, (a, b) in r.changes.items())
        self.status.emit(tr("gui.art.tune_applied", changes=changes))
        self.run_pipeline()

    def clear_manual_artifacts(self) -> None:
        res = self.result
        if res is None or res.artifacts is None or not (res.artifacts.manual_add or res.artifacts.manual_remove):
            return
        apply_manual(res, set(), set())
        self.save_labels()
        self.artifacts_changed.emit()
        self.recompute_derived()

    # ── Artefakte: Markierungen dauerhaft speichern (core/labels.py) ──────
    def recording_sha(self) -> Optional[str]:
        """SHA-256 der geoeffneten Aufnahme (zwischengespeichert, solange Groesse und Aenderungszeit gleich sind)."""
        if self.path is None:
            return None
        try:
            st = self.path.stat()
            key = (str(self.path), st.st_size, st.st_mtime_ns)
            if self._sha is None or self._sha[0] != key:
                self._sha = (key, core_labels.file_sha256(self.path))
        except OSError:
            return None
        return self._sha[1]

    def save_labels(self) -> Optional[Path]:
        """Markierungen der Aufnahme speichern (nach jedem Klick). Ohne Markierungen und ohne bisherige Datei: nichts."""
        res = self.result
        art = res.artifacts if res is not None else None
        if art is None or not labels_enabled():
            return None
        try:
            sha = self.recording_sha()
            if sha is None:
                return None
            if not (art.manual_add or art.manual_remove) and core_labels.find_label_file(label_dir(), sha) is None:
                return None
            self.label_file = core_labels.save_labels(label_dir(), res, sha, __version__)
            return self.label_file
        except (OSError, ValueError) as e:
            self.status.emit(tr("gui.labels.save_failed", err=str(e)))
            return None

    def _restore_saved_labels(self, res: AnalysisResult) -> None:
        """Beim ersten Ergebnis nach dem Oeffnen: gespeicherte Markierungen zuordnen (ueber die Zeit) und anwenden."""
        art = res.artifacts
        if not self._labels_pending or art is None:      # ohne Artefakterkennung: spaeter, wenn sie laeuft
            return
        self._labels_pending = False
        if art.manual_add or art.manual_remove or not labels_enabled():
            return
        try:
            sha = self.recording_sha()
            path = core_labels.find_label_file(label_dir(), sha) if sha else None
            if path is None:
                return
            d = core_labels.load_labels(path)
        except (OSError, ValueError) as e:
            self.status.emit(tr("gui.labels.load_failed", err=str(e)))
            return
        add, rem, lost = core_labels.match_marks(d, res.df_rr_raw["Time"].to_numpy(float))
        self.label_file = path
        if not (add or rem):
            return
        apply_manual(res, add, rem)
        msg = tr("gui.labels.restored", n=len(add) + len(rem))
        self.status.emit(msg + (tr("gui.labels.restored_lost", n=lost) if lost else ""))

    # ── Einstellungen ─────────────────────────────────────────────────────
    def set_window(self, t0: float, t1: float) -> None:
        self.window = (t0, t1)
        self.window_changed.emit()
        self.recompute_derived()

    def set_edr(self, es: EdrSettings) -> None:
        self.settings.edr = es
        self.recompute_derived()

    def set_protocol(self, protocol: Optional[Protocol], ps: ProtocolSettings) -> None:
        self.protocol = protocol
        self.settings.protocol = ps
        self.protocol_changed.emit()
        self.recompute_derived()

    def set_theme(self, theme: Theme, ref: Optional[str] = None) -> None:
        """``ref``: eingebauter Name oder Dateipfad, wird im Preset gespeichert."""
        self.theme = theme
        self.settings.theme = ref or theme.name
        self.theme_changed.emit()

    def set_kubios(self, df: Optional[pd.DataFrame]) -> None:
        self.kubios = df
        self.protocol_changed.emit()
        self.derived_changed.emit()
