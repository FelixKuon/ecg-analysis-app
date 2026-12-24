"""Pipeline Rohdatei -> Beats -> RR/EDR-Kandidaten, mit gestuftem Cache.

Stufen und wovon sie abhaengen:

1. ``signal``    Laden + EKG-Filter + Transformation     <- load, ecg_filter, Datei
2. ``beats``     Kinematik, R-Peaks, Annotation, df_rr   <- Stufe 1
3. ``artifacts`` Erkennung/Korrektur                     <- Stufe 2, artifacts

Aendert sich nur eine spaetere Einstellung, laufen nur die Stufen ab dieser Einstellung neu.
"""

from __future__ import annotations

import json
import threading
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Callable, Optional

import pandas as pd
import vcgsuite as vcg
from vcgsuite.config import LEAD_ORDER

from . import single_lead
from . import long_recording
from .console import safe_console
from .artifacts import ArtifactResult, apply_manual, detect_and_correct, detect_resp_model, update_correction
from .loading import FileInfo, RecordingError, inspect_file
from .settings import Settings, amplitude_channel

Progress = Callable[[str, float], None]
MIN_WINDOW_S = 5.0


@dataclass
class SignalResult:
    info: FileInfo
    df_analysis: Optional[pd.DataFrame]                      # None bei langen Aufnahmen
    long: Optional[long_recording.LongSignal] = None


@dataclass
class BeatResult:
    df_analysis: Optional[pd.DataFrame]
    df_annotations: pd.DataFrame
    df_r: pd.DataFrame
    df_rr_raw: pd.DataFrame
    notes: list = field(default_factory=list)


@dataclass
class AnalysisResult:
    info: FileInfo
    settings: Settings
    df_analysis: Optional[pd.DataFrame]      # ganzes Signal; None bei langen Aufnahmen -> ``signal_between``
    df_annotations: pd.DataFrame
    df_r: pd.DataFrame
    df_rr: pd.DataFrame            # nach (optionaler) Artefaktkorrektur
    df_rr_raw: pd.DataFrame        # unveraendert
    artifacts: Optional[ArtifactResult] = None
    warnings: list = field(default_factory=list)
    long: Optional[long_recording.LongSignal] = None

    @property
    def signal_columns(self) -> tuple:
        return tuple(self.df_analysis.columns) if self.long is None else self.long.columns

    @property
    def signal_attrs(self) -> dict:
        return self.df_analysis.attrs if self.long is None else self.long.attrs

    @property
    def signal_span(self) -> tuple:
        """(erste, letzte) Zeit des Signals [s]."""
        if self.long is not None:
            return 0.0, self.long.rec.duration - 1.0 / self.long.rec.fs
        t = self.df_analysis["Time"]
        return float(t.iloc[0]), float(t.iloc[-1])

    def signal_between(self, t0: float, t1: float) -> pd.DataFrame:
        """Signal fuer [t0, t1]: kurze Aufnahmen das ganze ``df_analysis``, lange nur der Ausschnitt mit 1 s Rand."""
        if self.long is None:
            return self.df_analysis
        if t1 - t0 > long_recording.MAX_SIGNAL_S:
            raise RecordingError(f"Ausschnitt zu lang ({(t1 - t0) / 60:.0f} min); bei langen Aufnahmen hoechstens "
                                 f"{long_recording.MAX_SIGNAL_S / 60:.0f} min auf einmal.")
        return self.long.between(t0 - 1.0, t1 + 1.0)


def _key(*parts) -> str:
    return json.dumps(parts, sort_keys=True, default=str)


def has_vcg(res) -> bool:
    """Gibt es einen Herzvektor (EASI/12 Kanaele)? Einkanal-Aufnahmen haben keinen."""
    return res.info.mode != "1ch"


def usable_features(features, columns) -> list:
    """Mahalanobis-Merkmale, die es in den Beat-Daten gibt; ``Rpeak_r`` faellt beim Einkanal auf ``QRS_amp`` zurueck."""
    cols = set(columns)
    out = []
    for f in features:
        g = f if f in cols else (amplitude_channel(cols) if f in ("Rpeak_r", "QRS_amp") else None)
        if g and g not in out:
            out.append(g)
    return out or ["RR_interval"]


def _run_signal(path: Path, s: Settings) -> SignalResult:
    info = inspect_file(path, fs=s.load.fs)
    mode = info.mode if s.load.mode == "auto" else s.load.mode
    if mode != info.mode:
        raise RecordingError(
            f"Einstellung '{mode}' passt nicht zur Datei (erkannt: '{info.mode}')."
        )
    avail = info.duration_s - s.load.start_sec
    window = avail if s.load.duration is None else min(s.load.duration, avail)
    if window < MIN_WINDOW_S:
        raise RecordingError(
            f"Zeitfenster zu kurz ({max(window, 0):.1f} s verfuegbar, mindestens {MIN_WINDOW_S:.0f} s "
            f"- die Aufnahme ist {info.duration_s:.1f} s lang)."
        )
    f = s.ecg_filter
    if mode == "1ch":                                # ein Kanal: kein Herzvektor, eigener Weg (core.single_lead)
        return SignalResult(info=info, df_analysis=single_lead.load_signal(info, s.load.start_sec, s.load.duration, f))
    if window >= long_recording.LONG_S and long_recording.available():
        try:
            return SignalResult(info=info, df_analysis=None, long=long_recording.open_long(path, mode, info.sep, s.load, f))
        except (KeyError, ValueError) as e:
            raise RecordingError(f"Verarbeitung fehlgeschlagen: {e}") from e
    kwargs = dict(
        mode=mode, fs=s.load.fs, sep=info.sep,
        start_sec=s.load.start_sec, duration=s.load.duration,
        use_zapline=f.use_zapline, fline=f.fline, nremove_zap=f.nremove_zap,
        hp_cutoff=f.hp_cutoff, hp_taps=f.hp_taps, lp_cutoff=f.lp_cutoff, lp_taps=f.lp_taps,   # Hochpass: nur Geometrie (Xg/Yg/Zg)
        # parse_subject_id raet bei fremden Dateinamen falsche IDs -> Dateiname verwenden
        subject_id_fn=lambda p: (Path(p).stem, Path(p).stem),
    )
    if mode == "12ch":
        kwargs.update(transform=s.load.transform, lead_order=LEAD_ORDER)
    try:
        df = vcg.load_and_process(str(path), **kwargs)
    except (KeyError, ValueError) as e:
        raise RecordingError(f"Verarbeitung fehlgeschlagen: {e}") from e
    return SignalResult(info=info, df_analysis=df)


def _run_beats(sig: SignalResult, detector_1ch: str = "envelope", progress=None) -> BeatResult:
    if sig.long is not None:
        try:
            ann, df_r, notes = long_recording.analyze_long(sig.long, sig.info, progress)
        except ValueError as e:
            raise RecordingError(f"Verarbeitung fehlgeschlagen: {e}") from e
        return BeatResult(df_analysis=None, df_annotations=ann, df_r=df_r, df_rr_raw=vcg.build_rr_dataframe(df_r), notes=notes)
    if sig.info.mode == "1ch":
        ann, df_r, df_rr = single_lead.beat_tables(sig.df_analysis, detector_1ch)
        return BeatResult(df_analysis=sig.df_analysis, df_annotations=ann, df_r=df_r, df_rr_raw=df_rr)
    df, dt = vcg.compute_vcg_kinematics(sig.df_analysis.copy())
    df.attrs["fs"] = sig.df_analysis.attrs.get("fs", 1.0 / dt)
    r_times, _ = vcg.detect_r_peaks(df)
    if len(r_times) < 10:
        raise RecordingError(f"Nur {len(r_times)} Herzschlaege erkannt - Signalqualitaet oder Filter pruefen.")
    r_turn, _ = vcg.detect_r_turn(df, r_times)
    ann = vcg.annotate_all_beats(df, r_times, r_turn)
    df_r = vcg.compute_beat_rotation(ann, df)
    df_rr = vcg.build_rr_dataframe(df_r)
    return BeatResult(df_analysis=df, df_annotations=ann, df_r=df_r, df_rr_raw=df_rr)


def warm_up() -> threading.Thread:
    """ZapLine (meegkit) laedt beim ersten Import scikit-learn und matplotlib nach (~1 s). Im Hintergrund vorab laden, damit die
    erste Datei nicht darauf wartet."""
    def load():
        try:
            from meegkit import dss  # noqa: F401
        except Exception:                            # fehlt es, meldet sich load_and_process mit einer klaren Meldung
            pass
    t = threading.Thread(target=load, name="warm-up", daemon=True)
    t.start()
    return t


class Analysis:
    """Haelt eine Datei und die Zwischenergebnisse; ``run(settings)`` nutzt den Cache."""

    def __init__(self, path):
        self.path = Path(path)
        self._cache: dict = {}

    def _stage(self, name: str, key: str, fn):
        hit = self._cache.get(name)
        if hit and hit[0] == key:
            return hit[1], True
        value = fn()
        self._cache[name] = (key, value)
        # alle spaeteren Stufen sind damit ungueltig
        order = ["signal", "beats", "artifacts"]
        for later in order[order.index(name) + 1:]:
            self._cache.pop(later, None)
        return value, False

    def run(self, settings: Settings, progress: Optional[Progress] = None) -> AnalysisResult:
        safe_console()                       # vcgsuite druckt Sonderzeichen; cp1252-stdout (Windows) darf nicht abbrechen
        settings.validate()
        say = progress or (lambda *_: None)
        mtime = self.path.stat().st_mtime if self.path.exists() else None

        k1 = _key(str(self.path), mtime, asdict(settings.load), asdict(settings.ecg_filter))
        say("Laden, Filtern, Transformieren", 0.05)
        sig, _ = self._stage("signal", k1, lambda: _run_signal(self.path, settings))

        det = settings.beats.detector_1ch if sig.info.mode == "1ch" else None   # 3D: immer vcgsuite, kein Neurechnen
        k2 = _key(k1, det)
        say("Herzschlaege erkennen und annotieren", 0.35)
        beats, _ = self._stage("beats", k2, lambda: _run_beats(
            sig, det or "envelope", lambda x: say("Herzschlaege erkennen und annotieren", 0.35 + 0.55 * x)))

        art_s = settings.artifacts
        k3 = _key(k2, asdict(art_s))
        say("Artefakte", 0.9)

        def _artifacts():
            if not art_s.enabled:
                return None
            if art_s.method == "resp_model":
                art = detect_resp_model(beats.df_rr_raw, art_s, correct=art_s.correct)
            else:                                     # Korrektur wie beim Atemphasen-Vergleich (plan_correction)
                art = detect_and_correct(beats.df_rr_raw, usable_features(art_s.features, beats.df_rr_raw.columns),
                                         window_drr=art_s.window_drr, window_mrr=art_s.window_mrr, a=art_s.a,
                                         correct=False)
                art.df = update_correction(art, beats.df_rr_raw, art_s.correct)
            art.params = replace(art_s, features=list(art_s.features))
            return art
        art, _ = self._stage("artifacts", k3, _artifacts)

        warnings = list(beats.notes)
        if beats.df_rr_raw.attrs.get("detector_note"):
            warnings.append(beats.df_rr_raw.attrs["detector_note"])
        if art is not None and art.warning:
            warnings.append(art.warning)
        say("Fertig", 1.0)
        result = AnalysisResult(
            info=sig.info, settings=settings, df_analysis=beats.df_analysis,
            df_annotations=beats.df_annotations, df_r=beats.df_r,
            df_rr=art.df if art is not None else beats.df_rr_raw,
            df_rr_raw=beats.df_rr_raw, artifacts=art, warnings=warnings, long=sig.long,
        )
        if art is not None and (art.manual_add or art.manual_remove):
            apply_manual(result)                    # manuelle Klicks bleiben bei Cache-Treffern erhalten
        return result
