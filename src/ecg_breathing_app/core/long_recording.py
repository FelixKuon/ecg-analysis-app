"""Lange Aufnahmen (24-Stunden-EKG): blockweise auswerten statt das ganze Signal im Speicher zu halten.

Ab ``LONG_S`` rechnet ``vcgsuite.LongRecording`` (ab 0.5.0) die Kette in Bloecken zu 30 min mit Rand. Im Speicher bleiben die Tabellen je
Schlag; Signalausschnitte fuer die Plots rechnet ``LongSignal.between`` bei Bedarf (die zuletzt gebrauchten Bloecke bleiben gemerkt). Je
Block entstehen gleich die VCG-Tabelle, die Grundlinien und die R-Vektoren, damit das Signal nicht ein zweites Mal gefiltert werden muss.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
import pandas as pd
import vcgsuite as vcg
from vcgsuite.config import LEAD_ORDER

LONG_S = 2 * 3600.0            # ab dieser Dauer blockweise (kuerzer: am Stueck, Zahlen wie bisher)
MAX_SIGNAL_S = 3600.0          # laengster Signalausschnitt, den ein Plot anfordern darf
BASE_COLS = ["bx", "by", "bz", "src", "kind"]
R_COLS = ["Rx", "Ry", "Rz"]


def available() -> bool:
    return hasattr(vcg, "LongRecording")


def default_workers() -> int:
    """Bloecke gleichzeitig: bis zu drei (je rund 0,4 GB), auf kleinen Rechnern einer."""
    n = os.cpu_count() or 1
    return 3 if n >= 6 else 2 if n >= 4 else 1


@dataclass
class LongSignal:
    """Ersatz fuer ``df_analysis`` einer langen Aufnahme."""
    rec: "vcg.LongRecording"
    columns: tuple = ()
    attrs: dict = field(default_factory=dict)
    table: Optional[pd.DataFrame] = None         # wie core.vcg.compute_vcg_table
    baselines: Optional[pd.DataFrame] = None     # wie core.vcg.beat_baselines
    r_vec: Optional[np.ndarray] = None           # (X, Y, Z) an der R-Zacke, Zeilen wie die Annotation

    def between(self, t0: float, t1: float) -> pd.DataFrame:
        return self.rec.window(t0, t1)


def open_long(path, mode: str, sep: str, load, filt) -> LongSignal:
    opts = dict(use_zapline=filt.use_zapline, fline=filt.fline, nremove_zap=filt.nremove_zap, hp_cutoff=filt.hp_cutoff,
                hp_taps=filt.hp_taps, lp_cutoff=filt.lp_cutoff, lp_taps=filt.lp_taps)
    if mode == "12ch":
        opts["transform"] = load.transform
    rec = vcg.LongRecording.from_file(str(path), mode=mode, fs=load.fs, sep=sep, start_sec=load.start_sec, duration=load.duration,
                                      lead_order=LEAD_ORDER, **opts)
    probe = rec.window(0.0, 1.0)
    return LongSignal(rec=rec, columns=tuple(probe.columns), attrs=dict(probe.attrs))


def analyze_long(sig: LongSignal, info, progress: Optional[Callable[[float], None]] = None) -> tuple:
    """Alle Bloecke auswerten -> (df_annotations, df_r, Hinweise); Tabelle, Grundlinien und R-Vektoren landen in ``sig``."""
    from .heartvector import nearest_index
    from .pipeline import AnalysisResult
    from .settings import Settings
    from .vcg import beat_baselines, compute_vcg_table

    def per_block(df, ann, rot, _tab):
        part = AnalysisResult(info=info, settings=Settings(), df_analysis=df, df_annotations=ann, df_r=rot, df_rr=None, df_rr_raw=None)
        tab = compute_vcg_table(part)
        base = beat_baselines(part).loc[ann["beat_id"].to_numpy(), BASE_COLS].reset_index(drop=True)
        i = nearest_index(df["Time"].to_numpy(float), ann["t_R_peak+"].to_numpy(float))
        rvec = pd.DataFrame(df[["X", "Y", "Z"]].to_numpy(float)[i], columns=R_COLS)
        return pd.concat([tab.drop(columns="beat_id"), base, rvec], axis=1)
    res = sig.rec.analyze(features=False, boundaries=False, workers=default_workers(), progress=progress, per_block=per_block)
    ids = res.annotations["beat_id"].to_numpy()
    sig.r_vec = res.extra[R_COLS].to_numpy(float)
    sig.baselines = res.extra[BASE_COLS].set_axis(ids)
    sig.table = res.extra.drop(columns=[*BASE_COLS, *R_COLS, "beat_id"], errors="ignore")
    sig.table.insert(0, "beat_id", ids)
    notes = [f"{_clock(a)}–{_clock(b)}: nicht ausgewertet ({why})." for a, b, why in res.skipped]
    if sig.rec.n_filled:
        notes.append(f"{sig.rec.n_filled} fehlende Messwerte ueberbrueckt.")
    return res.annotations, res.rotation, notes


def _clock(s: float) -> str:
    return f"{int(s // 3600)}:{int(s % 3600 // 60):02d} h"
