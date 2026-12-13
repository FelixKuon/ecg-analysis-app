import os
from pathlib import Path

import numpy as np
import pytest

from ecg_breathing_app.core.loading import RecordingError
from ecg_breathing_app.core.pipeline import Analysis
from ecg_breathing_app.core.settings import Settings


def test_easi_end_to_end(easi_file):
    path, beats = easi_file
    res = Analysis(path).run(Settings())
    assert res.info.mode == "easi"
    assert abs(len(res.df_rr) - len(beats)) <= 3
    assert abs(res.df_rr.RR_interval.mean() - np.diff(beats).mean()) < 0.03
    assert {"Time", "RR_interval", "Rpeak_r", "Rpeak_ca", "RR_derived"} <= set(res.df_rr.columns)


@pytest.mark.parametrize("transform", ["IDT", "KORS", "QLSV", "PLSV"])
def test_12ch_all_transforms(ecg12_file, transform):
    path, beats = ecg12_file
    s = Settings(); s.load.transform = transform
    res = Analysis(path).run(s)
    assert res.info.mode == "12ch"
    assert res.df_analysis.attrs["transform"] == transform
    assert abs(len(res.df_rr) - len(beats)) <= 3


def test_mode_mismatch_is_clear_error(easi_file):
    s = Settings(); s.load.mode = "12ch"
    with pytest.raises(RecordingError, match="passt nicht"):
        Analysis(easi_file[0]).run(s)


def test_window_selection(easi_file):
    s = Settings(); s.load.start_sec = 10; s.load.duration = 30
    res = Analysis(easi_file[0]).run(s)
    assert abs(res.df_analysis.Time.iloc[-1] - 30) < 0.1


def test_too_short_window(easi_file):
    s = Settings(); s.load.duration = 2
    with pytest.raises(RecordingError, match="zu kurz"):
        Analysis(easi_file[0]).run(s)


def test_stage_cache(easi_file):
    a = Analysis(easi_file[0])
    r1 = a.run(Settings())
    s2 = Settings(); s2.artifacts.enabled = True
    r2 = a.run(s2)
    assert r2.df_analysis is r1.df_analysis            # Stufen 1+2 wiederverwendet
    assert r2.artifacts is not None and r1.artifacts is None
    s3 = Settings(); s3.ecg_filter.lp_cutoff = 30.0
    r3 = a.run(s3)
    assert r3.df_analysis is not r1.df_analysis        # Filter geaendert -> neu


def test_artifact_marking_does_not_change_rr(easi_file):
    s = Settings(); s.artifacts.enabled = True; s.artifacts.correct = False
    res = Analysis(easi_file[0]).run(s)
    assert res.df_rr.equals(res.df_rr_raw)


def test_progress_callback(easi_file):
    seen = []
    Analysis(easi_file[0]).run(Settings(), progress=lambda m, f: seen.append((m, f)))
    assert seen[-1][1] == 1.0 and [f for _, f in seen] == sorted(f for _, f in seen)


REAL = os.environ.get("ECG_APP_REAL_FILE")


@pytest.mark.skipif(not REAL, reason="ECG_APP_REAL_FILE nicht gesetzt")
def test_real_file_regression():
    """Echte Aufnahme (nur lokal). Sollwerte aus einem frueheren Lauf per ``ECG_APP_REAL_BEATS`` (Schlaege, +-2) und
    ``ECG_APP_REAL_HR`` (mittlere HF in 1/min, +-1); ohne sie nur Plausibilitaet."""
    res = Analysis(Path(REAL)).run(Settings())
    n, hr = len(res.df_rr), 60 / res.df_rr.RR_interval.mean()
    assert n > 10 and 30 < hr < 220
    if os.environ.get("ECG_APP_REAL_BEATS"):
        assert abs(n - int(os.environ["ECG_APP_REAL_BEATS"])) <= 2
    if os.environ.get("ECG_APP_REAL_HR"):
        assert abs(hr - float(os.environ["ECG_APP_REAL_HR"])) < 1.0


def test_start_beyond_end(easi_file):
    s = Settings(); s.load.start_sec = 58
    with pytest.raises(RecordingError, match="zu kurz"):
        Analysis(easi_file[0]).run(s)


def test_cp1252_stdout_does_not_break_processing(easi_file, monkeypatch):
    """Windows-Fall (Selbsttest des Windows-Builds): stdout cp1252, vcgsuite druckt '→'. Die Pipeline sichert die Konsole
    selbst ab (core.console.safe_console), auch fuer Skripte ohne GUI."""
    import io
    import sys

    def cp1252():
        return io.TextIOWrapper(io.BytesIO(), encoding="cp1252", errors="strict")

    raw = cp1252()
    with pytest.raises(UnicodeEncodeError):
        print("→", file=raw)                                       # so brach es vorher mitten in vcgsuite ab
    monkeypatch.setattr(sys, "stdout", cp1252())
    res = Analysis(easi_file[0]).run(Settings())
    assert len(res.df_rr) > 10
