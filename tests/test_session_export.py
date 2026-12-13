import json

import numpy as np
import pandas as pd
import pytest

from ecg_breathing_app.core.edr import EdrError
from ecg_breathing_app.core.export import beats_table, export_bundle, hrv_windows_table, ridge_table
from ecg_breathing_app.core.pipeline import Analysis
from ecg_breathing_app.core.protocol import Protocol
from ecg_breathing_app.core.session import clamp_window, compute_derived, default_window
from ecg_breathing_app.core.settings import EdrSettings, Settings


@pytest.fixture(scope="module")
def res(easi_file):
    s = Settings(); s.artifacts.enabled = True
    return Analysis(easi_file[0]).run(s)


def test_default_and_clamp(res):
    es = EdrSettings(window_s=30)
    t0, t1 = default_window(res, es)
    assert t1 - t0 == pytest.approx(30)
    assert clamp_window(res, -50, 1e6)[0] == pytest.approx(res.df_rr.Time.iloc[0])
    with pytest.raises(EdrError, match="zu kurz"):
        clamp_window(res, 20, 25)
    with pytest.raises(EdrError):
        clamp_window(res, 1000, 1100)


def test_compute_derived(res):
    d = compute_derived(res, EdrSettings(window_s=30), (10, 40))
    assert d.window == (10, 40) and d.hrv is not None and d.summary.n_beats > 15
    assert d.edr.channel == "Rpeak_r" and len(d.scalo.ridge) == len(d.edr.t)


def test_derived_hrv_error_is_captured_not_raised(res):
    d = compute_derived(res, EdrSettings(), (10, 20.5))
    assert d.hrv is None or d.hrv_error == ""     # 10 s mit ~12 Beats: je nach Beatzahl; darf nicht werfen


def test_derived_warns_for_protocol_vs_filter(res):
    d = compute_derived(res, EdrSettings(channel="RR_derived", f_low=0.15), (10, 50), protocol=Protocol.staircase(6, 16, 2, 60))
    assert d.warnings
    d2 = compute_derived(res, EdrSettings(channel="RR_derived", f_low=0.05), (10, 50), protocol=Protocol.staircase(6, 16, 2, 60))
    assert not d2.warnings


def test_exclude_from_hrv_option(easi_file):
    s = Settings(); s.artifacts.enabled = True; s.artifacts.exclude_from_hrv = True
    r = Analysis(easi_file[0]).run(s)
    r.artifacts.mask[20] = True
    d = compute_derived(r, EdrSettings(), (5, 50))
    assert d.hrv.n_excluded >= 1
    s.artifacts.exclude_from_hrv = False
    r2 = Analysis(easi_file[0]).run(s)
    r2.artifacts.mask[20] = True
    assert compute_derived(r2, EdrSettings(), (5, 50)).hrv.n_excluded == 0


def test_beats_table(res):
    t = beats_table(res)
    assert len(t) == len(res.df_rr_raw) and set(t.artifact) <= {0, 1}
    assert {"time_s", "rr_raw_ms", "rr_used_ms", "rpeak_r", "rpeak_ca"} <= set(t.columns)


def test_ridge_table_and_hrv_windows(res):
    d = compute_derived(res, EdrSettings(), (5, 50))
    t = ridge_table(d)
    assert len(t) == len(d.edr.t) and np.allclose(t.ridge_bpm, t.ridge_hz * 60, equal_nan=True)
    w = hrv_windows_table(res, [(5, 50), (50, 52)])
    assert len(w) == 2 and "rmssd_ms" in w and "error" in w and isinstance(w.error.iloc[1], str)


def test_export_bundle(res, tmp_path):
    d = compute_derived(res, EdrSettings(), (5, 50))
    p = Protocol.staircase(6, 8, 2, 20, onset_s=5)
    written = export_bundle(tmp_path / "out", res, d, p)
    assert {"beats.csv", "edr_ridge.csv", "hrv_window.csv", "protocol_vs_measured.csv", "hrv_by_stage.csv",
            "settings.json", "info.json", "vcg_features.csv", "vcg_window.csv"} == set(written)
    for n in written:
        assert (tmp_path / "out" / n).stat().st_size > 10
    info = json.loads((tmp_path / "out" / "info.json").read_text())
    assert info["n_beats"] == len(res.df_rr_raw) and info["mode"] == "easi"
    import vcgsuite

    from ecg_breathing_app import __version__
    assert info["app_version"] == __version__ and info["vcgsuite_version"] == vcgsuite.__version__
    assert info["filters"]["annotation_hp_hz"] == 1.5 and info["filters"]["geometry_hp_hz"] == res.settings.ecg_filter.hp_cutoff
    vcg = pd.read_csv(tmp_path / "out" / "vcg_features.csv")
    assert {"theta_QT_D", "baseline_kind", "QT_t3", "VM_dihedral", "t_T_off_t3"} <= set(vcg.columns)
    assert Settings.load_file(tmp_path / "out" / "settings.json") == res.settings
    assert len(pd.read_csv(tmp_path / "out" / "hrv_by_stage.csv")) == 2


def test_export_without_protocol(res, tmp_path):
    d = compute_derived(res, EdrSettings(), (5, 50))
    assert "protocol_vs_measured.csv" not in export_bundle(tmp_path, res, d, None)


# ── HRV nur aus RR-Intervallen ────────────────────────────────────────────

def _hrv_core(d):
    rec = d.hrv.to_record()
    rec.pop("resp_band_ms2")                         # haengt (gewollt) an der Atemfrequenz aus dem EDR
    return rec


def test_hrv_independent_of_edr_channel_and_filter(res):
    """EDR-Kanaele/-Filter dienen nur der Atemfrequenz; alle HRV-Kennwerte kommen aus den RR-Intervallen."""
    base = _hrv_core(compute_derived(res, EdrSettings(channel="Rpeak_r"), (5, 50)))
    for es in (EdrSettings(channel="Rpeak_ca"), EdrSettings(channel="RR_derived", f_low=0.15),
               EdrSettings(channel="Rpeak_r", filter_type="bp", f_low=0.05, f_high=0.4, order=2),
               EdrSettings(channel="Rpeak_r", filter_type="none")):
        assert _hrv_core(compute_derived(res, es, (5, 50))) == base


def test_hrv_ignores_rpeak_columns(res):
    from ecg_breathing_app.core.hrv import window_hrv
    a = window_hrv(res.df_rr, 5, 50).to_record()
    altered = res.df_rr.copy()
    altered["Rpeak_r"] = altered["Rpeak_r"] * 3 + 5; altered["Rpeak_ca"] = 0.0
    assert window_hrv(altered, 5, 50).to_record() == a
