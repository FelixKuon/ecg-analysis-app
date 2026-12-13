import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from vcgsuite.hrv.helpers import compute_hrv_full

from ecg_breathing_app.core.hrv import HrvError, dfa_alpha1, sample_entropy, window_hrv


def rr_table(duration=300.0, f=0.25, amp_ms=30.0, hr=70.0, noise_ms=2.0, seed=0):
    """Beat-Tabelle, RR = Grundwert + Sinus (Amplitude amp_ms bei f Hz) + Rauschen."""
    rng = np.random.default_rng(seed)
    t, tb = [], 0.0
    while tb < duration:
        tb += 60 / hr + amp_ms / 1000 * np.sin(2 * np.pi * f * tb) + rng.normal(0, noise_ms / 1000)
        t.append(tb)
    t = np.array(t)
    return pd.DataFrame({"Time": t, "RR_interval": np.diff(t, prepend=t[0] - 60 / hr)})


@pytest.fixture(scope="module")
def df_hf():
    return rr_table(f=0.25, amp_ms=30)


# ── Gegenprobe gegen die Bibliothek ───────────────────────────────────────

def test_matches_library_on_clean_window(df_hf):
    w = df_hf[(df_hf.Time >= 60) & (df_hf.Time <= 240)]
    res = window_hrv(df_hf, 60, 240)
    lib = compute_hrv_full(w.RR_interval.to_numpy())
    assert res.mean_rr_ms == pytest.approx(lib["mean_rr"] * 1e3)
    assert res.sdnn_ms == pytest.approx(lib["sdnn"] * 1e3)
    assert res.rmssd_ms == pytest.approx(lib["rmssd"] * 1e3)
    assert res.pnn50_pct == pytest.approx(lib["pnn50"])
    assert res.sd1_ms == pytest.approx(lib["SD1"] * 1e3)
    assert res.sd2_ms == pytest.approx(lib["SD2"] * 1e3)
    assert res.stress_index == pytest.approx(lib["SI"])
    assert res.pns_index == pytest.approx(lib["PNS_index"])
    assert res.sns_index == pytest.approx(lib["SNS_index"])


# ── Frequenzbereich ───────────────────────────────────────────────────────

def test_hf_power_of_sine(df_hf):
    res = window_hrv(df_hf, 30, 270)
    assert res.hf_ms2 == pytest.approx(30 ** 2 / 2, rel=0.15)     # Varianz einer Sinus = A^2/2
    assert res.lf_ms2 < 0.1 * res.hf_ms2
    assert res.lf_hf < 0.2 and res.hf_nu > 80


def test_lf_power_of_slow_sine():
    df = rr_table(f=0.1, amp_ms=40)
    res = window_hrv(df, 30, 270)
    assert res.lf_ms2 == pytest.approx(40 ** 2 / 2, rel=0.15)
    assert res.lf_hf > 5


def test_resp_band_with_slow_breathing_warns():
    df = rr_table(f=0.1, amp_ms=40)
    res = window_hrv(df, 30, 270, f_resp=0.1)
    assert res.resp_band_ms2 == pytest.approx(40 ** 2 / 2, rel=0.15)
    assert any("LF-Band" in n for n in res.notes)
    res2 = window_hrv(rr_table(f=0.25), 30, 270, f_resp=0.25)
    assert not any("LF-Band" in n for n in res2.notes)


def test_band_availability_by_window_length():
    df = rr_table()
    r = window_hrv(df, 100, 120)                    # ~20 s: gar kein Band aufloesbar
    assert r.hf_ms2 is None and r.lf_ms2 is None and r.lf_hf is None and any("HF nicht berechnet" in n for n in r.notes)
    r = window_hrv(df, 100, 140)                    # 40 s: HF ja (eingeschraenkt), LF nein
    assert r.hf_ms2 is not None and r.lf_ms2 is None
    assert any("HF eingeschränkt" in n for n in r.notes) and any("LF nicht berechnet" in n for n in r.notes)
    r = window_hrv(df, 100, 160)                    # 60 s: HF voll, LF eingeschraenkt, kein VLF
    assert r.hf_ms2 is not None and r.lf_ms2 is not None and r.lf_hf is not None and r.vlf_ms2 is None
    assert not any(n.startswith("HF eingeschränkt") for n in r.notes)
    assert any(n.startswith("LF eingeschränkt") for n in r.notes) and any("ohne VLF" in n for n in r.notes)
    r = window_hrv(df, 0, 200)                      # 200 s: LF ohne Hinweis? (< 120 s empfohlen -> ja ok), VLF eingeschraenkt
    assert r.vlf_ms2 is not None and any("VLF eingeschränkt" in n for n in r.notes)
    assert not any(n.startswith("LF eingeschränkt") for n in r.notes)
    r = window_hrv(df, 0, 300)
    assert r.vlf_ms2 is not None and not any("eingeschränkt" in n for n in r.notes)


def test_60s_window_values_match_theory():
    """60-s-Fenster liefert brauchbare HF- und LF-Leistung (Sinus A^2/2)."""
    hf = window_hrv(rr_table(f=0.25, amp_ms=30), 100, 160)
    assert hf.hf_ms2 == pytest.approx(450, rel=0.25) and hf.lf_ms2 < 0.15 * hf.hf_ms2
    lf = window_hrv(rr_table(f=0.1, amp_ms=40), 100, 160)
    assert lf.lf_ms2 == pytest.approx(800, rel=0.3) and lf.lf_hf > 3


def test_psd_window_60s_resolves_hf():
    df = rr_table(f=0.25, amp_ms=30)
    res = window_hrv(df, 100, 160)
    assert res.hf_ms2 == pytest.approx(30 ** 2 / 2, rel=0.25)


# ── Ausschluss ────────────────────────────────────────────────────────────

def test_exclusion_removes_outlier_effect():
    df = rr_table(f=0.25, amp_ms=20)
    clean = window_hrv(df, 30, 270)
    d2 = df.copy(); idx = d2.index[(d2.Time > 100) & (d2.Time < 102)][0]
    d2.loc[idx, "RR_interval"] += 0.6
    mask = np.zeros(len(d2), bool); mask[idx] = True
    dirty = window_hrv(d2, 30, 270)
    fixed = window_hrv(d2, 30, 270, exclude=mask)
    assert dirty.rmssd_ms > 1.3 * clean.rmssd_ms
    assert fixed.rmssd_ms == pytest.approx(clean.rmssd_ms, rel=0.1)
    assert fixed.n_excluded == 1 and fixed.n_beats == clean.n_beats - 1
    assert any("ausgeschlossen" in n for n in fixed.notes)


def test_exclude_length_mismatch(df_hf):
    with pytest.raises(ValueError):
        window_hrv(df_hf, 0, 100, exclude=np.zeros(3, bool))


def test_too_few_beats(df_hf):
    with pytest.raises(HrvError, match="Zu wenige"):
        window_hrv(df_hf, 100, 105)
    with pytest.raises(HrvError):
        window_hrv(df_hf, 1000, 1100)


def test_nan_rr_is_excluded(df_hf):
    d = df_hf.copy(); d.loc[d.index[100], "RR_interval"] = np.nan
    res = window_hrv(d, 0, 300)
    assert res.n_excluded == 1 and np.isfinite(res.rmssd_ms)


# ── Nichtlinear ───────────────────────────────────────────────────────────

def test_sampen_white_noise_vs_sine():
    rng = np.random.default_rng(0)
    assert sample_entropy(rng.normal(size=600)) == pytest.approx(2.2, abs=0.35)
    assert sample_entropy(np.sin(np.linspace(0, 40 * np.pi, 600))) < 0.3
    assert sample_entropy(np.ones(100)) is None


def test_dfa_noise_vs_random_walk():
    rng = np.random.default_rng(0)
    x = rng.normal(size=1000)
    assert dfa_alpha1(x) == pytest.approx(0.5, abs=0.15)
    assert dfa_alpha1(np.cumsum(x)) == pytest.approx(1.5, abs=0.2)
    assert dfa_alpha1(np.ones(5)) is None


def test_nonlinear_skipped_for_short_windows():
    df = rr_table()
    res = window_hrv(df, 100, 120)                  # ~23 Beats
    assert res.sampen is None and res.dfa_alpha1 is None
    assert any("SampEn" in n for n in res.notes)
    res = window_hrv(df, 0, 300)
    assert res.sampen is not None and res.dfa_alpha1 is not None


def test_sd1_sd2_consistency(df_hf):
    res = window_hrv(df_hf, 0, 300)
    assert res.sd1_ms == pytest.approx(res.rmssd_ms / np.sqrt(2), rel=0.02)
    assert res.sd1_sd2 == pytest.approx(res.sd1_ms / res.sd2_ms)


# ── Ausgabeformat ─────────────────────────────────────────────────────────

def test_record_and_table(df_hf):
    res = window_hrv(df_hf, 0, 300, f_resp=0.25)
    rec = res.to_record()
    assert len(rec) == len(set(rec)) and rec["t0_s"] == 0 and "rmssd_ms" in rec
    rows = res.table_rows()
    assert {g for g, _, _ in rows} == {"time", "frequency", "nonlinear", "ans"}
    assert len(rows) == sum(len(v) for v in res.GROUPS.values())
    pd.DataFrame([rec])                                   # CSV-faehig


def test_plot_arrays_present(df_hf):
    res = window_hrv(df_hf, 0, 300)
    assert len(res.t_beats) == len(res.rr_ms) == len(res.valid) and len(res.psd_f) == len(res.psd) > 0


# ── echte Aufnahme ────────────────────────────────────────────────────────

REAL = os.environ.get("ECG_APP_REAL_FILE")


@pytest.mark.skipif(not REAL, reason="ECG_APP_REAL_FILE nicht gesetzt")
def test_real_file_runs_and_matches_library():
    from ecg_breathing_app.core.pipeline import Analysis
    from ecg_breathing_app.core.settings import Settings
    rr = Analysis(Path(REAL)).run(Settings()).df_rr
    for t0, t1 in [(30, 90), (200, 320)]:
        res = window_hrv(rr, t0, t1)
        w = rr[(rr.Time >= t0) & (rr.Time <= t1)]
        assert res.rmssd_ms == pytest.approx(compute_hrv_full(w.RR_interval.to_numpy())["rmssd"] * 1e3)
