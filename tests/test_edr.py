import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from vcgsuite.hrv.analysis import _compute_cwt

from ecg_breathing_app.core.edr import (EdrError, build_edr, beat_series_uniform, check_band_vs_rates,
                                        check_filter_vs_rates, compute_scalogram, filter_gain_db, heart_rate_track,
                                        hr_band_hz, hr_weight, narrowband_amplitude, rr_amplitude_coupling,
                                        sliding_spectrum, smooth_rate, spectrum_ridge, window_summary)
from ecg_breathing_app.core.settings import EdrSettings, Settings
from synth import synth_beats


def make_rr(duration=240.0, f_fn=lambda t: 0.1, rsa_ms=40.0, edr_amp=0.08, noise_ms=3.0, seed=0, hr=70.0):
    """Beat-Tabelle mit RSA (RR) und R-Amplitude, beide mit Atemphase phi(t)=int f dt."""
    rng = np.random.default_rng(seed)
    t, tb, phase = [], 0.5, 0.0
    ts = np.arange(0, duration + 1, 0.01)
    phi = np.cumsum([f_fn(x) for x in ts]) * 0.01 * 2 * np.pi
    ph = lambda x: np.interp(x, ts, phi)
    while tb < duration:
        t.append(tb)
        tb += 60 / hr + rsa_ms / 1000 * np.sin(ph(tb)) + rng.normal(0, noise_ms / 1000)
    t = np.array(t)
    rr = np.diff(t, prepend=t[0] - 60 / hr)
    return pd.DataFrame({"Time": t, "RR_interval": rr, "RR_derived": rr,
                         "Rpeak_r": 1 + edr_amp * np.sin(ph(t)) + rng.normal(0, 0.01, len(t)),
                         "Rpeak_ca": 2.5 + 0.2 * np.sin(ph(t)) + rng.normal(0, 0.02, len(t))})


@pytest.fixture(scope="module")
def rr_fixed():
    return make_rr()


@pytest.fixture(scope="module")
def rr_sweep():
    # 6 -> 16/min linear ueber 300 s
    return make_rr(duration=300, f_fn=lambda t: (6 + 10 * min(t, 300) / 300) / 60)


# ── Filter ────────────────────────────────────────────────────────────────

def test_build_edr_uniform_grid_and_zero_mean(rr_fixed):
    e = build_edr(rr_fixed, EdrSettings())
    assert np.allclose(np.diff(e.t), 0.25)
    assert abs(e.signal.mean()) < 0.05 * e.signal.std()


@pytest.mark.parametrize("ch", ["Rpeak_ca", "Rpeak_r", "RR_derived"])
def test_all_channels(rr_fixed, ch):
    e = build_edr(rr_fixed, EdrSettings.for_channel(ch))
    assert e.channel == ch and np.isfinite(e.signal).all()


def test_defaults_rr_derived_is_005():
    assert EdrSettings.for_channel("RR_derived").f_low == 0.05
    assert EdrSettings.for_channel("Rpeak_r").f_low == 0.03


def test_filter_none_and_bandpass(rr_fixed):
    assert np.isfinite(build_edr(rr_fixed, EdrSettings(filter_type="none")).signal).all()
    e = build_edr(rr_fixed, EdrSettings(filter_type="bp", f_low=0.05, f_high=0.3, order=2))
    assert e.signal.std() > 0


def test_unknown_channel_and_missing_column(rr_fixed):
    with pytest.raises(EdrError):
        build_edr(rr_fixed, EdrSettings(channel="foo"))
    with pytest.raises(EdrError, match="fehlt"):
        build_edr(rr_fixed.drop(columns=["Rpeak_r"]), EdrSettings())


def test_too_few_beats(rr_fixed):
    with pytest.raises(EdrError, match="Zu wenige"):
        build_edr(rr_fixed.iloc[:10], EdrSettings())


def test_duplicate_times_are_dropped(rr_fixed):
    df = pd.concat([rr_fixed.iloc[:50], rr_fixed.iloc[49:]], ignore_index=True)
    assert np.isfinite(build_edr(df, EdrSettings()).signal).all()


def test_gain_and_warning_hp015_vs_slow_breathing():
    hp015 = EdrSettings(filter_type="hp", f_low=0.15)
    hp005 = EdrSettings(filter_type="hp", f_low=0.05)
    assert filter_gain_db(hp015, 6 / 60)[0] < -3                 # 6/min wird stark gedaempft
    assert filter_gain_db(hp005, 6 / 60)[0] > -3
    assert check_filter_vs_rates(hp015, [6 / 60, 16 / 60])        # Warnung
    assert "bei 6.0/min" in check_filter_vs_rates(hp015, [6 / 60, 16 / 60])[0]
    assert "ab 6.0 bis" in check_filter_vs_rates(hp015, [6 / 60, 8 / 60])[0]
    assert check_filter_vs_rates(hp005, [6 / 60, 16 / 60]) == []
    assert check_filter_vs_rates(EdrSettings(filter_type="none"), [0.05]) == []
    assert check_filter_vs_rates(hp015, [None, float("nan")]) == []


def test_hp015_really_kills_slow_rsa():
    """Konsistenz Gain-Vorhersage <-> tatsaechliche Filterung bei 6/min."""
    df = make_rr(duration=300, f_fn=lambda t: 0.1, rsa_ms=60, noise_ms=0.5)
    a = build_edr(df, EdrSettings(channel="RR_derived", f_low=0.05)).signal.std()
    b = build_edr(df, EdrSettings(channel="RR_derived", f_low=0.15)).signal.std()
    assert b < 0.6 * a


# ── Scalogramm / Ridge ────────────────────────────────────────────────────

def test_scalogram_matches_vcgsuite(rr_fixed):
    # volles Band, ohne Randmaske und ohne HF-angepasstes Atemband = Verhalten der Bibliothek
    e = build_edr(rr_fixed, EdrSettings(ridge_fmin=0.01, ridge_edge_s=0, hr_adaptive=False))
    s = compute_scalogram(e)
    f_ref, p_ref, r_ref = _compute_cwt(e.t, e.signal)
    assert np.allclose(s.freqs, f_ref) and np.allclose(s.power, p_ref) and np.allclose(s.ridge, r_ref)


def test_ridge_fixed_frequency(rr_fixed):
    s = compute_scalogram(build_edr(rr_fixed, EdrSettings()))
    inner = (s.t > 40) & (s.t < s.t[-1] - 40)
    assert abs(np.median(s.ridge[inner]) - 0.1) < 0.01


def test_ridge_tracks_sweep(rr_sweep):
    s = compute_scalogram(build_edr(rr_sweep, EdrSettings()))
    for t0 in (60, 150, 240):
        truth = (6 + 10 * t0 / 300) / 60
        assert abs(s.ridge[np.argmin(abs(s.t - t0))] - truth) < 0.02


def test_ridge_stays_in_breathing_band_on_noise():
    from ecg_breathing_app.core.edr import EdrSignal
    rng = np.random.default_rng(1)
    t = np.arange(0, 300, 0.25)
    sig = EdrSignal("Rpeak_r", t, rng.normal(size=len(t)), rng.normal(size=len(t)), 4.0, EdrSettings())
    r = compute_scalogram(sig).ridge
    assert np.nanmin(r) >= 0.05 - 1e-9


def test_ridge_masked_at_edges(rr_fixed):
    s = compute_scalogram(build_edr(rr_fixed, EdrSettings(ridge_edge_s=10)))
    n = int(10 * 4)
    assert np.isnan(s.ridge[:n]).all() and np.isnan(s.ridge[-n:]).all() and np.isfinite(s.ridge[n:-n]).all()
    assert np.isfinite(compute_scalogram(build_edr(rr_fixed, EdrSettings(ridge_edge_s=0))).ridge).all()


def test_spectrum_ridge_band_edge_is_not_a_peak():
    t = np.arange(0, 300, 0.25)
    f, tc, P = sliding_spectrum(t, np.sin(2 * np.pi * 0.04 * t))       # unter dem Suchband (0.07-0.45)
    assert np.isnan(spectrum_ridge(f, P, min_snr=1.0)).all()
    f, tc, P = sliding_spectrum(t, np.sin(2 * np.pi * 0.2 * t))
    assert np.nanmedian(spectrum_ridge(f, P)) == pytest.approx(0.2, abs=0.01)


def test_ridge_gate_on_noise():
    rng = np.random.default_rng(1)
    t = np.arange(0, 300, 0.25)
    from ecg_breathing_app.core.edr import EdrSignal
    sig = EdrSignal("Rpeak_r", t, rng.normal(size=len(t)), rng.normal(size=len(t)), 4.0,
                    EdrSettings(ridge_min_snr=8.0))
    assert np.isnan(compute_scalogram(sig).ridge).mean() > 0.5


# ── Gleitendes Spektrum ───────────────────────────────────────────────────

def test_sliding_spectrum_ridge(rr_sweep):
    t, y = beat_series_uniform(rr_sweep, "Rpeak_r")
    f, tc, P = sliding_spectrum(t, y, win_s=60)
    r = spectrum_ridge(f, P)
    k = np.argmin(abs(tc - 150))
    assert abs(r[k] - (6 + 10 * 150 / 300) / 60) < 0.02


def test_sliding_spectrum_too_short():
    t = np.arange(0, 30, 0.25)
    with pytest.raises(EdrError, match="kuerzer"):
        sliding_spectrum(t, np.sin(t), win_s=60)


def test_spectrum_ridge_noise_is_nan():
    rng = np.random.default_rng(2)
    t = np.arange(0, 300, 0.25)
    f, tc, P = sliding_spectrum(t, rng.normal(size=len(t)))
    assert np.isnan(spectrum_ridge(f, P, min_snr=15)).mean() > 0.7


# ── Schmalband ────────────────────────────────────────────────────────────

def test_narrowband_recovers_amplitude(rr_fixed):
    f = smooth_rate(*(lambda s: (s.t, s.ridge))(compute_scalogram(build_edr(rr_fixed, EdrSettings()))))
    nb = narrowband_amplitude(rr_fixed.Time.values, rr_fixed.RR_interval.values, f,
                              np.arange(60, 200, 10.0), scale=1000.0)
    assert abs(np.nanmedian(nb.amp) - 40) < 5
    assert np.nanmedian(nb.snr) > 5


def test_narrowband_noise_only_snr_near_one():
    df = make_rr(rsa_ms=0.0, noise_ms=20.0)
    nb = narrowband_amplitude(df.Time.values, df.RR_interval.values, lambda t: 0.1,
                              np.arange(60, 200, 5.0), scale=1000.0)
    assert np.nanmedian(nb.snr) < 2.5


def test_narrowband_few_beats_nan():
    nb = narrowband_amplitude(np.arange(5.0), np.ones(5), lambda t: 0.1, [2.0])
    assert np.isnan(nb.amp[0])


def test_smooth_rate_all_nan_raises():
    with pytest.raises(EdrError):
        smooth_rate(np.arange(10.0), np.full(10, np.nan))


# ── Fensterwerte ──────────────────────────────────────────────────────────

def test_window_summary(rr_fixed):
    s = compute_scalogram(build_edr(rr_fixed, EdrSettings()))
    w = window_summary(rr_fixed, s, 60, 120)
    assert abs(w.rpm - 6.0) < 0.6 and abs(w.rsa_narrowband_ms - 40) < 8 and w.notes == []


def test_window_summary_few_beats(rr_fixed):
    s = compute_scalogram(build_edr(rr_fixed, EdrSettings()))
    w = window_summary(rr_fixed, s, 100, 108)
    assert w.rsa_narrowband_ms is None and w.notes


def test_window_summary_flags_noise_floor():
    df = make_rr(rsa_ms=0.0, noise_ms=25.0)
    s = compute_scalogram(build_edr(df, EdrSettings(channel="RR_derived", f_low=0.05)))
    w = window_summary(df, s, 60, 120)
    assert w.rsa_snr is not None and any("Rauschboden" in n for n in w.notes) or w.rsa_snr > 2


# ── Atemband nach der Herzfrequenz ────────────────────────────────────────
# Szenarien wie tools/edr_vergleich.py: Amplitude (QRS_amp) traegt die Atmung, RR bei hoher HF vor allem Blutdruckwellen

def _rates(df, es, t_starts=range(30, 220, 30)):
    s = compute_scalogram(build_edr(df, es))
    return np.array([window_summary(df, s, a, a + 60).rpm or np.nan for a in t_starts]), s


def test_hr_band_examples():
    es = EdrSettings()
    lo, hi = hr_band_hz(120, es)
    assert lo * 60 == pytest.approx(7.5) and hi * 60 == pytest.approx(48)
    lo, hi = hr_band_hz(70, es)
    assert lo * 60 == pytest.approx(4.375) and hi * 60 == pytest.approx(28)


def test_heart_rate_track_follows_rr():
    df, _ = synth_beats(duration=200, hr=110, hr_drift_bpm=1.0, seed=1)
    t = np.arange(10, 190, 0.25)
    hr = heart_rate_track(df, t)
    assert hr.shape == t.shape and np.all(np.abs(hr - 110) < 6)
    assert heart_rate_track(df.drop(columns="RR_interval"), t) is None


def test_hr_weight_damps_blood_pressure_wave_at_high_hr():
    es = EdrSettings()
    f = np.array([0.1, 0.4])                      # Blutdruckwelle 6/min, Atmung 24/min
    w120 = hr_weight(f, np.array([120.0]), es)[:, 0]
    w65 = hr_weight(f, np.array([65.0]), es)[:, 0]
    assert w120[1] > 0.9 and w120[0] < 0.2        # HF 120: 6/min stark gedaempft, 24/min frei
    assert w65[0] > 0.3                           # HF 65: 6/min nur wenig (Rand des Bands, weiche Flanke)


def test_adaptive_band_finds_breathing_at_high_hr():
    """Belastung: HF 120, Atmung 24/min, RSA schwach, Blutdruckwelle (6/min) in RR stark und etwas in der Amplitude.
    Ohne Anpassung landet der Ridge der Amplitude bei ~6/min, mit Anpassung bei der Atmung."""
    df, true = synth_beats(hr=120, f_resp=0.4, rsa_ms=6, mayer_ms=25, amp_mod=0.10, amp_noise=0.08, amp_mayer=0.2, seed=0)
    fixed, _ = _rates(df, EdrSettings.for_channel("QRS_amp", hr_adaptive=False))
    adapt, s = _rates(df, EdrSettings.for_channel("QRS_amp"))
    assert np.nanmedian(fixed) < 10
    assert np.all(np.abs(adapt - np.median(true)) <= 2)
    assert s.band is not None and np.all(s.band[0] * 60 > 6.5)


def test_adaptive_band_keeps_slow_breathing_at_rest():
    df, true = synth_beats(hr=65, f_resp=0.1, rsa_ms=60, mayer_ms=15, seed=0)
    for ch in ("QRS_amp", "RR_derived"):
        r, _ = _rates(df, EdrSettings.for_channel(ch))
        assert np.all(np.abs(r - 6.0) <= 1), ch


def test_adaptive_band_tolerates_slow_breathing_at_high_hr_in_amplitude():
    """Grenzfall HF 115 bei 6/min (knapp unter dem Band): weiche Flanken daempfen nur, die Amplitude findet die Atmung."""
    df, _ = synth_beats(hr=115, f_resp=0.1, rsa_ms=15, mayer_ms=10, amp_mod=0.12, seed=0)
    r, _ = _rates(df, EdrSettings.for_channel("QRS_amp"))
    assert np.all(np.abs(r - 6.0) <= 1)


def test_adaptive_band_extends_wavelet_range_for_fast_breathing():
    df, true = synth_beats(hr=110, f_resp=0.6, rsa_ms=5, mayer_ms=20, seed=0)
    fixed, s0 = _rates(df, EdrSettings.for_channel("QRS_amp", hr_adaptive=False))
    adapt, s = _rates(df, EdrSettings.for_channel("QRS_amp"))
    assert s0.freqs[-1] == pytest.approx(0.5) and s.freqs[-1] > 0.75     # HF 110: Band bis 44/min
    assert np.nanmedian(np.abs(fixed - 36)) > 5 and np.all(np.abs(adapt - 36) <= 2)


def test_adaptive_band_unchanged_below_75_bpm(rr_fixed):
    s = compute_scalogram(build_edr(rr_fixed, EdrSettings()))
    assert s.freqs[-1] == pytest.approx(0.5) and s.band is not None   # HF 70: Wavelet-Bereich bleibt 0,01-0,5 Hz


def test_band_warning_and_coupling():
    es = EdrSettings.for_channel("QRS_amp")
    assert check_band_vs_rates(es, 120.0, [0.4]) == []
    assert "6/min" in check_band_vs_rates(es, 120.0, [0.1, 0.4])[0]
    assert check_band_vs_rates(EdrSettings(hr_adaptive=False), 120.0, [0.1]) == []
    df, _ = synth_beats(hr=120, f_resp=0.4, rsa_ms=6, mayer_ms=25, amp_mod=0.10, amp_noise=0.08, amp_mayer=0.2, seed=0)
    c = rr_amplitude_coupling(df, (60, 120), hr_bpm=120.0, es=es)
    assert c is not None and c.rr_peak_bpm < 10 and abs(c.coupled_bpm - 24) <= 3 and c.rr_not_resp


# ── Settings ──────────────────────────────────────────────────────────────

@pytest.mark.parametrize("patch", [
    {"edr": {"channel": "x"}}, {"edr": {"filter_type": "lp"}}, {"edr": {"f_low": 5.0}},
    {"edr": {"filter_type": "bp", "f_low": 0.1}}, {"edr": {"filter_type": "bp", "f_low": 0.3, "f_high": 0.1}},
    {"edr": {"order": 0}}, {"edr": {"ridge_edge_s": -1}}, {"edr": {"cwt_fmin": 0.6}}, {"edr": {"window_s": 2}},
    {"edr": {"prq_min": 1.5}}, {"edr": {"prq_min": 8, "prq_max": 6}}, {"edr": {"prq_max": 60}},
])
def test_edr_settings_validation(patch):
    with pytest.raises(ValueError):
        Settings.from_dict(patch)


def test_edr_settings_roundtrip(tmp_path):
    s = Settings(); s.edr = EdrSettings.for_channel("RR_derived", window_s=90.0)
    s.save(tmp_path / "p.json")
    assert Settings.load_file(tmp_path / "p.json") == s


# ── echte Aufnahme ────────────────────────────────────────────────────────

REAL = os.environ.get("ECG_APP_REAL_FILE")


@pytest.mark.skipif(not REAL, reason="ECG_APP_REAL_FILE nicht gesetzt")
def test_real_file_ridge_matches_notebook():
    from ecg_breathing_app.core.pipeline import Analysis
    rr = Analysis(Path(REAL)).run(Settings()).df_rr
    s = compute_scalogram(build_edr(rr, EdrSettings(channel="Rpeak_r")))
    at = lambda t: s.ridge[np.argmin(abs(s.t - t))] * 60
    assert abs(at(105) - 7.7) < 0.8 and abs(at(345) - 15.8) < 0.8      # Notebook cardiosecur_edr_vs_rsa


def test_comparison_tool_runs():
    """tools/edr_vergleich.py: Schaetzer laufen auf einem kurzen Szenario (Tabelle mit allen Verfahren)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("edr_vergleich", Path(__file__).parents[1] / "tools" / "edr_vergleich.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    df, _ = synth_beats(duration=180, **m.SCEN["Belastung HF120, 24/min"])
    d = m.estimate(df, [40.0])
    assert set(m.METHODS) <= set(d.columns) and len(d) == 1
    assert abs(d["App HF-Band (Amp.)"][0] - 24) <= 3 and abs(d["CCA HF-Band"][0] - 24) <= 3 and d["einig"][0] in (True, False)
