"""Kombination (CCA aus RR, Amplitude, Rotation), Bestaetigung und Pruefung gegen die Herzfrequenz (core/fusion)."""
import json

import numpy as np
import pytest

from ecg_breathing_app.core.fusion import (AGREE_BPM, CcaEstimate, cca_channels, cca_grid, cca_rate, choose_rate,
                                           hr_fits)
from ecg_breathing_app.core.pipeline import Analysis
from ecg_breathing_app.core.protocol import Protocol
from ecg_breathing_app.core.session import compute_derived
from ecg_breathing_app.core.settings import EdrSettings, Settings
from synth import synth_beats

# HF 120, Atmung 24/min, Amplitude verrauscht (tools/edr_vergleich.py): Ridge der Amplitude allein ~50 %, CCA mit Band ~98 %
NOISY = dict(hr=120, f_resp=0.4, rsa_ms=6, mayer_ms=25, amp_mod=0.06, amp_noise=0.12, amp_drift=0.1, amp_mayer=0.2, hrv_ms=6)


def _est(rpm):
    return CcaEstimate(rpm=rpm, rho1=0.8, rho2=0.5, grid=np.array([rpm]), score=np.array([1.0]),
                       channels=("RR_interval", "QRS_amp"),
                       window=(0, 60), hr_bpm=None)


# ── CCA ───────────────────────────────────────────────────────────────────

def test_cca_finds_breathing_at_high_hr_only_with_band():
    """HF 120, verrauschte Amplitude: mit Suchbereich nach HF trifft die CCA die Atmung (24/min); ohne faellt sie auf
    die Blutdruckwelle (~6/min), die in RR und etwas in der Amplitude steckt."""
    df, true = synth_beats(**NOISY, seed=0)
    es = EdrSettings.for_channel("QRS_amp")
    for t0 in (40, 100, 160):
        c = cca_rate(df, (t0, t0 + 60), es, hr_bpm=120.0)
        assert abs(c.rpm - 24) <= 2 and c.rho1 > 0.3 and c.rho1 >= c.rho2 and c.channels == ("RR_interval", "QRS_amp")
        assert c.score.max() == pytest.approx(1.0) and len(c.grid) == len(c.score)
    fixed = [cca_rate(df, (t0, t0 + 60), EdrSettings.for_channel("QRS_amp", hr_adaptive=False), hr_bpm=120.0).rpm
             for t0 in (40, 100, 160)]
    assert max(fixed) < 10


def test_cca_slow_breathing_at_rest():
    df, _ = synth_beats(hr=65, f_resp=0.1, rsa_ms=80, mayer_ms=15, seed=1)
    c = cca_rate(df, (60, 120), EdrSettings.for_channel("QRS_amp"), hr_bpm=65.0)
    assert abs(c.rpm - 6) <= 1


def test_cca_grid_follows_heart_rate():
    es = EdrSettings()
    assert cca_grid(es, 70.0)[-1] == pytest.approx(30)              # Ridge-Band 0,05-0,5 Hz
    assert cca_grid(es, 120.0)[-1] == pytest.approx(48)             # HF/2,5
    assert cca_grid(EdrSettings(hr_adaptive=False), 120.0)[-1] == pytest.approx(30)


def test_cca_none_without_amplitude_or_short_window():
    df, _ = synth_beats(duration=120, seed=2)
    es = EdrSettings.for_channel("QRS_amp")
    assert cca_rate(df.drop(columns="QRS_amp"), (20, 80), es, 70.0) is None
    assert cca_rate(df, (20, 35), es, 70.0) is None                 # kuerzer als 20 s
    assert cca_rate(df, (20, 80), es, 70.0, channels=("QRS_amp",)) is None


def test_cca_channels_follow_the_recording():
    assert cca_channels(["Time", "RR_interval", "RR_derived", "QRS_amp"]) == ("RR_interval", "QRS_amp")
    easi = ["Time", "RR_interval", "RR_derived", "Rpeak_r", "Rpeak_ca"]
    assert cca_channels(easi) == ("RR_interval", "Rpeak_r", "Rpeak_ca")
    assert cca_channels(easi, rotation=False) == ("RR_interval", "Rpeak_r")      # θ springt: Rotation draussen
    assert cca_channels(["Time", "RR_interval", "RR_derived"]) == ()


@pytest.mark.parametrize("rot", [dict(rot_mod=0.10, rot_noise=0.05), dict(rot_mod=0.04, rot_noise=0.12, rot_drift=0.1),
                                 dict(rot_mod=1e-6, rot_noise=0.05)])
def test_rotation_in_combination_does_not_hurt(rot):
    """Rotation als drittes Signal (gut, verrauscht, ohne Atemsignal): die Kombination bleibt bei der Atmung, auch im
    Grenzfall HF 115 und 6/min, wo der Suchbereich die Atmung daempft (quadrierter Wert, siehe core/fusion)."""
    es = EdrSettings.for_channel("QRS_amp")
    for kw, f in ((NOISY, 24), (dict(hr=115, f_resp=0.10, rsa_ms=30, mayer_ms=10, hrv_ms=8), 6)):
        df, _ = synth_beats(**kw, **rot, seed=0)
        for t0 in (40, 160):
            c = cca_rate(df, (t0, t0 + 60), es, hr_bpm=kw["hr"])
            assert c.channels == ("RR_interval", "QRS_amp", "Rpeak_ca") and abs(c.rpm - f) <= 2


# ── Quelle, Bestaetigung, Pruefung ────────────────────────────────────────

@pytest.mark.parametrize("source, ridge, cca, used, rpm, agree", [
    ("cca", 23.0, 24.0, "cca", 24.0, True),                         # Kombination, vom Ridge bestaetigt
    ("cca", 6.5, 24.0, "cca", 24.0, False),                         # uneinig: trotzdem die Kombination (mit Hinweis)
    ("cca", None, 24.0, "cca", 24.0, None),
    ("cca", 23.0, None, "ridge", 23.0, None),                       # Kombination nicht moeglich: Ridge als Ersatz
    ("cca", None, None, None, None, None),
    ("ridge", 6.5, 24.0, "ridge", 6.5, False),                      # ein Signal: wie gewaehlt, auch wenn uneinig
    ("ridge", 23.0, 24.0, "ridge", 23.0, True),
    ("ridge", None, 24.0, None, None, None),                        # gewaehltes Signal ohne Ridge: kein Ersatz
    ("manual", 23.0, 24.0, "manual", 12.0, True),
])
def test_choose_rate(source, ridge, cca, used, rpm, agree):
    r = choose_rate(source, ridge, None if cca is None else _est(cca), manual_rpm=12.0)
    assert r.used == used and r.agree == agree and r.hr_ok is None
    assert (r.rpm is None and rpm is None) or r.rpm == pytest.approx(rpm)
    assert r.f_resp == (None if rpm is None else pytest.approx(rpm / 60))


def test_agree_threshold_is_inclusive():
    assert choose_rate("cca", 20.0, _est(20.0 + AGREE_BPM), None).agree is True
    assert choose_rate("cca", 20.0, _est(20.0 + AGREE_BPM + 0.25), None).agree is False


def test_heart_rate_check():
    """2,5 bis 16 Schlaege je Atemzug: HF 120 -> 7,5 bis 48/min; laeuft auch ohne Suchbereich und bei „von Hand“."""
    es = EdrSettings()
    assert hr_fits(24.0, 120.0, es) and hr_fits(7.5, 120.0, es) and hr_fits(48.0, 120.0, es)
    assert hr_fits(6.0, 120.0, es) is False and hr_fits(50.0, 120.0, es) is False
    assert hr_fits(None, 120.0, es) is None and hr_fits(6.0, None, es) is None
    r = choose_rate("manual", None, None, 6.0, hr_bpm=120.0, es=EdrSettings(hr_adaptive=False))
    assert r.hr_ok is False and r.beats_per_breath == pytest.approx(20.0)
    assert choose_rate("cca", 23.0, _est(24.0), None, hr_bpm=120.0, es=es).hr_ok is True


def test_old_setting_auto_becomes_combination():
    assert EdrSettings(rate_source="auto").rate_source == "cca"
    assert Settings.from_dict({"edr": {"rate_source": "auto"}}).edr.rate_source == "cca"


# ── im Fenster und im Export ──────────────────────────────────────────────

@pytest.fixture(scope="module")
def res(easi_file):
    s = Settings(); s.artifacts.enabled = True
    return Analysis(easi_file[0]).run(s)


def test_derived_uses_chosen_rate(res):
    d = compute_derived(res, EdrSettings(), (5, 50))
    r = d.rate
    assert r.source == "cca" and r.used == "cca" and r.agree and abs(r.rpm - 6) <= 1   # Synthese: 6/min
    assert d.summary.f_resp == pytest.approx(r.f_resp) and r.cca.channels == ("RR_interval", "Rpeak_r", "Rpeak_ca")
    assert r.hr_ok is True and r.hr_bpm is not None
    one = compute_derived(res, EdrSettings(rate_source="ridge", channel="Rpeak_r"), (5, 50))
    assert one.rate.used == "ridge" and one.rate.agree and one.summary.rpm == pytest.approx(one.rate.ridge_rpm)
    m = compute_derived(res, EdrSettings(rate_source="manual", manual_rpm=9.0), (5, 50))
    assert m.rate.used == "manual" and m.summary.rpm == pytest.approx(9.0)
    lo, hi = m.hrv.resp_band_hz                                     # Atemband im HRV-Spektrum folgt der Wahl
    assert (lo + hi) / 2 == pytest.approx(9.0 / 60, abs=1e-6)


def test_rotation_left_out_when_theta_jumps(easi_minusx_file):
    """R-Vektor nahe −X: θ springt bei ±180°, die Rotation schwingt doppelt so schnell -> nicht in der Kombination."""
    r = Analysis(easi_minusx_file[0]).run(Settings())
    d = compute_derived(r, EdrSettings(), (5, 50))
    assert d.theta_wrap and d.rate.cca is not None and "Rpeak_ca" not in d.rate.cca.channels


def test_export_contains_rate_and_stage_sources(res, tmp_path):
    d = compute_derived(res, EdrSettings(), (5, 50))
    from ecg_breathing_app.core.export import export_bundle
    export_bundle(tmp_path, res, d, protocol=Protocol.staircase(6, 8, 2, 20))
    info = json.loads((tmp_path / "info.json").read_text())
    rr = info["resp_rate"]
    assert rr["used"] == "cca" and rr["ridge_cca_agree"] is True and rr["fits_heart_rate"] is True
    assert rr["cca_channels"] == ["RR_interval", "Rpeak_r", "Rpeak_ca"] and rr["beats_per_breath"] > 2.5
    import pandas as pd
    st = pd.read_csv(tmp_path / "hrv_by_stage.csv")
    assert {"resp_rate_bpm", "resp_rate_source", "resp_ridge_bpm", "resp_cca_bpm", "resp_fits_heart_rate"} <= set(st.columns)


@pytest.mark.parametrize("patch", [{"edr": {"rate_source": "x"}}, {"edr": {"manual_rpm": 0.5}},
                                   {"edr": {"manual_rpm": 200}}])
def test_rate_settings_validation(patch):
    with pytest.raises(ValueError):
        Settings.from_dict(patch)
