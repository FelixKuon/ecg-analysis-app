import os
from pathlib import Path

import numpy as np
import pytest

from ecg_breathing_app.core.edr import check_filter_vs_rates
from ecg_breathing_app.core.protocol import (Protocol, ProtocolError, Segment, compare_to_ridge, cycle_rate,
                                             estimate_onset)
from ecg_breathing_app.core.settings import EdrSettings, ProtocolSettings, Settings


# ── Treppe ────────────────────────────────────────────────────────────────

def test_staircase_rates_and_boundaries():
    p = Protocol.staircase(6, 16, 2, 60, onset_s=17)
    assert len(p.segments) == 6 and p.t_start == 17 and p.t_end == 17 + 360
    r = p.rate_bpm([10, 17, 76.9, 77, 376.9, 377])
    assert np.isnan(r[0]) and r[1] == 6 and r[2] == 6 and r[3] == 8 and r[4] == 16 and np.isnan(r[5])


def test_staircase_odd_step_includes_only_reached_rates():
    assert [s.rate_start for s in Protocol.staircase(6, 17, 5).segments] == [6, 11, 16]


@pytest.mark.parametrize("kw", [dict(rate_step=0), dict(step_s=-1), dict(rate_start=10, rate_stop=6)])
def test_staircase_invalid(kw):
    with pytest.raises(ProtocolError):
        Protocol.staircase(**kw)


def test_stages_and_windows():
    p = Protocol.staircase(6, 10, 2, 60)
    st = p.stages()
    assert [x[4] for x in st] == [6, 8, 10] and st[1][1] == "8/min"
    assert p.stage_window(1, 10) == (70, 110)
    assert Protocol([Segment(0, 15, 6)]).stage_window(0, 10) == (0, 15)      # zu kurz zum Trimmen


# ── Rampen, Pausen, Zyklen ────────────────────────────────────────────────

def test_ramp_and_gap():
    p = Protocol([Segment(0, 300, 6, 16), Segment(300, 330, None), Segment(330, 390, 10)])
    r = p.rate_bpm([0, 150, 299.99, 310, 340])
    assert r[0] == 6 and r[1] == pytest.approx(11) and r[2] == pytest.approx(16, abs=0.01)
    assert np.isnan(r[3]) and r[4] == 10
    assert p.rates_hz() == pytest.approx([6 / 60, 10 / 60, 16 / 60])


def test_cycle_rate():
    assert cycle_rate(4, 6) == 6.0
    assert cycle_rate(4, 7, 0, 8) == pytest.approx(60 / 19)
    with pytest.raises(ProtocolError):
        cycle_rate(0, 5)


def test_polyline_has_nan_separators():
    t, r = Protocol([Segment(0, 60, 6), Segment(90, 150, 8, 10)]).polyline()
    assert list(t[:3]) == [0, 60, pytest.approx(np.nan, nan_ok=True)] and np.isnan(t[2]) and np.isnan(r[5])
    assert r[3] == 8 and r[4] == 10


def test_shift():
    p = Protocol.staircase(6, 8, 2, 60).shifted(20)
    assert p.t_start == 20 and p.rate_bpm([25])[0] == 6
    with pytest.raises(ProtocolError):
        Protocol.staircase(6, 8, 2, 60).shifted(-5)


# ── Validierung ───────────────────────────────────────────────────────────

@pytest.mark.parametrize("segs, msg", [
    ([], "leer"),
    ([Segment(10, 5, 6)], "Ende"),
    ([Segment(0, 60, 6), Segment(50, 100, 8)], "ueberlappen"),
    ([Segment(0, 60, 0.2)], "ausserhalb"),
    ([Segment(0, 60, 70)], "ausserhalb"),
    ([Segment(0, 60, 6, None), Segment(60, 120, None, 8)], "beide"),
])
def test_validation(segs, msg):
    with pytest.raises(ProtocolError, match=msg):
        Protocol(segs)


# ── CSV ───────────────────────────────────────────────────────────────────

def test_csv_chain_mode_with_onset():
    p = Protocol.from_csv_text("duration_s;rate_bpm;label\n60;6;a\n60;8;b\n30;;frei\n", onset_s=17)
    assert [s.t_start for s in p.segments] == [17, 77, 137] and p.segments[2].rate_start is None
    assert p.rate_bpm([100])[0] == 8


def test_csv_explicit_times_ramp_and_comma_sep():
    p = Protocol.from_csv_text("t_start_s,t_end_s,rate_start_bpm,rate_end_bpm\n0,100,6,12\n")
    assert p.rate_bpm([50])[0] == pytest.approx(9)


def test_csv_decimal_comma_semicolon():
    p = Protocol.from_csv_text("duration_s;rate_bpm\n60;6,5\n")
    assert p.segments[0].rate_start == 6.5


def test_csv_cycle_columns():
    p = Protocol.from_csv_text("duration_s;inhale_s;exhale_s;hold_out_s\n60;4;6;0\n60;4;4;2\n")
    assert p.rate_bpm([30])[0] == 6 and p.rate_bpm([90])[0] == 6.0     # 60/(4+4+2) = 6


def test_csv_file_errors(tmp_path):
    with pytest.raises(ProtocolError, match="nicht gefunden"):
        Protocol.from_csv(tmp_path / "nix.csv")
    b = tmp_path / "b.csv"; b.write_bytes(b"\xff\xfe\x00\x80" * 20)
    with pytest.raises(ProtocolError, match="Textdatei"):
        Protocol.from_csv(b)


def test_csv_roundtrip(tmp_path):
    p = Protocol([Segment(0, 60, 6, 8, "x"), Segment(80, 120, 10)])
    f = tmp_path / "p.csv"; p.to_csv(f)
    q = Protocol.from_csv(f)
    assert [(s.t_start, s.t_end, s.rate_start, s.r_end) for s in q.segments] == \
           [(s.t_start, s.t_end, s.rate_start, s.r_end) for s in p.segments]


@pytest.mark.parametrize("text, msg", [
    ("", "leer"), ("duration_s;rate_bpm\n", "keine Zeilen"),
    ("foo;bar\n1;2\n", "Spalten fehlen"), ("duration_s;foo\n60;6\n", "Spalten fehlen"),
    ("duration_s;rate_bpm\n60;abc\n", "Zeile 2.*keine Zahl"), ("duration_s;rate_bpm\n-5;6\n", "duration_s"),
    ("t_start_s;t_end_s;rate_bpm\n0;;6\n", "Start/Ende"),
])
def test_csv_errors(text, msg):
    with pytest.raises(ProtocolError, match=msg):
        Protocol.from_csv_text(text)


# ── Settings ──────────────────────────────────────────────────────────────

def test_settings_staircase_and_segments_roundtrip(tmp_path):
    s = Settings(); s.protocol = ProtocolSettings(kind="staircase", onset_s=17)
    s.save(tmp_path / "a.json"); assert Settings.load_file(tmp_path / "a.json") == s
    p = Protocol.from_settings(s.protocol)
    assert p.t_start == 17 and len(p.segments) == 6
    s2 = Settings(); s2.protocol = p.to_settings()
    s2.save(tmp_path / "b.json")
    q = Protocol.from_settings(Settings.load_file(tmp_path / "b.json").protocol)
    assert q.to_dataframe().equals(p.to_dataframe())
    assert Protocol.from_settings(ProtocolSettings()) is None


def test_settings_segments_onset_shifts():
    ps = ProtocolSettings(kind="segments", segments=[dict(t_start=0, t_end=60, rate_start=6)], onset_s=10)
    assert Protocol.from_settings(ps).t_start == 10


@pytest.mark.parametrize("patch", [
    {"protocol": {"kind": "x"}}, {"protocol": {"kind": "staircase", "rate_step": 0}},
    {"protocol": {"kind": "staircase", "rate_start": 20, "rate_stop": 10}},
    {"protocol": {"kind": "segments"}}, {"protocol": {"onset_s": -1}},
])
def test_settings_validation(patch):
    with pytest.raises(ValueError):
        Settings.from_dict(patch)


def test_feeds_filter_warning():
    p = Protocol.staircase(6, 16, 2, 60)
    assert check_filter_vs_rates(EdrSettings(channel="RR_derived", f_low=0.15), p.rates_hz())
    assert not check_filter_vs_rates(EdrSettings(channel="RR_derived", f_low=0.05), p.rates_hz())


# ── Vergleich und Onset ───────────────────────────────────────────────────

@pytest.fixture
def ridge_obeying():
    p = Protocol.staircase(6, 16, 2, 60, onset_s=20)
    t = np.arange(0, 420, 0.25)
    rng = np.random.default_rng(0)
    r = np.where(np.isnan(p.rate_bpm(t)), 6.0, p.rate_bpm(t)) + rng.normal(0, 0.2, len(t))
    return p, t, r / 60


def test_compare_compliant(ridge_obeying):
    p, t, ridge = ridge_obeying
    df, med = compare_to_ridge(p, t, ridge)
    assert len(df) == 6 and df.compliant.all() and med < 0.3
    assert df.soll_bpm.round(1).tolist() == [6, 8, 10, 12, 14, 16]


def test_compare_detects_noncompliance(ridge_obeying):
    p, t, _ = ridge_obeying
    df, med = compare_to_ridge(p, t, np.full_like(t, 6 / 60))        # haengt bei 6/min fest
    assert not df.compliant.iloc[1:].any() and df.compliant.iloc[0] and med > 2


def test_compare_ignores_nan_and_gaps():
    p = Protocol([Segment(0, 60, 6), Segment(60, 120, None), Segment(120, 180, 8)])
    t = np.arange(0, 180, 0.25); ridge = np.full_like(t, 6 / 60); ridge[t >= 120] = np.nan
    df, _ = compare_to_ridge(p, t, ridge)
    assert len(df) == 2 and df.n_punkte.iloc[1] == 0 and not df.compliant.iloc[1]


def test_estimate_onset_recovers_shift(ridge_obeying):
    p, t, ridge = ridge_obeying
    base = Protocol.staircase(6, 16, 2, 60, onset_s=0)
    est = estimate_onset(base, t, ridge)
    assert abs(est.shift_s - 20) <= 1.0 and est.error_bpm < 0.5
    assert est.range_s[0] <= 20 <= est.range_s[1] and est.range_s[1] - est.range_s[0] < 10


def test_estimate_onset_none_without_data(ridge_obeying):
    p, t, _ = ridge_obeying
    assert estimate_onset(p, t, np.full_like(t, np.nan)) is None


# ── echte Aufnahme ────────────────────────────────────────────────────────

REAL = os.environ.get("ECG_APP_REAL_FILE")


@pytest.mark.skipif(not REAL, reason="ECG_APP_REAL_FILE nicht gesetzt")
def test_real_file_follows_staircase():
    from ecg_breathing_app.core.edr import build_edr, compute_scalogram
    from ecg_breathing_app.core.pipeline import Analysis
    rr = Analysis(Path(REAL)).run(Settings()).df_rr
    sc = compute_scalogram(build_edr(rr, EdrSettings()))
    base = Protocol.staircase(6, 16, 2, 60)
    est = estimate_onset(base, sc.t, sc.ridge)
    print("onset", est)
    assert 3 <= est.shift_s <= 20 and est.error_bpm < 0.7
