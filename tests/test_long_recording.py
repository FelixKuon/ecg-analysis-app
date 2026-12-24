"""Lange Aufnahmen (core/long_recording): blockweise gerechnet, gleiche Ergebnisse wie am Stueck. Schwelle hier herabgesetzt."""

import numpy as np
import pytest

from ecg_breathing_app.core import comparison, edr, long_recording
from ecg_breathing_app.core.comparison import compute_comparison
from ecg_breathing_app.core.heartvector import HeartVectorError, heart_vector_series, projection_beat, window_theta_wraps
from ecg_breathing_app.core.hrv import dfa_alpha1, sample_entropy
from ecg_breathing_app.core.loading import RecordingError
from ecg_breathing_app.core.pipeline import Analysis
from ecg_breathing_app.core.session import compute_derived
from ecg_breathing_app.core.settings import EdrSettings, Settings
from ecg_breathing_app.core.vcg import beat_baselines, compute_vcg_table, vector_features
from ecg_breathing_app.themes import STANDARD
from synth import write_easi_rot

needs_long = pytest.mark.skipif(not long_recording.available(), reason="braucht vcgsuite ab 0.5.0 (LongRecording)")


def _settings():
    s = Settings()
    s.ecg_filter.use_zapline = False            # ZapLine haengt vom Block ab
    return s


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    """(am Stueck, in Bloecken) fuer dieselbe Datei."""
    if not long_recording.available():
        pytest.skip("braucht vcgsuite ab 0.5.0")
    import vcgsuite.long as vl
    f = tmp_path_factory.mktemp("long") / "synth.txt"
    write_easi_rot(f, duration=300.0)
    whole = Analysis(f).run(_settings())
    with pytest.MonkeyPatch.context() as m:
        m.setattr(long_recording, "LONG_S", 200.0)
        init = vl.LongRecording.__init__
        m.setattr(vl.LongRecording, "__init__", lambda self, *a, **k: init(self, *a, **{**k, "block_s": 120.0, "margin_s": 30.0}))
        steps = []
        blocks = Analysis(f).run(_settings(), lambda text, x: steps.append(x))
    assert whole.long is None and blocks.long is not None and blocks.long.rec.n_blocks >= 2
    assert steps == sorted(steps) and len(steps) > 4                 # Fortschritt je Block
    return whole, blocks


def _close(a, b, cols, tol=1e-4):
    for c in cols:
        x, y = a[c].to_numpy(float), b[c].to_numpy(float)
        np.testing.assert_array_equal(np.isnan(x), np.isnan(y), err_msg=c)
        atol = 1e-6 if c == "Time" or c.startswith("t_") else tol * np.nanmax(np.abs(x), initial=1e-9)
        np.testing.assert_allclose(y, x, rtol=0, atol=atol, err_msg=c)


@needs_long
def test_tables_equal_whole_recording(results):
    a, b = results
    _close(a.df_rr, b.df_rr, a.df_rr.columns)
    _close(a.df_annotations, b.df_annotations, a.df_annotations.columns)
    ta, tb = compute_vcg_table(a), compute_vcg_table(b)
    assert list(ta.columns) == list(tb.columns)
    edge = np.abs(ta["t_R_peak"] - 120) > 35                          # Auffuellen der Grundlinie sieht am Blockrand 30 s weit
    _close(ta[edge], tb[edge], ta.columns)
    _close(beat_baselines(a), beat_baselines(b), ["bx", "by", "bz", "src"])


@needs_long
def test_signal_views_equal_whole_recording(results):
    from ecg_breathing_app.plots.signal import available_signals, rpeak_figure, signal_figure
    from ecg_breathing_app.plots.vcg3d import vcg_loop_figure
    a, b = results
    assert available_signals(a) == available_signals(b) and a.signal_span == pytest.approx(b.signal_span)
    for f in (lambda r: signal_figure(r, STANDARD, "X", 115, 125), lambda r: signal_figure(r, STANDARD, "V_IS", beat_id=40),
              lambda r: rpeak_figure(r, STANDARD, 100, 130), lambda r: vcg_loop_figure(r, STANDARD, beat_id=200),
              lambda r: vcg_loop_figure(r, STANDARD, mode="mean", window=(100, 140))):
        x, y = f(a), f(b)
        assert [t.name for t in x.data] == [t.name for t in y.data]
        for t, u in zip(x.data, y.data):
            if t.y is not None and len(t.y) and not isinstance(t.y[0], str):
                ty, uy = np.array(t.y, float), np.array(u.y, float)
                if len(ty) != len(uy):                                # ein Punkt genau am Rand des Ausschnitts
                    assert abs(len(ty) - len(uy)) <= 2
                    continue
                np.testing.assert_allclose(uy, ty, atol=1e-3 * np.nanmax(np.abs(ty)) + 1e-9)
    for w in ((0, 60), (100, 160), (0, 300)):
        assert window_theta_wraps(a, w) == window_theta_wraps(b, w)
    s, t = heart_vector_series(a, (100, 160)), heart_vector_series(b, (100, 160))
    np.testing.assert_allclose(t.r_vec, s.r_vec, atol=1e-6)
    np.testing.assert_allclose(projection_beat(b, 50).xyz, projection_beat(a, 50).xyz, atol=1e-6)


@needs_long
def test_derived_values_equal(results):
    a, b = (compute_derived(r, EdrSettings.for_channel("Rpeak_r"), (90, 150)) for r in results)
    assert a.rate.rpm == b.rate.rpm and a.hrv.rmssd_ms == pytest.approx(b.hrv.rmssd_ms) and a.theta_wrap == b.theta_wrap


@needs_long
def test_too_long_views_are_refused(results, monkeypatch):
    monkeypatch.setattr(long_recording, "MAX_SIGNAL_S", 30.0)
    with pytest.raises((RecordingError, HeartVectorError), match="Ausschnitt zu lang"):
        heart_vector_series(results[1], (0, 60))


def test_scalogram_in_steps_equals_one_go(results, monkeypatch):
    es = EdrSettings.for_channel("Rpeak_r", ridge_min_snr=3.0)
    sig = edr.build_edr(results[0].df_rr, es)
    one = edr.compute_scalogram(sig)
    monkeypatch.setattr(edr, "POWER_FLOAT64_MAX", 10)
    monkeypatch.setattr(edr, "RIDGE_CHUNK", 101)
    many = edr.compute_scalogram(sig)
    assert many.power.dtype == np.float32
    np.testing.assert_allclose(many.power, one.power, rtol=1e-5)
    np.testing.assert_array_equal(many.ridge, one.ridge)


def test_comparison_uses_coarser_steps_for_long_recordings(results, monkeypatch):
    fine = compute_comparison(results[0].df_rr)
    monkeypatch.setattr(comparison, "MAX_COLUMNS", 100)
    coarse = compute_comparison(results[0].df_rr)
    ch = fine.ref_channel
    assert np.diff(fine.channels[ch].t)[0] == pytest.approx(1.0) and np.diff(coarse.channels[ch].t)[0] == pytest.approx(3.0)
    np.testing.assert_allclose(coarse.channels[ch].P, fine.channels[ch].P[:, ::3][:, :coarse.channels[ch].P.shape[1]], rtol=1e-9)


def test_entropy_and_dfa_match_simple_versions():
    x = np.random.default_rng(3).normal(0.8, 0.05, 700)
    r = 0.2 * np.std(x, ddof=1)

    def count(m):
        tpl = np.array([x[i:i + m] for i in range(len(x) - 2)])
        return ((np.abs(tpl[:, None] - tpl[None]).max(axis=2) <= r).sum() - len(tpl)) / 2
    assert sample_entropy(x) == pytest.approx(-np.log(count(3) / count(2)))
    y, F = np.cumsum(x - x.mean()), []
    for n in range(4, 17):
        k = np.arange(n)
        F.append(np.sqrt(np.mean([np.square(s - np.polyval(np.polyfit(k, s, 1), k)) for s in y[:len(y) // n * n].reshape(-1, n)])))
    assert dfa_alpha1(x) == pytest.approx(np.polyfit(np.log(range(4, 17)), np.log(F), 1)[0])
