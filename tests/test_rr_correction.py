"""RR-Korrektur (core.artifacts.plan_correction): Erwartung ohne Artefakte, Ausgleichsschlaege, Gesamtzeit."""

import numpy as np
import pytest

from ecg_breathing_app.core.artifacts import (correct_rr, detect_and_correct, detect_resp_model, expected_rr,
                                              plan_correction, update_correction)
from ecg_breathing_app.core.settings import ArtifactSettings
from test_artifacts_resp import beats, rebuild

P = ArtifactSettings(enabled=True, correct=True)
ECT = [100, 200, 300]


def premature(hr=95, f=0.1, rsa=0.14, shift=0.25, seed=0):
    """Vorzeitige Schlaege (um ``shift`` RR frueher) -> kurzes RR, danach kompensatorische Pause."""
    base = beats(seed=seed, duration=300, hr=hr, f_fn=lambda t: f, rsa=rsa)
    t = base.Time.to_numpy().copy()
    for i in ECT:
        t[i] -= shift * 60 / hr
    return base, rebuild(t, base)


def fix(df, mask, art):
    return correct_rr(df, mask, art.exp_dev, art.exp_half).RR_interval.to_numpy()


@pytest.mark.parametrize("hr,f,rsa,need", [(95, 0.1, 0.14, 3), (60, 0.1, 0.12, 3), (120, 0.4, 0.04, 2), (70, 0.25, 0.06, 2)])
def test_marking_only_the_ectopic_also_corrects_the_pause(hr, f, rsa, need):
    """Langsame Atmung: alle Ausgleichsschlaege; schnelle (wenige Schlaege je Atemzug): nie ein falscher, die
    meisten gefunden -- ein nicht gefundener bleibt unveraendert (wie vorher)."""
    base, df = premature(hr, f, rsa)
    clean, raw = base.RR_interval.to_numpy(), df.RR_interval.to_numpy()
    art = detect_resp_model(df, P)
    m = np.zeros(len(df), bool); m[0] = True; m[ECT] = True
    plan = plan_correction(df.Time.to_numpy(), raw, m, art.exp_dev, art.exp_half)
    found = set(np.flatnonzero(plan.partner))
    assert found <= {i + 1 for i in ECT} and len(found) >= need, found
    out = fix(df, m, art)
    for i in ECT:
        if i + 1 in found:
            assert np.abs(out[i:i + 2] - clean[i:i + 2]).max() < 0.025, (i, out[i:i + 2] - clean[i:i + 2])
            assert out[i:i + 2].sum() == pytest.approx(raw[i:i + 2].sum())      # Gesamtzeit bleibt
        else:
            assert out[i + 1] == raw[i + 1]
    others = np.ones(len(df), bool); others[[0, *ECT, *found]] = False
    assert np.array_equal(out[others], raw[others])                              # sonst nichts angefasst


def test_marking_only_the_pause_finds_the_premature_beat_before():
    base, df = premature()
    art = detect_resp_model(df, P)
    m = np.zeros(len(df), bool); m[0] = True; m[[i + 1 for i in ECT]] = True
    plan = plan_correction(df.Time.to_numpy(), df.RR_interval.to_numpy(), m, art.exp_dev, art.exp_half)
    assert set(np.flatnonzero(plan.partner)) == set(ECT)
    assert np.abs(plan.rr[ECT] - base.RR_interval.to_numpy()[ECT]).max() < 0.02


def test_missed_beat_is_replaced_without_partner():
    base = beats(seed=3, duration=300)
    t = np.delete(base.Time.to_numpy(), 150)                    # fehlender Schlag: ein RR ~ doppelt so lang
    df = rebuild(t, base)
    m = np.zeros(len(df), bool); m[0] = True; m[149] = True
    art = detect_resp_model(df, P)
    plan = plan_correction(df.Time.to_numpy(), df.RR_interval.to_numpy(), m, art.exp_dev, art.exp_half)
    assert not plan.partner.any()
    neighbours = df.RR_interval.to_numpy()[[147, 148, 150, 151]]
    assert neighbours.min() - 0.05 < plan.rr[149] < neighbours.max() + 0.05


def test_expectation_is_not_pulled_up_by_the_artifact_at_fast_breathing():
    """Frueher: Zyklusmittel einschliesslich des Artefakts -> bei ~5 Schlaegen je Atemzug ~90 ms zu hoch."""
    df = beats(seed=4, duration=300, hr=120, f_fn=lambda t: 0.4, rsa=0.03)
    clean = df.RR_interval.to_numpy().copy()
    df.loc[[80, 160, 240], "RR_interval"] += 0.45
    art = detect_resp_model(df, P, correct=True)
    assert art.mask[[80, 160, 240]].all()
    err = np.abs(art.df.RR_interval.to_numpy()[[80, 160, 240]] - clean[[80, 160, 240]])
    assert err.max() < 0.03, err
    assert not art.partner[[79, 81, 159, 161, 239, 241]].any()                   # nichts gleicht aus


def test_partner_without_correction_is_still_known_and_excluded():
    base, df = premature()
    p = ArtifactSettings(enabled=True, correct=False)
    art = detect_resp_model(df, p)
    art.mask[:] = False; art.mask[0] = True; art.mask[ECT] = True
    out = update_correction(art, df, correct=False)
    assert out is df
    assert set(np.flatnonzero(art.partner)) == {i + 1 for i in ECT}
    assert art.excluded[[*ECT, *[i + 1 for i in ECT]]].all() and art.excluded.sum() == 1 + 2 * len(ECT)


def test_mahalanobis_result_uses_the_same_correction():
    base, df = premature()
    art = detect_and_correct(df, ["RR_interval"], correct=False)
    art.mask[:] = False; art.mask[ECT] = True
    out = update_correction(art, df, correct=True)
    assert set(np.flatnonzero(art.partner)) == {i + 1 for i in ECT}
    clean = base.RR_interval.to_numpy()
    for i in ECT:
        assert np.abs(out.RR_interval.to_numpy()[i:i + 2] - clean[i:i + 2]).max() < 0.03


def test_amplitudes_only_interpolated_at_marked_beats():
    base, df = premature()
    art = detect_resp_model(df, P)
    m = np.zeros(len(df), bool); m[0] = True; m[ECT] = True
    out = correct_rr(df, m, art.exp_dev, art.exp_half)
    pause = [i + 1 for i in ECT]
    assert np.array_equal(out.Rpeak_r.to_numpy()[pause], df.Rpeak_r.to_numpy()[pause])
    assert (out.RR_derived == out.RR_interval).all()


def test_expected_rr_spline_and_long_gaps():
    df = beats(seed=6, duration=200)
    t, rr = df.Time.to_numpy(), df.RR_interval.to_numpy()
    bad = np.zeros(len(df), bool); bad[50] = True
    e = expected_rr(t, rr, bad)
    assert abs(e[50] - rr[50]) < 0.01                                            # Spline trifft die RSA
    bad[60:70] = True                                                            # lange Luecke: linear, kein Ueberschwingen
    e = expected_rr(t, rr, bad)
    lo, hi = sorted((rr[59], rr[70]))
    assert ((e[60:70] >= lo - 1e-9) & (e[60:70] <= hi + 1e-9)).all()
    assert np.isnan(expected_rr(t, rr, np.ones(len(df), bool))).all()


def test_beats_table_lists_partner_beats():
    from types import SimpleNamespace
    from ecg_breathing_app.core.export import beats_table
    base, df = premature()
    art = detect_resp_model(df, P)
    art.mask[:] = False; art.mask[0] = True; art.mask[ECT] = True
    used = update_correction(art, df, correct=True)
    bt = beats_table(SimpleNamespace(df_rr_raw=df, df_rr=used, artifacts=art))
    assert bt.loc[[i + 1 for i in ECT], "artifact_partner"].tolist() == [1, 1, 1]
    assert bt.loc[[i + 1 for i in ECT], "artifact"].tolist() == [0, 0, 0]
    assert bt["artifact_partner"].sum() == 3
