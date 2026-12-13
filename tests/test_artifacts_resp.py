import numpy as np
import pandas as pd
import pytest

from ecg_breathing_app.core.artifacts import KIND_NAMES, apply_manual, correct_rr, detect_and_correct, detect_resp_model
from ecg_breathing_app.core.settings import ArtifactSettings, Settings


def beats(duration=240.0, hr=95.0, f_fn=lambda t: 0.1, rsa=0.14, shape2=0.4, noise_ms=4.0, seed=0, edr=True):
    """Beat-Tabelle mit nicht-sinusfoermiger RSA (Grundwelle + 2. Harmonische) und atemmodulierter R-Amplitude."""
    rng = np.random.default_rng(seed)
    ts = np.arange(0, duration + 5, 0.02)
    phi = 2 * np.pi * np.cumsum([f_fn(x) for x in ts]) * 0.02
    ph = lambda x: np.interp(x, ts, phi)
    t, tb = [], 0.5
    while tb < duration:
        t.append(tb)
        tb += 60 / hr + rsa * (np.sin(ph(tb)) + shape2 * np.sin(2 * ph(tb) + 0.7)) + rng.normal(0, noise_ms / 1000)
    t = np.array(t)
    rr = np.diff(t, prepend=t[0] - 60 / hr)
    return pd.DataFrame({"Time": t, "RR_interval": rr, "RR_derived": rr,
                         "Rpeak_r": 1 + 0.08 * np.sin(ph(t)) + rng.normal(0, 0.01, len(t)),
                         "Rpeak_ca": 2.5 + 0.2 * np.sin(ph(t)) + rng.normal(0, 0.02, len(t))})


def rebuild(t, base):
    """Neue Tabelle aus (veraenderten) Schlagzeiten; Rpeak_* per Interpolation uebernommen."""
    rr = np.diff(t, prepend=t[0] - base.RR_interval.iloc[0])
    return pd.DataFrame({"Time": t, "RR_interval": rr, "RR_derived": rr,
                         "Rpeak_r": np.interp(t, base.Time, base.Rpeak_r), "Rpeak_ca": np.interp(t, base.Time, base.Rpeak_ca)})


P = ArtifactSettings(enabled=True)


def test_clean_strong_slow_rsa_has_few_false_positives():
    df = beats()                                          # 6/min, ±140 ms Grundwelle, HF 95/min
    r = detect_resp_model(df, P)
    assert r.mask[1:].mean() <= 0.02, r.mask.sum()                  # erster Schlag zaehlt immer (kind 5)
    assert r.method == "resp_model" and r.f_resp_known and r.kind.shape == (len(df),)


def test_old_method_flags_more_on_same_clean_data():
    df = beats(seed=1)
    old = detect_and_correct(df, ["RR_interval", "Rpeak_ca", "Rpeak_r"], correct=False)
    new = detect_resp_model(df, P)
    assert new.mask[1:].sum() <= old.mask.sum()


def test_detects_outlier_missed_and_extra_beats():
    base = beats(seed=2)
    t = base.Time.to_numpy().copy()
    i_out, i_miss, i_extra = 60, 130, 200
    t[i_out:] += 0.35                                      # eine Verzoegerung = ein langer RR (Ausreisser)
    t_df = np.delete(t, i_miss)                            # fehlender Schlag: RR verdoppelt
    extra_t = (t_df[i_extra - 1] + t_df[i_extra]) / 2      # zusaetzlicher Schlag in der Mitte eines RR
    t_df = np.sort(np.append(t_df, extra_t))
    df = rebuild(t_df, base)
    r = detect_resp_model(df, P)
    j_out, j_miss, j_extra = 60, 129 + (1 if False else 0), None
    flagged = np.flatnonzero(r.mask)
    # Ausreisser (Index 60) und der lange RR nach dem fehlenden Schlag (129/130) und mind. ein kurzer RR am Extra (~200/201)
    assert 60 in flagged or 61 in flagged
    assert any(i in flagged for i in (129, 130))
    assert any(i in flagged for i in (199, 200, 201, 202))
    assert r.mask.sum() <= 12
    kinds = {KIND_NAMES[k] for k in r.kind[r.mask]}
    assert "missed" in kinds and "extra" in kinds


def test_physiological_limits_rule():
    df = beats(seed=3)
    df.loc[40, "RR_interval"] = 0.2
    df.loc[41, "RR_interval"] = 2.6
    r = detect_resp_model(df, P)
    assert r.kind[40] == 4 and r.kind[41] == 4


def test_correction_replaces_by_model_and_keeps_rsa():
    df = beats(seed=4)
    clean = df.RR_interval.copy()
    df.loc[100, "RR_interval"] += 0.4
    r = detect_resp_model(df, P, correct=True)
    assert r.mask[100] and abs(r.df.loc[100, "RR_interval"] - clean[100]) < 0.06      # Modell trifft den wahren Wert
    assert (r.df["RR_derived"] == r.df["RR_interval"]).all()
    assert np.allclose(r.df.RR_interval[~r.mask], df.RR_interval[~r.mask])            # nur markierte Beats geaendert


def test_detect_only_leaves_data_unchanged():
    df = beats(seed=5); df.loc[100, "RR_interval"] += 0.4
    r = detect_resp_model(df, P, correct=False)
    pd.testing.assert_frame_equal(r.df, df)


def test_works_on_frequency_sweep():
    f = lambda t: (6 + 10 * min(t, 300) / 300) / 60
    df = beats(duration=300, f_fn=f, hr=95, rsa=0.12, seed=6)
    r = detect_resp_model(df, P)
    assert r.mask[1:].mean() <= 0.03 and r.f_resp_known


def test_without_edr_signal_falls_back_to_trend_only():
    df = beats(seed=7)
    df["Rpeak_r"] = np.random.default_rng(0).normal(1, 0.05, len(df))      # kein Atemsignal
    r = detect_resp_model(df, P)
    assert not r.f_resp_known and "nicht bestimmbar" in r.warning


def test_short_recording_uses_fixed_frequency():
    df = beats(duration=40, seed=8)
    r = detect_resp_model(df, P)
    assert r.method == "resp_model" and len(r.mask) == len(df)


def test_first_beat_is_flagged_as_start():
    df = beats(seed=12)
    r = detect_resp_model(df, P)
    assert r.kind[0] == 5 and r.mask[0] and KIND_NAMES[5] == "start"


def test_slow_modulation_interior_is_not_flagged():
    df = beats(seed=13, hr=75)
    df.loc[120:127, "RR_interval"] += 0.18                  # 8 Schlaege lang verlangsamt (Mayer-Welle o. ae.)
    r = detect_resp_model(df, P)
    assert not r.mask[122:126].any()                         # Inneres der Serie ist Physiologie (Kanten duerfen auffallen)


def test_runs_longer_than_max_run_are_dropped():
    from ecg_breathing_app.core.artifacts import _runs_longer_than
    m = np.array([0, 1, 1, 0, 1, 1, 1, 1, 0, 1], bool)
    assert list(np.flatnonzero(_runs_longer_than(m, 3))) == [4, 5, 6, 7]
    assert not _runs_longer_than(m, 4).any()


def test_tolerates_phase_jitter_at_sharp_rsa_step():
    """RSA mit Sprung in einem Schlag (wie bei 6/min, HF 95/min) und Sprungposition +-1 Schlag: keine Fehlalarme."""
    rng = np.random.default_rng(14)
    t, tb = [], 0.5
    k = 0
    while tb < 240:
        t.append(tb)
        pos = k % 14
        base = 1.15 - 0.045 * pos if pos else 1.15           # Spitze, dann langsamer Abfall (Saegezahn)
        k = 0 if (pos == 13 and rng.random() > 0.2) else (k + 1 if pos < 13 else (0 if rng.random() > 0.5 else 13))
        tb += base + rng.normal(0, 0.006)
    t = np.array(t)
    rr = np.diff(t, prepend=t[0] - 1.0)
    ph = 2 * np.pi * (t / 10.0)
    df = pd.DataFrame({"Time": t, "RR_interval": rr, "RR_derived": rr, "Rpeak_r": 1 + 0.08 * np.sin(ph) + rng.normal(0, 0.01, len(t)),
                       "Rpeak_ca": 2.5 + 0.2 * np.sin(ph)})
    r = detect_resp_model(df, P)
    assert r.mask[1:].mean() <= 0.03, (int(r.mask[1:].sum()), len(df))


def test_too_few_beats():
    with pytest.raises(ValueError, match="Zu wenige"):
        detect_resp_model(beats().iloc[:10], P)


# ── manuelle Eingriffe ────────────────────────────────────────────────────

class _Res:
    def __init__(self, df, art, settings):
        self.df_rr_raw, self.df_rr, self.artifacts, self.settings = df, df, art, settings


def test_apply_manual_add_remove_and_correct():
    df = beats(seed=9); df.loc[50, "RR_interval"] += 0.5
    s = Settings(); s.artifacts.enabled = True; s.artifacts.correct = True
    art = detect_resp_model(df, s.artifacts, correct=True)
    res = _Res(df, art, s); res.df_rr = art.df
    assert art.mask[50]
    apply_manual(res, add={10}, remove={50})
    assert res.artifacts.mask[10] and not res.artifacts.mask[50] and res.artifacts.auto_mask[50]
    assert res.df_rr.loc[50, "RR_interval"] == df.loc[50, "RR_interval"]          # freigegeben -> Originalwert
    assert res.df_rr.loc[10, "RR_interval"] != df.loc[10, "RR_interval"]          # manuell markiert -> ersetzt
    apply_manual(res, add=set(), remove=set())
    assert res.artifacts.mask[50] and not res.artifacts.mask[10]


def test_apply_manual_without_correct_keeps_raw():
    df = beats(seed=10)
    s = Settings(); s.artifacts.enabled = True; s.artifacts.correct = False
    art = detect_resp_model(df, s.artifacts)
    res = _Res(df, art, s)
    apply_manual(res, add={5})
    assert res.artifacts.mask[5] and res.df_rr is res.df_rr_raw


def test_correct_rr_edge_cases():
    df = beats(seed=11)
    assert correct_rr(df, np.ones(len(df), bool)).equals(df)                       # nichts Gutes -> unveraendert
    m = np.zeros(len(df), bool); m[5] = True
    out = correct_rr(df, m)                                                       # ohne Modell: kubischer Spline
    from scipy.interpolate import CubicSpline
    exp = CubicSpline(df.Time[~m], df.RR_interval[~m])(df.Time[5])
    assert out.loc[5, "RR_interval"] == pytest.approx(exp)


# ── Settings ──────────────────────────────────────────────────────────────

@pytest.mark.parametrize("patch", [
    {"artifacts": {"method": "x"}}, {"artifacts": {"width_beats": 0}}, {"artifacts": {"k_sigma": 0}},
    {"artifacts": {"neighbor_cycles": 0}}, {"artifacts": {"rr_min_ms": 3000}}, {"artifacts": {"max_run": 0}},
    {"artifacts": {"min_dev_ms": -1}},
])
def test_settings_validation(patch):
    with pytest.raises(ValueError):
        Settings.from_dict(patch)


def test_settings_default_method_and_old_preset_loads():
    assert Settings().artifacts.method == "resp_model"
    s = Settings.from_dict({"artifacts": {"enabled": True, "window_drr": 91, "a": 5.2}})   # altes Preset ohne neue Felder
    assert s.artifacts.method == "resp_model" and s.artifacts.enabled


REAL = __import__("os").environ.get("ECG_APP_REAL_FILE")


@pytest.mark.skipif(not REAL, reason="ECG_APP_REAL_FILE nicht gesetzt")
def test_real_file_no_false_positives_at_slow_breathing():
    """Aufnahme mit 6-16/min: altes Verfahren markierte 11 von 15 in den ersten 100 s (echte RSA-Spitzen)."""
    import io, contextlib
    from pathlib import Path
    from ecg_breathing_app.core.pipeline import Analysis
    s = Settings(); s.artifacts.enabled = True
    with contextlib.redirect_stdout(io.StringIO()):
        res = Analysis(Path(REAL)).run(s)
    a, t = res.artifacts, res.df_rr_raw.Time.to_numpy()
    assert a.method == "resp_model" and a.f_resp_known
    early = np.flatnonzero(a.mask & (t <= 100))
    assert set(early) <= {0, 1}, early                          # nur die ersten Schlaege (RR am Anfang aufgefuellt)
    assert a.mask.sum() <= 8
    assert a.mask[int(np.argmin(abs(t - 180.6)))]                # der Seufzer/die Pause bei ~181 s (RR 1180 ms)
