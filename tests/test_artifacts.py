import numpy as np
import pandas as pd
import pytest
from scipy.interpolate import interp1d

from ecg_breathing_app.core.artifacts import detect_and_correct


def _reference(df, cols, wd, wm, a):
    """Originalimplementierung (Schleifen) aus BeyondSingleLeadEDR.ipynb, Zelle 27."""
    X = df[cols].values; t = df["Time"].values
    mean = X.mean(0); inv = np.linalg.inv(np.cov(X, rowvar=False))
    dist = np.array([np.sqrt((x - mean) @ inv @ (x - mean)) for x in X])

    def iqd(x, w):
        o = np.zeros_like(x); h = w // 2
        for i in range(len(x)):
            o[i] = np.subtract(*np.percentile(x[max(0, i - h):min(len(x), i + h + 1)], [75, 25]))
        return o

    def mdiff(z, w):
        o = np.zeros_like(z); h = w // 2
        for i in range(len(z)):
            o[i] = z[i] - np.median(z[max(0, i - h):min(len(z), i + h + 1)])
        return o

    dD = np.diff(dist, prepend=dist[0]); th1 = a * iqd(dD, wd) + 1e-6
    mD = mdiff(dist, wm); th2 = a * iqd(mD, wm) + 1e-6
    mask = (np.abs(dD / th1) > 1) | (np.abs(mD / th2) > 1)
    good = np.where(~mask)[0]
    out = df.copy()
    for c in cols:
        f = interp1d(t[good], df[c].values[good], fill_value="extrapolate")
        z = df[c].values.copy(); z[mask] = f(t)[mask]; out[c] = z
    return mask, out, dist


@pytest.fixture
def beats():
    rng = np.random.default_rng(3)
    n = 300
    t = np.cumsum(0.8 + 0.05 * rng.standard_normal(n))
    rr = 0.8 + 0.05 * np.sin(2 * np.pi * 0.1 * t) + 0.01 * rng.standard_normal(n)
    df = pd.DataFrame({"Time": t, "RR_interval": rr,
                       "Rpeak_r": 1 + 0.1 * np.sin(2 * np.pi * 0.1 * t) + 0.01 * rng.standard_normal(n),
                       "Rpeak_ca": 2.5 + 0.2 * rng.standard_normal(n)})
    df["RR_derived"] = df["RR_interval"]
    return df


def test_matches_reference_implementation(beats):
    df = beats.copy()
    for i in (60, 150, 220):                      # Ausreisser einbauen
        df.loc[i, "RR_interval"] *= 1.8
        df.loc[i, "Rpeak_r"] *= 2.5
    cols = ["RR_interval", "Rpeak_r", "Rpeak_ca"]
    res = detect_and_correct(df, cols, window_drr=91, window_mrr=11, a=5.2)
    mask_ref, out_ref, dist_ref = _reference(df, cols, 91, 11, 5.2)
    assert np.allclose(res.distances, dist_ref)
    assert np.array_equal(res.mask, mask_ref)
    assert res.mask[[60, 150, 220]].all()
    inner = np.arange(len(df))[(df.Time >= df.Time[~mask_ref].iloc[0]) & (df.Time <= df.Time[~mask_ref].iloc[-1])]
    for c in cols:
        assert np.allclose(res.df[c].values[inner], out_ref[c].values[inner])


def test_detect_only_leaves_data_unchanged(beats):
    df = beats.copy(); df.loc[100, "RR_interval"] *= 2
    res = detect_and_correct(df, ["RR_interval", "Rpeak_r"], correct=False)
    assert res.mask[100]
    pd.testing.assert_frame_equal(res.df, df)


def test_correction_syncs_rr_derived(beats):
    df = beats.copy(); df.loc[100, "RR_interval"] *= 2
    res = detect_and_correct(df, ["RR_interval", "Rpeak_r"], correct=True)
    assert res.df.loc[100, "RR_interval"] < df.loc[100, "RR_interval"]
    assert (res.df["RR_derived"] == res.df["RR_interval"]).all()


def test_clean_data_few_artifacts(beats):
    res = detect_and_correct(beats, ["RR_interval", "Rpeak_r", "Rpeak_ca"])
    assert res.n_artifacts < 0.1 * len(beats)


def test_singular_covariance_warns_not_crashes(beats):
    df = beats.copy(); df["dup"] = df["RR_interval"] * 2
    res = detect_and_correct(df, ["RR_interval", "dup", "Rpeak_r"])
    assert "singulaer" in res.warning


def test_constant_feature_dropped(beats):
    df = beats.copy(); df["konst"] = 1.0
    res = detect_and_correct(df, ["RR_interval", "konst", "Rpeak_r"])
    assert res.n_features_used == 2


def test_nan_beat_is_artifact_and_filled(beats):
    df = beats.copy(); df.loc[50, "Rpeak_r"] = np.nan
    res = detect_and_correct(df, ["RR_interval", "Rpeak_r"])
    assert res.mask[50] and np.isfinite(res.df.loc[50, "Rpeak_r"])


def test_errors(beats):
    with pytest.raises(ValueError, match="fehlen"):
        detect_and_correct(beats, ["gibtsnicht"])
    with pytest.raises(ValueError, match="Zu wenige"):
        detect_and_correct(beats.iloc[:5], ["RR_interval"])
    df = beats.copy(); df["a"] = 1.0
    with pytest.raises(ValueError, match="konstant"):
        detect_and_correct(df, ["a"])
