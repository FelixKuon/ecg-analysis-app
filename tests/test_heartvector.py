"""core/heartvector: Ableitung als Projektion, R-Vektor (θ, φ, Heartmovement) ueber das Analysefenster."""

import numpy as np
import pytest
from vcgsuite.config import LEAD_ORDER
from vcgsuite.transform import MATRICES

from ecg_breathing_app.core.heartvector import (BEAT_WINDOW_S, HeartVectorError, default_beat, easi_matrix,
                                                heart_vector_series, lead_names, peak_distance_for, project_point,
                                                projection_beat, r_angles, rise_fall_segments, seg_codes,
                                                theta_continuous, theta_wraps, window_theta_wraps)
from ecg_breathing_app.core.pipeline import Analysis
from ecg_breathing_app.core.settings import LoadSettings, Settings


@pytest.fixture(scope="module")
def res(easi_file):
    return Analysis(easi_file[0]).run(Settings())


@pytest.fixture(scope="module")
def res12(ecg12_file):
    return Analysis(ecg12_file[0]).run(Settings(load=LoadSettings(transform="KORS")))


# ── Formel ────────────────────────────────────────────────────────────────

def test_r_angles_formula_on_known_vectors():
    r, th, ph, hm = r_angles(np.array([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 2.0], [1.0, 1.0, 0]]))
    assert np.allclose(r, [1, 1, 2, np.sqrt(2)])
    assert np.allclose(th, [0, np.pi / 2, 0, np.pi / 4])
    # +1e-10 im Nenner wie in der Bibliothek: bei φ ≈ 0 ergibt arccos(r / (r + 1e-10)) ~1e-5 rad statt 0
    assert np.allclose(ph, [np.pi / 2, np.pi / 2, 0, np.pi / 2], atol=1e-4)
    assert np.allclose(hm, np.abs(ph + 1j * th))


def test_heartmovement_equals_pipeline_rpeak_ca_and_r(res):
    """|φ + iθ| aus X/Y/Z am R-Punkt == Rpeak_ca der Pipeline (gleiche Formel, gleicher Abtastwert); |R| == Rpeak_r."""
    t0, t1 = float(res.df_rr_raw.Time.iloc[0]), float(res.df_rr_raw.Time.iloc[-1])
    s = heart_vector_series(res, (t0, t1))
    ref = res.df_r.set_index("beat_id").loc[s.beat_id]
    assert s.n == len(res.df_r)
    assert np.allclose(s.hm, ref["Rpeak_ca"].to_numpy(float), rtol=0, atol=1e-12)
    assert np.allclose(s.r_mag, ref["Rpeak_r"].to_numpy(float), rtol=0, atol=1e-12)
    assert np.allclose(np.abs(s.phi + 1j * s.theta), s.hm)


def test_rr_matches_pipeline_and_first_beat_has_none(res):
    t0, t1 = float(res.df_rr_raw.Time.iloc[0]), float(res.df_rr_raw.Time.iloc[-1])
    s = heart_vector_series(res, (t0, t1))
    ref = res.df_r.set_index("beat_id").loc[s.beat_id, "RR_ms"].to_numpy(float)
    assert np.isnan(s.rr_ms[0]) and np.isnan(ref[0])
    assert np.allclose(s.rr_ms[1:], ref[1:])


def test_series_window_selects_beats_and_rr_uses_previous_beat_outside(res):
    s = heart_vector_series(res, (20.0, 40.0))
    assert (s.t >= 20).all() and (s.t <= 40).all() and s.window == (20.0, 40.0)
    assert np.isfinite(s.rr_ms).all()                      # Vorgaenger liegt vor dem Fenster -> auch erster Schlag hat RR
    assert len(s.waves) == len(s.loops) == s.n
    for w, loop, c in zip(s.waves, s.loops, s.complete):
        if c:
            assert set(w) == {"P", "QRS", "T"} and len(loop) > len(w["QRS"])


def test_unit_vectors_and_sphere_geometry(res):
    s = heart_vector_series(res, (5.0, 55.0))
    u = s.unit()
    assert np.allclose(np.linalg.norm(u, axis=1), 1.0)
    m = s.mean_direction()
    assert np.isclose(np.linalg.norm(m), 1.0) and 0 <= s.max_angle_deg() < 90


def test_too_few_beats_raises(res):
    with pytest.raises(HeartVectorError):
        heart_vector_series(res, (10.0, 10.5))
    with pytest.raises(HeartVectorError):
        heart_vector_series(res, (20.0, 10.0))


def test_peaks_valleys_alternate_into_rise_fall(res):
    s = heart_vector_series(res, (0.0, 60.0), f_resp=0.1)
    assert s.peak_distance == peak_distance_for(s.rr_ms, 0.1)
    for i0, i1, kind in rise_fall_segments(s):
        assert i1 > i0 and kind in ("rise", "fall")
        if kind == "rise":
            assert i0 in s.valleys and i1 in s.peaks
        else:
            assert i0 in s.peaks and i1 in s.valleys


def test_peak_distance_follows_breathing_rate():
    rr = np.full(50, 1000.0)                                # 60/min
    assert peak_distance_for(rr, None) == 6
    assert peak_distance_for(rr, 0.1) == 6                  # 6/min: 10 Schlaege je Atemzug -> 6
    assert peak_distance_for(rr, 0.25) == 2                 # 15/min: 4 Schlaege -> 2 (Mindestwert)
    assert peak_distance_for(rr, float("nan")) == 6


# ── Projektion ────────────────────────────────────────────────────────────

def test_easi_lead_directions_are_exact_least_squares(res):
    b = projection_beat(res, default_beat(res))
    assert list(b.leads) == ["V_IS", "V_ES", "V_AS"] == lead_names(res) and b.method == "easi_lstsq"
    Minv = np.linalg.inv(easi_matrix())                    # (V_IS, V_ES, V_AS) = Minv · (X, Y, Z)
    d = res.df_analysis
    m = (d.Time >= b.t_r - BEAT_WINDOW_S[0]) & (d.Time <= b.t_r + BEAT_WINDOW_S[1])
    for k, name in enumerate(("V_IS", "V_ES", "V_AS")):
        L = b.leads[name]
        assert L.fit_r2 == pytest.approx(1.0, abs=1e-9)    # exakt: XYZ ist linear und umkehrbar aus den drei Ableitungen
        assert np.isclose(np.linalg.norm(L.axis), 1.0)
        assert np.allclose(L.axis * L.gain, Minv[k], rtol=1e-6, atol=1e-8)
        assert np.allclose(L.values, d.loc[m, name].to_numpy(), atol=1e-8)      # Projektion = gemessene Ableitung
        assert L.recorded is None


def test_easi_matrix_reproduces_library_transform(res):
    d = res.df_analysis.iloc[:500]
    M = easi_matrix()
    xyz = M @ d[["V_IS", "V_ES", "V_AS"]].to_numpy().T
    assert np.allclose(xyz.T, d[["X", "Y", "Z"]].to_numpy(), atol=1e-9)


def test_12ch_leads_are_rows_of_pinv_of_selected_transform(res12):
    b = projection_beat(res12)
    assert b.method == "pinv:KORS" and list(b.leads) == list(LEAD_ORDER)
    L = np.linalg.pinv(MATRICES["KORS"])
    for k, name in enumerate(LEAD_ORDER):
        a = b.leads[name]
        assert np.allclose(a.axis * a.gain, L[k])
        assert np.allclose(a.values, b.xyz @ L[k])
        assert a.recorded is not None and len(a.recorded) == len(b.t_ms)
    # die Rekonstruktion aus dem VCG ist die Projektion der gemessenen Ableitungen auf den Zeilenraum von M
    E = np.vstack([b.leads[n].recorded for n in LEAD_ORDER])
    assert np.allclose(np.vstack([b.leads[n].values for n in LEAD_ORDER]), L @ MATRICES["KORS"] @ E, atol=1e-8)


def test_projection_beat_window_segments_and_default(res):
    bid = default_beat(res, (20.0, 40.0))
    b = projection_beat(res, bid)
    assert abs(b.t_r - 30.0) < 1.0 and b.complete
    assert b.t_ms[0] >= -300.0 - 1e-6 and b.t_ms[-1] <= 550.0 + 1e-6
    assert len(b.t_ms) == len(b.xyz) == len(b.seg)
    assert set(np.unique(b.seg)) == {0, 1, 2, 3}
    i_r = int(np.argmin(np.abs(b.t_ms)))
    assert b.seg[i_r] == 2                                  # R-Zacke liegt im QRS
    with pytest.raises(HeartVectorError):
        projection_beat(res, 99999)


def test_seg_codes_missing_bounds_are_zero():
    t = np.linspace(0, 1, 11)
    row = {"t_P_on": 0.1, "t_P_off": 0.2, "t_Q_on": np.nan, "t_S_off": 0.5, "t_T_on": 0.6, "t_T_off": 0.9}
    c = seg_codes(t, row)
    assert c[1] == 1 and c[4] == 0 and c[7] == 3 and c[0] == 0


def test_project_point_is_orthogonal_foot():
    a = np.array([1.0, 2.0, 2.0]) / 3
    p = np.array([0.3, -1.0, 0.7])
    f = project_point(p, a)
    assert np.isclose(np.dot(p - f, a), 0.0) and np.allclose(np.cross(f, a), 0.0)


# ── Datensatz mit Atemdrehung des Herzvektors ─────────────────────────────

@pytest.fixture(scope="module")
def res_rot(easi_rot_file):
    return Analysis(easi_rot_file[0]).run(Settings())


def test_heartmovement_follows_breathing_rotation(res_rot):
    """Synthetischer Herzvektor kippt mit 0.1 Hz: Heartmovement schwingt mit derselben Frequenz, ein Gipfel je Atemzug."""
    s = heart_vector_series(res_rot, (0.0, 60.0), f_resp=0.1)
    hm = s.hm - s.hm.mean()
    f = np.linspace(0.02, 0.5, 241)
    power = [abs(np.sum(hm * np.exp(-2j * np.pi * fi * s.t))) for fi in f]
    assert f[int(np.argmax(power))] == pytest.approx(0.1, abs=0.01)
    assert 5 <= len(s.peaks) <= 6 and 5 <= len(s.valleys) <= 7
    assert 2 < s.max_angle_deg() < 15                       # Kippung +-8 Grad um eine schraege Achse
    segs = rise_fall_segments(s)
    assert len(segs) >= 9 and {k for *_, k in segs} == {"rise", "fall"}


def _dominant_hz(t, y):
    y = y - y.mean()
    f = np.linspace(0.02, 0.5, 241)
    return f[int(np.argmax([abs(np.sum(y * np.exp(-2j * np.pi * fi * t))) for fi in f]))]


def test_no_theta_jump_on_normal_orientation(res_rot):
    s = heart_vector_series(res_rot, (0.0, 60.0), f_resp=0.1)
    assert not s.theta_wrapped and np.array_equal(s.theta_cont, s.theta)
    assert not window_theta_wraps(res_rot, (0.0, 60.0))


# ── R-Vektor nahe −X: θ springt bei ±180° ─────────────────────────────────

def test_theta_wraps_and_continuous_on_known_values():
    th = np.radians([170, 175, -179, -175, -179, 175])
    assert theta_wraps(th)
    c = theta_continuous(th)
    assert np.allclose(np.degrees(c), [170, 175, 181, 185, 181, 175])
    plain = np.radians([10, 20, -30, 40])
    assert not theta_wraps(plain) and np.array_equal(theta_continuous(plain), plain)
    assert not theta_wraps(np.array([np.nan, 1.0])) and not theta_wraps(np.array([3.0]))
    # Start bei −179°: unwrap liefert Werte um −181°, der Median wird um eine Umdrehung zurueck nach [−π, π] geschoben
    c2 = theta_continuous(np.radians([-179, 179, 177, 179, -179, -177, 178]))
    assert np.allclose(np.degrees(c2), [181, 179, 177, 179, 181, 183, 178])


@pytest.fixture(scope="module")
def res_mx(easi_minusx_file):
    return Analysis(easi_minusx_file[0]).run(Settings())


def test_theta_jump_folds_heartmovement_but_not_coloring(res_mx):
    """R-Vektor nahe −X, Atmung 0.1 Hz: θ springt bei ±180°, dadurch schwingt Heartmovement (= Rpeak_ca) mit 0.2 Hz.
    ``hm`` bleibt die Bibliotheksgroesse; θ_cont ist stetig, und die Gipfel/Taeler-Faerbung folgt der Atmung (0.1 Hz)."""
    s = heart_vector_series(res_mx, (0.0, 60.0), f_resp=0.1)
    deg = np.degrees(s.theta)
    assert s.theta_wrapped and deg.max() > 170 and deg.min() < -170
    assert np.all(np.abs(np.diff(s.theta_cont)) < np.radians(30)) and np.ptp(np.degrees(s.theta_cont)) < 40
    ref = res_mx.df_r.set_index("beat_id").loc[s.beat_id]
    assert np.allclose(s.hm, ref["Rpeak_ca"].to_numpy(float), rtol=0, atol=1e-12)        # Bibliothek unveraendert
    assert _dominant_hz(s.t, s.hm) == pytest.approx(0.2, abs=0.02)                         # gefaltet: doppelte Frequenz
    assert _dominant_hz(s.t, np.abs(s.phi + 1j * s.theta_cont)) == pytest.approx(0.1, abs=0.01)
    assert 5 <= len(s.peaks) <= 6 and 5 <= len(s.valleys) <= 7                             # ein Gipfel je Atemzug
    assert window_theta_wraps(res_mx, (0.0, 60.0))


def test_compute_derived_flags_theta_jump(res_mx, res_rot):
    from ecg_breathing_app.core.session import compute_derived
    from ecg_breathing_app.core.settings import EdrSettings
    assert compute_derived(res_mx, EdrSettings(channel="Rpeak_ca"), (5, 55)).theta_wrap
    assert not compute_derived(res_rot, EdrSettings(channel="Rpeak_ca"), (5, 55)).theta_wrap


def test_nearest_index_matches_argmin_including_ties():
    from ecg_breathing_app.core.heartvector import nearest_index
    t = np.arange(0, 10, 0.004)
    rng = np.random.default_rng(3)
    x = np.concatenate([rng.uniform(-1, 11, 500), t[[0, 5, 100]] + 0.002, [0.0, 9.996]])   # Rand, Gleichstand, exakt
    ref = np.array([int(np.argmin(np.abs(t - v))) for v in x])
    assert np.array_equal(nearest_index(t, x), ref)
