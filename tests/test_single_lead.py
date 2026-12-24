"""Einkanal-EKG (Unicorn ``Time,ECG``): Format, Abtastrate, R-Zacken (auch hohe HF), EDR-Kanaele, Kopplung, Export."""

import json
import sys

import numpy as np
import pytest

from ecg_breathing_app.core.comparison import compute_comparison
from ecg_breathing_app.core.edr import rr_amplitude_coupling
from ecg_breathing_app.core.export import beats_table, export_bundle
from ecg_breathing_app.core.loading import RecordingError, detect_format, inspect_file
from ecg_breathing_app.core.pipeline import Analysis, has_vcg, usable_features
from ecg_breathing_app.core.session import compute_derived
from ecg_breathing_app.core.settings import (ArtifactSettings, BeatSettings, EdrSettings, LoadSettings, Settings,
                                             available_channels,
                                             default_channel)
from synth import write_1ch


@pytest.fixture(scope="module")
def res1(single_lead_file):
    return Analysis(single_lead_file[0]).run(Settings(edr=EdrSettings.for_channel("QRS_amp")))


@pytest.fixture(scope="module")
def res_mayer(single_lead_mayer_file):
    return Analysis(single_lead_mayer_file[0]).run(Settings(edr=EdrSettings.for_channel("QRS_amp")))


def _match(found, true, tol=0.012):
    """Anzahl wahrer Schlaege mit einem gefundenen innerhalb ``tol`` s, und Anzahl gefundener ohne wahren."""
    j = np.clip(np.searchsorted(found, true), 1, len(found) - 1)
    d = np.minimum(np.abs(found[j - 1] - true), np.abs(found[j] - true))
    k = np.clip(np.searchsorted(true, found), 1, len(true) - 1)
    e = np.minimum(np.abs(true[k - 1] - found), np.abs(true[k] - found))
    return int((d <= tol).sum()), int((e > tol).sum())


# ── Format ────────────────────────────────────────────────────────────────

def test_detects_unicorn_format_and_rate_from_time_column(single_lead_file):
    info = inspect_file(single_lead_file[0], fs=500)                     # eingestellte Rate gilt nicht: Zeitspalte
    assert info.mode == "1ch" and info.signal_col == "ECG" and info.time_col == "Time"
    assert info.fs == 250 and abs(info.duration_s - 180) < 0.01


@pytest.mark.parametrize("unit,header", [("s", ("Time [s]", "ECG")), ("ms", ("time_ms", "Kanal1")),
                                         ("s", ("t", "EKG"))])
def test_time_units_and_column_names(tmp_path, unit, header):
    p = tmp_path / "x.csv"
    write_1ch(p, time_unit=unit, header=header, duration=20.0)
    info = inspect_file(p)
    assert info.mode == "1ch" and info.fs == 250 and info.signal_col == header[1]


def test_without_time_column_uses_configured_rate(tmp_path):
    p = tmp_path / "x.csv"
    write_1ch(p, header=("ECG",), duration=20.0)
    info = inspect_file(p, fs=250)
    assert info.mode == "1ch" and info.time_col == "" and info.fs == 250 and info.sep == ","


def test_gap_in_time_column_is_rejected(tmp_path):
    p = tmp_path / "x.csv"
    rows = [f"{4.0 * i:.1f},{np.sin(i):.3f}" for i in range(200)] + [f"{4.0 * i + 500:.1f},0" for i in range(200, 400)]
    p.write_text("Time,ECG\n" + "\n".join(rows) + "\n")
    with pytest.raises(RecordingError, match="ungleichmaessig"):
        inspect_file(p)


def test_implausible_rate_points_to_time_unit(tmp_path):
    p = tmp_path / "x.csv"                                              # Zeit in s, aber als "ms" beschriftet
    p.write_text("Time [ms],ECG\n" + "\n".join(f"{i / 250:.4f},0" for i in range(500)) + "\n")
    with pytest.raises(RecordingError, match="Einheit"):
        inspect_file(p)


def test_single_column_counts_as_ecg_only_by_name(tmp_path):
    assert detect_format(["ECG"]) == "1ch" and detect_format(["Time", "Signal"]) == "1ch"
    with pytest.raises(RecordingError, match="Unbekanntes Format"):
        detect_format(["a", "b"])
    p = tmp_path / "x.txt"; p.write_text("R M L\n1 2 3\n4 5 6\n")       # EASI mit falschem Trennzeichen: kein EKG
    with pytest.raises(RecordingError, match="Kopfzeile"):
        inspect_file(p)


def test_mode_setting_must_match_file(single_lead_file):
    with pytest.raises(RecordingError, match="passt nicht"):
        Analysis(single_lead_file[0]).run(Settings(load=LoadSettings(mode="easi")))
    Settings(load=LoadSettings(mode="1ch")).validate()


# ── R-Zacken ──────────────────────────────────────────────────────────────

def test_pipeline_finds_every_beat_at_normal_rate(res1, single_lead_file):
    true = single_lead_file[1]
    found = res1.df_rr_raw["Time"].to_numpy()
    hit, extra = _match(found, true)
    assert res1.info.mode == "1ch" and not has_vcg(res1)
    assert hit >= len(true) - 1 and extra == 0
    assert list(res1.df_rr.columns) == ["Time", "RR_interval", "RR_derived", "QRS_amp"]
    assert res1.df_analysis.attrs["mode"] == "1ch" and "ECG" in res1.df_analysis.columns


@pytest.mark.parametrize("hr", [120.0, 150.0])
def test_high_heart_rate_loses_no_beats(tmp_path, hr):
    """vcgsuite setzt die Schwelle auf das 95. Perzentil; bei ~120/min verlor das an echten Daten ~40 % der RR."""
    p = tmp_path / "x.csv"
    true = write_1ch(p, duration=60.0, hr=hr, f_resp=0.4, rsa_ms=6.0)
    res = Analysis(p).run(Settings(edr=EdrSettings.for_channel("QRS_amp")))
    hit, extra = _match(res.df_rr_raw["Time"].to_numpy(), true)
    assert hit >= len(true) - 1 and extra == 0


def test_negative_polarity_keeps_beat_timing(tmp_path):
    p = tmp_path / "x.csv"
    true = write_1ch(p, duration=60.0, hr=80.0, polarity=-1.0)
    res = Analysis(p).run(Settings(edr=EdrSettings.for_channel("QRS_amp")))
    hit, extra = _match(res.df_rr_raw["Time"].to_numpy(), true)
    assert res.df_rr_raw.attrs["polarity"] == -1 and hit >= len(true) - 1 and extra == 0
    assert (res.df_rr_raw["QRS_amp"] > 0).all()                         # Spitze-Spitze: unabhaengig von der Polaritaet


# ── EDR ───────────────────────────────────────────────────────────────────

def test_channels_follow_the_recording(res1):
    cols = res1.df_rr.columns
    assert available_channels(cols) == ["RR_derived", "QRS_amp"] and default_channel(cols) == "QRS_amp"
    assert usable_features(["RR_interval", "Rpeak_ca", "Rpeak_r"], cols) == ["RR_interval", "QRS_amp"]
    assert usable_features(["RR_interval", "Rpeak_ca", "Rpeak_r"], ["RR_interval", "Rpeak_ca", "Rpeak_r"]) == \
        ["RR_interval", "Rpeak_ca", "Rpeak_r"]                           # EASI unveraendert


@pytest.mark.parametrize("channel", ["QRS_amp", "RR_derived"])
def test_breathing_rate_from_both_channels(res1, channel):
    d = compute_derived(res1, EdrSettings.for_channel(channel), (30, 150))
    assert d.summary.rpm == pytest.approx(15.0, abs=1.5) and d.hrv is not None
    assert d.theta_wrap is False                                         # ohne Herzvektor kein θ


def test_coupling_confirms_breathing_without_hint(res1):
    c = compute_derived(res1, EdrSettings.for_channel("RR_derived"), (30, 90)).coupling
    assert c.amp_channel == "QRS_amp" and c.t1 - c.t0 >= 120
    assert c.coupled_bpm == pytest.approx(15.0, abs=2.0) and c.rr_peak_bpm == pytest.approx(15.0, abs=2.0)
    assert not c.rr_not_resp


def test_coupling_flags_rr_peak_that_is_not_breathing(res_mayer):
    """Wie eine Einkanal-Aufnahme bei Belastung: staerkste RR-Schwingung 6/min, RR und Amplitude gemeinsam bei 24/min."""
    c = rr_amplitude_coupling(res_mayer.df_rr, (30, 90))
    assert c.rr_peak_bpm == pytest.approx(6.0, abs=2.0)
    assert c.coupled_bpm == pytest.approx(24.0, abs=2.0) and c.coupled_coh >= 0.5
    assert c.rr_not_resp
    d = compute_derived(res_mayer, EdrSettings.for_channel("QRS_amp"), (30, 150))
    assert d.summary.rpm == pytest.approx(24.0, abs=2.0)                # die Amplitude trifft die Atmung


def test_coupling_ignores_single_rr_jumps(res1):
    df = res1.df_rr.copy()
    rr = df["RR_interval"].to_numpy().copy()
    rr[[20, 60, 100]] *= 1.8                                             # verpasste Schlaege
    df["RR_interval"] = rr
    c = rr_amplitude_coupling(df, (30, 150))
    assert c.coupled_bpm == pytest.approx(15.0, abs=2.0) and c.coupled_coh >= 0.5


def test_coupling_needs_amplitude_channel_and_length(res1):
    assert rr_amplitude_coupling(res1.df_rr[["Time", "RR_interval"]], (0, 60)) is None
    assert rr_amplitude_coupling(res1.df_rr[res1.df_rr.Time < 50], (0, 40)) is None


def test_comparison_uses_available_channels(res1):
    comp = compute_comparison(res1.df_rr)
    assert set(comp.channels) == {"RR_derived", "QRS_amp"} and comp.ref_channel == "QRS_amp"


def test_respiration_model_artifacts_use_amplitude_channel(single_lead_file):
    res = Analysis(single_lead_file[0]).run(Settings(artifacts=ArtifactSettings(enabled=True),
                                                     edr=EdrSettings.for_channel("QRS_amp")))
    assert res.artifacts is not None and res.artifacts.f_resp_known and res.artifacts.n_artifacts <= 2


# ── Export ────────────────────────────────────────────────────────────────

def test_export_without_vcg_files(res1, tmp_path):
    d = compute_derived(res1, EdrSettings.for_channel("QRS_amp"), (30, 150))
    written = export_bundle(tmp_path / "out", res1, d)
    assert "vcg_features.csv" not in written and "vcg_window.csv" not in written and "beats.csv" in written
    tab = beats_table(res1)
    assert "qrs_amp" in tab.columns and "rpeak_r" not in tab.columns
    info = json.loads((tmp_path / "out" / "info.json").read_text())
    assert info["mode"] == "1ch" and info["fs"] == 250
    assert info["filters"]["annotation_hp_hz"] == 1.5 and "geometry_hp_hz" not in info["filters"]   # keine Geometrie
    assert info["rr_amplitude_coupling"]["amp_channel"] == "QRS_amp"


# ── Detektor-Auswahl (Einkanal) ───────────────────────────────────────────

@pytest.mark.parametrize("detector", ["nvg", "whvg", "envelope"])
@pytest.mark.parametrize("kw", [dict(hr=70.0), dict(hr=150.0, f_resp=0.4, rsa_ms=6.0), dict(hr=80.0, polarity=-1.0)],
                         ids=["70", "150", "negativ"])
def test_every_detector_finds_every_beat(tmp_path, detector, kw):
    """Auch die Visibility-Graph-Detektoren bei negativen R-Zacken: sie bekommen das Signal in der Richtung der groesseren
    QRS-Spitze (ohne das: 0 % Treffer, sie finden dann die S-Welle)."""
    if detector != "envelope":
        pytest.importorskip("vg_beat_detectors")
    p = tmp_path / "x.csv"
    true = write_1ch(p, duration=60.0, **kw)
    res = Analysis(p).run(Settings(beats=BeatSettings(detector_1ch=detector), edr=EdrSettings.for_channel("QRS_amp")))
    hit, extra = _match(res.df_rr_raw["Time"].to_numpy(), true)
    assert res.df_rr_raw.attrs["detector"] == detector and hit >= len(true) - 1 and extra == 0
    assert res.df_rr_raw.attrs["polarity"] == int(kw.get("polarity", 1))


def test_default_detector_is_visibility_graph(monkeypatch):
    pytest.importorskip("vg_beat_detectors")
    assert Settings().beats.detector_1ch == "nvg"
    monkeypatch.setitem(sys.modules, "vg_beat_detectors", None)        # wie in den App-Builds (Paket ausgeschlossen)
    assert Settings().beats.detector_1ch == "envelope"
    assert Settings.from_dict({"beats": {"detector_1ch": "nvg"}}).beats.detector_1ch == "nvg"   # gespeicherte Wahl bleibt
    with pytest.raises(ValueError, match="detector_1ch"):
        Settings(beats=BeatSettings(detector_1ch="pantompkins")).validate()


def test_falls_back_to_envelope_without_package(single_lead_file, monkeypatch):
    monkeypatch.setitem(sys.modules, "vg_beat_detectors", None)        # Import schlaegt fehl wie ohne Paket
    res = Analysis(single_lead_file[0]).run(Settings(beats=BeatSettings(detector_1ch="nvg"),
                                                     edr=EdrSettings.for_channel("QRS_amp")))
    assert res.df_rr_raw.attrs["detector"] == "envelope"
    assert any("vg-beat-detectors" in w for w in res.warnings)
    assert _match(res.df_rr_raw["Time"].to_numpy(), single_lead_file[1])[0] >= len(single_lead_file[1]) - 1


def test_detector_is_exported(res1, tmp_path):
    d = compute_derived(res1, EdrSettings.for_channel("QRS_amp"), (30, 150))
    export_bundle(tmp_path / "out", res1, d)
    info = json.loads((tmp_path / "out" / "info.json").read_text())
    assert info["beat_detector"] == res1.df_rr_raw.attrs["detector"]


def test_detector_setting_does_not_rerun_vcg_beats(easi_file):
    """EASI/12 Kanaele: immer vcgsuite -- ein Wechsel der Einkanal-Einstellung rechnet dort nichts neu."""
    a = Analysis(easi_file[0])
    r1 = a.run(Settings(beats=BeatSettings(detector_1ch="nvg")))
    r2 = a.run(Settings(beats=BeatSettings(detector_1ch="envelope")))
    assert r1.df_annotations is r2.df_annotations and "detector" not in r1.df_rr_raw.attrs


def test_mains_hum_is_removed(tmp_path):
    """Netzbrummen wird auch bei einem Kanal abgezogen (Schalter ``remove_hum``)."""
    import pandas as pd
    p, q = tmp_path / "sauber.csv", tmp_path / "brumm.csv"
    write_1ch(p, duration=60.0)
    d = pd.read_csv(p)
    amp = 0.3 * np.ptp(d["ECG"])
    d["ECG"] += amp * np.sin(2 * np.pi * 50.0 * np.arange(len(d)) / 250 + 0.5)
    d.to_csv(q, index=False)
    err = {}
    for hum in (True, False):
        s = Settings(); s.ecg_filter.remove_hum = hum; s.ecg_filter.lp_cutoff = 90.0        # hoher Tiefpass: laesst 50 Hz durch
        a, b = (Analysis(f).run(s).df_analysis["ECG"].to_numpy() for f in (p, q))
        err[hum] = np.sqrt(np.mean((a - b)[500:-500] ** 2))
    assert err[False] > 0.5 * amp and err[True] < 0.03 * err[False]
