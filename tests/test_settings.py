import json

import pytest

from ecg_breathing_app.core.settings import Settings


def test_roundtrip(tmp_path):
    s = Settings()
    s.load.transform = "KORS"
    s.ecg_filter.hp_cutoff = 0.7
    s.artifacts.features = ["RR_interval"]
    p = tmp_path / "preset.json"
    s.save(p)
    assert Settings.load_file(p) == s


def test_unknown_keys_ignored_missing_default():
    s = Settings.from_dict({"load": {"fs": 500, "zukunft": 1}, "neu": {}})
    assert s.load.fs == 500 and s.ecg_filter.hp_cutoff == 0.5 and s.ecg_filter.hp_taps is None


def test_newer_schema_rejected():
    with pytest.raises(ValueError, match="neuer"):
        Settings.from_dict({"schema_version": 99})


@pytest.mark.parametrize("patch", [
    {"load": {"mode": "foo"}},
    {"load": {"transform": "XYZ"}},
    {"load": {"fs": 0}},
    {"load": {"duration": -1}},
    {"ecg_filter": {"hp_cutoff": 40.0}},       # hp >= lp
    {"ecg_filter": {"lp_cutoff": 200.0}},      # >= Nyquist
    {"ecg_filter": {"hp_taps": 200}},          # gerade
    {"ecg_filter": {"hp_taps": 1}},
    {"artifacts": {"window_mrr": 1}},
    {"artifacts": {"features": []}},
])
def test_validation_rejects(patch):
    with pytest.raises(ValueError):
        Settings.from_dict(patch)


def test_json_is_plain(tmp_path):
    p = tmp_path / "x.json"
    Settings().save(p)
    d = json.loads(p.read_text())
    assert d["schema_version"] == 2 and d["load"]["fs"] == 250 and d["ecg_filter"]["hp_taps"] is None


def test_migrate_v1_default_hp_to_geometry_default():
    """Schema 1 (vcgsuite 0.1): der alte Standard 1,5 Hz / 201 Taps wird zum Geometrie-Standard 0,5 Hz / automatisch."""
    s = Settings.from_dict({"schema_version": 1, "ecg_filter": {"hp_cutoff": 1.5, "hp_taps": 201, "lp_cutoff": 30.0}})
    assert (s.ecg_filter.hp_cutoff, s.ecg_filter.hp_taps, s.ecg_filter.lp_cutoff) == (0.5, None, 30.0)


def test_migrate_v1_keeps_custom_hp():
    s = Settings.from_dict({"schema_version": 1, "ecg_filter": {"hp_cutoff": 0.7, "hp_taps": 301}})
    assert (s.ecg_filter.hp_cutoff, s.ecg_filter.hp_taps) == (0.7, 301)


def test_annotation_hp_matches_vcgsuite():
    """Der Einkanal-Weg und der Hinweistext nutzen den festen Annotations-Hochpass der Bibliothek."""
    from vcgsuite.preprocessing import ANNOTATION_HP

    from ecg_breathing_app.core.settings import ANNOTATION_HP_HZ, ANNOTATION_HP_TAPS
    assert ANNOTATION_HP == {"hp_cutoff": ANNOTATION_HP_HZ, "hp_taps": ANNOTATION_HP_TAPS}


def test_app_version_consistent():
    """pyproject und __version__ (App-Fenster, Info.plist, Release-Tag v*) muessen gleich sein."""
    import re
    from pathlib import Path

    from ecg_breathing_app import __version__
    toml = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8")
    assert re.search(r'^version = "([^"]+)"', toml, re.M).group(1) == __version__
