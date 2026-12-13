"""Manuelle Markierungen dauerhaft speichern (core/labels.py): Datei je Aufnahme, Zuordnung ueber die Zeit, Sammeltabelle."""

import json
import shutil
from dataclasses import replace

import numpy as np
import pytest

from ecg_breathing_app.core import labels as L
from ecg_breathing_app.core.artifacts import apply_manual
from ecg_breathing_app.core.pipeline import Analysis
from ecg_breathing_app.core.settings import Settings


@pytest.fixture(scope="module")
def res(easi_file):
    s = Settings()
    s.artifacts = replace(s.artifacts, enabled=True)
    return Analysis(easi_file[0]).run(s)


def test_save_and_load_roundtrip(res, easi_file, tmp_path):
    apply_manual(res, {20, 30}, set(np.flatnonzero(res.artifacts.auto_mask)[1:2]))
    sha = L.file_sha256(easi_file[0])
    p = L.save_labels(tmp_path, res, sha, "9.9")
    assert p.name == L.label_name(easi_file[0].name, sha) and p.name.endswith(f"_{sha[:12]}.json")
    raw = p.read_text(encoding="utf-8")
    assert "NaN" not in raw and "Infinity" not in raw                          # gueltiges JSON
    d = L.load_labels(p)
    assert d["meta"]["recording"]["sha256"] == sha and d["meta"]["app_version"] == "9.9"
    assert d["meta"]["n_beats"] == len(res.df_rr_raw) and d["meta"]["artifact_params"]["enabled"] is True
    assert [m["beat"] for m in d["marks"]["add"]] == [20, 30]
    beats = d["beats"]
    assert len(beats["time_s"]) == len(res.df_rr_raw)
    assert beats["artifact_manual"][20] == 1 and beats["artifact"][20] == 1
    assert sum(1 for v in beats["artifact_manual"] if v == -1) == len(res.artifacts.manual_remove)
    np.testing.assert_allclose(beats["rpeak_r"], res.df_rr_raw["Rpeak_r"].to_numpy())   # Amplituden roh
    add, rem, lost = L.match_marks(d, res.df_rr_raw["Time"].to_numpy())
    assert add == {20, 30} and rem == res.artifacts.manual_remove and lost == 0
    # nochmal speichern ersetzt dieselbe Datei
    apply_manual(res, {20}, set())
    assert L.save_labels(tmp_path, res, sha) == p and len(list(tmp_path.glob("*.json"))) == 1
    assert [m["beat"] for m in L.load_labels(p)["marks"]["add"]] == [20]
    apply_manual(res, set(), set())


def test_found_by_content_after_renaming(res, easi_file, tmp_path):
    other = tmp_path / "umbenannt.txt"
    shutil.copy(easi_file[0], other)
    sha = L.file_sha256(easi_file[0])
    assert L.file_sha256(other) == sha
    p = L.save_labels(tmp_path / "m", res, sha)
    assert L.find_label_file(tmp_path / "m", L.file_sha256(other)) == p
    assert L.find_label_file(tmp_path / "m", "0" * 64) is None and L.find_label_file(tmp_path / "fehlt", sha) is None


def test_match_by_time_tolerates_small_shifts():
    labels = {"marks": {"add": [{"beat": 5, "time_s": 5.0}, {"beat": 9, "time_s": 9.0}],
                        "remove": [{"beat": 7, "time_s": 7.0}, {"beat": 5, "time_s": 5.0}]}}
    times = np.arange(0, 20.0) + 0.02                                           # Schlaege leicht verschoben
    add, rem, lost = L.match_marks(labels, times)
    assert add == {9} and rem == {7} and lost == 2                              # 5: widerspruechlich -> weg
    add, rem, lost = L.match_marks(labels, np.arange(0, 20.0) + 0.3)            # zu weit weg
    assert not add and not rem and lost == 4
    assert L.match_marks(labels, []) == (set(), set(), 4)


def test_collect_labels_as_one_table(res, easi_file, tmp_path):
    apply_manual(res, {12}, set())
    sha = L.file_sha256(easi_file[0])
    L.save_labels(tmp_path, res, sha)
    d = json.loads(next(tmp_path.glob("*.json")).read_text(encoding="utf-8"))
    d["meta"]["recording"].update(name="zweite.txt", sha256="f" * 64)            # zweite Aufnahme
    (tmp_path / L.label_name("zweite.txt", "f" * 64)).write_text(json.dumps(d), encoding="utf-8")
    (tmp_path / "kaputt.json").write_text("{", encoding="utf-8")                # wird uebersprungen
    (tmp_path / "fremd.json").write_text("[1, 2]", encoding="utf-8")
    df = L.collect_labels(tmp_path)
    n = len(res.df_rr_raw)
    assert len(df) == 2 * n and list(df.columns[:2]) == ["recording", "sha256"]
    assert df["sha256"].nunique() == 2 and set(df["recording"]) == {easi_file[0].name, "zweite.txt"}
    assert int((df["artifact_manual"] == 1).sum()) == 2
    assert L.collect_labels(tmp_path / "leer").empty
    apply_manual(res, set(), set())


def test_newer_format_and_foreign_files_are_rejected(tmp_path):
    p = tmp_path / "x.json"
    p.write_text(json.dumps({"meta": {"format": L.LABEL_FORMAT + 1}, "marks": {}}), encoding="utf-8")
    with pytest.raises(ValueError, match="neueren"):
        L.load_labels(p)
    p.write_text(json.dumps({"a": 1}), encoding="utf-8")
    with pytest.raises(ValueError, match="Keine Markierungsdatei"):
        L.load_labels(p)
