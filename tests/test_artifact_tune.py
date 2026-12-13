"""„An Markierungen anpassen“: Regelparameter der Artefakterkennung aus manuellen Markierungen (core.artifact_tune)."""

from dataclasses import replace

import numpy as np
import pytest

from ecg_breathing_app.core.artifact_tune import W_EXTRA, tune_artifacts
from ecg_breathing_app.core.artifacts import _runs_longer_than, detect_and_correct, detect_resp_model
from ecg_breathing_app.core.settings import ArtifactSettings
from test_artifacts_resp import beats, rebuild

P = ArtifactSettings(enabled=True)
STRONG = [40, 120, 260]                  # deutlich vorzeitige Schlaege: erkennt schon die Voreinstellung
WEAK = [70, 150, 190, 230, 300, 340]     # schwach vorzeitige: teils nicht erkannt


def ectopic(seed=0):
    base = beats(seed=seed, duration=300)
    t = base.Time.to_numpy().copy()
    for i in STRONG:
        t[i] -= 0.30
    for i in WEAK:
        t[i] -= 0.15
    return rebuild(t, base)


def auto(df, p):
    return set(np.flatnonzero(detect_resp_model(df, p).mask))


def test_marked_ectopics_are_found_and_similar_ones_too():
    df = ectopic()
    before = auto(df, P)
    marked = [i for i in WEAK if i not in before][:3]
    assert len(marked) >= 2, "Testaufbau: die Voreinstellung soll einige schwache Ektopien verpassen"
    r = tune_artifacts(df, P, add=marked, remove=[])
    assert r.improved and r.after.hits > r.before.hits and r.after.viol == 0
    after = auto(df, r.apply_to(P))
    assert set(marked) <= after                                   # die Beispiele erkennt die Automatik jetzt
    assert before - {0} <= after                                  # nichts Bisheriges verloren
    ectopic_like = {i for e in STRONG + WEAK for i in (e, e + 1)}
    assert after - ectopic_like <= {0}                            # neu erkannt nur Ektopien bzw. Ausgleichspausen
    assert set(r.new_beats) == after - before - set(marked)
    assert r.after.extra * W_EXTRA <= r.after.hits                # Abzug fuer Zusaetzliche begrenzt


def test_released_false_alarms_lead_to_a_less_sensitive_setting():
    df = ectopic(seed=0)
    sens = replace(P, k_sigma=1.5, min_dev_ms=20.0)
    flagged = auto(df, sens)
    ectopic_like = {i for e in STRONG + WEAK for i in (e, e + 1)} | {0}
    false = sorted(flagged - ectopic_like)
    assert false, "Testaufbau: die empfindliche Einstellung soll Fehlalarme liefern"
    r = tune_artifacts(df, sens, add=[], remove=false)
    assert r.improved and r.after.viol < r.before.viol
    after = auto(df, r.apply_to(sens))
    assert not (set(false) & after)
    assert {i for i in flagged & ectopic_like if i in STRONG} <= after       # deutliche Ektopien bleiben


def test_no_change_when_the_current_setting_already_fits():
    df = ectopic(seed=2)
    hit = sorted(auto(df, P) - {0})[:2]                           # schon automatisch erkannte Schlaege bestaetigen
    r = tune_artifacts(df, P, add=hit, remove=[])
    assert not r.improved and r.changes == {} and r.best == r.current
    assert r.after.hits == r.before.hits == len(hit)
    assert r.apply_to(P) == P


def test_unreachable_mark_is_not_bought_with_many_false_alarms():
    """Ein normaler Schlag als „Artefakt“ markiert: dafuer markiert die Anpassung nicht reihenweise andere."""
    df = beats(seed=3, duration=300)
    r = tune_artifacts(df, P, add=[200], remove=[])
    if r.improved:
        assert r.after.extra * W_EXTRA < r.after.hits - r.before.hits + 1e-9
    else:
        assert r.best == r.current


def test_mahalanobis_parameters_are_tuned():
    df = ectopic()
    p = replace(P, method="mahalanobis", a=8.0)
    feats = ["RR_interval"]
    run = lambda a: detect_and_correct(df, feats, window_drr=p.window_drr, window_mrr=p.window_mrr, a=a, correct=False).mask
    missed = list(np.flatnonzero(run(5.2) & ~run(p.a)))        # findet die Voreinstellung, a = 8 nicht
    assert missed, "Testaufbau: mit a = 8 sollen Schlaege fehlen, die a = 5.2 erkennt"
    r = tune_artifacts(df, p, add=missed, remove=[], feature_cols=feats)
    assert r.improved and set(r.best) == {"a", "window_drr", "window_mrr"} and "a" in r.changes
    q = r.apply_to(p)
    m = detect_and_correct(df, feats, window_drr=q.window_drr, window_mrr=q.window_mrr, a=q.a, correct=False).mask
    assert all(m[i] for i in missed)


def test_grid_reproduces_the_detector_exactly():
    """Die Suche nutzt dieselbe Rechnung wie die Erkennung: der aktuelle Rasterpunkt ergibt dieselbe Maske."""
    df = ectopic()
    for p in (P, replace(P, k_sigma=2.0, min_dev_ms=40.0, width_beats=1.0, neighbor_cycles=2, max_run=2)):
        r = tune_artifacts(df, p, add=[WEAK[0]], remove=[])
        assert r.before.n_auto == len(auto(df, p))


def test_needs_marks_and_ignores_out_of_range_indices():
    df = ectopic()
    with pytest.raises(ValueError, match="Markierungen"):
        tune_artifacts(df, P, add=[], remove=[])
    with pytest.raises(ValueError):
        tune_artifacts(df, P, add=[10_000], remove=[-1])


def test_without_respiration_only_thresholds_are_tuned():
    df = ectopic().drop(columns=["Rpeak_r", "Rpeak_ca"])
    r = tune_artifacts(df, P, add=[WEAK[0], WEAK[1]], remove=[])
    assert r.best["width_beats"] == P.width_beats and r.best["neighbor_cycles"] == P.neighbor_cycles
    assert r.n_tried < 1000


def test_runs_longer_than_vectorised():
    m = np.array([1, 1, 0, 1, 1, 1, 1, 0, 1], bool)
    assert _runs_longer_than(m, 3).tolist() == [0, 0, 0, 1, 1, 1, 1, 0, 0]
    assert _runs_longer_than(m, 1).tolist() == [1, 1, 0, 1, 1, 1, 1, 0, 0]
    assert not _runs_longer_than(np.zeros(5, bool), 1).any()
