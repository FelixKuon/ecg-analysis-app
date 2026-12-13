"""Artefakterkennung an die manuellen Markierungen anpassen („An Markierungen anpassen“, Autotune).

Die Klicks im Tachogramm sind Beispiele: von Hand markierte Schlaege (``manual_add``) soll die Automatik erkennen, von
Hand freigegebene (``manual_remove``) nicht markieren. Gesucht wird im Raster der Regelparameter des aktiven Verfahrens
(Atemphasen-Vergleich: Toleranz, Mindesttoleranz, Phasenfenster, Vergleichszyklen, max. Serienlaenge; Mahalanobis:
Faktor a, Fenster dRR/mRR) die Einstellung mit der hoechsten Bewertung

    Treffer − Verstoesse − 0.5 · Entfallene − 0.25 · Zusaetzliche

- *Treffer*: von Hand markierte Schlaege, die die Automatik erkennt;
- *Verstoesse*: von Hand freigegebene Schlaege, die sie trotzdem markiert;
- *Entfallene*: bisher automatisch markierte, nicht freigegebene Schlaege, die sie nicht mehr markiert (sie standen im
  Tachogramm und wurden nicht widersprochen -- gelten halb als bestaetigt);
- *Zusaetzliche*: neu markierte Schlaege ohne manuelle Angabe. Das sind die aehnlichen Ektopien, die die angepasste
  Erkennung mitfinden soll, aber auch moegliche Fehlalarme: ein Treffer darf hoechstens vier davon kosten. Sie stehen
  im Vorschlag, damit man sie vor dem Uebernehmen pruefen kann.

Bei gleicher Bewertung gewinnt die Einstellung, die am wenigsten von der aktuellen abweicht; ist keine besser als die
aktuelle, bleibt sie. Physiologische Grenzen (RR min/max), der erste Schlag und die Merkmale (Mahalanobis) bleiben, wie
sie sind. Die manuellen Markierungen selbst gelten weiter -- die Anpassung aendert nur, was automatisch erkannt wird.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from itertools import product

import numpy as np
import pandas as pd

from .artifacts import (_local_iqd, _local_median_diff, _maha_prepare, _resp_flag, _resp_prepare, _resp_span,
                        _runs_longer_than)

W_VIOL = 1.0              # je freigegebenem, trotzdem markiertem Schlag
W_LOST = 0.5              # je entfallener bisheriger Markierung
W_EXTRA = 0.25            # je zusaetzlich markiertem Schlag ohne manuelle Angabe (Treffer zaehlt 1)

RESP_GRID = {"k_sigma": (1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0),
             "min_dev_ms": (20.0, 30.0, 40.0, 50.0, 60.0, 80.0, 100.0, 120.0, 150.0),
             "width_beats": (0.5, 1.0, 1.5, 2.0),
             "neighbor_cycles": (2, 3, 4),
             "max_run": (1, 2, 3, 4, 5)}
MAHA_GRID = {"a": (2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.2, 6.0, 7.0, 8.0),
             "window_drr": (31, 61, 91, 121, 151),
             "window_mrr": (5, 7, 11, 15, 21)}
# typische Schrittweite je Parameter: Mass fuer „wie stark weicht der Vorschlag ab“ (Gleichstand)
_STEP = {"k_sigma": 0.5, "min_dev_ms": 20.0, "width_beats": 0.5, "neighbor_cycles": 1, "max_run": 1,
         "a": 0.5, "window_drr": 30, "window_mrr": 4}


@dataclass
class TuneScore:
    hits: int = 0
    viol: int = 0
    lost: int = 0
    extra: int = 0
    n_auto: int = 0

    @property
    def value(self) -> float:
        return self.hits - W_VIOL * self.viol - W_LOST * self.lost - W_EXTRA * self.extra


@dataclass
class TuneResult:
    method: str
    current: dict                       # Parameter bisher
    best: dict                          # Parameter vorgeschlagen
    n_add: int
    n_remove: int
    before: TuneScore
    after: TuneScore
    new_beats: list = field(default_factory=list)      # zusaetzlich markiert (Index), ohne manuelle Angabe
    lost_beats: list = field(default_factory=list)     # bisher automatisch markiert, jetzt nicht mehr
    n_tried: int = 0

    @property
    def changes(self) -> dict:
        """{Parameter: (bisher, neu)} nur fuer geaenderte Werte."""
        return {k: (self.current[k], v) for k, v in self.best.items() if not np.isclose(float(v), float(self.current[k]))}

    @property
    def improved(self) -> bool:
        return bool(self.changes) and self.after.value > self.before.value + 1e-9

    def apply_to(self, params):
        """``ArtifactSettings`` mit den vorgeschlagenen Werten (Verfahren wie beim Anpassen)."""
        return replace(params, method=self.method, **self.best)


def _score(mask: np.ndarray, add: np.ndarray, rem: np.ndarray, kept: np.ndarray, other: np.ndarray) -> TuneScore:
    """``kept``: bisher automatisch markiert und nicht widersprochen; ``other``: ohne Angabe und bisher unmarkiert."""
    return TuneScore(hits=int(mask[add].sum()), viol=int(mask[rem].sum()), lost=int((kept & ~mask).sum()),
                     extra=int((mask & other).sum()), n_auto=int(mask.sum()))


def _grid(base: dict, params) -> dict:
    """Raster je Parameter, ergaenzt um den aktuellen Wert."""
    return {k: tuple(sorted(set(v) | {type(v[0])(getattr(params, k))})) for k, v in base.items()}


def _distance(cand: dict, current: dict) -> float:
    return sum(abs(float(cand[k]) - float(current[k])) / _STEP[k] for k in cand)


def _resp_masks(df_rr: pd.DataFrame, params):
    """Erzeugt (Parameter, automatische Maske) fuer alle Rasterpunkte des Atemphasen-Vergleichs."""
    prep = _resp_prepare(df_rr)
    rr = prep.rr
    base = ~prep.finite | (rr * 1000 < params.rr_min_ms) | (rr * 1000 > params.rr_max_ms)
    base[0] = True                                         # erster Schlag (wie detect_resp_model)
    grid = _grid(RESP_GRID, params)
    for w, c in product(grid["width_beats"], grid["neighbor_cycles"]):
        if not prep.has_resp and (w, c) != (grid["width_beats"][0], grid["neighbor_cycles"][0]):
            continue                                       # ohne Atemsignal haengt die Spanne nicht davon ab
        span = _resp_span(prep, w, c)
        for k, md in product(grid["k_sigma"], grid["min_dev_ms"]):
            flag = _resp_flag(prep, span, k, md)
            for mr in grid["max_run"]:
                mask = (flag & ~_runs_longer_than(flag, mr)) | base
                cand = dict(k_sigma=k, min_dev_ms=md, max_run=mr,
                            width_beats=w if prep.has_resp else params.width_beats,
                            neighbor_cycles=c if prep.has_resp else params.neighbor_cycles)
                yield cand, mask


def _maha_masks(df_rr: pd.DataFrame, params, feature_cols):
    _, dist, finite, _, _ = _maha_prepare(df_rr, feature_cols)
    grid = _grid(MAHA_GRID, params)
    dD = np.diff(dist, prepend=dist[0])
    iqd1 = {w: _local_iqd(dD, w) for w in grid["window_drr"]}
    mD = {w: _local_median_diff(dist, w) for w in grid["window_mrr"]}
    iqd2 = {w: _local_iqd(mD[w], w) for w in grid["window_mrr"]}
    for a, w1, w2 in product(grid["a"], grid["window_drr"], grid["window_mrr"]):
        # gleiche Rechnung wie detect_and_correct (th = a·IQD + 1e-6)
        mask = (np.abs(dD / (a * iqd1[w1] + 1e-6)) > 1) | (np.abs(mD[w2] / (a * iqd2[w2] + 1e-6)) > 1) | ~finite
        yield dict(a=a, window_drr=w1, window_mrr=w2), mask


def tune_artifacts(df_rr: pd.DataFrame, params, add, remove, feature_cols=None) -> TuneResult:
    """Regelparameter des Verfahrens ``params.method`` an die manuellen Markierungen anpassen (siehe Moduldoku).

    ``df_rr``: Rohe Beat-Tabelle (``df_rr_raw``); ``params``: ``ArtifactSettings`` der aktuellen Erkennung;
    ``add``/``remove``: Indizes der von Hand markierten bzw. freigegebenen Schlaege; ``feature_cols``: Merkmale
    fuer Mahalanobis (Standard: ``params.features``).
    """
    n = len(df_rr)
    add = np.array(sorted(i for i in set(add or ()) if 0 <= i < n), int)
    rem = np.array(sorted(i for i in set(remove or ()) if 0 <= i < n), int)
    if not len(add) and not len(rem):
        raise ValueError("Keine manuellen Markierungen: erst Schlaege im Tachogramm markieren oder freigeben.")
    if params.method == "resp_model":
        keys, masks = tuple(RESP_GRID), _resp_masks(df_rr, params)
    else:
        keys, masks = tuple(MAHA_GRID), _maha_masks(df_rr, params, list(feature_cols or params.features))
    current = {k: getattr(params, k) for k in keys}
    labelled = np.zeros(n, bool); labelled[add] = True; labelled[rem] = True
    cands = list(masks)
    cur_mask = next((m for c, m in cands if _distance(c, current) == 0), None)
    if cur_mask is None:                                   # nicht im Raster (sollte nicht vorkommen)
        raise RuntimeError("Aktuelle Einstellung fehlt im Suchraster.")
    kept = cur_mask & ~labelled
    other = ~cur_mask & ~labelled
    kept[0] = other[0] = False                             # erster Schlag: RR nicht definiert, zaehlt nicht
    before = _score(cur_mask, add, rem, kept, other)
    best, best_mask, best_score, best_key = current, cur_mask, before, (before.value, 0.0)
    for cand, mask in cands:
        sc = _score(mask, add, rem, kept, other)
        key = (round(sc.value, 9), -_distance(cand, current))
        if key > best_key:
            best, best_mask, best_score, best_key = cand, mask, sc, key
    new_beats = np.flatnonzero(best_mask & other).tolist()
    lost_beats = np.flatnonzero(kept & ~best_mask).tolist()
    return TuneResult(method=params.method, current=current, best=dict(best), n_add=len(add), n_remove=len(rem),
                      before=before, after=best_score, new_beats=new_beats, lost_beats=lost_beats, n_tried=len(cands))
