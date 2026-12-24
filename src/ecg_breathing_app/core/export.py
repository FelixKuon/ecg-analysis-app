"""Rohdaten-Export als CSV/JSON (ohne Qt). Rohdaten statt Bericht: mehrere Aufnahmen lassen sich so
spaeter zusammenfuehren. Jeder Export schreibt die verwendeten Einstellungen mit."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

import vcgsuite

from .. import __version__
from .artifacts import KIND_NAMES
from .edr import Scalogram
from .heartvector import window_theta_wraps
from .hrv import HrvError, window_hrv
from .pipeline import AnalysisResult, has_vcg
from .protocol import Protocol, compare_to_ridge
from .session import Derived, rate_for_window
from .settings import ANNOTATION_HP_HZ, ANNOTATION_HP_TAPS
from .vcg import compute_vcg_table, window_summary


def beats_table(res: AnalysisResult) -> pd.DataFrame:
    """Eine Zeile je Schlag: Zeit, RR roh/verwendet, R-Amplitude, Rotation, Artefaktflag."""
    raw, used = res.df_rr_raw, res.df_rr
    art = res.artifacts
    n = len(raw)
    mask = art.mask if art is not None else np.zeros(n, bool)
    auto = art.auto_mask if art is not None else np.zeros(n, bool)
    manual = np.zeros(n, int)                       # +1 manuell markiert, -1 manuell freigegeben
    kind = np.array([""] * n, dtype=object)
    expected = np.full(n, np.nan)
    if art is not None:
        for i in art.manual_add:
            manual[i] = 1
        for i in art.manual_remove:
            manual[i] = -1
        if art.kind is not None:
            kind = np.array([KIND_NAMES[k] if k else "" for k in art.kind], dtype=object)
        if art.pred is not None:
            expected = art.pred * 1000
    cols = {"beat": np.arange(n), "time_s": raw["Time"].to_numpy(),
            "rr_raw_ms": raw["RR_interval"].to_numpy() * 1000, "rr_used_ms": used["RR_interval"].to_numpy() * 1000,
            "rr_expected_ms": expected}
    for c in ("Rpeak_r", "Rpeak_ca", "QRS_amp"):            # EDR-Amplituden, soweit vorhanden (Einkanal: QRS_amp)
        if c in used.columns:
            cols[c.lower()] = used[c].to_numpy()
    partner = art.partner if (art is not None and art.partner is not None) else np.zeros(n, bool)
    cols.update({"artifact_auto": auto.astype(int), "artifact_manual": manual, "artifact": mask.astype(int),
                 "artifact_partner": np.asarray(partner, bool).astype(int), "artifact_kind": kind})
    return pd.DataFrame(cols)


def ridge_table(d: Derived) -> pd.DataFrame:
    s = d.scalo
    return pd.DataFrame({"time_s": s.t, "edr_signal": d.edr.signal, "ridge_hz": s.ridge, "ridge_bpm": s.ridge * 60})


def protocol_table(protocol: Protocol, scalo: Scalogram) -> pd.DataFrame:
    df, _ = compare_to_ridge(protocol, scalo.t, scalo.ridge)
    return df


def hrv_windows_table(res: AnalysisResult, windows, f_resp_by_window: Optional[list] = None) -> pd.DataFrame:
    """HRV-Kennwerte je Fenster ``[(t0, t1), ...]`` (z. B. alle Protokollstufen) als Tabelle."""
    rows = []
    for i, (t0, t1) in enumerate(windows):
        f = None if f_resp_by_window is None else f_resp_by_window[i]
        try:
            rows.append(window_hrv(res.df_rr, t0, t1, f_resp=f).to_record())
        except HrvError as e:
            rows.append({"t0_s": t0, "t1_s": t1, "error": str(e)})
    return pd.DataFrame(rows)


def export_bundle(folder, res: AnalysisResult, derived: Derived, protocol: Optional[Protocol] = None,
                  vcg_table: Optional[pd.DataFrame] = None) -> list:
    """Alles in einen Ordner: Beats, Ridge, HRV (aktuelles Fenster und Protokollstufen), Soll-Ist, Einstellungen."""
    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    written = []

    def put(name, df):
        df.to_csv(out / name, index=False)
        written.append(name)

    put("beats.csv", beats_table(res))
    put("edr_ridge.csv", ridge_table(derived))
    if derived.hrv is not None:
        put("hrv_window.csv", pd.DataFrame([derived.hrv.to_record()]))
    if has_vcg(res):                                      # Einkanal: kein Herzvektor, keine VCG-Kennzahlen
        tab = vcg_table if vcg_table is not None else compute_vcg_table(res)
        put("vcg_features.csv", tab)
        put("vcg_window.csv", window_summary(tab, *derived.window))
    if protocol is not None:
        put("protocol_vs_measured.csv", protocol_table(protocol, derived.scalo))
        wins = [protocol.stage_window(i) for i, *_ in protocol.stages() if protocol.segments[i].rate_start is not None]
        rates = [rate_for_window(res.df_rr, derived.edr, derived.scalo, w, rotation=not window_theta_wraps(res, w))
                 for w in wins]                                   # wie im Fenster gewaehlt
        tab = hrv_windows_table(res, wins, [r.f_resp for r in rates])
        if len(tab) == len(rates):
            tab["resp_rate_bpm"] = [r.rpm for r in rates]
            tab["resp_rate_source"] = [r.used for r in rates]
            tab["resp_ridge_bpm"] = [r.ridge_rpm for r in rates]
            tab["resp_cca_bpm"] = [r.cca_rpm for r in rates]
            tab["resp_ridge_cca_agree"] = [r.agree for r in rates]
            tab["resp_fits_heart_rate"] = [r.hr_ok for r in rates]
        put("hrv_by_stage.csv", tab)
    res.settings.save(out / "settings.json")
    written.append("settings.json")
    info = {"source_file": str(res.info.path), "mode": res.info.mode, "fs": res.info.fs,
            # tatsaechlich verwendete R-Zacken-Erkennung (Einkanal: nvg/whvg/envelope, sonst vcgsuite)
            "beat_detector": res.df_rr_raw.attrs.get("detector", "vcgsuite"),
            "duration_s": res.info.duration_s, "n_beats": len(res.df_rr_raw),
            "n_artifacts": 0 if res.artifacts is None else res.artifacts.n_artifacts,
            "window_s": list(derived.window), "exported": datetime.now().isoformat(timespec="seconds"),
            # Werte haengen an den Versionen (vcgsuite 0.2.0: Geometriesignal, Grundlinie D) und an den Filtern
            "app_version": __version__, "vcgsuite_version": getattr(vcgsuite, "__version__", None),
            "filters": {"annotation_hp_hz": ANNOTATION_HP_HZ, "annotation_hp_taps": ANNOTATION_HP_TAPS,
                        "lp_hz": res.settings.ecg_filter.lp_cutoff,
                        "mains_removed_hz": res.settings.ecg_filter.fline if res.settings.ecg_filter.remove_hum else None}}
    if has_vcg(res):                                      # Einkanal hat kein Geometriesignal
        info["filters"].update({"geometry_hp_hz": res.settings.ecg_filter.hp_cutoff,
                                "geometry_hp_taps": res.settings.ecg_filter.hp_taps or "auto (4 s)"})
    band = derived.band_bpm()
    if band is not None:                                  # HF-angepasstes Atemband im Analysefenster
        info["resp_band_bpm"] = {"heart_rate_bpm": band[0], "low": band[1], "high": band[2]}
    r = derived.rate
    if r is not None:                                     # Atemfrequenz: Quelle, Ridge, CCA, Bestaetigung
        info["resp_rate"] = {"source_setting": r.source, "used": r.used, "rpm": r.rpm, "ridge_rpm": r.ridge_rpm,
                             "cca_rpm": r.cca_rpm, "ridge_cca_agree": r.agree,
                             "cca_rho": None if r.cca is None else [r.cca.rho1, r.cca.rho2],
                             "cca_channels": None if r.cca is None else list(r.cca.channels),
                             "heart_rate_bpm": r.hr_bpm, "beats_per_breath": r.beats_per_breath,
                             "fits_heart_rate": r.hr_ok}
    c = derived.coupling
    if c is not None:                                     # RR <-> Amplitude um das Analysefenster
        info["rr_amplitude_coupling"] = {"amp_channel": c.amp_channel, "range_s": [c.t0, c.t1],
                                         "rr_peak_bpm": c.rr_peak_bpm, "coherence_at_rr_peak": c.coh_at_rr_peak,
                                         "coupled_bpm": c.coupled_bpm, "coupled_coherence": c.coupled_coh,
                                         "rr_peak_probably_not_breathing": c.rr_not_resp}
    (out / "info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    written.append("info.json")
    return written
