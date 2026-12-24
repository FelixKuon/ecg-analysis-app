"""Auswertung einer Aufnahme als einfache Daten (dict/list, JSON-tauglich), fuer Kommandozeile und MCP-Server.

Aufnahmen sind personenbezogen. Deshalb gilt fuer alles, was dieser Dienst zurueckgibt:

* gelesen wird nur im freigegebenen Ordner (``root``), auch nicht ueber symbolische Verweise hinaus;
* Aufnahmen heissen ``aufnahme-01`` usw.; Dateinamen (oft Namen oder Kuerzel) gibt es nur mit ``show_names``;
* zurueck kommen Kennwerte, nie das Signal und nie die Liste der Schlaege.
"""

from __future__ import annotations

import contextlib
import io
import math
import threading
from collections import OrderedDict
from dataclasses import replace
from pathlib import Path
from typing import Optional

import numpy as np

from ..core.edr import EdrError
from ..core.edr import window_summary as rsa_summary
from ..core.export import export_bundle
from ..core.heartvector import window_theta_wraps
from ..core.hrv import HrvError, window_hrv
from ..core.loading import RecordingError, inspect_file
from ..core.pipeline import Analysis, AnalysisResult, has_vcg
from ..core.protocol import Protocol, ProtocolError, compare_to_ridge
from ..core.session import (clamp_window, compute_derived, default_window, edr_and_scalogram, rate_for_window)
from ..core.settings import EdrSettings, Settings, default_channel
from ..core.vcg import GROUPS, compute_vcg_table, window_summary

SUFFIXES = (".txt", ".csv")
KEEP = 4                      # so viele ausgewertete Aufnahmen bleiben im Speicher
MAX_ROWS = 200                # laengste Tabelle in einer Antwort
ERRORS = (RecordingError, EdrError, HrvError, ProtocolError)


class ServiceError(Exception):
    """Anfrage nicht erfuellbar. Die Meldung ist fuer den Aufrufer gedacht und nennt keinen Dateinamen."""


def plain(x, digits: int = 4):
    """numpy -> JSON: NaN und unendlich werden None, Zahlen auf ``digits`` geltende Stellen (mindestens ganze Zahlen genau)."""
    if isinstance(x, dict):
        return {str(k): plain(v, digits) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [plain(v, digits) for v in x]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        x = float(x)
        if not math.isfinite(x):
            return None
        return round(x, max(0, digits - 1 - math.floor(math.log10(abs(x))))) if x else 0.0
    return x


def analyze_file(path, settings: Optional[Settings] = None) -> AnalysisResult:
    """Pipeline ohne Ausgaben auf stdout (vcgsuite druckt; beim MCP-Server gehoert stdout dem Protokoll)."""
    with contextlib.redirect_stdout(io.StringIO()):
        return Analysis(path).run(settings or Settings())


class Service:
    def __init__(self, root, out=None, show_names: bool = False, settings: Optional[Settings] = None, only=None):
        """``only``: genau diese eine Datei in ``root`` (heisst dann wie die Datei) statt des ganzen Ordners."""
        self.root = Path(root).expanduser().resolve()
        self._only = only
        if not self.root.is_dir():
            raise ServiceError(f"Ordner nicht gefunden: {root}")
        self.out = Path(out).expanduser().resolve() if out else None
        self.show_names = show_names
        self.settings = settings or Settings()
        self._ids: dict = {}                                       # Pfad -> Kuerzel, bleibt fuer die Laufzeit gleich
        self._done: OrderedDict = OrderedDict()                    # (Pfad, Aenderungszeit) -> [Ergebnis, VCG-Tabelle oder None]
        self._info: dict = {}                                      # (Pfad, Aenderungszeit) -> FileInfo
        self._lock = threading.RLock()

    # ── Aufnahmen ─────────────────────────────────────────────────────────
    def _scan(self) -> dict:
        """Kuerzel -> Pfad aller Messdateien im Ordner; neue Dateien bekommen die naechste Nummer."""
        if self._only is not None:
            return {self._only.name: self._only}
        for p in sorted(self.root.rglob("*")):
            if p.suffix.lower() in SUFFIXES and not p.name.startswith(".") and p.is_file() \
                    and p.resolve().is_relative_to(self.root) and p not in self._ids:
                self._ids[p] = f"aufnahme-{len(self._ids) + 1:02d}"
        return {i: p for p, i in self._ids.items() if p.is_file()}

    def _path(self, recording: str) -> Path:
        known = self._scan()
        if recording not in known:
            raise ServiceError(f"Unbekannte Aufnahme {recording!r}. Vorhanden: {', '.join(known) or 'keine'}.")
        return known[recording]

    def _clean(self, e: Exception, path: Path) -> str:
        return str(e) if self.show_names else str(e).replace(str(path), "(Datei)").replace(path.name, "(Datei)")

    @contextlib.contextmanager
    def _errors(self, path: Path):
        try:
            yield
        except ERRORS as e:
            raise ServiceError(self._clean(e, path)) from None

    def recordings(self) -> list:
        out = []
        with self._lock:
            for i, p in self._scan().items():
                row = {"recording": i}
                if self.show_names:
                    row["file"] = str(p.relative_to(self.root))
                try:
                    key = (p, p.stat().st_mtime_ns)               # 24-h-Dateien zu lesen dauert Sekunden: merken
                    info = self._info.get(key) or inspect_file(p, fs=self.settings.load.fs)
                    self._info[key] = info
                    row.update(format=info.mode, duration_s=info.duration_s, fs_hz=info.fs)
                except RecordingError as e:
                    row["error"] = self._clean(e, p)
                out.append(plain(row))
        return out

    def _entry(self, recording: str) -> list:
        path = self._path(recording)
        key = (path, path.stat().st_mtime_ns)
        if key not in self._done:
            with self._errors(path):
                self._done[key] = [analyze_file(path, self.settings), None]
            while len(self._done) > KEEP:
                self._done.popitem(last=False)
        self._done.move_to_end(key)
        return self._done[key]

    def _edr_settings(self, res: AnalysisResult) -> EdrSettings:
        es = self.settings.edr
        ch = default_channel(res.df_rr.columns)
        return replace(es) if es.channel in res.df_rr.columns else EdrSettings.for_channel(ch)

    def _window(self, res: AnalysisResult, start_s, end_s) -> tuple:
        lo, hi = default_window(res, self._edr_settings(res))
        whole = float(res.df_rr["Time"].iloc[-1])
        t0 = lo if start_s is None else float(start_s)
        t1 = (hi if start_s is None else min(t0 + hi - lo, whole)) if end_s is None else float(end_s)
        return clamp_window(res, t0, t1)

    # ── Auswertung ────────────────────────────────────────────────────────
    def overview(self, recording: str) -> dict:
        """Aufnahme insgesamt: Dauer, Schlaege, Herzfrequenz, Warnungen."""
        with self._lock:
            res = self._entry(recording)[0]
            rr = res.df_rr["RR_interval"].to_numpy(float)
            hr = 60.0 / rr[np.isfinite(rr) & (rr > 0)]
            q = np.percentile(hr, [5, 50, 95])
            return plain({"recording": recording, "format": res.info.mode, "fs_hz": res.info.fs, "duration_s": res.info.duration_s,
                          "n_beats": len(res.df_rr), "first_beat_s": res.df_rr["Time"].iloc[0], "last_beat_s": res.df_rr["Time"].iloc[-1],
                          "heart_rate_bpm": {"median": q[1], "p5": q[0], "p95": q[2]}, "has_vcg": has_vcg(res),
                          "n_artifacts": None if res.artifacts is None else res.artifacts.n_artifacts, "warnings": list(res.warnings)})

    def _derived(self, recording: str, start_s, end_s, protocol=None):
        res = self._entry(recording)[0]
        with self._errors(self._path(recording)):
            return res, compute_derived(res, self._edr_settings(res), self._window(res, start_s, end_s), protocol)

    def breathing(self, recording: str, start_s=None, end_s=None) -> dict:
        """Atemfrequenz (mit Bestaetigung und Pruefung gegen die Herzfrequenz) und RSA-Amplitude im Fenster."""
        with self._lock:
            _, d = self._derived(recording, start_s, end_s)
            r, s, c = d.rate, d.summary, d.coupling
            return plain({"recording": recording, "window_s": d.window, "resp_rate_bpm": r.rpm, "method": r.used,
                          "combined_cca_bpm": r.cca_rpm, "ridge_bpm": r.ridge_rpm, "methods_agree": r.agree,
                          "heart_rate_bpm": r.hr_bpm, "beats_per_breath": r.beats_per_breath, "plausible_for_heart_rate": r.hr_ok,
                          "rsa_amplitude_ms": s.rsa_narrowband_ms, "rsa_snr": s.rsa_snr,
                          "rr_amplitude_coupled_bpm": None if c is None else c.coupled_bpm,
                          "strongest_rr_rhythm_is_probably_not_breathing": None if c is None else c.rr_not_resp,
                          "notes": [*s.notes, *d.warnings]})

    def hrv(self, recording: str, start_s=None, end_s=None) -> dict:
        """HRV-Kennwerte im Fenster samt Hinweisen zur Belastbarkeit."""
        with self._lock:
            _, d = self._derived(recording, start_s, end_s)
            if d.hrv is None:
                raise ServiceError(d.hrv_error or "HRV im Fenster nicht berechenbar.")
            return plain({"recording": recording, **d.hrv.to_record(), "resp_rate_bpm": d.rate.rpm, "notes": list(d.hrv.notes)})

    def timeline(self, recording: str, window_s: float = 60.0, step_s: Optional[float] = None) -> dict:
        """Verlauf ueber die Aufnahme: je Fenster Herzfrequenz, Atemfrequenz, RSA, RMSSD, SDNN."""
        with self._lock:
            res = self._entry(recording)[0]
            lo, hi = float(res.df_rr["Time"].iloc[0]), float(res.df_rr["Time"].iloc[-1])
            if not 20 <= window_s <= 600:
                raise ServiceError("window_s muss zwischen 20 und 600 s liegen.")
            step = float(step_s or window_s)
            if step <= 0:
                raise ServiceError("step_s muss groesser als 0 sein.")
            starts = np.arange(lo, hi - window_s + 1e-9, step)
            if not len(starts):
                raise ServiceError(f"Aufnahme ({hi - lo:.0f} s) kuerzer als das Fenster ({window_s:.0f} s).")
            if len(starts) > MAX_ROWS:
                raise ServiceError(f"{len(starts)} Fenster sind zu viele (hoechstens {MAX_ROWS}); step_s auf mindestens "
                                   f"{math.ceil((hi - lo - window_s) / (MAX_ROWS - 1))} s setzen.")
            with self._errors(self._path(recording)):
                edr, scalo = edr_and_scalogram(res, self._edr_settings(res))
                rows = [self._timeline_row(res, edr, scalo, (t, t + window_s)) for t in starts]
            return plain({"recording": recording, "window_s": window_s, "step_s": step, "rows": rows})

    @staticmethod
    def _timeline_row(res, edr, scalo, win) -> dict:
        r = rate_for_window(res.df_rr, edr, scalo, win, rotation=not window_theta_wraps(res, win))
        s = rsa_summary(res.df_rr, scalo, *win, f_resp=r.f_resp, from_ridge=False)
        row = {"start_s": win[0], "heart_rate_bpm": None, "resp_rate_bpm": r.rpm, "methods_agree": r.agree, "rsa_ms": s.rsa_narrowband_ms,
               "rmssd_ms": None, "sdnn_ms": None}
        try:
            h = window_hrv(res.df_rr, *win, f_resp=r.f_resp)
            row.update(heart_rate_bpm=h.mean_hr_bpm, rmssd_ms=h.rmssd_ms, sdnn_ms=h.sdnn_ms)
        except HrvError:
            pass                                                   # zu wenige gueltige Schlaege: Werte bleiben leer
        return row

    def vcg(self, recording: str, start_s=None, end_s=None, group: Optional[str] = None) -> dict:
        """Median und Quartile der VCG-Kennzahlen im Fenster. ``group``: p, qrs, t, angles, intervals; None = alle."""
        if group is not None and group not in GROUPS:
            raise ServiceError(f"group={group!r}: {', '.join(GROUPS)} oder weglassen.")
        with self._lock:
            entry = self._entry(recording)
            res = entry[0]
            if not has_vcg(res):
                raise ServiceError("Einkanal-Aufnahme: kein Herzvektor, keine VCG-Kennzahlen.")
            with self._errors(self._path(recording)):
                win = self._window(res, start_s, end_s)
                if entry[1] is None:
                    with contextlib.redirect_stdout(io.StringIO()):
                        entry[1] = compute_vcg_table(res)
            w = window_summary(entry[1], *win)
            rows = w[(w["group"] == group) if group else slice(None)].to_dict("records")
            return plain({"recording": recording, "window_s": win, "parameters": rows,
                          "note": "Amplituden sind unkalibriert (a.u.); caution = nur eingeschraenkt deutbar."})

    def protocol(self, recording: str, csv_text: Optional[str] = None, rate_start: float = 6.0, rate_stop: float = 16.0,
                 rate_step: float = 2.0, step_s: float = 60.0, onset_s: float = 0.0) -> dict:
        """Soll-Ist-Vergleich der Atmung: Treppe (``rate_start`` ... ``rate_stop``) oder Protokoll als CSV-Text."""
        with self._lock:
            with self._errors(self._path(recording)):
                proto = Protocol.from_csv_text(csv_text, onset_s) if csv_text else \
                    Protocol.staircase(rate_start, rate_stop, rate_step, step_s, onset_s)
            if len(proto.segments) > MAX_ROWS:
                raise ServiceError(f"Protokoll hat zu viele Segmente (hoechstens {MAX_ROWS}).")
            res = self._entry(recording)[0]
            with self._errors(self._path(recording)):
                _, scalo = edr_and_scalogram(res, self._edr_settings(res))
            tab, err = compare_to_ridge(proto, scalo.t, scalo.ridge)
            return plain({"recording": recording, "median_abs_error_bpm": err, "segments": tab.to_dict("records")})

    def export(self, recording: str, start_s=None, end_s=None) -> dict:
        """Alle Tabellen als CSV/JSON in den Ausgabeordner schreiben; zurueck kommen nur die Dateinamen."""
        if self.out is None:
            raise ServiceError("Kein Ausgabeordner freigegeben (--out).")
        with self._lock:
            entry = self._entry(recording)
            res, d = self._derived(recording, start_s, end_s)
            with contextlib.redirect_stdout(io.StringIO()):
                files = export_bundle(self.out / recording, res, d, vcg_table=entry[1])
            return {"recording": recording, "folder": recording, "files": files}


def report(path, start_s=None, end_s=None, vcg: bool = False, settings: Optional[Settings] = None) -> dict:
    """Alles zu einer Datei in einem dict (Kommandozeile): Ueberblick, Atmung, HRV, auf Wunsch VCG."""
    p = Path(path).resolve()
    if not p.is_file():
        raise ServiceError(f"Datei nicht gefunden: {path}")
    s = Service(p.parent, show_names=True, settings=settings, only=p)
    out = {**s.overview(p.name), "breathing": s.breathing(p.name, start_s, end_s)}
    try:
        out["hrv"] = s.hrv(p.name, start_s, end_s)
    except ServiceError as e:
        out["hrv"] = {"error": str(e)}
    if vcg and out["has_vcg"]:
        out["vcg"] = s.vcg(p.name, start_s, end_s)
    for part in ("breathing", "hrv", "vcg"):
        out.get(part, {}).pop("recording", None)
    return out
