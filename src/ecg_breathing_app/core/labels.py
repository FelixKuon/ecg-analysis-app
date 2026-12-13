"""Manuelle Artefakt-Markierungen dauerhaft speichern -- Beispiele fuer eine spaetere, bessere Erkennung.

Je Aufnahme eine JSON-Datei ``<Name>_<sha256[:12]>.json`` im Markierungen-Ordner (lokal im Benutzerordner der App, nie
im Repository: die Werte sind personenbezogen). Die Aufnahme wird ueber den SHA-256 ihres Inhalts erkannt, auch wenn die
Datei umbenannt oder verschoben wurde. Inhalt:

- ``meta``: Format, App-Version, Speicherzeit, Aufnahme (Name, SHA-256, Modus, Abtastrate), Einstellungen der Analyse
  und die Parameter der Artefakterkennung;
- ``marks``: von Hand markierte (``add``) und freigegebene (``remove``) Schlaege, je mit Index und Zeit;
- ``beats``: die Schlagtabelle wie im Export (``export.beats_table``: Zeit, RR roh/verwendet, Erwartung, Amplituden
  roh, ``artifact_auto``/``artifact_manual``/``artifact``/``artifact_partner``/``artifact_kind``) -- damit laesst sich
  eine Erkennung trainieren und pruefen, ohne die Aufnahme neu zu analysieren.

Beim erneuten Oeffnen kommen die Markierungen zurueck: zugeordnet ueber die Zeit (naechster Schlag innerhalb
``MATCH_TOL_S``), damit sie auch nach leicht geaenderter R-Zacken-Erkennung am richtigen Schlag landen.
``collect_labels`` fasst alle Dateien eines Ordners zu einer Tabelle zusammen (eine Zeile je Schlag und Aufnahme).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

LABEL_FORMAT = 1
MATCH_TOL_S = 0.05            # gespeicherte Markierung -> naechster Schlag, hoechstens so weit entfernt
AMP_COLS = ("Rpeak_r", "Rpeak_ca", "QRS_amp")


def file_sha256(path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def label_name(rec_name: str, sha: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(rec_name).stem).strip("._") or "aufnahme"
    return f"{stem[:60]}_{sha[:12]}.json"


def find_label_file(folder, sha: str) -> Optional[Path]:
    """Markierungsdatei zur Aufnahme mit diesem SHA-256 (Name egal), juengste zuerst."""
    folder = Path(folder)
    if not folder.is_dir():
        return None
    hits = [p for p in folder.glob(f"*_{sha[:12]}.json") if p.is_file()]
    return max(hits, key=lambda p: p.stat().st_mtime) if hits else None


def _clean(v):
    """JSON-taugliche Werte (NaN/inf -> null, numpy -> Python), auch in Listen und dicts."""
    if isinstance(v, dict):
        return {str(k): _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    if isinstance(v, (np.floating, float)):
        return float(v) if math.isfinite(v) else None
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.bool_):
        return bool(v)
    return v


def beat_labels(res) -> pd.DataFrame:
    """Schlagtabelle fuer die Markierungsdatei: wie ``beats_table``, Amplituden aber roh (vor der Korrektur)."""
    from .export import beats_table
    bt = beats_table(res)
    for c in AMP_COLS:
        if c in res.df_rr_raw.columns:
            bt[c.lower()] = res.df_rr_raw[c].to_numpy()
    return bt


def labels_dict(res, sha: str, app_version: str = "") -> dict:
    art = res.artifacts
    if art is None:
        raise ValueError("Keine Artefakterkennung: nichts zu speichern.")
    times = res.df_rr_raw["Time"].to_numpy(float)
    marks = {k: [{"beat": int(i), "time_s": float(times[i])} for i in sorted(s) if 0 <= i < len(times)]
             for k, s in (("add", art.manual_add), ("remove", art.manual_remove))}
    params = art.params if art.params is not None else res.settings.artifacts
    info = res.info
    meta = {"format": LABEL_FORMAT, "app_version": app_version,
            "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "recording": {"name": Path(info.path).name, "sha256": sha, "mode": info.mode, "fs": float(info.fs),
                          "n_samples": int(info.n_samples)},
            "n_beats": int(len(times)), "artifact_method": art.method,
            "artifact_params": {k: _clean(v) for k, v in vars(params).items()},
            "settings": _clean(res.settings.to_dict())}
    bt = beat_labels(res)
    beats = {c: [_clean(v) for v in bt[c].tolist()] for c in bt.columns}
    return {"meta": meta, "marks": marks, "beats": beats}


def save_labels(folder, res, sha: str, app_version: str = "") -> Path:
    """Schreibt (bzw. ersetzt) die Markierungsdatei der Aufnahme; atomar ueber eine temporaere Datei."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    old = find_label_file(folder, sha)
    path = old or folder / label_name(Path(res.info.path).name, sha)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(labels_dict(res, sha, app_version), ensure_ascii=False, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)
    return path


def load_labels(path) -> dict:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(d, dict) or "marks" not in d or "meta" not in d:
        raise ValueError(f"Keine Markierungsdatei: {Path(path).name}")
    if int(d["meta"].get("format", 0)) > LABEL_FORMAT:
        raise ValueError(f"Markierungsdatei aus einer neueren App-Version: {Path(path).name}")
    return d


def match_marks(labels: dict, times, tol: float = MATCH_TOL_S):
    """Gespeicherte Markierungen den Schlaegen ``times`` zuordnen -> (add, remove, nicht zuordenbar)."""
    times = np.asarray(times, float)
    out, lost = {"add": set(), "remove": set()}, 0
    if not len(times):
        return out["add"], out["remove"], sum(len(labels["marks"].get(k, [])) for k in out)
    for k in out:
        for m in labels["marks"].get(k, []):
            t = float(m["time_s"])
            i = int(np.argmin(np.abs(times - t)))
            if abs(times[i] - t) <= tol:
                out[k].add(i)
            else:
                lost += 1
    both = out["add"] & out["remove"]                 # widerspruechlich (zwei Markierungen am selben Schlag): weglassen
    return out["add"] - both, out["remove"] - both, lost + 2 * len(both)


def collect_labels(folder) -> pd.DataFrame:
    """Alle Markierungsdateien eines Ordners als eine Tabelle: Spalten ``recording``, ``sha256`` und die Schlagtabelle."""
    frames = []
    for p in sorted(Path(folder).glob("*.json")):
        try:
            d = load_labels(p)
        except (ValueError, OSError, json.JSONDecodeError):
            continue
        bt = pd.DataFrame(d.get("beats", {}))
        if bt.empty:
            continue
        rec = d["meta"].get("recording", {})
        bt.insert(0, "sha256", rec.get("sha256", ""))
        bt.insert(0, "recording", rec.get("name", p.stem))
        frames.append(bt)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
