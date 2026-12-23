"""Kommandozeile ohne Oberflaeche::

    ecg-analysis report datei.txt [--window 60 120] [--vcg]        # JSON, eine Zeile je Datei
    ecg-analysis report ordner/*.txt --jobs 4 > ergebnisse.jsonl   # viele Dateien parallel
    ecg-analysis timeline datei.txt --window-s 60 --step-s 30      # Verlauf als CSV
    ecg-analysis mcp --data ordner [--out ordner]                  # MCP-Server fuer KI-Assistenten
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from ..core.console import safe_console
from ..core.settings import Settings
from .service import Service, ServiceError, report


def _safe_report(path, **kw) -> dict:
    """Eine schlechte Datei bricht den Stapel nicht ab."""
    try:
        return report(path, **kw)
    except ServiceError as e:
        return {"recording": Path(path).name, "error": str(e)}


def _report(a) -> int:
    s = Settings.load_file(a.settings) if a.settings else None
    t0, t1 = a.window or (None, None)
    fn = partial(_safe_report, start_s=t0, end_s=t1, vcg=a.vcg, settings=s)
    bad = 0

    def put(rows):
        nonlocal bad
        for r in rows:
            bad += "error" in r
            print(json.dumps(r, ensure_ascii=False), flush=True)
    if a.jobs > 1 and len(a.files) > 1:
        with ProcessPoolExecutor(min(a.jobs, len(a.files))) as ex:
            put(ex.map(fn, a.files))
    else:
        put(map(fn, a.files))
    return 1 if bad else 0


def _timeline(a) -> int:
    p = Path(a.file).resolve()
    if not p.is_file():
        raise ServiceError(f"Datei nicht gefunden: {a.file}")
    rows = Service(p.parent, show_names=True, only=p).timeline(p.name, a.window_s, a.step_s)["rows"]
    w = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return 0


def _mcp(a) -> int:
    try:
        import mcp.server.mcpserver  # noqa: F401
    except ImportError:
        raise ServiceError('Der MCP-Server braucht das Paket mcp ab Version 2: pip install "ecg-breathing-app[mcp]"') from None
    from .mcp_server import serve
    service = Service(a.data, out=a.out, show_names=a.show_names)
    print("Freigegebene Aufnahmen (Zuordnung nur hier, nicht fuer das Sprachmodell):", file=sys.stderr)
    for i, p in service._scan().items():
        print(f"  {i}  {p.relative_to(service.root)}", file=sys.stderr)
    serve(service)
    return 0


def main(argv=None) -> int:
    safe_console()
    ap = argparse.ArgumentParser(prog="ecg-analysis", description="EKG-Auswertung ohne Oberflaeche")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("report", help="Kennwerte je Datei als JSON-Zeilen")
    p.add_argument("files", nargs="+")
    p.add_argument("--window", nargs=2, type=float, metavar=("START", "ENDE"), help="Analysefenster in s (Standard: erste 60 s)")
    p.add_argument("--vcg", action="store_true", help="auch VCG-Kennzahlen")
    p.add_argument("--jobs", type=int, default=1, help="so viele Dateien gleichzeitig")
    p.add_argument("--settings", help="Einstellungen aus der App (JSON)")
    p.set_defaults(fn=_report)
    p = sub.add_parser("timeline", help="Verlauf ueber die Aufnahme als CSV")
    p.add_argument("file")
    p.add_argument("--window-s", type=float, default=60.0)
    p.add_argument("--step-s", type=float)
    p.set_defaults(fn=_timeline)
    p = sub.add_parser("mcp", help="MCP-Server (stdio) fuer KI-Assistenten")
    p.add_argument("--data", required=True, help="Ordner mit Aufnahmen; nur daraus wird gelesen")
    p.add_argument("--out", help="Ordner fuer Exporte; ohne ihn schreibt der Server nichts")
    p.add_argument("--show-names", action="store_true", help="Dateinamen an das Sprachmodell geben (Standard: neutrale Kuerzel)")
    p.set_defaults(fn=_mcp)
    a = ap.parse_args(argv)
    try:
        return a.fn(a)
    except ServiceError as e:
        print(f"Fehler: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
