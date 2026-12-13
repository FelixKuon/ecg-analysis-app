"""App bauen (PyInstaller) -- macOS und Windows, ein Skript.

Aufruf (aus dem Projektordner, im venv mit ``.[gui,build]``):

    python packaging/build.py                 # bauen + ZIP
    python packaging/build.py --smoke DATEI   # zusaetzlich Selbsttest des fertigen Programms mit DATEI

Ergebnis:
* macOS:   ``dist/ECG Breathing App.app`` + ``dist/ECG-Breathing-App-macOS-<arch>.zip``. Danach wird das WebEngine-Framework
           repariert (``fix_webengine_framework.py``, nur macOS) und ad-hoc signiert.
* Windows: ``dist/ECG Breathing App/ECG Breathing App.exe`` (Ordner) + ``dist/ECG-Breathing-App-Windows-<arch>.zip``.
* Linux:   Ordner + ZIP (nicht offiziell unterstuetzt, nur zum Testen).

Der Selbsttest startet das gebaute Programm mit ``--smoke`` (laden, rendern, exportieren) und prueft ``smoke.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIST = ROOT / "dist"
NAME = "ECG Breathing App"


def run(cmd: list, **kw) -> None:
    print("+", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run(cmd, check=True, **kw)


def arch() -> str:
    """Architektur im ZIP-Namen: macOS ``arm64`` (Apple-Chip) bzw. ``intel``, Windows ``x64``."""
    m = platform.machine().lower()
    if sys.platform == "darwin" and m == "x86_64":
        return "intel"
    return {"amd64": "x64", "x86_64": "x64", "arm64": "arm64", "aarch64": "arm64"}.get(m, m)


def build() -> Path:
    """PyInstaller ausfuehren; liefert den Pfad des Programms (.app bzw. Ordner)."""
    run([sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", str(ROOT / "packaging" / "ecg_breathing_app.spec")],
        cwd=ROOT)
    if sys.platform == "darwin":
        app = DIST / f"{NAME}.app"
        # PySide6-WebEngine-Framework reparieren (nur macOS, siehe README „Bekannte Fallen“) und neu signieren
        run([sys.executable, str(ROOT / "packaging" / "fix_webengine_framework.py"), str(app)])
        run(["codesign", "--force", "--deep", "--sign", "-", str(app)])
        run(["codesign", "--verify", "--deep", "--strict", str(app)])
        return app
    return DIST / NAME


def package(app: Path) -> Path:
    plat = {"darwin": "macOS", "win32": "Windows"}.get(sys.platform, "Linux")
    zip_path = DIST / f"ECG-Breathing-App-{plat}-{arch()}.zip"
    zip_path.unlink(missing_ok=True)
    if sys.platform == "darwin":
        run(["ditto", "-c", "-k", "--keepParent", str(app), str(zip_path)])       # erhaelt Symlinks und Signatur
    else:
        shutil.make_archive(str(zip_path.with_suffix("")), "zip", root_dir=app.parent, base_dir=app.name)
    print(f"ZIP: {zip_path} ({zip_path.stat().st_size / 1e6:.0f} MB)")
    return zip_path


def executable(app: Path) -> Path:
    if sys.platform == "darwin":
        return app / "Contents" / "MacOS" / NAME
    return app / (NAME + (".exe" if sys.platform == "win32" else ""))


def smoke(app: Path, data: Path, outdir: Path, timeout: int = 600, shots: bool = False) -> dict:
    """Gebautes Programm ohne Python-Umgebung starten (Selbsttest) und das Ergebnis pruefen.

    ``shots``: zusaetzlich Bildschirmfotos aller Bereiche nach ``outdir/shots`` (dauert einige Minuten laenger).
    """
    outdir.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTHON", "VIRTUAL_ENV", "CONDA"))}
    if sys.platform != "darwin":
        env.setdefault("QT_QPA_PLATFORM", "offscreen")                         # CI ohne Bildschirm
    cmd = [str(executable(app)), str(data), "--smoke", str(outdir)] + (["--shots"] if shots else [])
    proc = subprocess.run(cmd, env=env, timeout=timeout + (900 if shots else 0), capture_output=True, text=True)
    report_file = outdir / "smoke.json"
    report = json.loads(report_file.read_text(encoding="utf-8")) if report_file.exists() else {"ok": False}
    report["exit_code"] = proc.returncode
    if not report.get("ok"):
        print(proc.stdout[-4000:], proc.stderr[-4000:], sep="\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", metavar="DATEI", type=Path, help="nach dem Bauen Selbsttest mit dieser Messdatei")
    ap.add_argument("--smoke-out", type=Path, default=DIST / "smoke", help="Ausgabeordner des Selbsttests")
    ap.add_argument("--shots", action="store_true", help="mit --smoke: zusaetzlich Bildschirmfotos aller Bereiche")
    ap.add_argument("--no-build", action="store_true", help="nur Selbsttest/ZIP eines vorhandenen Builds")
    args = ap.parse_args(argv)
    app = build() if not args.no_build else (DIST / f"{NAME}.app" if sys.platform == "darwin" else DIST / NAME)
    if not app.exists():
        print(f"FEHLER: {app} fehlt", file=sys.stderr)
        return 1
    package(app)
    if args.smoke:
        report = smoke(app, args.smoke, args.smoke_out, shots=args.shots)
        shots = sorted((args.smoke_out / "shots").glob("*.png")) if args.shots else []
        if args.shots:
            print(f"Bildschirmfotos: {len(shots)} in {args.smoke_out / 'shots'}")
        return 0 if report.get("ok") and report.get("exit_code") == 0 else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
