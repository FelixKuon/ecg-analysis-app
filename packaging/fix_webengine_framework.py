"""Repariert QtWebEngineCore.framework im PyInstaller-Bundle (macOS).

Das PySide6-Wheel legt ``Helpers/`` und ``Resources/`` auf oberster Ebene des Frameworks ab; PyInstaller
kopiert sie nach ``Versions/Resources/`` und verlinkt ``Helpers -> Versions/Current/Helpers`` ins Leere.
Folge: ``QtWebEngineProcess`` wird nicht gefunden, die App bricht beim Start ab. Hier werden beide Ordner
nach ``Versions/A/`` verschoben, dort erwartet Qt sie ueber die Symlinks.

Aufruf:  python packaging/fix_webengine_framework.py "dist/ECG Breathing App.app"
Danach das Bundle neu signieren (build_macos.sh macht das).
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path


def fix(framework: Path) -> bool:
    stray = framework / "Versions" / "Resources"
    target = framework / "Versions" / "A"
    if not stray.is_dir() or not target.is_dir():
        return False
    if (stray / "Helpers").is_dir():
        shutil.move(str(stray / "Helpers"), str(target / "Helpers"))
    if (stray / "Resources").is_dir():
        shutil.copytree(stray / "Resources", target / "Resources", dirs_exist_ok=True, symlinks=True)
    shutil.rmtree(stray)
    return True


def main(app: str) -> int:
    fws = list(Path(app).rglob("QtWebEngineCore.framework"))
    if not fws:
        print("kein QtWebEngineCore.framework gefunden", file=sys.stderr)
        return 1
    done = [fix(f) for f in fws]
    for f, d in zip(fws, done):
        print(("repariert: " if d else "unveraendert: ") + str(f))
    helper = [p for f in fws for p in f.rglob("QtWebEngineProcess") if p.is_file()]
    if not helper:
        print("FEHLER: QtWebEngineProcess fehlt weiterhin", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
