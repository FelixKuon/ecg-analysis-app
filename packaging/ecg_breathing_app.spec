# -*- mode: python ; coding: utf-8 -*-
# Bauen:  python packaging/build.py   (ruft PyInstaller mit dieser Datei auf; macOS: danach Framework-Reparatur + Signatur)
# macOS -> dist/ECG Breathing App.app ; Windows -> dist/ECG Breathing App/ECG Breathing App.exe (Ordner, als ZIP weitergeben)
import re
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_submodules

ROOT = Path(SPECPATH).parent
ICON = str(ROOT / "src/ecg_breathing_app/assets/icon.png")   # erzeugt von packaging/make_icon.py; Pillow wandelt um
VERSION = re.search(r'__version__ = "([^"]+)"', (ROOT / "src/ecg_breathing_app/__init__.py").read_text()).group(1)

datas = []
datas += collect_data_files("plotly")                  # plotly.min.js, Vorlagen, Farbskalen
datas += collect_data_files("pywt")                    # Wavelet-Daten
datas += collect_data_files("ecg_breathing_app")       # i18n/*.json
datas += collect_data_files("vcgsuite")
hidden = collect_submodules("vcgsuite") + collect_submodules("ecg_breathing_app")
# dynamisch nachgeladene Pakete der Kette vcgsuite -> meegkit -> pyriemann -> array_api_compat
for pkg in ("array_api_compat", "pyriemann", "meegkit"):
    hidden += collect_submodules(pkg)
    datas += collect_data_files(pkg)
hidden += ["scipy.special._cdflib"]

# Nicht benoetigt (spart Platz): Notebook-/Test-Werkzeuge, Chrome-gebundener PNG-Export
excludes = ["tkinter", "IPython", "jupyter", "notebook", "nbformat", "pytest", "kaleido", "choreographer",
            "matplotlib.tests", "PyQt5", "PyQt6", "PySide2",
            # GPLv3: nicht in die weitergegebene App, bis die Lizenzfrage entschieden ist. Ohne das Paket nimmt der
            # Einkanal-Weg die QRS-Huellkurve (VG-Eintraege gesperrt). Zum Einschliessen diese Zeile entfernen.
            "vg_beat_detectors"]

a = Analysis([str(ROOT / "packaging/entry.py")], pathex=[str(ROOT / "src")], datas=datas, hiddenimports=hidden,
             excludes=excludes, noarchive=False)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="ECG Breathing App", console=False,
          disable_windowed_traceback=False, argv_emulation=False, icon=ICON)
coll = COLLECT(exe, a.binaries, a.datas, name="ECG Breathing App")
if sys.platform == "darwin":                           # .app nur auf macOS; Windows/Linux: Ordner aus COLLECT
    app = BUNDLE(coll, name="ECG Breathing App.app", bundle_identifier="de.felixkuon.ecg-breathing-app", icon=ICON,
                 info_plist={"CFBundleShortVersionString": VERSION, "CFBundleVersion": VERSION,
                             "NSHighResolutionCapable": True, "LSMinimumSystemVersion": "14.0",
                             "CFBundleDocumentTypes": [{"CFBundleTypeName": "Messdatei", "CFBundleTypeExtensions": ["txt", "csv"],
                                                        "CFBundleTypeRole": "Viewer"}]})
