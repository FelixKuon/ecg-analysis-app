#!/bin/zsh
# Baut "dist/ECG Breathing App.app" (nur fuer die Architektur dieses Macs) und eine ZIP zum Weitergeben.
# Gemeinsames Build-Skript fuer macOS und Windows: packaging/build.py (Framework-Reparatur und Signatur nur auf macOS).
set -euo pipefail
cd "$(dirname "$0")/.."
.venv/bin/python packaging/build.py "$@"
du -sh "dist/ECG Breathing App.app" dist/ECG-Breathing-App-macOS-*.zip
