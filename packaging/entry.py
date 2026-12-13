"""Einstiegspunkt fuer PyInstaller (Skript, kein Paketimport)."""
import sys

from ecg_breathing_app.gui.app import main

if __name__ == "__main__":
    sys.exit(main())
