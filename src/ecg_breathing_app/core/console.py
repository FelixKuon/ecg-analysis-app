"""Konsolenausgabe robust machen (ohne Qt).

``vcgsuite`` gibt Fortschritt mit Sonderzeichen aus (z. B. „→“, „✅“). Unter Windows ist stdout bei Umleitung in eine Datei
oder Pipe cp1252-kodiert; dann wirft ``print`` mitten in der Verarbeitung ``UnicodeEncodeError`` (in der Pipeline als
„Verarbeitung fehlgeschlagen: 'charmap' codec can't encode ...“ sichtbar; gefunden im Selbsttest des Windows-Builds).
``safe_console()`` laesst die Kodierung, ersetzt aber nicht darstellbare Zeichen statt abzubrechen. Die App ruft es beim
Start auf; Skripte, die ``core`` unter Windows nutzen, sollten es ebenfalls tun.
"""

from __future__ import annotations

import sys


def safe_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        if stream is not None and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(errors="backslashreplace")
            except (ValueError, OSError, AttributeError):
                pass
