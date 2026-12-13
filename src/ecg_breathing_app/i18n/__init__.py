"""Uebersetzung: alle Oberflaechentexte laufen ueber ``tr(key)``.

Neue Sprache = neue ``<code>.json`` in diesem Ordner, ``set_language("en")``.
Fehlt ein Schluessel, wird der Schluessel selbst angezeigt (sichtbar statt Absturz).
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

_DIR = Path(__file__).parent
_lang = "de"


@lru_cache(maxsize=None)
def _load(lang: str) -> dict:
    p = _DIR / f"{lang}.json"
    if not p.exists():
        raise ValueError(f"Sprache nicht vorhanden: {lang}")
    return json.loads(p.read_text(encoding="utf-8"))


def set_language(lang: str) -> None:
    global _lang
    _load(lang)
    _lang = lang


def tr(key: str, **fmt) -> str:
    text = _load(_lang).get(key, key)
    return text.format(**fmt) if fmt else text
