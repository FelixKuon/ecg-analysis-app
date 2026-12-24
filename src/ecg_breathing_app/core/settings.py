"""Einstellungen als Dataclasses + Presets als JSON.

Ein Preset enthaelt alle Einstellungen, die das Ergebnis beeinflussen. Dasselbe
JSON dient spaeter der Batch-Verarbeitung und wird bei jedem Export mitgeschrieben.
"""

from __future__ import annotations

import json
from dataclasses import MISSING, asdict, dataclass, field, fields, is_dataclass
from importlib.util import find_spec
from pathlib import Path
from typing import Optional

SCHEMA_VERSION = 3       # 3: ``remove_hum`` statt ZapLine (vcgsuite 0.5.0); 2: Hochpass gilt nur fuer das Geometriesignal (vcgsuite 0.2.0), Standard 0,5 Hz / Taps automatisch
TRANSFORMS = ("IDT", "KORS", "QLSV", "PLSV")


LOAD_MODES = ("auto", "easi", "12ch", "1ch")


@dataclass
class LoadSettings:
    mode: str = "auto"                 # "auto" | "easi" | "12ch" | "1ch" (ein EKG-Kanal)
    fs: int = 250                      # Hz (CardioSecur; Einkanal mit Zeitspalte: Rate aus der Datei)
    start_sec: float = 0.0
    duration: Optional[float] = None   # None = bis zum Ende
    transform: str = "IDT"             # nur 12-Kanal: IDT | KORS | QLSV | PLSV


DETECTORS_1CH = ("nvg", "whvg", "envelope")
VG_DETECTORS = ("nvg", "whvg")                      # brauchen das Paket vg-beat-detectors


def vg_available() -> bool:
    """Ist ``vg-beat-detectors`` installiert? (GPLv3, optional, in den App-Builds ausgeschlossen)"""
    try:
        return find_spec("vg_beat_detectors") is not None
    except (ImportError, ValueError):
        return False


def default_detector_1ch() -> str:
    return "nvg" if vg_available() else "envelope"


@dataclass
class BeatSettings:
    """R-Zacken-Erkennung. EASI/12 Kanaele: immer ``vcgsuite`` (Herzvektor). Einkanal: waehlbar --
    ``nvg``/``whvg`` = Visibility-Graph-Detektoren FastNVG/FastWHVG (Paket ``vg-beat-detectors``, GPLv3, optional),
    ``envelope`` = QRS-Energiehuelle (``core.single_lead``). Standard FastNVG, ohne das Paket die Huelle; verlangt eine
    Einstellung (z. B. aus einer anderen Installation) den fehlenden Detektor, gilt die Huelle mit Hinweis."""
    detector_1ch: str = field(default_factory=default_detector_1ch)


# Annotation (R-Zacken, Wellengrenzen, Schlagtabelle, EDR) laeuft seit vcgsuite 0.2.0 fest auf diesem Hochpass
# (``vcgsuite.preprocessing.ANNOTATION_HP``, LUDB-validiert); der einstellbare Hochpass gilt nur fuer das Geometriesignal.
ANNOTATION_HP_HZ = 1.5
ANNOTATION_HP_TAPS = 201


@dataclass
class EcgFilterSettings:
    """EKG-Filter. ``hp_cutoff``/``hp_taps``: Hochpass des **Geometriesignals** (``Xg/Yg/Zg``: VCG-Kennzahlen,
    Grundlinie D, 3D-Schleife, globale Wellengrenzen). ``hp_taps=None`` = Kernlaenge 4 s (vcgsuite ``hp_taps_for``).
    Die Annotation nutzt immer 1,5 Hz / 201 Taps (``ANNOTATION_HP_HZ``); der Einkanal-Weg ebenso, er hat keine Geometrie."""
    remove_hum: bool = True            # Netzbrummen je Kanal abziehen (vcgsuite ``remove_mains``), auch beim Einkanal-Weg
    fline: float = 50.0                # Netzfrequenz; 60 Hz in Nordamerika
    hp_cutoff: float = 0.5
    hp_taps: Optional[int] = None
    lp_cutoff: float = 37.5
    lp_taps: int = 21


@dataclass
class ArtifactSettings:
    enabled: bool = False              # Erkennung/Markierung
    correct: bool = False              # Interpolation (nur wirksam, wenn enabled)
    exclude_from_hrv: bool = False     # markierte Beats aus den HRV-Kennwerten ausschliessen
    method: str = "resp_model"         # "resp_model" (Atemmodell, Standard) | "mahalanobis" (alt)
    # Atemphasen-Vergleich
    k_sigma: float = 3.0               # Toleranz in robusten Streuungen der Nachbarzyklen
    min_dev_ms: float = 80.0           # Mindesttoleranz ausserhalb der Spanne der Nachbarzyklen (ms)
    width_beats: float = 1.5           # Phasenfenster in Schlaegen (toleriert Sprungposition +-1 Schlag)
    neighbor_cycles: int = 3           # verglichene Atemzyklen je Seite
    max_run: int = 3                   # laengere Abweichungsserien gelten als Physiologie, nicht als Artefakt
    rr_min_ms: float = 300.0           # physiologische Grenzen
    rr_max_ms: float = 2000.0
    # Mahalanobis (alt)
    window_drr: int = 91
    window_mrr: int = 11
    a: float = 5.2
    features: list = field(default_factory=lambda: ["RR_interval", "Rpeak_ca", "Rpeak_r"])


EDR_CHANNELS = ("Rpeak_ca", "Rpeak_r", "RR_derived", "QRS_amp")
# Woher die Atemfrequenz des Fensters kommt (core/fusion.choose_rate): Kombination (CCA aus RR, Amplitude und, wenn
# vorhanden, Rotation), ein einzelnes Signal (Ridge von ``EdrSettings.channel``) oder von Hand
RATE_SOURCES = ("cca", "ridge", "manual")
# Mechanische EDR-Kanaele (Amplitude), unabhaengig vom RR: Referenz der Atemfrequenz. Rpeak_r = |R| des Herzvektors
# (EASI/12 Kanaele), QRS_amp = QRS-Amplitude Spitze-Spitze eines einzelnen Kanals (Einkanal).
AMPLITUDE_CHANNELS = ("Rpeak_r", "QRS_amp")
# Voreinstellung je Kanal: (Typ, f_low). RR_derived: 0.05 Hz (nicht Kubios-nahe 0.15 Hz),
# damit RSA bei langsamer Atmung (< 9/min) nicht weggefiltert wird.
EDR_DEFAULT_FILTER = {"Rpeak_ca": ("hp", 0.03), "Rpeak_r": ("hp", 0.03), "RR_derived": ("hp", 0.05), "QRS_amp": ("hp", 0.03)}


def available_channels(columns) -> list:
    """EDR-Kanaele, die in den Beat-Daten vorhanden sind (Reihenfolge wie ``EDR_CHANNELS``)."""
    cols = set(columns)
    return [c for c in EDR_CHANNELS if c in cols]


def amplitude_channel(columns) -> Optional[str]:
    """Erster vorhandener mechanischer EDR-Kanal (``Rpeak_r``, sonst ``QRS_amp``) oder None."""
    cols = set(columns)
    return next((c for c in AMPLITUDE_CHANNELS if c in cols), None)


def default_channel(columns) -> str:
    """Standard-EDR-Kanal fuer diese Beat-Daten: Amplitude, sonst RR."""
    return amplitude_channel(columns) or "RR_derived"


@dataclass
class EdrSettings:
    channel: str = "Rpeak_r"
    filter_type: str = "hp"            # "hp" | "bp" | "none"
    f_low: float = 0.03                # Hz (hp: Grenzfrequenz; bp: untere Grenze)
    f_high: Optional[float] = None     # Hz, nur bp
    order: int = 1
    fs_interp: float = 4.0             # Hz, gleichmaessiges Raster
    cwt_fmin: float = 0.01
    cwt_fmax: float = 0.5
    cwt_nscales: int = 150
    ridge_fmin: float = 0.05           # Ridge nur im Atemband suchen (3..30/min), nicht im LF-Drift
    ridge_fmax: float = 0.5
    ridge_edge_s: float = 20.0         # Ridge in den ersten/letzten Sekunden verwerfen (CWT-Randeffekt, bei 0.06-0.1 Hz ~20 s)
    ridge_min_snr: float = 0.0         # 0 = Ridge immer; >0: Spitze/Median unter Schwelle -> NaN
    window_s: float = 60.0             # Analysefenster (Spektrogramm, Fensterwerte)
    # Atemband an die Herzfrequenz anpassen (core/edr.hr_weight): Atemfrequenz zwischen HF/prq_max und HF/prq_min,
    # weich gewichtet und mit der HF mitlaufend. prq = Schlaege je Atemzug (Puls-Atem-Quotient).
    hr_adaptive: bool = True
    prq_min: float = 2.5               # weniger Schlaege je Atemzug kann die Schlagreihe nicht abbilden (Nyquist: HF/2)
    prq_max: float = 16.0              # mehr passt nicht zusammen (Rueckmeldung 2026-12: HF > 100 und ~6/min)
    rate_source: str = "cca"           # RATE_SOURCES
    manual_rpm: float = 15.0           # Atemfrequenz [1/min] bei rate_source="manual"

    def __post_init__(self):
        if self.rate_source == "auto":    # alte Einstellung (Ridge + CCA, bestaetigt): jetzt die Kombination
            self.rate_source = "cca"

    @classmethod
    def for_channel(cls, channel: str, **overrides) -> "EdrSettings":
        """Voreinstellung eines Kanals (z. B. beim Wechsel im Dropdown)."""
        if channel not in EDR_DEFAULT_FILTER:
            raise ValueError(f"Unbekannter EDR-Kanal: {channel!r}")
        ftype, flow = EDR_DEFAULT_FILTER[channel]
        return cls(channel=channel, filter_type=ftype, f_low=flow, **overrides)


@dataclass
class ProtocolSettings:
    """Soll-Atemprotokoll. ``segments`` ist eine Liste von dicts (siehe core.protocol.Segment)."""
    kind: str = "none"                 # "none" | "staircase" | "segments"
    rate_start: float = 6.0            # /min (Treppe)
    rate_stop: float = 16.0
    rate_step: float = 2.0
    step_s: float = 60.0
    onset_s: float = 0.0               # Beginn des Protokolls in der Aufnahme
    segments: list = field(default_factory=list)


@dataclass
class Settings:
    load: LoadSettings = field(default_factory=LoadSettings)
    beats: BeatSettings = field(default_factory=BeatSettings)
    ecg_filter: EcgFilterSettings = field(default_factory=EcgFilterSettings)
    artifacts: ArtifactSettings = field(default_factory=ArtifactSettings)
    edr: EdrSettings = field(default_factory=EdrSettings)
    protocol: ProtocolSettings = field(default_factory=ProtocolSettings)
    theme: str = "standard"            # eingebauter Name oder Pfad zu einer Theme-JSON

    def validate(self) -> None:
        if self.load.mode not in LOAD_MODES:
            raise ValueError(f"load.mode muss auto/easi/12ch/1ch sein, nicht {self.load.mode!r}")
        if self.load.transform not in TRANSFORMS:
            raise ValueError(f"load.transform muss eines von {TRANSFORMS} sein")
        if self.load.fs <= 0:
            raise ValueError("load.fs muss positiv sein")
        if self.beats.detector_1ch not in DETECTORS_1CH:
            raise ValueError(f"beats.detector_1ch muss eines von {DETECTORS_1CH} sein")
        if self.load.start_sec < 0:
            raise ValueError("load.start_sec darf nicht negativ sein")
        if self.load.duration is not None and self.load.duration <= 0:
            raise ValueError("load.duration muss positiv oder None sein")
        f = self.ecg_filter
        nyq = self.load.fs / 2
        if not 0 < f.hp_cutoff < f.lp_cutoff < nyq:
            raise ValueError(f"Filter: 0 < hp ({f.hp_cutoff}) < lp ({f.lp_cutoff}) < Nyquist ({nyq}) verletzt")
        if f.hp_taps is not None and (f.hp_taps < 3 or f.hp_taps % 2 == 0):
            raise ValueError("ecg_filter.hp_taps muss ungerade und >= 3 sein (oder None = automatisch)")
        if f.fline <= 0 or f.fline >= nyq:
            raise ValueError("ecg_filter.fline muss zwischen 0 und Nyquist liegen")
        a = self.artifacts
        if a.method not in ("resp_model", "mahalanobis"):
            raise ValueError("artifacts.method muss resp_model oder mahalanobis sein")
        if a.window_drr < 3 or a.window_mrr < 3:
            raise ValueError("Artefakt-Fenster muessen >= 3 sein")
        if a.k_sigma <= 0 or a.min_dev_ms < 0 or a.width_beats <= 0:
            raise ValueError("artifacts: k_sigma/width_beats muessen > 0, min_dev_ms >= 0 sein")
        if not 1 <= a.neighbor_cycles <= 10 or a.max_run < 1:
            raise ValueError("artifacts: neighbor_cycles zwischen 1 und 10, max_run >= 1")
        if not 0 < a.rr_min_ms < a.rr_max_ms:
            raise ValueError("artifacts: 0 < rr_min_ms < rr_max_ms erforderlich")
        if a.a <= 0:
            raise ValueError("artifacts.a muss positiv sein")
        if not a.features:
            raise ValueError("artifacts.features darf nicht leer sein")
        e = self.edr
        if e.channel not in EDR_CHANNELS:
            raise ValueError(f"edr.channel muss eines von {EDR_CHANNELS} sein")
        if e.filter_type not in ("hp", "bp", "none"):
            raise ValueError("edr.filter_type muss hp/bp/none sein")
        enyq = e.fs_interp / 2
        if e.filter_type != "none" and not 0 < e.f_low < enyq:
            raise ValueError(f"edr.f_low muss zwischen 0 und {enyq} Hz liegen")
        if e.filter_type == "bp" and (e.f_high is None or not e.f_low < e.f_high < enyq):
            raise ValueError("edr.f_high muss bei Bandpass gesetzt sein und f_low < f_high < Nyquist erfuellen")
        if e.order < 1 or e.order > 8:
            raise ValueError("edr.order muss zwischen 1 und 8 liegen")
        if not 0 < e.cwt_fmin < e.cwt_fmax <= enyq or e.cwt_nscales < 10:
            raise ValueError("edr: CWT-Bereich ungueltig (0 < fmin < fmax <= Nyquist, nscales >= 10)")
        if not e.cwt_fmin <= e.ridge_fmin < e.ridge_fmax <= e.cwt_fmax:
            raise ValueError("edr: Ridge-Band muss innerhalb des CWT-Bereichs liegen (fmin < fmax)")
        if e.ridge_edge_s < 0:
            raise ValueError("edr.ridge_edge_s darf nicht negativ sein")
        if e.window_s < 10:
            raise ValueError("edr.window_s muss >= 10 s sein")
        if not 2.0 <= e.prq_min < e.prq_max <= 40.0:
            raise ValueError("edr: Schlaege je Atemzug muessen 2 <= prq_min < prq_max <= 40 erfuellen")
        if e.rate_source not in RATE_SOURCES:
            raise ValueError(f"edr.rate_source muss eines von {RATE_SOURCES} sein")
        if not 1.0 <= e.manual_rpm <= 120.0:
            raise ValueError("edr.manual_rpm muss zwischen 1 und 120 /min liegen")
        if not self.theme:
            raise ValueError("theme darf nicht leer sein")
        pr = self.protocol
        if pr.kind not in ("none", "staircase", "segments"):
            raise ValueError("protocol.kind muss none/staircase/segments sein")
        if pr.kind == "staircase":
            if not (0 < pr.rate_start <= pr.rate_stop <= 60) or pr.rate_step <= 0 or pr.step_s <= 0:
                raise ValueError("protocol: Treppe ungueltig (0 < Start <= Stopp <= 60, Schritt > 0, Stufendauer > 0)")
        if pr.kind == "segments" and not pr.segments:
            raise ValueError("protocol.segments ist leer")
        if pr.onset_s < 0:
            raise ValueError("protocol.onset_s darf nicht negativ sein")

    def to_dict(self) -> dict:
        return {"schema_version": SCHEMA_VERSION, **asdict(self)}

    @classmethod
    def from_dict(cls, d: dict) -> "Settings":
        ver = d.get("schema_version", SCHEMA_VERSION)
        if ver > SCHEMA_VERSION:
            raise ValueError(f"Preset-Version {ver} ist neuer als unterstuetzt ({SCHEMA_VERSION})")
        if ver < 2:
            d = _migrate_v1(d)
        if ver < 3:
            d = _migrate_v2(d)
        s = _build(cls, d)
        s.validate()
        return s

    def save(self, path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load_file(cls, path) -> "Settings":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def _migrate_v1(d: dict) -> dict:
    """Schema 1 -> 2: Bis vcgsuite 0.1 galt der Hochpass fuer alles. Der alte Standard (1,5 Hz / 201 Taps) wirkt fuer die
    Annotation jetzt ohnehin fest; fuer die Geometrie gilt deshalb der neue Standard (0,5 Hz, Taps automatisch). Andere,
    bewusst gesetzte Werte bleiben als Geometrie-Hochpass erhalten."""
    f = d.get("ecg_filter")
    if isinstance(f, dict) and f.get("hp_cutoff", 1.5) == 1.5 and f.get("hp_taps", 201) == 201:
        d = {**d, "ecg_filter": {**f, "hp_cutoff": 0.5, "hp_taps": None}}
    return d


def _migrate_v2(d: dict) -> dict:
    """Schema 2 -> 3: ZapLine gibt es nicht mehr. War es aus, bleibt auch die neue Brumm-Entfernung aus."""
    f = d.get("ecg_filter")
    if isinstance(f, dict) and "use_zapline" in f:
        d = {**d, "ecg_filter": {**f, "remove_hum": f["use_zapline"]}}
    return d


def _build(cls, d: dict):
    """Rekursiv aus dict bauen; unbekannte Schluessel werden ignoriert, fehlende bleiben Default."""
    kwargs = {}
    for f in fields(cls):
        if f.name not in d:
            continue
        v = d[f.name]
        default = f.default_factory() if f.default_factory is not MISSING else f.default
        if is_dataclass(default) and isinstance(v, dict):
            kwargs[f.name] = _build(type(default), v)
        else:
            kwargs[f.name] = v
    return cls(**kwargs)
