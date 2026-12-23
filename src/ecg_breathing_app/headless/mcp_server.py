"""MCP-Server: ein KI-Assistent (Claude Desktop, Claude Code, ...) fragt Kennwerte lokaler Aufnahmen ab.

Der Server laeuft auf dem eigenen Rechner und spricht nur ueber stdin/stdout mit dem Programm, das ihn startet. Was die
Werkzeuge zurueckgeben, geht aber an das Sprachmodell dieses Programms, also in der Regel in die Cloud. Deshalb die Regeln in
``service``: nur der freigegebene Ordner, nur Kennwerte, neutrale Kuerzel statt Dateinamen.
"""

from __future__ import annotations

from typing import Any, Optional

from .. import __version__
from ..core.pipeline import warm_up
from .service import Service, ServiceError

INSTRUCTIONS = """Auswertung lokaler EKG-Aufnahmen (CardioSecur-EASI, 12 Kanaele, Einkanal): Herzfrequenz, Atemfrequenz aus dem EKG, \
RSA, HRV und VCG-Kennzahlen. Beginne mit list_recordings. Zeiten sind Sekunden ab Aufnahmebeginn; ohne Fenster gelten die ersten 60 s. \
Fuer den Verlauf ueber die Aufnahme timeline benutzen, nicht viele Einzelfenster. Hinweise (notes, warnings, caution) mit angeben. \
Forschungswerkzeug, kein Medizinprodukt: keine Diagnosen ableiten."""


def build_server(service: Service):
    """``MCPServer`` mit den Werkzeugen des Dienstes; ``export_tables`` nur mit freigegebenem Ausgabeordner."""
    from mcp.server.mcpserver import MCPServer
    from mcp.server.mcpserver.exceptions import ToolError
    from mcp_types import ToolAnnotations
    server = MCPServer("ecg-analysis", title="ECG Analysis", instructions=INSTRUCTIONS, version=__version__)
    read = ToolAnnotations(read_only_hint=True, open_world_hint=False)

    def ask(fn, *args, **kw):
        try:
            return fn(*args, **kw)
        except ServiceError as e:                    # Meldung fuer das Modell statt einer Fehlerspur mit Pfaden
            raise ToolError(str(e)) from None

    @server.tool(annotations=read)
    def list_recordings() -> dict[str, Any]:
        """Verfuegbare Aufnahmen mit Kuerzel, Format, Dauer und Abtastrate."""
        return {"recordings": ask(service.recordings)}

    @server.tool(annotations=read)
    def recording_overview(recording: str) -> dict[str, Any]:
        """Eine Aufnahme insgesamt: Dauer, Zahl der Schlaege, Herzfrequenz (Median, 5./95. Perzentil), Warnungen."""
        return ask(service.overview, recording)

    @server.tool(annotations=read)
    def breathing_rate(recording: str, start_s: Optional[float] = None, end_s: Optional[float] = None) -> dict[str, Any]:
        """Atemfrequenz aus dem EKG und RSA-Amplitude im Fenster. methods_agree: zwei Verfahren stimmen ueberein;
        plausible_for_heart_rate: 2,5 bis 16 Schlaege je Atemzug."""
        return ask(service.breathing, recording, start_s, end_s)

    @server.tool(annotations=read)
    def hrv_metrics(recording: str, start_s: Optional[float] = None, end_s: Optional[float] = None) -> dict[str, Any]:
        """HRV im Fenster: SDNN, RMSSD, pNN50, LF/HF, SD1/SD2, SampEn, DFA, PNS-/SNS-Index. LF braucht mindestens 60 s, VLF 180 s."""
        return ask(service.hrv, recording, start_s, end_s)

    @server.tool(annotations=read)
    def timeline(recording: str, window_s: float = 60.0, step_s: Optional[float] = None) -> dict[str, Any]:
        """Verlauf ueber die ganze Aufnahme: je Fenster Herzfrequenz, Atemfrequenz, RSA, RMSSD, SDNN (hoechstens 200 Zeilen)."""
        return ask(service.timeline, recording, window_s, step_s)

    @server.tool(annotations=read)
    def vcg_metrics(recording: str, start_s: Optional[float] = None, end_s: Optional[float] = None, group: Optional[str] = None) -> dict[str, Any]:
        """Vektorkardiogramm im Fenster: Median und Quartile je Kennzahl. group: p, qrs, t, angles (z. B. QRS-T-Winkel), intervals (QT, PQ)."""
        return ask(service.vcg, recording, start_s, end_s, group)

    @server.tool(annotations=read)
    def compare_to_protocol(recording: str, rate_start: float = 6.0, rate_stop: float = 16.0, rate_step: float = 2.0,
                            step_s: float = 60.0, onset_s: float = 0.0, csv_text: Optional[str] = None) -> dict[str, Any]:
        """Getaktete Atmung: Soll gegen gemessene Atemfrequenz je Stufe. Treppe von rate_start bis rate_stop (1/min) oder csv_text mit
        den Spalten duration_s;rate_bpm bzw. t_start_s;t_end_s;rate_bpm."""
        return ask(service.protocol, recording, csv_text, rate_start, rate_stop, rate_step, step_s, onset_s)

    if service.out is not None:
        @server.tool(annotations=ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=True, open_world_hint=False))
        def export_tables(recording: str, start_s: Optional[float] = None, end_s: Optional[float] = None) -> dict[str, Any]:
            """Schreibt alle Tabellen (Schlaege, Atmung, HRV, VCG) als CSV/JSON lokal in den Ausgabeordner. Zurueck kommen nur die Dateinamen."""
            return ask(service.export, recording, start_s, end_s)
    return server


def serve(service: Service) -> None:
    server = build_server(service)
    warm_up()
    server.run("stdio")
