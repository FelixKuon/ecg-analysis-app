"""Betrieb ohne Oberflaeche: Dienst, Kommandozeile, MCP-Server. Werte gegen ``core``, dazu die Datenschutzregeln."""

import json
import subprocess
import sys

import numpy as np
import pytest

from ecg_breathing_app.core.session import compute_derived
from ecg_breathing_app.core.settings import EdrSettings
from ecg_breathing_app.headless import cli
from ecg_breathing_app.headless.service import Service, ServiceError, analyze_file, plain
from synth import write_1ch, write_easi

NAME = "Erika_Musterfrau_1960"


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    d = tmp_path_factory.mktemp("daten")
    write_easi(d / f"{NAME}.txt", duration=150)
    (d / "sub").mkdir()
    write_1ch(d / "sub" / "einkanal.csv", duration=150)
    (d / "z_kaputt.txt").write_text("kein;EKG\n1;2\n", encoding="utf-8")
    return d


@pytest.fixture(scope="module")
def service(folder, tmp_path_factory):
    return Service(folder, out=tmp_path_factory.mktemp("aus"))


def test_no_qt_import():
    code = "import sys, ecg_breathing_app.headless.cli, ecg_breathing_app.headless.mcp_server; print(any('PySide6' in m for m in sys.modules))"
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip() == "False"


def test_values_equal_core(service, folder):
    b, h = service.breathing("aufnahme-01", 30, 100), service.hrv("aufnahme-01", 30, 100)
    res = analyze_file(folder / f"{NAME}.txt")
    d = compute_derived(res, EdrSettings.for_channel("Rpeak_r"), (30, 100))
    assert b["resp_rate_bpm"] == plain(d.rate.rpm) and b["rsa_amplitude_ms"] == plain(d.summary.rsa_narrowband_ms)
    assert h["rmssd_ms"] == plain(d.hrv.rmssd_ms) and h["n_beats"] == d.hrv.n_beats
    assert service.overview("aufnahme-01")["n_beats"] == len(res.df_rr)


def test_timeline_rows_equal_single_windows(service):
    t = service.timeline("aufnahme-01", 60, 30)
    assert len(t["rows"]) >= 3
    for r in t["rows"]:
        assert r["resp_rate_bpm"] == service.breathing("aufnahme-01", r["start_s"], r["start_s"] + 60)["resp_rate_bpm"]


def test_answers_contain_no_names_paths_or_signal(service, folder):
    answers = [service.recordings(), service.overview("aufnahme-01"), service.breathing("aufnahme-01"), service.hrv("aufnahme-01"),
               service.timeline("aufnahme-01"), service.vcg("aufnahme-01"), service.protocol("aufnahme-01"), service.export("aufnahme-01")]
    text = json.dumps(answers, allow_nan=False)
    assert "Musterfrau" not in text and str(folder) not in text and str(service.out) not in text
    assert len(text) < 40_000                                      # 150 s Signal waeren ein Vielfaches
    with pytest.raises(ServiceError) as e:
        service.overview("aufnahme-03")
    assert "kaputt" not in str(e.value)


def test_only_released_folder(service, folder, tmp_path):
    outside = tmp_path / "fremd.txt"
    write_easi(outside, duration=30)
    link = folder / "verweis.txt"
    try:
        link.symlink_to(outside)
    except OSError:
        pytest.skip("symbolische Verweise nicht erlaubt")
    try:
        assert len(service.recordings()) == 3
    finally:
        link.unlink()
    for bad in ("../fremd.txt", str(outside), f"{NAME}.txt", ""):
        with pytest.raises(ServiceError, match="Unbekannte Aufnahme"):
            service.overview(bad)


def test_ids_stay_when_files_are_added(folder):
    s = Service(folder)
    before = {r["recording"]: r.get("duration_s") for r in s.recordings()}
    new = folder / "AAA.txt"
    write_easi(new, duration=20)
    try:
        after = {r["recording"]: r.get("duration_s") for r in s.recordings()}
    finally:
        new.unlink()
    assert {k: after[k] for k in before} == before and after["aufnahme-04"] == 20


def test_single_lead_and_limits(service):
    ids = {r["recording"]: r.get("format") for r in service.recordings()}
    one = next(i for i, f in ids.items() if f == "1ch")
    assert service.breathing(one)["resp_rate_bpm"] is not None
    with pytest.raises(ServiceError, match="Einkanal"):
        service.vcg(one)
    with pytest.raises(ServiceError, match="zu viele"):
        service.timeline("aufnahme-01", 20, 0.1)
    with pytest.raises(ServiceError, match="zu kurz"):
        service.hrv("aufnahme-01", 100, 102)
    with pytest.raises(ServiceError, match="Ausgabeordner"):
        Service(service.root).export("aufnahme-01")


def test_plain():
    assert plain({"a": np.nan, "b": np.float64(1234.567), "c": np.int64(3), "d": [np.bool_(True), 0.0012345]}) == \
        {"a": None, "b": 1235.0, "c": 3, "d": [True, 0.001234]}


def test_cli_report_and_timeline(folder, capsys):
    f = str(folder / f"{NAME}.txt")
    assert cli.main(["report", f, str(folder / "z_kaputt.txt"), "--vcg", "--window", "20", "90"]) == 1
    good, bad = [json.loads(x) for x in capsys.readouterr().out.splitlines()]
    assert good["breathing"]["window_s"] == [20.0, 90.0] and good["vcg"]["parameters"] and "error" in bad
    assert cli.main(["timeline", f, "--step-s", "30"]) == 0
    assert capsys.readouterr().out.startswith("start_s,heart_rate_bpm,")
    assert cli.main(["timeline", "gibtsnicht.txt"]) == 2


def test_mcp_over_stdio(folder):
    """Echter Client, echter Prozess: Ausgaben von vcgsuite duerfen das Protokoll auf stdout nicht stoeren."""
    pytest.importorskip("mcp.server.mcpserver")
    import anyio
    from mcp import Client, StdioServerParameters

    async def talk():
        params = StdioServerParameters(command=sys.executable, args=["-m", "ecg_breathing_app.headless.cli", "mcp", "--data", str(folder)],
                                       env={"PYTHONPATH": ":".join(p for p in sys.path if p)} if sys.platform != "win32" else None)
        async with Client(params, read_timeout_seconds=120) as c:
            tools = {t.name for t in (await c.list_tools()).tools}
            ok = await c.call_tool("breathing_rate", {"recording": "aufnahme-01"})
            bad = await c.call_tool("recording_overview", {"recording": NAME})
            return tools, ok, bad
    tools, ok, bad = anyio.run(talk)
    assert {"list_recordings", "timeline", "vcg_metrics"} <= tools and "export_tables" not in tools      # kein --out: nur lesen
    assert not ok.is_error and ok.structured_content["resp_rate_bpm"] > 0
    assert bad.is_error and "Unbekannte Aufnahme" in bad.content[0].text
