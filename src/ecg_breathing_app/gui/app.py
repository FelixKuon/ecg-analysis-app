from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

from PySide6.QtWidgets import QApplication

from .main_window import MainWindow


def _pump(app, cond, timeout: float) -> bool:
    t0 = time.time()
    while not cond() and time.time() - t0 < timeout:
        app.processEvents()
        time.sleep(0.02)
    return cond()


def _smoke(app, win: MainWindow, path: str, outdir: str) -> int:
    """Selbsttest fuer das verpackte Bundle: laden, rendern, exportieren; Ergebnis als smoke.json."""
    from ..core.export import export_bundle
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    report: dict = {"ok": False}
    try:
        st = win.state
        errors: list = []
        st.error.disconnect()                            # keine modalen Dialoge im Selbsttest
        st.error.connect(errors.append)
        win.tabs.setCurrentWidget(win.edr_tab)           # unabhaengig vom gemerkten Bereich: Dashboard wird geprueft
        win.open_path(path)
        if not _pump(app, lambda: st.derived is not None or bool(errors), 240):
            raise RuntimeError("Zeitueberschreitung bei der Berechnung")
        if st.derived is None:
            raise RuntimeError(errors[0] if errors else "keine Ergebnisse")
        _pump(app, lambda: win.edr_tab.view.figure is not None, 30)
        t_end = time.time() + 4
        while time.time() < t_end:                       # Webseite fertig rendern lassen
            app.processEvents(); time.sleep(0.02)
        ready: dict = {}
        t_end = time.time() + 20                         # Bruecke wiederholt abfragen (langsame Rechner, Last)
        while time.time() < t_end and ready.get("v") is not True:
            ready.clear()
            win.edr_tab.view.page().runJavaScript("window.__bridgeReady === true", lambda v: ready.update(v=v))
            _pump(app, lambda: "v" in ready, 5)
            if ready.get("v") is not True:
                _pump(app, lambda: False, 0.5)
        report.update(mode=st.result.info.mode, n_beats=len(st.result.df_rr_raw), hrv=st.derived.hrv is not None,
                      dashboard_figure=win.edr_tab.view.figure is not None,
                      mouse_bridge=ready.get("v") is True)       # QtWebChannel + qwebchannel.js im Bundle
        win.grab().save(str(out / "window.png"))
        win.edr_tab.view.save_html(out / "dashboard.html")
        report["html_bytes"] = (out / "dashboard.html").stat().st_size
        report["export_files"] = export_bundle(out / "export", st.result, st.derived, st.protocol)
        report["ok"] = report["dashboard_figure"] and report["mouse_bridge"] and report["html_bytes"] > 1_000_000
    except Exception as e:                               # noqa: BLE001
        report["error"] = f"{type(e).__name__}: {e}"
    (out / "smoke.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))
    return 0 if report["ok"] else 1


def _settle(app, sec: float) -> None:
    t_end = time.time() + sec
    while time.time() < t_end:
        app.processEvents(); time.sleep(0.02)


_DRAWN_JS = "(function(){var g=document.querySelector('.plotly-graph-div');return !g || !!g._fullLayout;})()"


def _drawn(app, view, timeout: float = 10.0) -> bool:
    """Plotly-Seite gezeichnet (Meldungsseiten ohne Plot gelten als fertig)?"""
    t_end = time.time() + timeout
    while time.time() < t_end:
        res: dict = {}
        view.page().runJavaScript(_DRAWN_JS, lambda v: res.update(v=v))
        if _pump(app, lambda: "v" in res, 3) and res["v"] is True:
            return True
        _settle(app, 0.2)
    return False


def _page_ready(app, win: MainWindow, timeout: float = 30.0) -> bool:
    """Aktueller Bereich fertig: nichts vorgemerkt, keine Hintergrundarbeit, alle sichtbaren Plots geladen und gezeichnet.

    Eine feste Wartezeit reichte nicht: die 3D-Seite braucht mit Software-WebGL gut 3 s, Foto 06 blieb dadurch leer.
    """
    from .plotview import PlotView
    from .widgets import wait_until
    page = win.tabs.currentWidget()
    _settle(app, 0.4)                                    # entprellte Neuzeichnungen (Debouncer) erst ausloesen lassen

    def views() -> list:
        return [v for v in page.findChildren(PlotView) if v.isVisible()]

    def idle() -> bool:
        return not getattr(page, "dirty", False) and not getattr(page, "busy", False) and not any(v.loading for v in views())

    return wait_until(idle, timeout) and all(_drawn(app, v) for v in views())


def _shots(app, win: MainWindow, outdir: Path) -> list:
    """Bildschirmfotos aller Bereiche (fuer Doku/PR): Seiten, Herzvektor-Ansichten, Projektion waehrend der Wiedergabe."""
    from .widgets import set_combo
    out = outdir / "shots"
    out.mkdir(parents=True, exist_ok=True)
    saved = []

    def grab(name: str, wait: float = 1.0) -> None:
        _page_ready(app, win)
        _settle(app, wait)                               # WebGL zeichnet nach dem Laden; bei Wiedergabe: Laufzeit
        path = out / f"{name}.png"
        win.grab().save(str(path))
        saved.append(path.name)

    for key in ("edr", "hrv", "vcg", "rpeaks", "export"):
        win.tabs.setCurrentWidget(win.pages[key])
        grab(f"{len(saved) + 1:02d}_{key}")
    st = win.signal_tab
    win.tabs.setCurrentWidget(st)
    set_combo(st.mode3, "single"); st._enable(); st.refresh()
    grab(f"{len(saved) + 1:02d}_signal_3d")
    set_combo(st.mode3, "projection"); st._enable(); st.refresh()
    _page_ready(app, win)
    st.anim3.toggle()
    grab(f"{len(saved) + 1:02d}_signal_projektion_play", 2.5)
    st.anim3.stop()
    hv = win.hv_tab
    win.tabs.setCurrentWidget(hv)
    hv.set_view("lapse")
    _page_ready(app, win)
    hv.anim.toggle()
    grab(f"{len(saved) + 1:02d}_herzvektor_zeitraffer_play", 4.0)
    hv.anim.stop()
    hv.set_view("sphere")
    _page_ready(app, win)
    hv.anim.toggle()
    grab(f"{len(saved) + 1:02d}_herzvektor_kugel_play", 4.0)
    hv.anim.stop()
    hv.set_view("pointer")
    grab(f"{len(saved) + 1:02d}_herzvektor_zeiger")
    hv._turn("side")
    grab(f"{len(saved) + 1:02d}_herzvektor_zeiger_seite", 2.0)
    return saved


def main(argv=None) -> int:
    from ..core.console import safe_console
    from ..core.pipeline import warm_up
    safe_console()                                       # Windows: cp1252-stdout darf die Verarbeitung nicht abbrechen
    logging.basicConfig(level=logging.INFO)
    argv = list(sys.argv if argv is None else argv)
    ap = argparse.ArgumentParser(prog="ecg-breathing-app")
    ap.add_argument("file", nargs="?", help="Messdatei (CardioSecur .txt)")
    ap.add_argument("--smoke", metavar="AUSGABEORDNER", help="Selbsttest: Datei laden, rendern, exportieren, beenden")
    ap.add_argument("--shots", action="store_true", help="mit --smoke: zusaetzlich Bildschirmfotos aller Bereiche (shots/)")
    ap.add_argument("--theme", help="Farbschema beim Start (z. B. standard, dunkel)")
    args, qt_args = ap.parse_known_args(argv[1:])
    app = QApplication([argv[0], *qt_args])
    app.setApplicationName("ecg-breathing-app")
    icon = Path(__file__).resolve().parent.parent / "assets" / "icon.png"
    if icon.is_file():
        from PySide6.QtGui import QIcon
        app.setWindowIcon(QIcon(str(icon)))
    win = MainWindow()
    if args.theme:
        win._select_theme(args.theme)
    win.show()
    warm_up()                                            # meegkit im Hintergrund laden, waehrend die Datei ausgesucht wird
    if args.smoke:
        if not args.file:
            print("--smoke braucht eine Datei", file=sys.stderr)
            return 2
        rc = _smoke(app, win, args.file, args.smoke)
        if args.shots:                                   # Fotos sind Beiwerk: ein Fehler hier macht den Selbsttest nicht rot
            try:
                print(json.dumps({"shots": _shots(app, win, Path(args.smoke))}, ensure_ascii=False))
            except Exception as e:                       # noqa: BLE001
                print(json.dumps({"shots_error": f"{type(e).__name__}: {e}"}, ensure_ascii=False))
        return rc
    if args.file:
        win.open_path(args.file)
    return app.exec()
