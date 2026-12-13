"""Hauptfenster: Seitenleiste (Navigation), Kopfzeile mit Kennwerten, Inhalt, einklappbare Einstellungsleiste rechts.

Aufbau nach docs/DESIGN.md: wichtigste Kennwerte zuerst (Kacheln), Signal pruefen vor der Analyse, eine Akzentfarbe.
``self.tabs`` ist der Seitenstapel (QStackedWidget, API wie bisher: ``setCurrentWidget``), die Seitenleiste folgt ihm.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QSize, Qt, QUrl
from PySide6.QtGui import QAction, QDesktopServices, QKeySequence
from PySide6.QtWidgets import (QApplication, QComboBox, QFileDialog, QFrame, QHBoxLayout, QLabel, QListWidget, QListWidgetItem,
                               QMainWindow, QMessageBox, QProgressBar, QPushButton, QSplitter, QStackedWidget, QVBoxLayout,
                               QWidget)

from .. import __version__
from ..core.labels import collect_labels
from ..core.settings import Settings
from ..i18n import tr
from ..themes import BUILTIN, ThemeError, load_theme
from .heartvector import HeartVectorTab
from .kpi import KpiRow
from .settings_panel import SettingsPanel
from .state import AppState, describe_error, label_dir, labels_enabled, set_labels_enabled
from .style import apply_style
from .tabs import EdrTab, ExportTab, HrvTab, RPeakTab, SignalTab, VcgTab
from .widgets import app_settings  # noqa: F401 (auch von hier importiert)
from .window_bar import WindowBar

RECENT_MAX = 8


# Navigation: (Abschnitt, [Seiten]) -- erst Signal pruefen (R-Zacken, Artefakte), dann auswerten, dann Ausgabe
NAV = (("signal", ("signal", "rpeaks")), ("analysis", ("edr", "hrv", "heartvector", "vcg")), ("output", ("export",)))


class MainWindow(QMainWindow):
    def __init__(self, state: AppState | None = None):
        super().__init__()
        self.state = state or AppState()
        self.qs = app_settings()
        self.setWindowTitle(tr("app.title"))
        self.resize(1500, 950)
        self.setAcceptDrops(True)                                        # Messdatei aufs Fenster ziehen = oeffnen

        # Seiten
        self.signal_tab, self.rpeak_tab = SignalTab(self.state), RPeakTab(self.state)
        self.edr_tab, self.hrv_tab = EdrTab(self.state), HrvTab(self.state)
        self.vcg_tab = VcgTab(self.state)
        self.hv_tab = HeartVectorTab(self.state)
        views = {"signal": (self.signal_tab, self.signal_tab.view), "rpeaks": (self.rpeak_tab, self.rpeak_tab.view),
                 "edr": (self.edr_tab, self.edr_tab.view), "psd": (self.hrv_tab, self.hrv_tab.v_psd),
                 "poincare": (self.hrv_tab, self.hrv_tab.v_poi), "ans": (self.hrv_tab, self.hrv_tab.v_ans),
                 "vcg3d": (self.signal_tab, self.signal_tab.view3d), "vcg": (self.vcg_tab, self.vcg_tab.view),
                 "heartvector": (self.hv_tab, self.hv_tab.view)}
        self.export_tab = ExportTab(self.state, views, self._show_view)
        self.pages = {"signal": self.signal_tab, "rpeaks": self.rpeak_tab, "edr": self.edr_tab, "hrv": self.hrv_tab,
                      "vcg": self.vcg_tab, "heartvector": self.hv_tab, "export": self.export_tab}
        self.tabs = QStackedWidget()
        for key, w in self.pages.items():
            self.tabs.addWidget(w)

        # Seitenleiste
        self.nav = QListWidget(); self.nav.setObjectName("nav")
        self.nav.setFocusPolicy(Qt.StrongFocus)
        self.nav.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._nav_rows = {}
        for section, keys in NAV:
            head = QListWidgetItem(tr(f"gui.nav.{section}").upper())
            head.setFlags(Qt.NoItemFlags)
            self.nav.addItem(head)
            for key in keys:
                it = QListWidgetItem(tr(f"tab.{key}"))
                it.setData(Qt.UserRole, key)
                it.setSizeHint(QSize(0, 32))
                self.nav.addItem(it)
                self._nav_rows[key] = self.nav.row(it)
        self.nav.currentRowChanged.connect(self._nav_changed)
        self.tabs.currentChanged.connect(self._page_changed)
        app_name = QLabel(tr("app.title")); app_name.setObjectName("appName")
        version = QLabel(f"v{__version__}"); version.setObjectName("secondary")
        sidebar = QWidget(); sidebar.setObjectName("sidebar"); sidebar.setFixedWidth(208)
        sl = QVBoxLayout(sidebar); sl.setContentsMargins(12, 18, 12, 12); sl.setSpacing(10)
        sl.addWidget(app_name); sl.addWidget(self.nav, 1); sl.addWidget(version)

        # Kopfzeile: Seitentitel, Datei, Aktionen
        self.title = QLabel(""); self.title.setObjectName("pageTitle")
        self.subtitle = QLabel(tr("gui.no_file")); self.subtitle.setObjectName("pageSubtitle")
        titles = QVBoxLayout(); titles.setSpacing(2); titles.addWidget(self.title); titles.addWidget(self.subtitle)
        self.theme_box = QComboBox()
        for name in BUILTIN:
            self.theme_box.addItem(tr(f"theme.{name}"), name)
        self.theme_box.addItem(tr("theme.file"), "__file__")
        self.theme_box.setToolTip(tr("gui.theme"))
        self.theme_box.activated.connect(self._theme_picked)
        self.settings_btn = QPushButton(tr("gui.settings")); self.settings_btn.setCheckable(True)
        self.settings_btn.setToolTip(tr("gui.settings.tip"))
        self.open_btn = QPushButton(tr("gui.open")); self.open_btn.setObjectName("primary")
        self.open_btn.clicked.connect(self.open_dialog)
        head = QHBoxLayout(); head.setSpacing(8)
        head.addLayout(titles, 1); head.addWidget(self.theme_box); head.addWidget(self.settings_btn); head.addWidget(self.open_btn)

        self.kpis = KpiRow(self.state)
        self.window_bar = WindowBar(self.state)
        wb = QFrame(); wb.setObjectName("windowBar")
        wl = QVBoxLayout(wb); wl.setContentsMargins(0, 0, 0, 6); wl.addWidget(self.window_bar)
        main = QWidget(); main.setObjectName("central")
        ml = QVBoxLayout(main); ml.setContentsMargins(24, 18, 20, 8); ml.setSpacing(12)
        ml.addLayout(head); ml.addWidget(self.kpis); ml.addWidget(wb); ml.addWidget(self.tabs, 1)

        # Einstellungsleiste rechts (einklappbar)
        self.panel = SettingsPanel(self.state)
        self.panel.setObjectName("inspector")
        self.panel.recompute_requested.connect(self.recompute)
        self.inspector = QWidget(); self.inspector.setObjectName("inspectorPane")
        il = QVBoxLayout(self.inspector); il.setContentsMargins(12, 18, 8, 8); il.setSpacing(8)
        ititle = QLabel(tr("gui.settings")); ititle.setObjectName("sectionTitle")
        il.addWidget(ititle); il.addWidget(self.panel, 1)
        self.inspector.setMinimumWidth(320)
        self.export_tab.sync = lambda: self.panel.read_into(self.state.settings)

        self.split = QSplitter(Qt.Horizontal)
        self.split.addWidget(main); self.split.addWidget(self.inspector)
        self.split.setStretchFactor(0, 1); self.split.setStretchFactor(1, 0); self.split.setSizes([1150, 340])
        self.split.setChildrenCollapsible(False)
        central = QWidget(); central.setObjectName("central")
        cl = QHBoxLayout(central); cl.setContentsMargins(0, 0, 0, 0); cl.setSpacing(0)
        cl.addWidget(sidebar); cl.addWidget(self.split, 1)
        self.setCentralWidget(central)
        show = self.qs.value("inspector_visible", False)              # Inhalt zuerst; Knopf „Einstellungen“ blendet ein
        self.settings_btn.setChecked(show in (True, "true", "1", 1))
        self.inspector.setVisible(self.settings_btn.isChecked())
        self.settings_btn.toggled.connect(self._toggle_inspector)

        self._menus()
        self.progress = QProgressBar(); self.progress.setMaximumWidth(220); self.progress.setVisible(False)
        self.statusBar().addPermanentWidget(self.progress)
        self.status_label = QLabel(tr("gui.no_file")); self.statusBar().addWidget(self.status_label, 1)

        st = self.state
        st.status.connect(self.status_label.setText)
        st.error.connect(lambda m: QMessageBox.warning(self, tr("app.title"), m))
        st.busy_changed.connect(self._busy)
        st.progress.connect(lambda m, f: (self.progress.setValue(int(f * 100)), self.status_label.setText(m)))
        st.result_changed.connect(lambda: self.status_label.setText(self._summary()))
        st.result_changed.connect(self._update_subtitle)
        st.file_changed.connect(self._update_subtitle)
        st.derived_error.connect(self.status_label.setText)
        st.theme_changed.connect(self._apply_theme)
        self.edr_tab.f_low.setValue(st.settings.edr.f_low)
        self.tabs.setCurrentWidget(self.pages[NAV[0][1][0]])            # erster Eintrag der Seitenleiste
        self._page_changed(self.tabs.currentIndex())
        self._apply_theme()
        self._restore()

    # ── Aufbau ────────────────────────────────────────────────────────────
    def _nav_changed(self, row: int) -> None:
        it = self.nav.item(row)
        key = it.data(Qt.UserRole) if it is not None else None
        if key in self.pages and self.tabs.currentWidget() is not self.pages[key]:
            self.tabs.setCurrentWidget(self.pages[key])

    def _page_changed(self, _index: int) -> None:
        """Seite gewechselt (per Seitenleiste oder Code): Titel und Auswahl in der Seitenleiste nachziehen."""
        w = self.tabs.currentWidget()
        key = next((k for k, p in self.pages.items() if p is w), None)
        if key is None:
            return
        self.title.setText(tr(f"tab.{key}"))
        row = self._nav_rows[key]
        if self.nav.currentRow() != row:
            self.nav.blockSignals(True); self.nav.setCurrentRow(row); self.nav.blockSignals(False)
        # Kennwerte und Analysefenster nur dort, wo sie gelten (nicht im Export)
        analysis = key != "export"
        self.kpis.setVisible(analysis); self.window_bar.parentWidget().setVisible(analysis)

    def _toggle_inspector(self, on: bool) -> None:
        self.inspector.setVisible(on)
        self.qs.setValue("inspector_visible", on)

    def _update_subtitle(self) -> None:
        st = self.state
        if st.path is None:
            return self.subtitle.setText(tr("gui.no_file"))
        r = st.result
        if r is None or st.info is None:
            info = st.info
            dur = "" if info is None else f" · {info.duration_s / 60:.1f} min"
            return self.subtitle.setText(f"{st.path.name}{dur}")
        dur = float(r.df_rr_raw["Time"].iloc[-1] - r.df_rr_raw["Time"].iloc[0])
        self.subtitle.setText(tr("gui.subtitle", name=r.info.path.name, mode=tr(f"gui.mode.{r.info.mode}"), dur=f"{dur / 60:.1f}",
                                 n=len(r.df_rr_raw)))

    def _menus(self):
        m = self.menuBar().addMenu(tr("gui.menu.file"))
        a = QAction(tr("gui.open"), self); a.triggered.connect(self.open_dialog); a.setShortcut(QKeySequence.Open); m.addAction(a)
        self.recent_menu = m.addMenu(tr("gui.menu.recent"))
        self.recent_menu.aboutToShow.connect(self._fill_recent)
        self._fill_recent()
        m.addSeparator()
        lm = m.addMenu(tr("gui.labels.menu"))                 # manuelle Markierungen (core/labels.py)
        lm.setToolTipsVisible(True)
        self.act_labels = QAction(tr("gui.labels.enabled"), self)
        self.act_labels.setCheckable(True); self.act_labels.setChecked(labels_enabled())
        self.act_labels.setToolTip(tr("gui.labels.enabled_tip"))
        self.act_labels.toggled.connect(set_labels_enabled)
        lm.addAction(self.act_labels)
        a = QAction(tr("gui.labels.open_dir"), self); a.triggered.connect(self.open_label_dir); lm.addAction(a)
        a = QAction(tr("gui.labels.export"), self); a.triggered.connect(self.export_labels); lm.addAction(a)
        m.addSeparator()
        for text, fn, key in ((tr("gui.menu.load_preset"), self.load_preset, None),
                              (tr("gui.export.preset"), self.export_tab.save_preset, None), (tr("gui.menu.quit"), self.close, QKeySequence.Quit)):
            a = QAction(text, self); a.triggered.connect(fn)
            if key:
                a.setShortcut(key)
            m.addAction(a)
        h = self.menuBar().addMenu(tr("gui.menu.help"))
        a = QAction(tr("gui.menu.about"), self); a.triggered.connect(self._about); h.addAction(a)

    # ── Aktionen ──────────────────────────────────────────────────────────
    def open_dialog(self):
        start = self.qs.value("last_dir", str(Path.home()))
        path, _ = QFileDialog.getOpenFileName(self, tr("gui.open"), start, tr("gui.open.filter"))
        if path:
            self.open_path(path)

    def open_path(self, path):
        self.qs.setValue("last_dir", str(Path(path).parent))
        self.panel.read_into(self.state.settings)
        if self.state.open_file(path):
            self._remember_recent(path)

    # ── Gespeicherte Markierungen ─────────────────────────────────────────
    def open_label_dir(self) -> None:
        d = label_dir()
        d.mkdir(parents=True, exist_ok=True)
        self.state.status.emit(tr("gui.labels.dir", path=str(d)))
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(d)))

    def export_labels_to(self, path) -> tuple:
        """Alle gespeicherten Markierungen als eine CSV-Tabelle -> (Schlaege, Aufnahmen)."""
        df = collect_labels(label_dir())
        if df.empty:
            return 0, 0
        df.to_csv(path, index=False)
        return len(df), df["sha256"].nunique()

    def export_labels(self) -> None:
        start = str(Path(self.qs.value("last_dir", str(Path.home()))) / "markierungen.csv")
        path, _ = QFileDialog.getSaveFileName(self, tr("gui.labels.export"), start, "CSV (*.csv)")
        if not path:
            return
        try:
            n, k = self.export_labels_to(path)
        except OSError as e:
            return QMessageBox.warning(self, tr("app.title"), str(e))
        if not n:
            return QMessageBox.information(self, tr("app.title"), tr("gui.labels.none", path=str(label_dir())))
        self.state.status.emit(tr("gui.labels.exported", n=n, k=k, name=Path(path).name))

    # ── Zuletzt geoeffnet, Drag & Drop, Fensterzustand ────────────────────
    def recent_files(self) -> list:
        val = self.qs.value("recent_files", [])
        items = [val] if isinstance(val, str) else list(val or [])
        return [p for p in items if p and Path(p).is_file()]

    def _remember_recent(self, path) -> None:
        p = str(Path(path).resolve())
        items = [p] + [q for q in self.recent_files() if q != p]
        self.qs.setValue("recent_files", items[:RECENT_MAX])

    def _fill_recent(self) -> None:
        self.recent_menu.clear()
        items = self.recent_files()
        for p in items:
            a = QAction(Path(p).name, self.recent_menu)
            a.setToolTip(p); a.setStatusTip(p)
            a.triggered.connect(lambda _=False, p=p: self.open_path(p))
            self.recent_menu.addAction(a)
        if not items:
            a = QAction(tr("gui.menu.recent_none"), self.recent_menu); a.setEnabled(False); self.recent_menu.addAction(a)
        else:
            self.recent_menu.addSeparator()
            a = QAction(tr("gui.menu.recent_clear"), self.recent_menu)
            a.triggered.connect(lambda: self.qs.setValue("recent_files", []))
            self.recent_menu.addAction(a)

    @staticmethod
    def _dropped_file(event):
        md = event.mimeData()
        if md is None or not md.hasUrls():
            return None
        files = [u.toLocalFile() for u in md.urls() if u.isLocalFile()]
        return next((f for f in files if Path(f).is_file()), None)

    def dragEnterEvent(self, event) -> None:
        if self._dropped_file(event):
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        path = self._dropped_file(event)
        if path:
            event.acceptProposedAction()
            self.open_path(path)

    def _restore(self) -> None:
        """Fenstergroesse, Farbschema und Bereich der letzten Sitzung (Presets ueberschreiben das Farbschema)."""
        geo = self.qs.value("geometry")
        if geo is not None:
            self.restoreGeometry(geo)
        theme = self.qs.value("theme")
        if isinstance(theme, str) and theme and theme != self.state.settings.theme:
            self._select_theme(theme)
        page = self.qs.value("page")
        if page in self.pages:
            self.tabs.setCurrentWidget(self.pages[page])

    def closeEvent(self, event) -> None:
        self.qs.setValue("geometry", self.saveGeometry())
        self.qs.setValue("theme", self.state.settings.theme)
        key = next((k for k, w in self.pages.items() if w is self.tabs.currentWidget()), None)
        if key:
            self.qs.setValue("page", key)
        self.qs.sync()
        super().closeEvent(event)

    def recompute(self):
        self.panel.read_into(self.state.settings)
        self.state.run_pipeline()

    def load_preset(self):
        path, _ = QFileDialog.getOpenFileName(self, tr("gui.menu.load_preset"), "", "JSON (*.json)")
        if not path:
            return
        try:
            s = Settings.load_file(path)
        except Exception as e:                           # noqa: BLE001
            return QMessageBox.warning(self, tr("app.title"), describe_error(e))
        self.state.settings = s
        self.panel.write_from(s)
        self._set_edr_widgets(s)
        self._select_theme(s.theme)
        if self.state.analysis is not None:
            self.state.run_pipeline()

    def _set_edr_widgets(self, s: Settings):
        e = self.edr_tab
        ws = (e.ftype, e.f_low, e.f_high, e.order, e.spec_win, e.ridge_edge, e.hr_adaptive, e.manual_rpm)
        for w in ws:
            w.blockSignals(True)
        from .widgets import set_combo
        set_combo(e.ftype, s.edr.filter_type); e.f_low.setValue(s.edr.f_low); e.f_high.setValue(s.edr.f_high or 0.5)
        e.order.setValue(s.edr.order); e.spec_win.setValue(s.edr.window_s); e.ridge_edge.setValue(s.edr.ridge_edge_s)
        e.hr_adaptive.setChecked(s.edr.hr_adaptive)
        e.manual_rpm.setValue(s.edr.manual_rpm)
        for w in ws:
            w.blockSignals(False)
        e.select_signal(s.edr)

    def _theme_picked(self, idx):
        key = self.theme_box.itemData(idx)
        if key == "__file__":
            path, _ = QFileDialog.getOpenFileName(self, tr("theme.file"), "", "JSON (*.json)")
            if not path:
                return self._select_theme(self.state.settings.theme)
            try:
                self.state.set_theme(load_theme(path), ref=path)
            except ThemeError as e:
                QMessageBox.warning(self, tr("app.title"), str(e))
                self._select_theme(self.state.settings.theme)
            return
        self.state.set_theme(BUILTIN[key], ref=key)

    def _select_theme(self, ref: str):
        from ..themes import resolve_theme
        try:
            self.state.set_theme(resolve_theme(ref), ref=ref)
        except ThemeError as e:
            self.state.status.emit(str(e))
            self.state.set_theme(BUILTIN["standard"], ref="standard")
            ref = "standard"
        i = self.theme_box.findData(ref)
        self.theme_box.setCurrentIndex(i if i >= 0 else self.theme_box.count() - 1)

    def _apply_theme(self):
        """Oberflaeche (hell/dunkel) folgt dem Plot-Theme; die Plots zeichnen sich selbst neu."""
        app = QApplication.instance()
        if app is not None:
            apply_style(app, self.state.theme)
        i = self.theme_box.findData(self.state.settings.theme)
        self.theme_box.setCurrentIndex(i if i >= 0 else self.theme_box.count() - 1)

    def _show_view(self, name: str):
        tab = self.export_tab.views[name][0]
        self.tabs.setCurrentWidget(tab)
        if name == "ans":                                       # ANS-Balance ist eingeklappt: fuers Bildschirmfoto zeigen
            self.hrv_tab.ans_box.set_expanded(True)

    def _busy(self, b: bool):
        self.progress.setVisible(b)
        if b:
            self.progress.setValue(0)

    def _summary(self) -> str:
        r = self.state.result
        if r is None:
            return tr("gui.no_file")
        art = "" if r.artifacts is None else tr("gui.status.art", n=r.artifacts.n_artifacts)
        return tr("gui.status.ready", name=r.info.path.name, mode=tr(f"gui.mode.{r.info.mode}"), n=len(r.df_rr_raw),
                  hr=f"{60 / r.df_rr_raw.RR_interval.mean():.0f}", art=art)

    def _about(self):
        QMessageBox.about(self, tr("gui.menu.about"), tr("gui.about", v=__version__))
