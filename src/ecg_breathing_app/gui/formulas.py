"""Formel und Berechnungsweg zu einem angezeigten Wert („Formel anzeigen“ per Rechtsklick bzw. Doppelklick).

Die Texte stehen in der Uebersetzung (``formula.<schluessel>``) und folgen dem Code in ``core.hrv`` und ``core.edr``.
Hier werden die konkret verwendeten Parameter des aktuellen Analysefensters eingesetzt (Fenster, N, Paare, Atemfrequenz,
Atemband, Welch-Segment, EDR-Kanal und -Filter, z-Werte), damit nachvollziehbar ist, was genau gerechnet wurde. Ohne
Ergebnis erscheint die Formel mit „–“ an den Stellen der Werte.
"""

from __future__ import annotations

import math
from typing import Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QMenu, QPushButton, QVBoxLayout, QWidget

from ..core.hrv import (BANDS_HZ, DFA_BOX, DFA_MIN_BEATS, MIN_COMPUTE_S, PNS_REF, PNS_STD, PSD_FS, PSD_MAX_SEGMENT_S,
                        PSD_NFFT_MIN, RECOMMENDED_S, RESP_BW_HZ, SAMPEN_M, SAMPEN_MIN_BEATS, SAMPEN_R, SNS_REF, SNS_STD,
                        HrvResult)
from ..core.fusion import AGREE_BPM, CCA_HP_HZ, CCA_RHO2_FLOOR, CCA_STEP_BPM
from ..i18n import tr

HRV_KEYS = tuple(k for keys in HrvResult.GROUPS.values() for k in keys)
OTHER_KEYS = ("resp_rate", "resp_cca", "rsa", "n_beats", "psd", "poincare", "ans")
FORMULA_KEYS = HRV_KEYS + OTHER_KEYS
KPI_FORMULA = {"hr": "mean_hr_bpm", "resp": "resp_rate", "rsa": "rsa", "rmssd": "rmssd_ms", "sdnn": "sdnn_ms",
               "beats": "n_beats"}
_UNITS = {"mean_rr_ms": "ms", "mean_hr_bpm": "/min", "sdnn_ms": "ms", "rmssd_ms": "ms", "pnn50_pct": "%",
          "vlf_ms2": "ms²", "lf_ms2": "ms²", "hf_ms2": "ms²", "total_ms2": "ms²", "resp_band_ms2": "ms²",
          "lf_nu": "n.u.", "hf_nu": "n.u.", "sd1_ms": "ms", "sd2_ms": "ms", "resp_rate": "/min", "resp_cca": "/min",
          "rsa": "ms"}


def signal_name(channel: str) -> str:
    """Kurzname eines EDR-Signals (RR, Amplitude, Rotation); ``RR_interval`` wie ``RR_derived``."""
    return tr(f"gui.edr.signal.name.{'RR_derived' if channel == 'RR_interval' else channel}")


def _num(v, nd: int = 2) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "–"
    return f"{v:.{nd}f}"


def title(key: str) -> str:
    return tr(f"hrv.{key}") if key in HRV_KEYS else tr(f"formula.{key}.title")


def params(state) -> dict:
    """Alle Platzhalter der Formeltexte; fehlende Werte als „–“."""
    p = {k: "–" for k in ("t0", "t1", "dur", "n", "excl", "pairs", "f_resp", "rpm", "lo", "hi", "seg", "df", "snr",
                          "n_win", "z1", "z2", "z3", "s1", "s2", "s3", "pns", "sns", "ch", "filt", "edge")}
    for name, (lo, hi) in BANDS_HZ.items():
        p[f"{name}_lo"], p[f"{name}_hi"] = f"{lo:g}", f"{hi:g}"
        p[f"{name}_min"], p[f"{name}_rec"] = f"{MIN_COMPUTE_S[name]:.0f}", f"{RECOMMENDED_S[name]:.0f}"
    nfft = PSD_NFFT_MIN
    es = state.settings.edr
    p.update(bw=f"{RESP_BW_HZ:g}", fs=f"{PSD_FS:g}", seg_max=f"{PSD_MAX_SEGMENT_S:.0f}", nfft=str(nfft),
             m=str(SAMPEN_M), r=f"{SAMPEN_R:g}", sampen_min=str(SAMPEN_MIN_BEATS), dfa_min=str(DFA_MIN_BEATS),
             box_lo=str(DFA_BOX[0]), box_hi=str(DFA_BOX[1]),
             pr_rr=f"{PNS_REF['mean_rr'] * 1000:.0f}", ps_rr=f"{PNS_STD['mean_rr'] * 1000:.0f}",
             pr_rmssd=f"{PNS_REF['rmssd'] * 1000:.0f}", ps_rmssd=f"{PNS_STD['rmssd'] * 1000:.0f}",
             pr_sd1=f"{PNS_REF['sd1_pct']:g}", ps_sd1=f"{PNS_STD['sd1_pct']:g}",
             sr_hr=f"{SNS_REF['mean_hr']:g}", ss_hr=f"{SNS_STD['mean_hr']:g}", sr_si=f"{SNS_REF['SI']:g}",
             ss_si=f"{SNS_STD['SI']:g}", sr_sd2=f"{SNS_REF['sd2_pct']:g}", ss_sd2=f"{SNS_STD['sd2_pct']:g}",
             fmin=f"{es.cwt_fmin:g}", fmax=f"{es.cwt_fmax:g}", nscales=str(es.cwt_nscales), rmin=f"{es.ridge_fmin:g}",
             rmax=f"{es.ridge_fmax:g}", fs_edr=f"{es.fs_interp:g}", edge=f"{es.ridge_edge_s:g}", band="",
             source=tr(f"formula.resp_source.{es.rate_source}", agree=f"{AGREE_BPM:g}", manual=f"{es.manual_rpm:g}",
                       ch=signal_name(es.channel)),
             used="–", rho1="–", rho2="–", cca_rpm="–", ridge_rpm="–", chans="–", check="", cca_step=f"{CCA_STEP_BPM:g}",
             cca_floor=f"{CCA_RHO2_FLOOR:g}", cca_hp=f"{CCA_HP_HZ:g}", agree=f"{AGREE_BPM:g}")
    d = state.derived
    if d is None:
        return p
    t0, t1 = d.window
    p.update(t0=f"{t0:.0f}", t1=f"{t1:.0f}", dur=f"{t1 - t0:.0f}")
    e = d.edr.settings
    filt = tr(f"gui.edr.{e.filter_type}")
    if e.filter_type != "none":
        filt += f" {e.f_low:g}" + (f"–{e.f_high:g}" if e.filter_type == "bp" and e.f_high else "") + \
                f" Hz, {tr('gui.edr.order')} {e.order}"
    p.update(ch=tr(f"ch.{e.channel}"), filt=filt, edge=f"{e.ridge_edge_s:g}", fmax=f"{d.scalo.freqs[-1]:.3g}")
    r = d.rate
    if r is not None:                          # Herkunft der Atemfrequenz (core/fusion)
        p.update(used=tr(f"plot.dash.src.{r.used}") if r.used else "–", ridge_rpm=_num(r.ridge_rpm, 1),
                 cca_rpm=_num(r.cca_rpm, 1))
        if r.cca is not None:
            p.update(rho1=_num(r.cca.rho1), rho2=_num(r.cca.rho2),
                     chans=", ".join(tr(f"ch.{'RR_derived' if c == 'RR_interval' else c}") for c in r.cca.channels))
        if r.hr_ok is not None:                # Pruefung gegen die Herzfrequenz (core/fusion.hr_fits)
            p["check"] = tr("formula.resp_check", hr=f"{r.hr_bpm:.0f}", rpm=_num(r.rpm, 1), bpb=_num(r.beats_per_breath, 1),
                            prq_min=f"{e.prq_min:g}", prq_max=f"{e.prq_max:g}",
                            verdict=tr("formula.resp_check.ok") if r.hr_ok else tr("formula.resp_check.bad"))
    band = d.band_bpm()
    if band is not None:                       # HF-angepasstes Atemband (core/edr.hr_weight)
        p["band"] = "<br>" + tr("formula.resp_band", prq_min=f"{e.prq_min:g}", prq_max=f"{e.prq_max:g}",
                                hr=f"{band[0]:.0f}", lo=f"{band[1]:.1f}", hi=f"{band[2]:.0f}")
    s = d.summary
    if s.f_resp is not None:
        p.update(f_resp=f"{s.f_resp:.3f}", rpm=f"{s.rpm:.1f}")
    p.update(n_win=str(s.n_beats), snr=_num(s.rsa_snr, 1))
    h = d.hrv
    if h is not None:
        p.update(n=str(h.n_beats), excl=str(h.n_excluded), pairs=str(h.n_pairs), seg=f"{h.psd_segment_s:.0f}")
        nfft = max(PSD_NFFT_MIN, int(h.psd_segment_s * PSD_FS))
        p.update(nfft=str(nfft), df=f"{PSD_FS / nfft:.4f}")
        if h.resp_band_hz is not None:
            p.update(lo=f"{h.resp_band_hz[0]:.3f}", hi=f"{h.resp_band_hz[1]:.3f}")
        z = [_num(v) for v in h.pns_zs] + [_num(v) for v in h.sns_zs]
        p.update(z1=z[0], z2=z[1], z3=z[2], s1=z[3], s2=z[4], s3=z[5], pns=_num(h.pns_index), sns=_num(h.sns_index))
    return p


def value(key: str, state) -> Optional[str]:
    """Wert im aktuellen Fenster als Text mit Einheit (None ohne Ergebnis)."""
    d = state.derived
    if d is None:
        return None
    if key == "resp_rate":
        v = d.summary.rpm
    elif key == "resp_cca":
        v = None if d.rate is None else d.rate.cca_rpm
    elif key == "rsa":
        v = d.summary.rsa_narrowband_ms
    elif key == "n_beats":
        return str(d.hrv.n_beats) if d.hrv is not None else str(d.summary.n_beats)
    elif key in HRV_KEYS and d.hrv is not None:
        v = getattr(d.hrv, key)
    else:
        return None
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "–"
    return f"{v:.2f} {_UNITS.get(key, '')}".strip()


def formula_html(key: str, state) -> str:
    p = params(state)
    keys = ("pns_index", "sns_index") if key == "ans" else (key,)
    body = "<br><br>".join(tr(f"formula.{k}", **p) for k in keys)
    parts = [f"<p>{body}</p>"]
    v = value(key, state)
    if state.derived is None:
        parts.append(f"<p><i>{tr('gui.formula.none')}</i></p>")
    else:
        here = tr("gui.formula.window", **p) + (f"<br>{tr('gui.formula.value', v=v)}" if v is not None else "")
        parts.append(f"<p>{here}</p>")
    return "".join(parts)


class FormulaDialog(QDialog):
    """Nicht modal: mehrere Formeln lassen sich nebeneinander offen halten."""

    def __init__(self, parent: Optional[QWidget], key: str, state):
        super().__init__(parent)
        self.key = key
        self.setWindowTitle(tr("gui.formula.dialog", name=title(key)))
        self.setAttribute(Qt.WA_DeleteOnClose)
        self.text = QLabel(formula_html(key, state))
        self.text.setTextFormat(Qt.RichText); self.text.setWordWrap(True)
        self.text.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.text.setMinimumWidth(520)
        head = QLabel(f"<b>{title(key)}</b>"); head.setObjectName("sectionTitle")
        close = QPushButton(tr("gui.formula.close")); close.clicked.connect(self.close); close.setDefault(True)
        row = QHBoxLayout(); row.addStretch(1); row.addWidget(close)
        lay = QVBoxLayout(self); lay.addWidget(head); lay.addWidget(self.text); lay.addLayout(row)


def show_formula(parent: Optional[QWidget], key: str, state) -> FormulaDialog:
    dlg = FormulaDialog(parent, key, state)
    dlg.show()
    return dlg


def formula_menu(parent: QWidget, keys, state, copy_rows=None) -> QMenu:
    """Kontextmenue mit „Formel anzeigen: …“ je Schluessel; mit ``copy_rows`` [(Bezeichnung, Wert, Einheit)] vorweg
    die Eintraege zum Kopieren (gui/copying.py)."""
    m = QMenu(parent)
    if copy_rows:
        from .copying import add_copy_actions
        add_copy_actions(m, copy_rows, state.status.emit)
        m.addSeparator()
    for k in keys:
        a = m.addAction(tr("gui.formula.show", name=title(k)))
        a.setData(k)
        a.triggered.connect(lambda _=False, k=k: show_formula(parent, k, state))
    return m
