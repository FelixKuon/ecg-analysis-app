"""Vergleich der Atemfrequenz-Schaetzung: festes Band vs. Atemband nach Herzfrequenz, Flankensteilheit, Fusion von
QRS-Amplitude und RR (Spektrenprodukt, Kohaerenz, CCA).

Hintergrund (Rueckmeldung 2026-12): Alle Parameter sollten einfliessen; eine Herzfrequenz ueber 100/min und
Atemfrequenzen um 6/min passen nicht zusammen. Bei hoher HF ist die RSA schwach, die staerkste langsame RR-Schwingung ist dann die
Blutdruckwelle (~6/min), und auch die Amplitude schwingt etwas mit. Die App sucht deshalb standardmaessig nur zwischen
HF/16 und HF/2,5 (``EdrSettings.hr_adaptive``, weich gewichtet, siehe ``core/edr.py``).

Aufruf (aus dem Projektordner)::

    .venv/bin/python tools/edr_vergleich.py                 # Simulation, 3 Durchlaeufe je Szenario
    .venv/bin/python tools/edr_vergleich.py --seeds 6
    ECG_APP_REAL_FILE=/pfad/aufnahme.txt .venv/bin/python tools/edr_vergleich.py --real

Ausgabe nur auf der Konsole (optional ``--csv ordner`` ausserhalb des Repos): Messdaten und Ergebnisse echter
Aufnahmen gehoeren nicht ins Repository.

Je 60-s-Fenster (Schritt 30 s) werden geschaetzt:

- ``App fest``/``App HF-Band``: Ridge der App (Morlet-Scalogramm, Median im Fenster), Kanal Amplitude bzw. RR, ohne bzw.
  mit Atemband nach HF (Butterworth-Gewicht Ordnung 2); ``HF-Band O4``/``O8``: dasselbe mit steileren Flanken.
- ``Fusion Amp×(RR+1)``: beide Signale mit dem HF-Bandpass gefiltert, Welch-Spektren (40-s-Segmente) normiert, Produkt
  Amplitude × (RR + 1): die Amplitude traegt, RR verstaerkt, wo es mitschwingt (ohne RR-Gipfel allein auszuwaehlen).
- ``Kohaerenz``: Frequenz mit hoechster Amplitudenleistung × Kohaerenz (``rr_amplitude_coupling``, mit HF-Band).
- ``CCA``: die Kombination der App (``core/fusion.cca_rate``): kanonische Korrelation von [RR, Amplitude] mit
  [sin, cos] je Kandidatenfrequenz, Wert ρ1²·(ρ2² + 0,3²), mit dem Gewicht des HF-Bands (``HF-Band``) bzw. ``ohne
  Band``; ``CCA +Rot.`` zusaetzlich mit der Rotation ``Rpeak_ca`` (in der Simulation mit mittlerer Guete, ``ROT``).
  Unter den Tabellen die Bestaetigung (``core/fusion.choose_rate``): wie oft Ridge (Amplitude, HF-Band) und CCA einig
  sind und wer bei Uneinigkeit recht hat.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from scipy.signal import butter, csd, detrend, sosfiltfilt, welch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from ecg_breathing_app.core import edr as E                                             # noqa: E402
from ecg_breathing_app.core import fusion as F                                          # noqa: E402
from ecg_breathing_app.core.settings import EdrSettings, amplitude_channel              # noqa: E402
from synth import synth_beats                                                           # noqa: E402

FS = 4.0
WIN_S, STEP_S = 60.0, 30.0

STAIR = lambda t: (6 + 2 * min(int(t // 60), 5)) / 60                                    # noqa: E731
SCEN = {
    "Belastung HF120, 24/min": dict(hr=120, f_resp=0.40, rsa_ms=6, mayer_ms=25, amp_mod=0.12, amp_noise=0.08,
                                       amp_mayer=0.2, hrv_ms=6),
    "HF120, 24/min, Amp. verrauscht": dict(hr=120, f_resp=0.40, rsa_ms=6, mayer_ms=25, amp_mod=0.06, amp_noise=0.12,
                                           amp_drift=0.1, amp_mayer=0.2, hrv_ms=6),
    "HF105, 18/min, Blutdruckw. stark": dict(hr=105, f_resp=0.30, rsa_ms=8, mayer_ms=30, amp_mod=0.10,
                                             amp_noise=0.06, amp_mayer=0.2, hrv_ms=8),
    "HF90, 12/min, Amp. schwach": dict(hr=90, f_resp=0.20, rsa_ms=20, mayer_ms=20, amp_mod=0.04, amp_noise=0.10,
                                       amp_drift=0.08, amp_mayer=0.1, hrv_ms=8),
    "HF110, 36/min (nahe Nyquist)": dict(hr=110, f_resp=0.60, rsa_ms=4, mayer_ms=20, amp_mod=0.10, amp_noise=0.05,
                                         hrv_ms=5),
    "Ruhe HF70, 14/min": dict(hr=70, f_resp=14 / 60, rsa_ms=30, mayer_ms=20, amp_mod=0.10, amp_noise=0.05, hrv_ms=10),
    "Ruhe HF65, 6/min": dict(hr=65, f_resp=0.10, rsa_ms=80, mayer_ms=15, amp_mod=0.10, amp_noise=0.05, hrv_ms=10),
    "Treppe 6-16/min, HF70": dict(hr=70, f_resp=STAIR, rsa_ms=50, mayer_ms=20, amp_mod=0.10, amp_noise=0.05,
                                  hrv_ms=10, duration=420, resp_jitter=0.0),
    "Grenzfall HF115 und 6/min": dict(hr=115, f_resp=0.10, rsa_ms=30, mayer_ms=10, amp_mod=0.10, amp_noise=0.05,
                                      hrv_ms=8),
}
# Rotation (Rpeak_ca, EASI/12 Kanaele) in allen Szenarien, schwaecher und verrauschter als die Amplitude; wird als
# letztes gezogen, die uebrigen Spalten bleiben gleich
ROT = dict(rot_mod=0.06, rot_noise=0.08)


# ── Schaetzer ─────────────────────────────────────────────────────────────

def _z(x):
    x = detrend(x)
    return (x - x.mean()) / (x.std() + 1e-12)


def _uniform(df, amp):
    tb = df["Time"].to_numpy(float)
    t = np.arange(tb[0] + 1, tb[-1] - 1, 1 / FS)
    sos = butter(2, 0.03 / (FS / 2), btype="high", output="sos")
    rr = sosfiltfilt(sos, interp1d(tb, df["RR_interval"].to_numpy(float), kind="cubic")(t))
    am = sosfiltfilt(sos, interp1d(tb, df[amp].to_numpy(float), kind="cubic")(t))
    return t, rr, am


class _Est:                                     # nur die Frequenz, fuer choose_rate
    def __init__(self, rpm):
        self.rpm = rpm


def _num(x):
    return None if x is None or not np.isfinite(x) else float(x)


def _app_rates(df, ch, adaptive, order=2):
    """Ridge der App je Fenster (window_summary), optional mit anderer Flankensteilheit."""
    old = E.ADAPT_ORDER
    E.ADAPT_ORDER = order
    try:
        es = EdrSettings.for_channel(ch, hr_adaptive=adaptive)
        e = E.build_edr(df, es)
        s = E.compute_scalogram(e)
    finally:
        E.ADAPT_ORDER = old
    return lambda t0, t1: E.window_summary(df, s, t0, t1).rpm or np.nan


def estimate(df, starts):
    """Tabelle: eine Zeile je Fenster, eine Spalte je Verfahren [1/min] (+ ``hr``)."""
    amp = amplitude_channel(df.columns) or "QRS_amp"
    es = EdrSettings.for_channel(amp)
    es_fixed = EdrSettings.for_channel(amp, hr_adaptive=False)
    app = {"App fest (Amp.)": _app_rates(df, amp, False), "App HF-Band (Amp.)": _app_rates(df, amp, True),
           "HF-Band O4 (Amp.)": _app_rates(df, amp, True, 4), "HF-Band O8 (Amp.)": _app_rates(df, amp, True, 8),
           "App fest (RR)": _app_rates(df, "RR_derived", False), "App HF-Band (RR)": _app_rates(df, "RR_derived", True)}
    t, rr, am = _uniform(df, amp)
    tb, rrb = df["Time"].to_numpy(float), df["RR_interval"].to_numpy(float)
    rows = []
    for t0 in starts:
        t1 = t0 + WIN_S
        hr = 60.0 / np.median(rrb[(tb >= t0) & (tb <= t1)])
        lo, hi = (x * 60 for x in E.hr_band_hz(hr, es))
        o = {"t0": t0, "hr": hr}
        o.update({k: f(t0, t1) for k, f in app.items()})
        m = (t >= t0) & (t <= t1)
        # Fusion: beide Signale mit dem HF-Bandpass (Ordnung 2, vorwaerts-rueckwaerts, 40 s Vorlauf), dann Welch
        ml = (t >= t0 - 40) & (t <= t1 + 40)
        sos = butter(E.ADAPT_ORDER, [lo / 60 / (FS / 2), min(hi / 60, 0.95 * FS / 2) / (FS / 2)], btype="band",
                     output="sos")
        inner = (t[ml] >= t0) & (t[ml] <= t1)
        xf, yf = sosfiltfilt(sos, rr[ml])[inner], sosfiltfilt(sos, am[ml])[inner]
        nps = min(len(xf), int(40 * FS))
        f, prr = welch(_z(xf), fs=FS, nperseg=nps, nfft=1024, detrend="linear")
        _, pa = welch(_z(yf), fs=FS, nperseg=nps, nfft=1024, detrend="linear")
        f = f * 60
        b = (f >= 3) & (f <= 45)
        score = pa / pa[b].mean() * (prr / prr[b].mean() + 1.0)
        o["Fusion Amp×(RR+1)"] = float(f[b][np.argmax(score[b])])
        c = E.rr_amplitude_coupling(df, (t0, t1), amp_channel=amp, hr_bpm=hr, es=es)
        o["Kohaerenz"] = np.nan if c is None or c.coupled_bpm is None else c.coupled_bpm
        # CCA wie in der App (core/fusion.cca_rate): RR + Amplitude ohne bzw. mit Suchbereich nach HF, dazu die Rotation
        two = ("RR_interval", amp)
        for key, e2, chans in (("CCA ohne Band", es_fixed, two), ("CCA HF-Band", es, two),
                               ("CCA +Rot.", es, two + ("Rpeak_ca",))):
            est = F.cca_rate(df, (t0, t1), e2, hr, channels=chans) if set(chans) <= set(df.columns) else None
            o[key] = np.nan if est is None else est.rpm
        # Bestaetigung wie in der App: Ridge (Amplitude) und CCA einig?
        ch = F.choose_rate("cca", _num(o["App HF-Band (Amp.)"]),
                           None if not np.isfinite(o["CCA HF-Band"]) else _Est(o["CCA HF-Band"]))
        o["einig"] = ch.agree
        rows.append(o)
    return pd.DataFrame(rows)


def _starts(df):
    tb = df["Time"].to_numpy(float)
    return np.arange(tb[0] + 25, tb[-1] - 25 - WIN_S, STEP_S)


# ── Laeufe ────────────────────────────────────────────────────────────────

def run_sim(seeds: int) -> pd.DataFrame:
    out = []
    for name, kw in SCEN.items():
        for seed in range(seeds):
            kw2 = {"duration": 300.0, "seed": seed, **kw, **ROT}
            df, true = synth_beats(**kw2)
            d = estimate(df, _starts(df))
            tb = df["Time"].to_numpy(float)
            d["truth"] = [np.median(true[(tb >= a) & (tb <= a + WIN_S)]) for a in d.t0]
            d["scen"], d["seed"] = name, seed
            out.append(d)
    return pd.concat(out, ignore_index=True)


def run_real(path: Path) -> pd.DataFrame:
    from ecg_breathing_app.core.pipeline import Analysis
    from ecg_breathing_app.core.settings import Settings
    with contextlib.redirect_stdout(io.StringIO()):
        res = Analysis(path).run(Settings())
    df = res.df_rr.copy()
    rr = df["RR_interval"].to_numpy(float)                  # grobe RR-Spruenge auslassen (wie rr_amplitude_coupling)
    med = pd.Series(rr).rolling(11, center=True, min_periods=3).median().to_numpy()
    df = df[np.abs(rr - med) <= 0.2 * med].reset_index(drop=True)
    if "QRS_amp" not in df.columns and amplitude_channel(df.columns) is None:
        raise SystemExit("Kein Amplitudenkanal in der Aufnahme.")
    return estimate(df, _starts(df))


METHODS = ["App fest (Amp.)", "App HF-Band (Amp.)", "HF-Band O4 (Amp.)", "HF-Band O8 (Amp.)", "App fest (RR)",
           "App HF-Band (RR)", "Fusion Amp×(RR+1)", "Kohaerenz", "CCA ohne Band", "CCA HF-Band", "CCA +Rot."]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seeds", type=int, default=3, help="Durchlaeufe je Szenario (Simulation)")
    ap.add_argument("--real", action="store_true", help="statt der Simulation ECG_APP_REAL_FILE auswerten")
    ap.add_argument("--file", type=Path, help="Aufnahme (statt ECG_APP_REAL_FILE)")
    ap.add_argument("--csv", type=Path, help="Ordner fuer die Fenstertabelle (nicht im Repository)")
    a = ap.parse_args(argv)
    warnings.filterwarnings("ignore")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 20)
    short = {m: m.replace("App ", "").replace(" (Amp.)", " A").replace(" (RR)", " RR") for m in METHODS}
    if a.real or a.file:
        path = a.file or (Path(os.environ["ECG_APP_REAL_FILE"]) if os.environ.get("ECG_APP_REAL_FILE") else None)
        if path is None:
            raise SystemExit("ECG_APP_REAL_FILE nicht gesetzt (oder --file angeben).")
        d = run_real(path)
        print(f"{path.name}: {len(d)} Fenster, HF median {d.hr.median():.0f}/min ({d.hr.min():.0f}-{d.hr.max():.0f})")
        ref = d["Kohaerenz"]
        tab = pd.DataFrame({short[m]: {"Median": d[m].median(), "Q1": d[m].quantile(.25), "Q3": d[m].quantile(.75),
                                       "% <10/min": 100 * (d[m] < 10).mean(),
                                       "Sprung (Median)": np.nanmedian(np.abs(np.diff(d[m]))),
                                       "% ±3 zur Kohaerenz": 100 * (np.abs(d[m] - ref) <= 3).mean()} for m in METHODS}).T
        print(tab.round(1).to_string())
        print(f"Ridge und CCA einig in {100 * (d['einig'] == True).mean():.0f} % der Fenster.")   # noqa: E712
    else:
        d = run_sim(a.seeds)
        for tol in (2.0, 1.0):
            tab = d.groupby("scen", sort=False).apply(
                lambda g: pd.Series({short[m]: 100 * (np.abs(g[m] - g.truth) <= tol).mean() for m in METHODS}))
            print(f"\nSimulation, {a.seeds} Durchlaeufe je Szenario: Fenster mit |Fehler| <= {tol:g}/min [%]")
            print(tab.round(0).astype(int).to_string())
            print("Mittel".ljust(tab.index.str.len().max()), "  ".join(f"{v:5.1f}" for v in tab.mean()))
        ag = d["einig"] == True                                                         # noqa: E712
        r, c = d["App HF-Band (Amp.)"], d["CCA HF-Band"]
        print(f"\nRidge und CCA einig (±{F.AGREE_BPM:g}/min) in {100 * ag.mean():.1f} % der Fenster; "
              f"dann Ridge richtig (±2/min) in {100 * ((r - d.truth).abs()[ag] <= 2).mean():.1f} %. Uneinig "
              f"({(~ag).sum()} Fenster): Ridge richtig in {100 * ((r - d.truth).abs()[~ag] <= 2).mean():.1f} %, "
              f"CCA in {100 * ((c - d.truth).abs()[~ag] <= 2).mean():.1f} %.")
    if a.csv:
        a.csv.mkdir(parents=True, exist_ok=True)
        d.to_csv(a.csv / ("edr_vergleich_real.csv" if (a.real or a.file) else "edr_vergleich_sim.csv"), index=False)


if __name__ == "__main__":
    main()
