"""Synthetische CardioSecur-Dateien fuer Tests (keine echten Messdaten im Repo)."""

import numpy as np

FS = 250
_WAVES = [  # (Amplitude, Lage rel. zur R-Zacke [s], sigma [s])
    (0.15, -0.18, 0.025),   # P
    (-0.10, -0.03, 0.010),  # Q
    (1.00, 0.00, 0.012),    # R
    (-0.25, 0.03, 0.012),   # S
    (0.30, 0.25, 0.050),    # T
]


def _beat_template(t_rel):
    return sum(a * np.exp(-0.5 * ((t_rel - mu) / sg) ** 2) for a, mu, sg in _WAVES)


def synth_signal(duration=60.0, hr=70.0, f_resp=0.1, rsa_ms=60.0, seed=0, n_leads=3):
    """Liefert (t, kanaele[n_leads, n], beat_times). RR mit RSA, R-Amplitude mit Atmung moduliert."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(duration * FS)) / FS
    beats, tb = [], 0.5
    while tb < duration - 0.6:
        beats.append(tb)
        tb += 60.0 / hr + rsa_ms / 1000 * np.sin(2 * np.pi * f_resp * tb)
    beats = np.array(beats)
    base = np.zeros_like(t)
    for b in beats:
        amp = 1.0 + 0.08 * np.sin(2 * np.pi * f_resp * b)
        base += amp * _beat_template(t - b)
    mix = np.array([[1.0, 0.4, 0.3], [0.5, 0.9, 0.2], [0.3, 0.2, 1.0]])[:n_leads]
    chans = np.array([m[0] * base for m in mix])
    # unterschiedliche Projektionen je Kanal (Formen leicht verschieden)
    shifted = np.zeros_like(t)
    for b in beats:
        shifted += _beat_template(t - b - 0.01)
    chans = np.array([1.0 * base, 0.6 * base + 0.4 * shifted, 0.8 * base - 0.2 * shifted])[:n_leads]
    chans += rng.normal(0, 0.01, chans.shape)
    return t, chans, beats


def write_easi(path, **kw):
    t, ch, beats = synth_signal(n_leads=3, **kw)
    offs = [44.0, 24.0, 45.0]
    with open(path, "w") as fh:
        fh.write("R;M;L\n")
        for i in range(len(t)):
            fh.write(";".join(f"{offs[k] + 5 * ch[k, i]:.6f}" for k in range(3)) + "\n")
    return beats


def write_12ch(path, **kw):
    t, ch, beats = synth_signal(n_leads=3, **kw)
    names = ["V1", "V2", "V3", "V4", "V5", "V6", "I", "II", "III", "aVR", "aVL", "aVF"]
    rng = np.random.default_rng(1)
    w = rng.uniform(0.3, 1.0, (12, 3))
    data = (w @ ch).T
    with open(path, "w") as fh:
        fh.write(";".join(names) + "\n")
        for row in data:
            fh.write(";".join(f"{v:.6f}" for v in row) + "\n")
    return beats


# ── Herzvektor mit Atemdrehung (fuer die Herzvektor-Ansichten) ─────────────
# Komponenten je Welle: (Amplitude, Lage rel. zur R-Zacke [s], sigma [s], Richtung im VCG-Raum).
# Verschiedene Richtungen zu verschiedenen Zeiten oeffnen die Schleifen in 3D (die einfachen Kanaele oben sind fast kollinear).
_VCG_COMPONENTS = [
    (0.10, -0.190, 0.020, (0.6, 0.6, 0.3)),     # P, aufsteigender Teil
    (0.08, -0.160, 0.020, (0.3, 0.8, -0.3)),    # P, absteigender Teil
    (0.15, -0.025, 0.008, (-0.3, 0.2, 0.9)),    # Q
    (1.00, 0.000, 0.011, (0.6, 0.75, -0.25)),   # R
    (0.35, 0.028, 0.010, (0.1, -0.5, 0.85)),    # S
    (0.22, 0.230, 0.045, (0.7, 0.3, 0.4)),      # T, erster Teil
    (0.18, 0.280, 0.045, (0.5, 0.7, -0.1)),     # T, zweiter Teil
]
_TILT_AXIS = (0.3, -0.5, 0.8)                   # Achse, um die die Schleife mit der Atmung kippt


def _rotation(axis, angle):
    k = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def synth_vcg(duration=60.0, hr=70.0, f_resp=0.1, rsa_ms=60.0, tilt_deg=8.0, seed=0):
    """(t, xyz[n, 3], beat_times): Herzschleife, die mit der Atmung um eine feste Achse kippt (+-tilt_deg), RR mit RSA."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(duration * FS)) / FS
    beats, tb = [], 0.5
    while tb < duration - 0.6:
        beats.append(tb)
        tb += 60.0 / hr + rsa_ms / 1000 * np.sin(2 * np.pi * f_resp * tb)
    beats = np.array(beats)
    xyz = np.zeros((len(t), 3))
    axis = _TILT_AXIS
    for b in beats:
        m = (t > b - 0.4) & (t < b + 0.6)
        tr = t[m] - b
        loop = sum(a * np.exp(-0.5 * ((tr - mu) / sg) ** 2)[:, None] * (np.asarray(u) / np.linalg.norm(u))
                   for a, mu, sg, u in _VCG_COMPONENTS)
        phase = np.sin(2 * np.pi * f_resp * b)
        rot = _rotation(axis, np.radians(tilt_deg) * phase)
        xyz[m] += (1.0 + 0.05 * phase) * loop @ rot.T
    return t, xyz + rng.normal(0, 0.004, xyz.shape), beats


def orientation_to(target):
    """Feste Drehung, die die R-Richtung der synthetischen Schleife auf ``target`` legt. Um ``target`` selbst wird so
    gedreht, dass die Atemkippung den R-Vektor moeglichst in Y bewegt: bei ``target`` nahe −X laeuft Y dann mit der Atmung
    durch 0, und θ = atan2(Y, X) springt bei ±180° (Testfall fuer das gefaltete Heartmovement)."""
    def unit(v):
        v = np.asarray(v, float)
        return v / np.linalg.norm(v)

    r_dir, target, tilt = unit(_VCG_COMPONENTS[3][3]), unit(target), unit(_TILT_AXIS)
    v = np.cross(r_dir, target)
    align = (_rotation(v, np.arccos(np.clip(r_dir @ target, -1, 1))) if np.linalg.norm(v) > 1e-12 else np.eye(3))

    def y_motion(g):
        rot = _rotation(target, g) @ align
        return abs(np.cross(rot @ tilt, target)[1])

    g = max(np.radians(np.arange(0.0, 180.0, 5.0)), key=y_motion)
    return _rotation(target, g) @ align


def write_easi_rot(path, r_target=None, **kw):
    """EASI-Datei (R;M;L) aus ``synth_vcg``: X/Y/Z ueber die inverse EASI-Matrix der Bibliothek in die drei Ableitungen.
    ``r_target``: Richtung, in die der R-Vektor zeigen soll (``orientation_to``); ohne Angabe die Grundrichtung."""
    from vcgsuite.transform import easi_to_frank_xyz
    t, xyz, beats = synth_vcg(**kw)
    if r_target is not None:
        xyz = xyz @ orientation_to(r_target).T
    eye = np.eye(3)
    M = np.vstack(easi_to_frank_xyz(eye[0], eye[1], eye[2]))         # (X, Y, Z) = M (V_IS, V_ES, V_AS)
    v = np.linalg.solve(M, xyz.T)
    offs = [44.0, 24.0, 45.0]
    with open(path, "w") as fh:
        fh.write("R;M;L\n")
        for i in range(len(t)):
            fh.write(";".join(f"{offs[k] + v[k, i]:.6f}" for k in range(3)) + "\n")
    return beats


# ── Einkanal-EKG (z. B. Unicorn ``Time,ECG``) ──────────────────────────────

def synth_single(duration=120.0, hr=70.0, f_resp=0.25, rsa_ms=40.0, amp_mod=0.15, mayer_hz=None, mayer_ms=0.0,
                 polarity=1.0, noise=2.0, seed=0):
    """(t, ekg[µV], beat_times): ein Kanal, RR mit RSA bei ``f_resp`` (optional zusaetzlich langsamere Schwingung
    ``mayer_hz`` wie Blutdruckwellen), QRS-Amplitude mit der Atmung moduliert (``amp_mod``)."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(duration * FS)) / FS
    beats, tb = [], 0.5
    while tb < duration - 0.6:
        beats.append(tb)
        rr = 60.0 / hr + rsa_ms / 1000 * np.sin(2 * np.pi * f_resp * tb)
        if mayer_hz:
            rr += mayer_ms / 1000 * np.sin(2 * np.pi * mayer_hz * tb)
        tb += rr
    beats = np.array(beats)
    x = np.zeros_like(t)
    for b in beats:
        m = (t > b - 0.4) & (t < b + 0.6)
        x[m] += (1.0 + amp_mod * np.sin(2 * np.pi * f_resp * b)) * _beat_template(t[m] - b)
    x = polarity * 100.0 * x + rng.normal(0, noise, len(t))
    return t, x, beats


def write_1ch(path, time_unit="ms", header=("Time", "ECG"), **kw):
    """CSV wie der Unicorn-Export: ``Time`` (ms oder s) und ``ECG``; ``header=("ECG",)`` ohne Zeitspalte."""
    t, x, beats = synth_single(**kw)
    tt = t * 1000.0 if time_unit == "ms" else t
    with open(path, "w") as fh:
        fh.write(",".join(header) + "\n")
        for i in range(len(t)):
            fh.write((f"{tt[i]:.4f},{x[i]:.4f}" if len(header) == 2 else f"{x[i]:.4f}") + "\n")
    return beats


# ── Schlag-Ebene (df_rr direkt, ohne EKG) ─────────────────────────────────

def _band_noise(rng, n, fs, lo, hi, rms):
    from scipy.signal import butter, sosfiltfilt
    sos = butter(2, [lo / (fs / 2), hi / (fs / 2)] if lo else hi / (fs / 2), btype="band" if lo else "low", output="sos")
    x = sosfiltfilt(sos, rng.standard_normal(n))
    return x / (x.std() + 1e-12) * rms


def synth_beats(duration=300.0, hr=70.0, f_resp=0.25, rsa_ms=40.0, mayer_ms=20.0, mayer_hz=0.1, hrv_ms=10.0,
                amp_mod=0.10, amp_noise=0.05, amp_drift=0.05, amp_mayer=0.0, resp_jitter=0.05, hr_drift_bpm=3.0,
                seed=0, fs=20.0, rot_mod=None, rot_noise=0.05, rot_drift=0.05, rot_fold=False):
    """Schlagtabelle wie ``df_rr`` der App (``Time``, ``RR_interval``, ``RR_derived``, ``QRS_amp``) und die wahre
    Atemfrequenz [1/min] je Schlag. RR: Herzfrequenz ``hr`` (langsam driftend) + RSA bei ``f_resp`` + Blutdruckwellen
    (schmalbandig um ``mayer_hz``, ``mayer_ms`` effektiv) + HRV-Rauschen; Amplitude: Atemmodulation ``amp_mod``,
    Messrauschen, Drift und optional ein Anteil der Blutdruckwelle (``amp_mayer``). Mit ``rot_mod`` zusaetzlich die
    Rotation ``Rpeak_ca`` (EASI/12 Kanaele): Atemmodulation mit eigener Phase, Rauschen, Drift; ``rot_fold`` = θ springt
    bei ±180° (gleichgerichtet: doppelte Atemfrequenz). Wie tools/edr_vergleich.py."""
    import pandas as pd
    rng = np.random.default_rng(seed)
    t = np.arange(0, duration + 30, 1 / fs)
    n = len(t)
    fr = np.array([f_resp(x) for x in t]) if callable(f_resp) else np.full(n, float(f_resp))   # Hz oder t -> Hz
    fr = fr * (1 + _band_noise(rng, n, fs, 0, 0.02, resp_jitter))
    ph = 2 * np.pi * np.cumsum(fr) / fs
    h = float(hr) + _band_noise(rng, n, fs, 0, 0.01, hr_drift_bpm)
    mayer = _band_noise(rng, n, fs, mayer_hz - 0.02, mayer_hz + 0.02, mayer_ms / 1000 / np.sqrt(2)) if mayer_ms else 0 * t
    rr_t = 60.0 / h + rsa_ms / 1000 * np.sin(ph) + mayer + _band_noise(rng, n, fs, 0, 0.5, hrv_ms / 1000)
    beats, tb = [], 1.0
    while tb < duration:
        beats.append(tb)
        tb += rr_t[int(tb * fs)]
    tb = np.array(beats)
    k = (tb * fs).astype(int)
    rr = np.diff(tb, prepend=tb[0] - rr_t[k[0]])
    amp = (1 + amp_mod * np.sin(ph[k] + 1.0) + amp_mayer * mayer[k] / (mayer_ms / 1000 + 1e-9) * 0.5
           + amp_noise * rng.standard_normal(len(tb)) + _band_noise(rng, n, fs, 0, 0.02, amp_drift)[k])
    df = pd.DataFrame({"Time": tb, "RR_interval": rr, "RR_derived": rr, "QRS_amp": amp})
    if rot_mod:                                       # nach allen anderen Zufallszahlen: die uebrigen Spalten bleiben gleich
        s_r = np.abs(np.sin(ph[k] + 2.0)) if rot_fold else np.sin(ph[k] + 2.0)
        df["Rpeak_ca"] = (1 + rot_mod * s_r + rot_noise * rng.standard_normal(len(tb))
                          + _band_noise(rng, n, fs, 0, 0.02, rot_drift)[k])
    return df, fr[k] * 60
