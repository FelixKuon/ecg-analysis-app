import pytest

from synth import write_12ch, write_easi


@pytest.fixture(scope="session")
def easi_file(tmp_path_factory):
    p = tmp_path_factory.mktemp("data") / "synth_easi.txt"
    beats = write_easi(p, duration=60.0)
    return p, beats


@pytest.fixture(scope="session")
def ecg12_file(tmp_path_factory):
    p = tmp_path_factory.mktemp("data") / "synth_12ch.txt"
    beats = write_12ch(p, duration=60.0)
    return p, beats


@pytest.fixture(scope="session")
def easi_rot_file(tmp_path_factory):
    """EASI-Aufnahme, deren Herzvektor mit der Atmung (0.1 Hz) kippt -- fuer die Herzvektor-Ansichten."""
    from synth import write_easi_rot
    p = tmp_path_factory.mktemp("data") / "synth_easi_rot.txt"
    beats = write_easi_rot(p, duration=60.0)
    return p, beats


# Nach dem Filter zeigt der R-Vektor auf (-1, 0, 0) und Y laeuft mit der Atmung durch 0: Der Hochpass der Annotation (1,5 Hz) zieht das Mittel
# der Umgebung samt T-Welle ab und verschiebt R hier um +0,24 in Y und +0,13 in Z; die Vorgabe gleicht das aus.
R_MINUS_X = (-1.0, -0.3, -0.15)


@pytest.fixture(scope="session")
def easi_minusx_file(tmp_path_factory):
    """Wie ``easi_rot_file``, aber der R-Vektor zeigt nahe −X (θ-Sprung, gefaltetes Heartmovement)."""
    from synth import write_easi_rot
    p = tmp_path_factory.mktemp("data") / "synth_easi_minusx.txt"
    beats = write_easi_rot(p, duration=60.0, r_target=R_MINUS_X)
    return p, beats


@pytest.fixture(scope="session")
def single_lead_file(tmp_path_factory):
    """Einkanal-CSV wie der Unicorn-Export (Time in ms, ECG): 70/min, Atmung 15/min (RSA und Amplitude)."""
    from synth import write_1ch
    p = tmp_path_factory.mktemp("data") / "synth_1ch.csv"
    beats = write_1ch(p, duration=180.0, hr=70.0, f_resp=0.25, rsa_ms=40.0, amp_mod=0.15)
    return p, beats


@pytest.fixture(scope="session")
def single_lead_mayer_file(tmp_path_factory):
    """Wie eine Einkanal-Aufnahme bei Belastung: 120/min, Atmung 24/min mit schwacher RSA, staerkere RR-Schwingung bei 6/min."""
    from synth import write_1ch
    p = tmp_path_factory.mktemp("data") / "synth_1ch_mayer.csv"
    beats = write_1ch(p, duration=180.0, hr=120.0, f_resp=0.4, rsa_ms=6.0, amp_mod=0.15, mayer_hz=0.1, mayer_ms=25.0)
    return p, beats


@pytest.fixture(autouse=True)
def _label_dir(tmp_path, monkeypatch):
    """Gespeicherte Markierungen (core/labels.py) je Test in einen eigenen Ordner, nie in den Benutzerordner."""
    monkeypatch.setenv("ECG_APP_LABEL_DIR", str(tmp_path / "markierungen"))
