import pytest

from ecg_breathing_app.core.loading import RecordingError, detect_format, inspect_file


def test_detects_easi(easi_file):
    info = inspect_file(easi_file[0])
    assert info.mode == "easi" and info.sep == ";"
    assert info.n_samples == 60 * 250 and abs(info.duration_s - 60) < 0.01


def test_detects_12ch(ecg12_file):
    assert inspect_file(ecg12_file[0]).mode == "12ch"


def test_unknown_format_message():
    with pytest.raises(RecordingError, match="Unbekanntes Format"):
        detect_format(["a", "b"])


def test_missing_file(tmp_path):
    with pytest.raises(RecordingError, match="nicht gefunden"):
        inspect_file(tmp_path / "nix.txt")


def test_empty_file(tmp_path):
    p = tmp_path / "leer.txt"; p.write_text("")
    with pytest.raises(RecordingError, match="leer"):
        inspect_file(p)


def test_header_only(tmp_path):
    p = tmp_path / "kopf.txt"; p.write_text("R;M;L\n")
    with pytest.raises(RecordingError, match="keine Messwerte"):
        inspect_file(p)


def test_binary_file(tmp_path):
    p = tmp_path / "bin.txt"; p.write_bytes(b"\xff\xfe\x00\x80" * 50)
    with pytest.raises(RecordingError):
        inspect_file(p)


def test_comma_separator(tmp_path):
    p = tmp_path / "komma.txt"; p.write_text("R,M,L\n1,2,3\n4,5,6\n")
    assert inspect_file(p).sep == ","
