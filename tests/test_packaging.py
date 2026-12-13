import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("fixfw", Path(__file__).parent.parent / "packaging" / "fix_webengine_framework.py")
fixfw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixfw)


def _broken_framework(root: Path) -> Path:
    """Nachbau des PyInstaller-Ergebnisses: Helpers/Resources unter Versions/Resources."""
    fw = root / "Contents/Frameworks/QtWebEngineCore.framework"
    (fw / "Versions/A/Resources").mkdir(parents=True)
    (fw / "Versions/A/Resources/Info.plist").write_text("x")
    (fw / "Versions/A/QtWebEngineCore").write_text("bin")
    h = fw / "Versions/Resources/Helpers/QtWebEngineProcess.app/Contents/MacOS"
    h.mkdir(parents=True)
    (h / "QtWebEngineProcess").write_text("helper")
    (fw / "Versions/Resources/Resources").mkdir(parents=True)
    (fw / "Versions/Resources/Resources/icudtl.dat").write_text("icu")
    (fw / "Versions/Current").symlink_to("A")
    (fw / "Helpers").symlink_to("Versions/Current/Helpers")
    (fw / "Resources").symlink_to("Versions/Current/Resources")
    return fw


def test_fix_moves_helpers_and_resources(tmp_path):
    fw = _broken_framework(tmp_path)
    assert not (fw / "Helpers/QtWebEngineProcess.app").exists()          # Symlink zeigt ins Leere
    assert fixfw.main(str(tmp_path)) == 0
    assert (fw / "Helpers/QtWebEngineProcess.app/Contents/MacOS/QtWebEngineProcess").is_file()
    assert (fw / "Resources/icudtl.dat").is_file() and (fw / "Resources/Info.plist").is_file()
    assert not (fw / "Versions/Resources").exists()


def test_fix_is_idempotent_and_reports_missing(tmp_path):
    _broken_framework(tmp_path)
    assert fixfw.main(str(tmp_path)) == 0
    assert fixfw.main(str(tmp_path)) == 0                                # zweiter Lauf: nichts zu tun
    assert fixfw.main(str(tmp_path / "leer")) == 1                       # kein Framework


def _make_icon():
    import pytest
    pytest.importorskip("matplotlib")                                    # kommt ueber vcgsuite -> meegkit (nicht direkt)
    s = importlib.util.spec_from_file_location("make_icon", Path(__file__).parent.parent / "packaging" / "make_icon.py")
    mod = importlib.util.module_from_spec(s)
    s.loader.exec_module(mod)
    return mod


def test_icon_t_loop_inside_qrs_and_p_small():
    """Gestaltungsregel des Symbols: P und T machen den Umriss nicht groesser (T in der QRS-Schleife, P klein)."""
    import numpy as np
    from matplotlib.path import Path as MPath
    mi = _make_icon()
    d = mi.DIRECTION + mi.SPREAD / 2                                     # juengster Schlag
    qrs = np.column_stack(mi.wave(mi.QRS, mi.SPANS["QRS"], d))
    t = np.column_stack(mi.wave(mi.T, mi.SPANS["T"], d))
    p = np.column_stack(mi.wave(mi.P, mi.SPANS["P"], d))
    r_qrs = np.hypot(*qrs.T).max()
    away = t[np.hypot(*t.T) > 0.05 * r_qrs]                              # am Ursprung beruehren sich alle Schleifen
    assert len(away) and MPath(qrs).contains_points(away).all()
    assert np.hypot(*p.T).max() < 0.15 * r_qrs
    x, y = qrs.T                                                         # asymmetrisch: Hin- und Rueckweg verschieden
    assert not np.allclose(np.hypot(x, y), np.hypot(x, y)[::-1], atol=0.05 * r_qrs)


def test_icon_generator_renders_every_background(tmp_path):
    from PIL import Image
    mi = _make_icon()
    assert set(mi.STYLES) == {"nacht", "hell", "blau", "graphit"} and mi.PT_MODES == ("farbig", "ton")
    out = mi.render(tmp_path / "icon.png", "blau", "ton")
    im = Image.open(out)
    assert im.size == (1024, 1024) and im.mode == "RGBA"
    assert im.getpixel((0, 0))[3] == 0 and im.getpixel((512, 512))[3] == 255     # Ecken transparent, Flaeche deckend


def test_app_icon_is_packaged_and_used_by_build():
    from PIL import Image
    icon = Path(__file__).parent.parent / "src/ecg_breathing_app/assets/icon.png"
    im = Image.open(icon)
    assert im.size == (1024, 1024) and im.mode == "RGBA"
    spec = (Path(__file__).parent.parent / "packaging/ecg_breathing_app.spec").read_text()
    assert "icon=ICON" in spec and "assets/icon.png" in spec
    toml = (Path(__file__).parent.parent / "pyproject.toml").read_text()
    assert '"assets/*.png"' in toml and "pillow" in toml
