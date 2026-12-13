"""Gleichheit mit vcgsuite: die Atemfrequenz-Verfahren der App (core/edr, core/fusion) sind als
``vcgsuite.hrv.respiration`` in die Bibliothek uebernommen (Begruendung: vcgsuite docs/atemfrequenz.md). Solange die App
eine vcgsuite-Version ohne dieses Modul nutzt (0.1.0), werden die Tests uebersprungen; danach stellen sie sicher, dass
App und Bibliothek dieselben Werte liefern (sonst eine Seite angleichen oder die App auf die Bibliothek umstellen)."""
import pytest

R = pytest.importorskip("vcgsuite.hrv.respiration")

from ecg_breathing_app.core import edr as E                                    # noqa: E402
from ecg_breathing_app.core.pipeline import Analysis                           # noqa: E402
from ecg_breathing_app.core.session import compute_derived, rate_for_window    # noqa: E402
from ecg_breathing_app.core.settings import EdrSettings, Settings              # noqa: E402
from synth import synth_beats                                                  # noqa: E402

NOISY = dict(hr=120, f_resp=0.4, rsa_ms=6, mayer_ms=25, amp_mod=0.06, amp_noise=0.12, amp_drift=0.1, amp_mayer=0.2,
             hrv_ms=6)
EDGE = dict(hr=115, f_resp=0.10, rsa_ms=30, mayer_ms=10, hrv_ms=8, rot_mod=0.04, rot_noise=0.12)


def _key(r):
    def f(x):
        return None if x is None else round(float(x), 6)
    return (r.used, f(r.rpm), f(r.ridge_rpm), f(r.cca_rpm), r.agree, r.hr_ok, f(r.hr_bpm),
            None if r.cca is None else tuple(r.cca.channels))


@pytest.mark.parametrize("kw", [NOISY, EDGE], ids=["hf120", "grenzfall"])
@pytest.mark.parametrize("source, channel, adapt", [("cca", "QRS_amp", True), ("ridge", "RR_derived", True),
                                                    ("cca", "QRS_amp", False), ("manual", "QRS_amp", True)])
def test_same_rate_as_vcgsuite(kw, source, channel, adapt):
    df, _ = synth_beats(**kw, seed=1)
    es = EdrSettings.for_channel(channel, rate_source=source, hr_adaptive=adapt, manual_rpm=9.0)
    e = E.build_edr(df, es)
    s = E.compute_scalogram(e)
    for w in ((40, 100), (130, 190)):
        app = rate_for_window(df, e, s, w)
        lib = R.estimate_resp_rate(df, w, source=source, channel=channel, hr_adaptive=adapt, manual_rpm=9.0)
        assert _key(app) == _key(lib), w


def test_same_rate_and_theta_check_on_whole_recording(easi_minusx_file):
    res = Analysis(easi_minusx_file[0]).run(Settings())
    es = EdrSettings()
    d = compute_derived(res, es, (5, 50))
    wrap = R.window_theta_wraps(res.df_annotations, res.df_analysis, (5, 50))
    assert wrap == d.theta_wrap is True
    lib = R.estimate_resp_rate(res.df_rr, (5, 50), channel=es.channel, rotation=not wrap)
    assert _key(d.rate) == _key(lib)
