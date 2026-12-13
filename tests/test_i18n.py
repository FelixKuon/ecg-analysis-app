import pytest

from ecg_breathing_app.i18n import set_language, tr


def test_known_and_missing_key():
    assert tr("tab.hrv") == "HRV"
    assert tr("gibt.es.nicht") == "gibt.es.nicht"


def test_unknown_language():
    with pytest.raises(ValueError):
        set_language("xx")
