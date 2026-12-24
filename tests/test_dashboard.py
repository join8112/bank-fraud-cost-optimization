"""The dashboard must run on the files that ship in dashboard/data."""
import pytest
from streamlit.testing.v1 import AppTest

from fraudcost.config import ROOT


@pytest.fixture
def app():
    at = AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=60).run()
    assert not at.exception
    return at


def test_every_dataset_and_threshold_button(app):
    for name in app.sidebar.radio(key="dataset").options:
        app.sidebar.radio(key="dataset").set_value(name).run()
        assert not app.exception and app.metric[0].label == "Fraud cases stopped"
        app.sidebar.button[0].click().run()                          # cost-optimal thresholds
        assert not app.exception and not app.sidebar.error
        block = app.sidebar.select_slider(key="t_block")
        block.set_value(float(block.options[0])).run()               # lowest threshold: review band closes
        assert not app.exception
