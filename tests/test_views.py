import pytest
from streamlit.testing.v1 import AppTest


def run_view(module,name):
    source=f"from views.{module} import {name}\n{name}()"
    app=AppTest.from_string(source,default_timeout=50).run()
    assert not app.exception,[e.message for e in app.exception]
    return app


@pytest.mark.parametrize("module,name",[("overview","overview"),("scoring","prediction"),("scoring","batch_page"),("scoring","live"),
    ("cases","transactions"),("cases","investigations"),("intelligence","analytics"),("intelligence","model_lab"),
    ("intelligence","explain_page"),("intelligence","drift_page"),("operations","performance"),("operations","settings_page")])
def test_fixture_pages(ledger,module,name):
    run_view(module,name)


def test_prediction_form(ledger):
    app=run_view("scoring","prediction")
    app.button[0].click().run()
    assert not app.exception
    assert any("Decision for transaction" in e.value for e in app.subheader)
    assert len(ledger.query("SELECT id FROM transactions WHERE source='Manual input'"))==1


def test_live_controls(ledger):
    app=run_view("scoring","live")
    app.button[0].click().run()
    assert not app.exception
    assert len(ledger.query("SELECT id FROM transactions WHERE source='Simulated stream'"))==1
    app.button[1].click().run()
    assert app.session_state["stream_state"]=="Paused"
    app.button[2].click().run()
    assert app.session_state["stream_state"]=="Stopped"


def test_app_entry(ledger):
    from src.config import ROOT
    app=AppTest.from_file(str(ROOT/"app.py"),default_timeout=60).run()
    assert not app.exception,[e.message for e in app.exception]
    assert app.title[0].value=="Executive overview"
    assert len(app.get("page_link"))==12

