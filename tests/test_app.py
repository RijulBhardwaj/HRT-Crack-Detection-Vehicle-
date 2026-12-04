import pytest
from streamlit.testing.v1 import AppTest


def run(page):
    at = AppTest.from_file("../streamlit_app.py", default_timeout=120).run()
    at.sidebar.radio(key="page").set_value(page).run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def test_single():
    at = run("Single image")
    assert any("CRACK" in e.value for e in at.error)
    at.slider(key="single_thr").set_value(0.95).run()
    assert not at.exception
    at.selectbox(key="single_sample").set_value("Clean concrete (METU sample)").run()
    assert any("No crack" in s.value for s in at.success)


def test_batch():
    at = run("Batch inspection")
    assert [m.label for m in at.metric] == ["high", "medium", "low", "none"]
    assert sum(int(m.value) for m in at.metric) == 6


def test_tiles():
    at = run("Tiled scan")
    assert at.metric[0].value == "4 of 12"


def test_about():
    at = run("About the model")
    assert any("99.92%" in m.value for m in at.metric)
