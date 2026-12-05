from streamlit.testing.v1 import AppTest


def run(page):
    at = AppTest.from_file("../streamlit_app.py", default_timeout=120).run()
    at.sidebar.radio(key="page").set_value(page).run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def test_single():
    at = run("Concrete: single image")
    assert any("CRACK" in e.value for e in at.error)
    at.slider(key="single_thr").set_value(0.95).run()
    assert not at.exception
    at.selectbox(key="single_sample").set_value("Clean concrete (METU sample)").run()
    assert any("No crack" in s.value for s in at.success)


def test_batch():
    at = run("Concrete: batch inspection")
    assert [m.label for m in at.metric] == ["high", "medium", "low", "none"]
    assert sum(int(m.value) for m in at.metric) == 6


def test_tiles():
    at = run("Concrete: tiled scan")
    assert at.metric[0].value == "4 of 12"


def test_about():
    at = run("About the models")
    assert any("99.92%" in m.value for m in at.metric)


def test_road_page():
    at = run("Road damage (asphalt)")
    assert [m.label for m in at.metric][:5] == ["P1", "P2", "P3", "P4", "no work"]
    assert any("PCI-style" in m.label for m in at.metric)
    at.selectbox(key="road_pick").set_value(0).run()
    assert not at.exception


def test_video_page():
    at = run("Road survey (video + GPS)")
    assert not at.exception
    assert any("8 frames" in c.value for c in at.caption)
