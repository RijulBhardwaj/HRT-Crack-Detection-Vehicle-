import json
import math

import numpy as np
import pytest
from defusedxml.common import EntitiesForbidden
from PIL import Image

from src import pci, roaddamage, survey, track, workorder
from src.roaddamage import Detection
from src.video import sample_frames

SAMPLES = roaddamage.ROOT / "samples"


@pytest.fixture(scope="module")
def session():
    return roaddamage.load_session()


def det(label, box, score=0.9):
    return Detection(label, score, box)


# ---- detector -------------------------------------------------------------------------------------------------
def test_postprocess_scales_and_thresholds():
    boxes = np.zeros((300, 4), np.float32)
    logits = np.full((300, 5), -10.0, np.float32)
    boxes[7] = [0.5, 0.5, 0.2, 0.4]
    logits[7, 3] = 2.0  # pothole, p ~ 0.88
    logits[9, 0] = -1.0  # p ~ 0.27, then filtered at conf 0.5
    out = roaddamage.postprocess(boxes, logits, (1000, 500), conf=0.25)
    assert [d.label for d in out] == ["pothole", "longitudinal_crack"]
    assert out[0].box == pytest.approx((400, 150, 600, 350))
    assert len(roaddamage.postprocess(boxes, logits, (1000, 500), conf=0.5)) == 1


def test_detector_on_real_samples(session):
    pothole = Image.open(SAMPLES / "road_pothole.jpg")
    clean = Image.open(SAMPLES / "road_clean.jpg")
    assert any(d.label == "pothole" for d in roaddamage.detect(pothole, session, 0.5))
    assert not roaddamage.detect(clean, session, 0.5)
    assert roaddamage.draw(pothole, roaddamage.detect(pothole, session)).size == pothole.size


# ---- PCI-style index ------------------------------------------------------------------------------------------
def test_index_monotonic_and_bounds():
    size = (100, 100)
    assert pci.condition_index([], size) == 100.0
    small = pci.condition_index([det("pothole", (0, 0, 10, 10))], size)
    big = pci.condition_index([det("pothole", (0, 0, 60, 60))], size)
    assert 0 <= big < small < 100
    everything = [det(c, (0, 0, 100, 100)) for c in pci.DEDUCT]
    assert pci.condition_index(everything, size) >= 0


def test_bands_priority_and_pothole_override():
    assert pci.band(100) == "Good" and pci.band(86) == "Good" and pci.band(85.9) == "Satisfactory"
    assert pci.band(0) == "Failed" and pci.band(41) == "Poor"
    assert pci.priority(100) == "-" and pci.priority(30) == "P1" and pci.priority(60) == "P3"
    assert pci.priority(95, has_pothole=True) == "P2"
    assert pci.priority(20, has_pothole=True) == "P1"


# ---- track ----------------------------------------------------------------------------------------------------
GPX = b"""<?xml version="1.0"?><gpx xmlns="http://www.topografix.com/GPX/1/1"><trk><trkseg>
<trkpt lat="10.0" lon="20.0"><time>2026-01-01T00:00:00Z</time></trkpt>
<trkpt lat="10.0" lon="20.002"><time>2026-01-01T00:00:10Z</time></trkpt>
<trkpt lat="0" lon="0"><time>2026-01-01T00:00:20Z</time></trkpt>
</trkseg></trk></gpx>"""


def test_gpx_and_interpolation():
    pts = track.parse_track("a.gpx", GPX)
    assert len(pts) == 2  # the 0,0 fix is dropped
    lat, lon = track.position_at(pts, 5.0, 10.0)
    assert lat == pytest.approx(10.0) and lon == pytest.approx(20.001)
    assert track.position_at(pts, 99, 10)[1] == pytest.approx(20.002)  # clamped
    assert track.position_at(pts, -5, 10)[1] == pytest.approx(20.0)


def test_csv_without_times_spreads_over_video():
    pts = track.parse_track("t.csv", b"Latitude,Longitude\n1,1\n1,3\n1,5\n")
    assert track.position_at(pts, 5, 10)[1] == pytest.approx(3.0)
    assert track.track_length_m(pts) > 400_000


def test_bad_tracks_rejected():
    with pytest.raises(ValueError):
        track.parse_track("x.csv", b"a,b\n1,2\n")
    with pytest.raises(ValueError):
        track.parse_track("x.csv", b"lat,lon\n1,2\n")
    with pytest.raises(EntitiesForbidden):  # defusedxml refuses entity expansion
        track.parse_gpx(b'<!DOCTYPE x [<!ENTITY a "b">]><gpx>&a;</gpx>')


# ---- work order -----------------------------------------------------------------------------------------------
def _records():
    s = (100, 100)
    out = []
    for i in range(6):
        dets = [det("pothole", (0, 0, 40, 40))] if i in (1, 2) else []
        out.append(workorder.make_record(f"f{i}", dets, s, 18.52 + i * 0.0005, 73.85, t_s=i * 2.0))
    out.append(workorder.make_record("nogps", [], s))
    return out


def test_segments_geojson_csv():
    recs = _records()
    segs = workorder.sort_work(workorder.segments(recs, 50))
    assert len(segs) >= 2 and sum(s["photos"] for s in segs) == 6  # the photo without GPS is excluded
    assert segs[0]["priority"] in ("P1", "P2") and segs[0]["n_D40"] >= 1  # worst first
    gj = json.loads(workorder.to_geojson(segs, recs))
    kinds = {f["properties"]["kind"] for f in gj["features"]}
    assert kinds == {"segment", "finding"}
    for f in gj["features"]:
        assert f["geometry"]["type"] in ("Point", "LineString")
        assert not math.isnan(
            f["geometry"]["coordinates"][0][0]
            if f["geometry"]["type"] == "LineString"
            else f["geometry"]["coordinates"][0]
        )
    rows = workorder.segments_csv(segs).decode().splitlines()
    assert rows[0].startswith("segment_id,priority,action") and len(rows) == len(segs) + 1
    assert b"source" in workorder.records_csv(recs)


# ---- pipelines on the bundled demo ----------------------------------------------------------------------------
def test_video_survey_end_to_end(session):
    data = (SAMPLES / "road_demo.mp4").read_bytes()
    dur, frames = sample_frames(data, 2.0)
    assert dur == pytest.approx(16, abs=0.5) and len(frames) == 8
    tr = track.parse_track("road_demo_track.csv", (SAMPLES / "road_demo_track.csv").read_bytes())
    records, shots, dets, _ = survey.survey_video(data, tr, session, every_s=2.0)
    assert len(records) == len(shots) == 8
    assert all(r["lat"] is not None for r in records)
    assert [r["priority"] for r in records].count("-") >= 1  # clean frames
    assert any(r["n_D40"] for r in records) and any(r["n_D20"] for r in records)
    segs = workorder.segments(records, 50)
    assert segs and segs[0]["length_m"] >= 0


def test_unreadable_video():
    with pytest.raises(ValueError):
        sample_frames(b"not a video")


def test_photo_survey_skips_junk(session):
    files = [("a.jpg", (SAMPLES / "road_alligator.jpg").read_bytes()), ("bad.jpg", b"xx"), ("n.txt", b"hi")]
    records, shots, _ = survey.survey_photos(files, session)
    assert [r["source"] for r in records] == ["a.jpg"] and records[0]["n_D20"] >= 1 and len(shots) == 1
