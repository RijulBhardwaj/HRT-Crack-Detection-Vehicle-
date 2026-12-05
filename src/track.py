"""GPS track parsing (GPX / CSV) and interpolation of a position for a video timestamp."""

import csv
import io
import math
from bisect import bisect_right
from dataclasses import dataclass
from datetime import UTC, datetime

from defusedxml import ElementTree as ET


@dataclass(frozen=True)
class TrackPoint:
    lat: float
    lon: float
    t: float | None = None  # epoch seconds, None when the file has no timestamps


def _ts(s: str) -> float | None:
    s = (s or "").strip()
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        pass
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        return (dt if dt.tzinfo else dt.replace(tzinfo=UTC)).timestamp()
    except ValueError:
        return None


def _valid(lat, lon) -> bool:
    return -90 <= lat <= 90 and -180 <= lon <= 180 and not (lat == 0 and lon == 0)


def parse_gpx(data: bytes) -> list:
    root = ET.fromstring(data)
    pts = []
    for el in root.iter():
        if el.tag.split("}")[-1] in ("trkpt", "rtept") and "lat" in el.attrib and "lon" in el.attrib:
            t = next((c.text for c in el if c.tag.split("}")[-1] == "time"), None)
            lat, lon = float(el.attrib["lat"]), float(el.attrib["lon"])
            if _valid(lat, lon):
                pts.append(TrackPoint(lat, lon, _ts(t)))
    return pts


def parse_csv(data: bytes) -> list:
    """CSV with a header: lat|latitude, lon|lng|longitude, optional time|timestamp|t (ISO-8601 or epoch seconds)."""
    rows = csv.DictReader(io.StringIO(data.decode("utf-8-sig")))
    names = {(n or "").strip().lower(): n for n in (rows.fieldnames or [])}
    pick = lambda *c: next((names[k] for k in c if k in names), None)  # noqa: E731
    la, lo, tt = (
        pick("lat", "latitude"),
        pick("lon", "lng", "long", "longitude"),
        pick("time", "timestamp", "t", "datetime"),
    )
    if la is None or lo is None:
        raise ValueError("CSV needs lat and lon columns (lat/latitude, lon/lng/longitude)")
    pts = []
    for r in rows:
        try:
            lat, lon = float(r[la]), float(r[lo])
        except (TypeError, ValueError):
            continue
        if _valid(lat, lon):
            pts.append(TrackPoint(lat, lon, _ts(r[tt]) if tt else None))
    return pts


def parse_track(name: str, data: bytes) -> list:
    pts = parse_gpx(data) if name.lower().endswith(".gpx") else parse_csv(data)
    if len(pts) < 2:
        raise ValueError("track needs at least 2 valid points")
    return pts


def haversine_m(a, b) -> float:
    (la1, lo1), (la2, lo2) = a, b
    p1, p2 = math.radians(la1), math.radians(la2)
    h = (
        math.sin((p2 - p1) / 2) ** 2
        + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lo2 - lo1) / 2) ** 2
    )
    return 2 * 6371000.0 * math.asin(math.sqrt(h))


def track_length_m(pts) -> float:
    return sum(haversine_m((p.lat, p.lon), (q.lat, q.lon)) for p, q in zip(pts, pts[1:], strict=False))


def position_at(pts, offset_s: float, duration_s: float) -> tuple:
    """(lat, lon) at ``offset_s`` seconds into a video of ``duration_s``.

    Timestamped track: the video is assumed to start at the first track point (shift with a negative/positive
    offset before calling). Untimestamped track: the video is spread evenly along the points."""
    if pts[0].t is not None and all(p.t is not None for p in pts):
        ts = [p.t - pts[0].t for p in pts]
        x = min(max(offset_s, ts[0]), ts[-1])
    else:
        ts = [i / (len(pts) - 1) * duration_s for i in range(len(pts))]
        x = min(max(offset_s, 0.0), duration_s)
    i = min(max(bisect_right(ts, x) - 1, 0), len(pts) - 2)
    span = ts[i + 1] - ts[i]
    f = 0.0 if span <= 0 else (x - ts[i]) / span
    a, b = pts[i], pts[i + 1]
    return a.lat + (b.lat - a.lat) * f, a.lon + (b.lon - a.lon) * f
