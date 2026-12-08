"""Turn per-photo detections into a municipal work order: per-photo records, road segments, GeoJSON and CSV."""

import csv
import io
import json
import math
from datetime import datetime

from . import pci
from .roaddamage import CODES
from .track import haversine_m

PRIORITY_ORDER = {"P1": 0, "P2": 1, "P3": 2, "P4": 3, "-": 4}
COUNT_COLS = [f"n_{c}" for c in CODES.values()]


def make_record(source: str, dets, size, lat=None, lon=None, t_s=None, time=None) -> dict:
    idx = pci.condition_index(dets, size)
    counts = {f"n_{CODES[lbl]}": sum(1 for d in dets if d.label == lbl) for lbl in CODES}
    return {
        "source": source,
        "t_s": t_s,
        "time": time,
        "lat": lat,
        "lon": lon,
        "condition_index": idx,
        "band": pci.band(idx),
        "priority": pci.priority(idx, counts["n_D40"] > 0),
        **counts,
        "max_score": round(max((d.score for d in dets), default=0.0), 3),
    }


def _geo(r) -> bool:
    return (
        r.get("lat") is not None
        and r.get("lon") is not None
        and not (isinstance(r["lat"], float) and math.isnan(r["lat"]))
    )


def segments(records, length_m: float = 50.0) -> list:
    """Group geo-referenced records, in the order given, into consecutive chunks of about ``length_m`` metres of travel."""
    geo = [r for r in records if _geo(r)]
    groups, cum, prev = {}, 0.0, None
    for r in geo:
        if prev is not None:
            cum += haversine_m(prev, (r["lat"], r["lon"]))
        prev = (r["lat"], r["lon"])
        groups.setdefault(int(cum // length_m), []).append(r)
    out = []
    for n, (_, rs) in enumerate(sorted(groups.items()), 1):
        mean_idx = round(sum(r["condition_index"] for r in rs) / len(rs), 1)
        counts = {c: sum(r[c] for r in rs) for c in COUNT_COLS}
        length = sum(
            haversine_m((a["lat"], a["lon"]), (b["lat"], b["lon"])) for a, b in zip(rs, rs[1:], strict=False)
        )
        out.append(
            {
                "segment_id": f"S{n:03d}",
                "photos": len(rs),
                "length_m": round(length, 1),
                "condition_index": mean_idx,
                "worst_photo_index": min(r["condition_index"] for r in rs),
                "band": pci.band(mean_idx),
                "priority": pci.priority(mean_idx, counts["n_D40"] > 0),
                "action": pci.action(mean_idx),
                **counts,
                "coords": [(r["lon"], r["lat"]) for r in rs],
                "sources": [r["source"] for r in rs],
            }
        )
    return out


def sort_work(segs) -> list:
    return sorted(segs, key=lambda s: (PRIORITY_ORDER[s["priority"]], s["condition_index"]))


def to_geojson(segs, records=None) -> str:
    feats = []
    for s in segs:
        geom = (
            {"type": "LineString", "coordinates": s["coords"]}
            if len(s["coords"]) > 1
            else {"type": "Point", "coordinates": s["coords"][0]}
        )
        props = {k: v for k, v in s.items() if k not in ("coords", "sources")} | {
            "kind": "segment",
            "photos_list": s["sources"],
        }
        feats.append({"type": "Feature", "geometry": geom, "properties": props})
    for r in records or []:
        if _geo(r) and sum(r[c] for c in COUNT_COLS):
            feats.append(
                {
                    "type": "Feature",
                    "geometry": {"type": "Point", "coordinates": [r["lon"], r["lat"]]},
                    "properties": {
                        "kind": "finding",
                        **{k: v for k, v in r.items() if k not in ("lat", "lon")},
                    },
                }
            )
    return json.dumps(
        {
            "type": "FeatureCollection",
            "name": "road_work_order",
            "generated": datetime.now().isoformat(timespec="seconds"),
            "features": feats,
        },
        indent=1,
    )


def segments_csv(segs) -> bytes:
    cols = [
        "segment_id",
        "priority",
        "action",
        "band",
        "condition_index",
        "worst_photo_index",
        "length_m",
        "photos",
        *COUNT_COLS,
        "start_lat",
        "start_lon",
        "end_lat",
        "end_lon",
    ]
    buf = io.StringIO()
    w = csv.DictWriter(buf, cols)
    w.writeheader()
    for s in segs:
        (lo0, la0), (lo1, la1) = s["coords"][0], s["coords"][-1]
        w.writerow(
            {
                **{c: s[c] for c in cols if c in s},
                "start_lat": la0,
                "start_lon": lo0,
                "end_lat": la1,
                "end_lon": lo1,
            }
        )
    return buf.getvalue().encode()


def records_csv(records) -> bytes:
    if not records:
        return b""
    buf = io.StringIO()
    w = csv.DictWriter(buf, list(records[0]))
    w.writeheader()
    w.writerows(records)
    return buf.getvalue().encode()
