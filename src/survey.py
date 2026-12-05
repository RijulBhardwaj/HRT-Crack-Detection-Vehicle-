"""Road-damage survey pipelines: photos (EXIF GPS) or dashcam video (+ GPX/CSV track) -> records + annotated images."""

import io

from PIL import Image, ImageOps

from . import roaddamage as rd
from . import workorder
from .exif import read_exif
from .track import position_at
from .uploads import expand_uploads
from .video import sample_frames


def survey_photos(files, session, conf: float = 0.25):
    """files: [(name, bytes)] (zips are unpacked). Returns (records, annotated PIL images, detections per photo)."""
    records, shots, all_dets = [], [], []
    for name, data in expand_uploads(files):
        try:
            img = Image.open(io.BytesIO(data))
            ex = read_exif(img)
            img = ImageOps.exif_transpose(img).convert("RGB")
        except Exception:  # unreadable image: skip it
            continue
        dets = rd.detect(img, session, conf)
        records.append(workorder.make_record(name, dets, img.size, ex["lat"], ex["lon"], time=ex["time"]))
        shots.append(rd.draw(img, dets))
        all_dets.append(dets)
    return records, shots, all_dets


def survey_video(
    video: bytes,
    track,
    session,
    every_s: float = 2.0,
    conf: float = 0.25,
    offset_s: float = 0.0,
    suffix: str = ".mp4",
):
    """Sample frames, detect damage, geo-reference each frame from the track. Returns (records, shots, dets, duration)."""
    duration, frames = sample_frames(video, every_s, suffix=suffix)
    records, shots, all_dets = [], [], []
    for t, img in frames:
        dets = rd.detect(img, session, conf)
        lat, lon = position_at(track, t + offset_s, duration) if track else (None, None)
        records.append(workorder.make_record(f"frame_{t:07.2f}s", dets, img.size, lat, lon, t_s=t))
        shots.append(rd.draw(img, dets))
        all_dets.append(dets)
    return records, shots, all_dets, duration
