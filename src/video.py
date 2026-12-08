"""Sample frames from a dashcam video file at a fixed interval."""

import os
import tempfile

import cv2
from PIL import Image

MAX_FRAMES = 200


def sample_frames(data: bytes, every_s: float = 2.0, max_frames: int = MAX_FRAMES, suffix: str = ".mp4"):
    """Return (duration_s, [(t_s, PIL.Image)]). Frames are RGB, taken every ``every_s`` seconds from t=0."""
    fd, path = tempfile.mkstemp(suffix=suffix)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        cap = cv2.VideoCapture(path)
        try:
            fps = cap.get(cv2.CAP_PROP_FPS) or 0
            n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
            if fps <= 0 or n <= 0:
                raise ValueError("could not read the video (unsupported codec or empty file)")
            duration = n / fps
            frames, t = [], 0.0
            while t < duration and len(frames) < max_frames:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps)))
                ok, bgr = cap.read()
                if not ok:
                    break
                frames.append((round(t, 2), Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))))
                t += every_s
        finally:
            cap.release()
        return duration, frames
    finally:
        os.unlink(path)
