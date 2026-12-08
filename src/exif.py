"""EXIF GPS and timestamp extraction."""

from datetime import datetime

from PIL import Image

_GPS_IFD, _EXIF_IFD = 0x8825, 0x8769


def _deg(v, ref):
    d, m, s = (float(x) for x in v)
    r = d + m / 60 + s / 3600
    return -r if ref in ("S", "W") else r


def read_exif(img: Image.Image) -> dict:
    """Return {"lat", "lon", "time"}; each None when absent or unparsable."""
    out = {"lat": None, "lon": None, "time": None}
    try:
        ex = img.getexif()
        gps = ex.get_ifd(_GPS_IFD)
        if gps and 1 in gps and 2 in gps and 3 in gps and 4 in gps:
            lat, lon = _deg(gps[2], gps[1]), _deg(gps[4], gps[3])
            if -90 <= lat <= 90 and -180 <= lon <= 180:
                out["lat"], out["lon"] = lat, lon
        raw = ex.get_ifd(_EXIF_IFD).get(36867) or ex.get(306)  # DateTimeOriginal / DateTime
        if raw:
            out["time"] = datetime.strptime(str(raw).strip(), "%Y:%m:%d %H:%M:%S").isoformat(sep=" ")
    except Exception:
        pass
    return out


def make_exif(lat=None, lon=None, when=None) -> Image.Exif:
    """Build an Exif block (used by tests and the sample generator)."""
    ex = Image.Exif()
    if lat is not None:
        ex.get_ifd(_GPS_IFD).update(
            {
                1: "N" if lat >= 0 else "S",
                2: (abs(int(lat)), int(abs(lat) % 1 * 60), abs(lat) % 1 * 60 % 1 * 60),
                3: "E" if lon >= 0 else "W",
                4: (abs(int(lon)), int(abs(lon) % 1 * 60), abs(lon) % 1 * 60 % 1 * 60),
            }
        )
    if when:
        ex.get_ifd(_EXIF_IFD)[36867] = when
    return ex
