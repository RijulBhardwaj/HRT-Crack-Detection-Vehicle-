"""Unpack uploaded images / zips (no heavy imports)."""

import io
import zipfile

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def expand_uploads(files):
    """[(name, bytes)] from (name, bytes) pairs, unpacking zips and skipping non-images."""
    out = []
    for name, data in files:
        if name.lower().endswith(".zip"):
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                for n in z.namelist():
                    if n.lower().endswith(IMG_EXT) and not n.startswith("__MACOSX") and not n.endswith("/"):
                        out.append((n, z.read(n)))
        elif name.lower().endswith(IMG_EXT):
            out.append((name, data))
    return out
