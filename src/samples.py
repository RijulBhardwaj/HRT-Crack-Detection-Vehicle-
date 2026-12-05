"""Bundled sample images (two real METU test-style crops cropped from assets/demo.png) and generators
for the demo mosaic and the geotagged demo set. Coordinates in the demo set are INVENTED for the demo."""

import io
import zipfile

from PIL import Image, ImageOps

from .exif import make_exif
from .paths import ROOT

DIR = ROOT / "samples"
SINGLES = {
    "Concrete crack (METU sample)": "concrete_crack.jpg",
    "Clean concrete (METU sample)": "concrete_clean.jpg",
}


def open_sample(name: str) -> Image.Image:
    return Image.open(DIR / SINGLES.get(name, name)).convert("RGB")


def mosaic(cols: int = 4, rows: int = 3) -> Image.Image:
    """Stitch flipped copies of the two samples; crack tiles at fixed positions. Synthetic composite."""
    crack, clean = open_sample("Concrete crack (METU sample)"), open_sample("Clean concrete (METU sample)")
    cracked = {(1, 0), (2, 1), (0, 2), (3, 2)}
    t = crack.width
    out = Image.new("RGB", (cols * t, rows * t))
    for r in range(rows):
        for c in range(cols):
            tile = crack if (c, r) in cracked else clean
            if (c + r) % 2:
                tile = ImageOps.mirror(tile)
            if (c * 3 + r) % 3 == 0:
                tile = ImageOps.flip(tile)
            out.paste(tile, (c * t, r * t))
    return out


def geotagged_zip() -> bytes:
    """Six flipped samples with invented EXIF GPS/time (Pune-area coordinates, demo only)."""
    crack, clean = open_sample("Concrete crack (METU sample)"), open_sample("Clean concrete (METU sample)")
    spec = [
        (crack, 18.5204, 73.8567),
        (clean, 18.5230, 73.8590),
        (crack.transpose(Image.FLIP_LEFT_RIGHT), 18.5251, 73.8521),
        (clean.transpose(Image.FLIP_TOP_BOTTOM), 18.5190, 73.8610),
        (crack.transpose(Image.FLIP_TOP_BOTTOM), 18.5275, 73.8555),
        (crack.transpose(Image.ROTATE_180), 18.5218, 73.8499),
    ]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for i, (im, la, lo) in enumerate(spec):
            b = io.BytesIO()
            im.save(b, "JPEG", quality=90, exif=make_exif(la, lo, f"2026:11:2{i % 9} 09:{10 + i}:00"))
            z.writestr(f"IMG_{i + 1:03d}.jpg", b.getvalue())
    return buf.getvalue()


if __name__ == "__main__":
    mosaic().save(DIR / "mosaic_synthetic.jpg", quality=90)
    (DIR / "geotagged_demo.zip").write_bytes(geotagged_zip())
