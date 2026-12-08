"""Sliding-window scan of large images."""

from PIL import Image, ImageDraw

from .predict import predict_batch


def tile_boxes(w: int, h: int, tile: int, stride: int):
    """(left, top, right, bottom) boxes covering the whole image; the last row/column is shifted
    inwards so every tile is full-size (an image smaller than a tile gives one box)."""
    xs = list(range(0, max(w - tile, 0) + 1, stride))
    ys = list(range(0, max(h - tile, 0) + 1, stride))
    if xs[-1] + tile < w:
        xs.append(w - tile)
    if ys[-1] + tile < h:
        ys.append(h - tile)
    return [(x, y, min(x + tile, w), min(y + tile, h)) for y in ys for x in xs]


def scan(img: Image.Image, model, tile: int = 227, stride: int | None = None):
    """Return (boxes, probabilities) for each window."""
    img = img.convert("RGB")
    boxes = tile_boxes(*img.size, tile, stride or tile)
    return boxes, predict_batch((img.crop(b) for b in boxes), model)


def draw_grid(img: Image.Image, boxes, probs, threshold: float = 0.5) -> Image.Image:
    """Heat-style translucent red on windows at/above threshold, thin outline on all."""
    base = img.convert("RGBA")
    layer = Image.new("RGBA", base.size)
    d = ImageDraw.Draw(layer)
    for b, p in zip(boxes, probs, strict=False):
        if p >= threshold:
            d.rectangle(b, fill=(255, 40, 40, int(70 + 110 * p)), outline=(255, 255, 255, 220), width=2)
        else:
            d.rectangle(b, outline=(255, 255, 255, 70), width=1)
    return Image.alpha_composite(base, layer).convert("RGB")
