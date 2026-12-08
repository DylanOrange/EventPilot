"""RGB frames: loading, drawing the targets, and the map from image pixels to the event encoder input."""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from eventpilot.events import INPUT_HW

TARGET_COLORS = {"A": (255, 140, 0)}
OTHER_COLOR = (30, 144, 255)


def _rotation(w: float, h: float) -> np.ndarray:
    return np.array([[-1.0, 0.0, w - 1.0], [0.0, -1.0, h - 1.0], [0.0, 0.0, 1.0]])


def load_frames(frames: list[dict[str, Any]], rotate180: bool, max_side: int
                ) -> tuple[list[Image.Image], list[np.ndarray], tuple[int, int]]:
    """Frames rotated and resized to ``max_side``, their maps from original pixels, and the original size."""
    images, to_image = [], []
    for frame in frames:
        with Image.open(frame["path"]) as im:
            image = im.convert("RGB")
        w, h = image.size
        m = _rotation(w, h) if rotate180 else np.eye(3)
        if rotate180:
            image = image.rotate(180)
        scale = min(1.0, max_side / max(w, h))
        if scale < 1:
            image = image.resize((round(w * scale), round(h * scale)), Image.Resampling.BICUBIC)
        images.append(image)
        to_image.append(np.diag([image.width / w, image.height / h, 1.0]) @ m)
    return images, to_image, (w, h)


def image_to_event(rgb_to_event: list, event_size: tuple[int, int], rotate180: bool, to_image: np.ndarray) -> np.ndarray:
    """3 x 3 map from current-image pixels to event encoder input pixels."""
    ew, eh = event_size
    s = min(INPUT_HW[1] / ew, INPUT_HW[0] / eh)
    to_event = np.diag([s, s, 1.0]) @ np.asarray(rgb_to_event, np.float64)
    if rotate180:
        to_event = _rotation(ew * s, eh * s) @ to_event
    return to_event @ np.linalg.inv(to_image)


def draw_targets(image: Image.Image, targets: list[dict[str, Any]], to_image: np.ndarray) -> Image.Image:
    """Draw each target's box (or, without one, a cross at its point) with its letter."""
    out = image.copy()
    w = out.size[0]
    radius, width = max(10, w // 50), max(3, w // 200)
    font = ImageFont.load_default(size=max(14, w // 32))
    draw = ImageDraw.Draw(out)

    def tf(x, y):
        p = to_image @ np.array([x, y, 1.0])
        return p[0] / p[2], p[1] / p[2]

    def label(x, y, name, color):
        box = draw.textbbox((x, y), name, font=font)
        draw.rectangle((box[0] - 2, box[1] - 2, box[2] + 2, box[3] + 2), fill=(0, 0, 0))
        draw.text((x, y), name, fill=color, font=font)

    for target in targets:
        name = str(target["name"])
        color = TARGET_COLORS.get(name, OTHER_COLOR)
        box, point = target.get("box"), target.get("point")
        drawn = False
        if box is not None and np.all(np.isfinite(box)):
            (ax, ay), (bx, by) = tf(box[0], box[1]), tf(box[2], box[3])
            x0, x1, y0, y1 = min(ax, bx), max(ax, bx), min(ay, by), max(ay, by)
            if x1 > x0 and y1 > y0:
                draw.rectangle((x0, y0, x1, y1), outline=color, width=width)
                label(max(0, x0), max(0, y0 - font.size - 4), name, color)
                drawn = True
        if not drawn and point is not None and np.all(np.isfinite(point)):
            x, y = tf(*point)
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), outline=color, width=width)
            draw.line((x - radius, y, x + radius, y), fill=color, width=max(2, width - 1))
            draw.line((x, y - radius, x, y + radius), fill=color, width=max(2, width - 1))
            label(x + radius + 3, y - radius, name, color)
    return out
