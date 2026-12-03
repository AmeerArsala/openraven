"""Draw panels the way RAVEN does: black outlines on white, filled with one of ten greys."""

from __future__ import annotations

import io
import math

import numpy as np
from PIL import Image, ImageDraw

from .model import ANGLES, SHADES, SIZES, Panel, Puzzle

SIDE = 160
_SS = 4  # supersampling, for smooth edges
_SIDES = {0: 3, 1: 4, 2: 5, 3: 6}  # triangle, square, pentagon, hexagon; 4 is the circle


def _shape(d: ImageDraw.ImageDraw, kind: int, cx: float, cy: float, r: float, angle: float, fill: int, width: int) -> None:
    if kind == 4:
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=fill, outline=0, width=width)
        return
    n = _SIDES[kind]
    # Triangles point up and squares sit flat when the angle is 0.
    base = -math.pi / 2 + (math.pi / n if n % 2 == 0 else 0) + math.radians(angle)
    pts = [(cx + r * math.cos(base + 2 * math.pi * i / n), cy + r * math.sin(base + 2 * math.pi * i / n)) for i in range(n)]
    d.polygon(pts, fill=fill, outline=0, width=width)


def render_panel(panel: Panel, side: int = SIDE) -> np.ndarray:
    big = side * _SS
    im = Image.new("L", (big, big), 255)
    d = ImageDraw.Draw(im)
    for comp in panel:  # outer components come first, so inner ones are drawn on top
        for e in comp.entities:
            y, x, h, w = comp.slots[e.slot]
            r = SIZES[e.size] * min(h, w) * big / 2
            angle = 0 if e.kind == 4 else ANGLES[e.angle]
            _shape(d, e.kind, x * big, y * big, r, angle, SHADES[e.shade], width=2 * _SS)
    return np.asarray(im.resize((side, side), Image.LANCZOS), dtype=np.uint8)


def render_puzzle(p: Puzzle, side: int = SIDE) -> np.ndarray:
    return np.stack([render_panel(pan, side) for pan in p.panels])


def strip_png(images: np.ndarray) -> bytes:
    """The 16 panels side by side in one greyscale PNG: what the demo's page cuts its pictures from."""
    n, h, w = images.shape
    strip = images.transpose(1, 0, 2).reshape(h, n * w)
    buf = io.BytesIO()
    Image.fromarray(strip, "L").save(buf, "PNG", optimize=True)
    return buf.getvalue()
