"""The structured form of a Raven matrix: panels made of components made of entities.

Both data sources (the A-I-RAVEN loader and our own generator) produce these objects, and
both models read them. Indices follow RAVEN: kind 0..4 = triangle, square, pentagon,
hexagon, circle; size 0..5 = scale 0.4..0.9; shade 0..9 = white..black; angle 0..7 =
-135..180 degrees in steps of 45 (angle is noise: no rule ever acts on it).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

KINDS = ("triangle", "square", "pentagon", "hexagon", "circle")
SIZES = (0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
SHADES = (255, 224, 196, 168, 140, 112, 84, 56, 28, 0)
ANGLES = (-135, -90, -45, 0, 45, 90, 135, 180)

# A slot is a bounding box (centre y, centre x, height, width) in panel coordinates 0..1.
Slot = tuple[float, float, float, float]


@dataclass(frozen=True)
class Entity:
    slot: int
    kind: int
    size: int
    shade: int
    angle: int = 3


@dataclass(frozen=True)
class Component:
    role: str  # shape | shapes | outer | inner | left | right | top | bottom
    slots: tuple[Slot, ...]
    entities: tuple[Entity, ...]  # sorted by slot

    @property
    def multi(self) -> bool:
        return len(self.slots) > 1


Panel = tuple[Component, ...]


@dataclass(frozen=True)
class LayoutSpec:
    name: str
    plain: str
    roles: tuple[str, ...]


LAYOUTS = {
    "center_single": LayoutSpec("center_single", "a single shape", ("shape",)),
    "distribute_four": LayoutSpec("distribute_four", "a 2x2 grid", ("shapes",)),
    "distribute_nine": LayoutSpec("distribute_nine", "a 3x3 grid", ("shapes",)),
    "left_center_single_right_center_single": LayoutSpec(
        "left_center_single_right_center_single", "left-right", ("left", "right")),
    "up_center_single_down_center_single": LayoutSpec(
        "up_center_single_down_center_single", "up-down", ("top", "bottom")),
    "in_center_single_out_center_single": LayoutSpec(
        "in_center_single_out_center_single", "a shape inside a shape", ("outer", "inner")),
    "in_distribute_four_out_center_single": LayoutSpec(
        "in_distribute_four_out_center_single", "a 2x2 grid inside a shape", ("outer", "inner")),
}

# The six layouts the demo uses (center_single is the trivial case and is left out, as in the original demo).
DEMO_LAYOUTS = (
    "in_distribute_four_out_center_single",
    "distribute_nine",
    "distribute_four",
    "in_center_single_out_center_single",
    "left_center_single_right_center_single",
    "up_center_single_down_center_single",
)


@dataclass
class Puzzle:
    id: str
    layout: str
    panels: list[Panel]  # 16 panels: 0..7 the context, 8..15 the candidates
    target: int  # index of the right candidate, 0..7
    rules: list[tuple[str, str, str]] = field(default_factory=list)  # (role, attribute, rule): ground truth, if known
    image_loader: Optional[object] = field(default=None, repr=False)  # callable -> uint8 array (16, H, W)

    def __post_init__(self) -> None:
        assert len(self.panels) == 16, f"{self.id}: expected 16 panels, got {len(self.panels)}"

    @property
    def context(self) -> list[Panel]:
        return self.panels[:8]

    @property
    def candidates(self) -> list[Panel]:
        return self.panels[8:]

    def grid(self, answer: Optional[int] = None) -> list[Panel]:
        """The 3x3 grid with the given candidate (default: the right one) in the ninth cell."""
        return self.panels[:8] + [self.panels[8 + (self.target if answer is None else answer)]]

    def images(self) -> np.ndarray:
        if self.image_loader is None:
            from .render import render_puzzle

            return render_puzzle(self)
        return self.image_loader()
