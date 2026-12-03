"""Loader for RAVEN-format datasets on disk: RAVEN, I-RAVEN and A-I-RAVEN (attributeless I-RAVEN).

Each puzzle is a pair of files, ``RAVEN_<n>_<split>.npz`` (16 rendered panels) and
``RAVEN_<n>_<split>.xml`` (the scene graph and the rules). We read the structure from the
XML and only open the npz when someone asks for the pictures.

A-I-RAVEN is at https://huggingface.co/datasets/mikmal/attributeless-i-raven (CC licence;
Małkiński and Mańdziuk, IJCAI 2025). Download one of the archives, e.g.
``I-RAVEN-attributeless-type.tar.gz``, and point ``root`` at the extracted directory.
"""

from __future__ import annotations

import ast
import functools
import os
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Iterator, Optional

import numpy as np

from ..model import LAYOUTS, Component, Entity, Puzzle

_HEAVY = re.compile(r' (?:mask|real_bbox)="[^"]*"')
_NAME = re.compile(r"RAVEN_(\d+)_(train|val|test)\.xml$")


def _slot(box) -> tuple[float, float, float, float]:
    if isinstance(box, str):
        box = ast.literal_eval(box)
    return tuple(round(float(v), 4) for v in box)  # type: ignore[return-value]


def parse_xml(text: str, layout: str, pid: str, npz: Optional[str] = None) -> Puzzle:
    root = ET.fromstring(_HEAVY.sub("", text))
    roles = LAYOUTS[layout].roles
    panels = []
    for p in root.find("Panels"):
        comps = []
        for i, c in enumerate(p.iter("Component")):
            lay = c.find("Layout")
            slots = tuple(_slot(s) for s in ast.literal_eval(lay.get("Position")))
            ents = []
            for e in lay.iter("Entity"):
                ents.append(Entity(
                    slot=slots.index(_slot(e.get("bbox"))),
                    kind=int(e.get("Type")) - 1,  # RAVEN's type 0 is "none"; shapes start at 1
                    size=int(e.get("Size")),
                    shade=int(e.get("Color")),
                    angle=int(e.get("Angle")),
                ))
            comps.append(Component(roles[i], slots, tuple(sorted(ents, key=lambda e: e.slot))))
        panels.append(tuple(comps))
    rules = []
    for g in root.find("Rules"):
        role = roles[int(g.get("id"))]
        for r in g:
            rules.append((role, r.get("attr"), r.get("name")))
    target = int(np.load(npz)["target"]) if npz else -1
    loader = functools.partial(_images, npz) if npz else None
    return Puzzle(id=pid, layout=layout, panels=panels, target=target, rules=rules, image_loader=loader)


def _images(npz: str) -> np.ndarray:
    return np.load(npz)["image"]


class RavenDir:
    """A directory of RAVEN-format puzzles, one subdirectory per layout.

    Puzzle ids are ``<layout>/<n>/<split>``, the same ids the demo's API uses.
    """

    def __init__(self, root: str | os.PathLike):
        self.root = Path(root)
        if not self.root.is_dir():
            raise FileNotFoundError(f"no such dataset directory: {self.root}")
        self._index: dict[tuple[str, str], list[int]] = {}

    def layouts(self) -> list[str]:
        return sorted(d.name for d in self.root.iterdir() if d.is_dir() and d.name in LAYOUTS)

    def ids(self, layout: str, split: str) -> list[int]:
        key = (layout, split)
        if key not in self._index:
            nums = []
            for name in os.listdir(self.root / layout):
                m = _NAME.match(name)
                if m and m.group(2) == split:
                    nums.append(int(m.group(1)))
            self._index[key] = sorted(nums)
        return self._index[key]

    def load(self, pid: str) -> Puzzle:
        layout, n, split = pid.split("/")
        if layout not in LAYOUTS or split not in ("train", "val", "test") or not n.isdigit():
            raise KeyError(pid)
        base = self.root / layout / f"RAVEN_{int(n)}_{split}"
        text = base.with_suffix(".xml").read_text()
        return parse_xml(text, layout, pid, str(base.with_suffix(".npz")))

    def sample(self, layout: str, split: str, k: int, rng: np.random.Generator) -> list[Puzzle]:
        nums = self.ids(layout, split)
        pick = rng.choice(len(nums), size=min(k, len(nums)), replace=False)
        return [self.load(f"{layout}/{nums[i]}/{split}") for i in sorted(pick)]

    def iter(self, layout: str, split: str, limit: Optional[int] = None) -> Iterator[Puzzle]:
        for n in self.ids(layout, split)[:limit]:
            yield self.load(f"{layout}/{n}/{split}")
