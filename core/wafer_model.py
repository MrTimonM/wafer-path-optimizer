"""Wafer geometry: 2D die grid, circular boundary and edge keep-out zone.

Zones (r = distance of a die from the wafer centre):
    valid    : r <= R - margin
    keepout  : R - margin < r <= R
    outside  : r > R
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

VALID = "valid"
KEEPOUT = "keepout"
OUTSIDE = "outside"


@dataclass(frozen=True)
class Defect:
    x: int
    y: int
    severity: float = 1.0  # w_i in [1, 10]

    @property
    def pos(self) -> tuple[int, int]:
        return (self.x, self.y)


@dataclass
class WaferModel:
    grid_size: int = 10
    margin: float = 1.0
    radius: float | None = None
    center: tuple[float, float] | None = None
    _r: float = field(init=False, repr=False)
    _c: tuple[float, float] = field(init=False, repr=False)

    def __post_init__(self):
        half = (self.grid_size - 1) / 2
        self._c = self.center if self.center is not None else (half, half)
        self._r = self.radius if self.radius is not None else half
        if self.margin < 0 or self.margin > self._r:
            raise ValueError("margin must be between 0 and the wafer radius")

    @property
    def R(self) -> float:
        return self._r

    @property
    def cx(self) -> float:
        return self._c[0]

    @property
    def cy(self) -> float:
        return self._c[1]

    @property
    def inner_radius(self) -> float:
        return self._r - self.margin

    def distance(self, x: float, y: float) -> float:
        return math.hypot(x - self.cx, y - self.cy)

    def zone(self, x: float, y: float) -> str:
        r = self.distance(x, y)
        # small epsilon so points exactly on a boundary land on the inside
        if r <= self.inner_radius + 1e-9:
            return VALID
        if r <= self._r + 1e-9:
            return KEEPOUT
        return OUTSIDE

    def is_valid(self, x: float, y: float) -> bool:
        return self.zone(x, y) == VALID

    def in_grid(self, x: int, y: int) -> bool:
        return 0 <= x < self.grid_size and 0 <= y < self.grid_size

    def grid_zones(self) -> dict[tuple[int, int], str]:
        """Zone label for every die on the grid."""
        return {(x, y): self.zone(x, y)
                for x in range(self.grid_size) for y in range(self.grid_size)}

    def valid_dies(self) -> list[tuple[int, int]]:
        return [p for p, z in self.grid_zones().items() if z == VALID]

    def filter_defects(self, defects: list[Defect]):
        """Split defects into (inspectable, excluded). Excluded keeps the zone name."""
        keep, dropped = [], []
        for d in defects:
            z = self.zone(d.x, d.y) if self.in_grid(d.x, d.y) else OUTSIDE
            if z == VALID:
                keep.append(d)
            else:
                dropped.append((d, z))
        return keep, dropped
