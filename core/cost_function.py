"""Route cost: J(pi) = sum Manhattan + alpha * N_turns + beta * sum(w_i * rank_i).

Turn model
----------
The AOI stage moves along X ('H') or Y ('V'). A step between two dies that
differ in both x and y is an L-shaped move and always contains one 90 deg turn.
For an L-move we start along the axis we were already moving on, so no extra
turn is paid when entering the step. A straight step costs a turn only if its
axis differs from the previous one.
"""
from __future__ import annotations

from dataclasses import dataclass

from .wafer_model import Defect

H, V = "H", "V"


def manhattan(a: tuple[int, int], b: tuple[int, int]) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def step_cost(a, b, last_axis):
    """Distance, turns and the axis we end on for one move a -> b.

    Returns (distance, turns, new_last_axis).
    """
    dx, dy = b[0] - a[0], b[1] - a[1]
    dist = abs(dx) + abs(dy)
    if dx == 0 and dy == 0:
        return 0, 0, last_axis
    if dx != 0 and dy != 0:
        # L-move: keep going on the current axis first, then turn once
        first = last_axis if last_axis is not None else H
        end = V if first == H else H
        return dist, 1, end
    axis = H if dx != 0 else V
    turn = 1 if (last_axis is not None and last_axis != axis) else 0
    return dist, turn, axis


@dataclass
class CostParams:
    alpha: float = 2.0  # penalty per 90 deg turn
    beta: float = 0.1   # weight of priority delay


@dataclass
class CostBreakdown:
    distance: float
    turns: int
    priority_delay: float
    total_cost: float
    alpha: float
    beta: float

    def as_dict(self):
        return {
            "distance": self.distance,
            "turns": self.turns,
            "priority_delay": self.priority_delay,
            "total_cost": self.total_cost,
        }


def tour_cost(tour: list[Defect], params: CostParams | None = None,
              start: tuple[int, int] | None = None) -> CostBreakdown:
    """Full cost of visiting `tour` in order (optionally from a fixed start point)."""
    p = params or CostParams()
    dist = 0
    turns = 0 
    prio = 0.0
    last_axis = None
    prev = start
    for rank, d in enumerate(tour, start=1):
        if prev is not None:
            sd, st, last_axis = step_cost(prev, d.pos, last_axis)
            dist += sd
            turns += st
        prio += d.severity * rank
        prev = d.pos
    total = dist + p.alpha * turns + p.beta * prio
    return CostBreakdown(dist, turns, prio, total, p.alpha, p.beta)


def total_cost(tour, params=None, start=None) -> float:
    return tour_cost(tour, params, start).total_cost
