from __future__ import annotations

from dataclasses import dataclass, field

from core.cost_function import CostBreakdown


@dataclass
class SearchResult:
    name: str
    tour: list               # list[Defect] in visit order
    cost: CostBreakdown
    nodes_expanded: int = 0  # A* only
    iterations: int = 0      # local search only
    history: list = field(default_factory=list)       # current cost per iteration
    best_history: list = field(default_factory=list)  # best-so-far per iteration
    extra: dict = field(default_factory=dict)
