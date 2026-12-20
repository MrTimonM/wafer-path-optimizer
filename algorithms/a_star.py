"""A* over states (current_die, last_axis, visited_mask).

g = distance + alpha*turns + beta*sum(w_i * rank_i) so far.
h = (max Manhattan distance from current to any unvisited die)
    + beta * (smallest possible priority delay of the unvisited dies,
              i.e. heaviest dies get the earliest remaining ranks).
Both parts never overestimate, so the route found is optimal.

The state space is n * 2 * 2^n, so this is meant for small cases (Case 1).
"""
from __future__ import annotations

import heapq
import itertools

from core.cost_function import CostParams, step_cost, manhattan, tour_cost
from .base import SearchResult

MAX_DEFECTS = 14


def _heuristic(cur_pos, visited_mask, defects, rank_next, beta):
    remaining = [d for i, d in enumerate(defects) if not visited_mask & (1 << i)]
    if not remaining:
        return 0.0
    h_dist = max(manhattan(cur_pos, d.pos) for d in remaining) if cur_pos else 0
    weights = sorted((d.severity for d in remaining), reverse=True)
    h_prio = sum(w * r for w, r in zip(weights, itertools.count(rank_next)))
    return h_dist + beta * h_prio


def a_star(defects, params: CostParams | None = None, start=None,
           max_expansions: int = 2_000_000) -> SearchResult:
    p = params or CostParams()
    n = len(defects)
    if n == 0:
        return SearchResult("A*", [], tour_cost([], p, start))
    if n > MAX_DEFECTS:
        raise ValueError(f"A* is limited to {MAX_DEFECTS} defects (got {n}); "
                         "use hill climbing or simulated annealing")

    full = (1 << n) - 1
    tie = itertools.count()
    # state: (cur index or -1, last_axis, mask)
    start_state = (-1, None, 0)
    best_g = {start_state: 0.0}
    parent = {start_state: None}
    h0 = _heuristic(start, 0, defects, 1, p.beta)
    frontier = [(h0, next(tie), 0.0, start_state)]
    expanded = 0

    while frontier:
        f, _, g, state = heapq.heappop(frontier)
        if g > best_g.get(state, float("inf")) + 1e-12:
            continue  # stale entry
        cur, last_axis, mask = state
        if mask == full:
            # rebuild path
            order = []
            s = state
            while s is not None and s[0] != -1:
                order.append(s[0])
                s = parent[s]
            tour = [defects[i] for i in reversed(order)]
            return SearchResult("A*", tour, tour_cost(tour, p, start),
                                nodes_expanded=expanded)
        expanded += 1
        if expanded > max_expansions:
            break
        cur_pos = defects[cur].pos if cur >= 0 else start
        rank = bin(mask).count("1") + 1
        for j in range(n):
            if mask & (1 << j):
                continue
            d = defects[j]
            if cur_pos is None:
                dist, turns, axis = 0, 0, None 
            else:
                dist, turns, axis = step_cost(cur_pos, d.pos, last_axis)
            g2 = g + dist + p.alpha * turns + p.beta * d.severity * rank
            nxt = (j, axis, mask | (1 << j))
            if g2 < best_g.get(nxt, float("inf")) - 1e-12:
                best_g[nxt] = g2
                parent[nxt] = state
                h = _heuristic(d.pos, nxt[2], defects, rank + 1, p.beta)
                heapq.heappush(frontier, (g2 + h, next(tie), g2, nxt))

    raise RuntimeError("A* stopped before finding a full tour (expansion limit)")
