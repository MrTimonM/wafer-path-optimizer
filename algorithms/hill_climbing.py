"""Hill climbing with 2-opt (segment reversal) and swap moves.

Best-improvement: every round we look at all 2-opt and swap neighbours and
take the best one. Stops at a local optimum. Optional random restarts.
"""
from __future__ import annotations

import random

from core.cost_function import CostParams, tour_cost, total_cost
from .base import SearchResult
from .naive import raster_scan


def two_opt(tour, i, k):
    return tour[:i] + tour[i:k + 1][::-1] + tour[k + 1:]


def swap(tour, i, k):
    t = list(tour)
    t[i], t[k] = t[k], t[i]
    return t


def neighbours(tour):
    n = len(tour)
    for i in range(n - 1):
        for k in range(i + 1, n):
            yield "2opt", two_opt(tour, i, k)
            if k > i + 1:  # swap of adjacent = 2-opt of length 2
                yield "swap", swap(tour, i, k)


def _climb(tour, p, start, max_iters):
    cur = list(tour)
    cur_cost = total_cost(cur, p, start)
    history = [cur_cost]
    it = 0
    while it < max_iters:
        it += 1
        best_nb, best_c = None, cur_cost
        for _, nb in neighbours(cur):
            c = total_cost(nb, p, start)
            if c < best_c - 1e-9:
                best_nb, best_c = nb, c
        if best_nb is None:
            break
        cur, cur_cost = best_nb, best_c
        history.append(cur_cost)
    return cur, cur_cost, history, it


def hill_climbing(defects, params: CostParams | None = None, start=None,
                  init_tour=None, restarts: int = 0, max_iters: int = 1000,
                  seed: int = 0) -> SearchResult:
    p = params or CostParams()
    rng = random.Random(seed)
    first = list(init_tour) if init_tour is not None else raster_scan(defects, p, start).tour
    best, best_cost, history, iters = _climb(first, p, start, max_iters)
    best_history = list(history)
    for _ in range(restarts):
        t = list(defects)
        rng.shuffle(t)
        tour, c, h, k = _climb(t, p, start, max_iters)
        iters += k
        history.extend(h)
        for v in h:
            best_history.append(min(best_history[-1], v))
        if c < best_cost:
            best, best_cost = tour, c
    return SearchResult("Hill Climbing", best, tour_cost(best, p, start),
                        iterations=iters, history=history, best_history=best_history,
                        extra={"restarts": restarts})
