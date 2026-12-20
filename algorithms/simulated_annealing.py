"""Simulated annealing with geometric cooling.

Moves: 2-opt, swap and insert (take one die out and put it somewhere else).
Accept a worse neighbour with probability exp(-delta / T).
If T0 is not given we pick it so that an average uphill move is accepted with
~80% probability at the start (sampled from random moves).
"""
from __future__ import annotations

import math
import random

from core.cost_function import CostParams, tour_cost, total_cost
from .base import SearchResult
from .naive import raster_scan


def _random_move(tour, rng):
    n = len(tour)
    i, k = sorted(rng.sample(range(n), 2))
    kind = rng.random()
    if kind < 0.5:
        return tour[:i] + tour[i:k + 1][::-1] + tour[k + 1:]
    if kind < 0.8:
        t = list(tour)
        t[i], t[k] = t[k], t[i]
        return t
    t = list(tour)
    d = t.pop(i)
    t.insert(k, d)
    return t


def auto_temperature(tour, p, start, rng, samples=200, accept=0.8):
    base = total_cost(tour, p, start)
    ups = []
    for _ in range(samples):
        c = total_cost(_random_move(tour, rng), p, start)
        if c > base:
            ups.append(c - base)
    if not ups:
        return 1.0
    return -(sum(ups) / len(ups)) / math.log(accept)


def simulated_annealing(defects, params: CostParams | None = None, start=None,
                        init_tour=None, T0: float | None = None,
                        cooling: float = 0.995, T_min: float = 1e-3,
                        iters_per_temp: int | None = None,
                        max_iters: int = 200_000, seed: int = 0) -> SearchResult:
    p = params or CostParams()
    rng = random.Random(seed)
    cur = list(init_tour) if init_tour is not None else raster_scan(defects, p, start).tour
    n = len(cur)
    if n < 3:
        return SearchResult("Simulated Annealing", cur, tour_cost(cur, p, start))

    T = T0 if T0 is not None else auto_temperature(cur, p, start, rng)
    T_start = T
    L = iters_per_temp or max(10, n)
    cur_cost = total_cost(cur, p, start)
    best, best_cost = list(cur), cur_cost
    history, best_history, temps = [cur_cost], [best_cost], [T]
    accepted_worse = 0
    it = 0
    while T > T_min and it < max_iters:
        for _ in range(L):
            it += 1
            cand = _random_move(cur, rng)
            c = total_cost(cand, p, start)
            delta = c - cur_cost
            if delta <= 0 or rng.random() < math.exp(-delta / T):
                if delta > 0:
                    accepted_worse += 1
                cur, cur_cost = cand, c
                if c < best_cost - 1e-9:
                    best, best_cost = list(cand), c
        history.append(cur_cost)
        best_history.append(best_cost)
        temps.append(T)
        T *= cooling

    return SearchResult("Simulated Annealing", best, tour_cost(best, p, start),
                        iterations=it, history=history, best_history=best_history,
                        extra={"T0": T_start, "cooling": cooling, "T_min": T_min,
                               "iters_per_temp": L, "temps": temps,
                               "accepted_worse": accepted_worse})
