"""Measure one algorithm run: wall time, peak memory, cost and search stats."""
from __future__ import annotations

import time
import tracemalloc
from dataclasses import dataclass


@dataclass
class RunMetrics:
    algorithm: str
    time_ms: float
    peak_memory_kb: float
    distance: float
    turns: int
    priority_delay: float
    total_cost: float
    nodes_expanded: int
    iterations: int
    improvement_pct: float | None = None  # vs the baseline

    def as_row(self):
        return {
            "Algorithm": self.algorithm,
            "Total cost": round(self.total_cost, 2),
            "Distance": self.distance,
            "Turns": self.turns,
            "Priority delay": round(self.priority_delay, 2),
            "Time (ms)": round(self.time_ms, 2),
            "Peak mem (KB)": round(self.peak_memory_kb, 1),
            "Nodes expanded": self.nodes_expanded,
            "Iterations": self.iterations,
            "Improvement vs baseline (%)": (None if self.improvement_pct is None
                                            else round(self.improvement_pct, 1)),
        }


def measure(fn, *args, **kwargs):
    """Run fn and return (SearchResult, RunMetrics)."""
    tracemalloc.start()
    t0 = time.perf_counter()
    try:
        res = fn(*args, **kwargs)
        elapsed = (time.perf_counter() - t0) * 1000
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    c = res.cost
    m = RunMetrics(res.name, elapsed, peak / 1024, c.distance, c.turns,
                   c.priority_delay, c.total_cost, res.nodes_expanded, res.iterations)
    return res, m


def add_improvement(metrics: list[RunMetrics], baseline_name: str):
    base = next((m for m in metrics if m.algorithm == baseline_name), None)
    if base is None or base.total_cost == 0:
        return metrics
    for m in metrics:
        m.improvement_pct = 100 * (base.total_cost - m.total_cost) / base.total_cost
    return metrics
