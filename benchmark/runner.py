"""Standalone benchmark runner: every algorithm on the same input.

    python -m benchmark.runner --case case1
    python -m benchmark.runner --case synthetic --grid 20 --defects 30 --seed 1
    python -m benchmark.runner --case wm811k --pattern Edge-Ring

(Warm-start / pipeline mode is planned for the later milestone.)
"""
from __future__ import annotations

import argparse

from core import CostParams
from core import dataset_loader as dl
from algorithms import (input_order, raster_scan, a_star, hill_climbing,
                        simulated_annealing, A_STAR_MAX)
from .metrics import measure, add_improvement

BASELINE = "Naive (raster)"


def load_case(case="case1", grid=20, defects=30, seed=0, pattern="Center", margin=1.0):
    if case == "case1":
        return dl.load_case1()
    if case == "synthetic":
        return dl.synthetic_case(grid, defects, margin=margin, seed=seed)
    if case == "wm811k":
        return dl.defects_from_wafer_map(dl.wm811k_style_sample(pattern, seed=seed),
                                         margin=margin)
    raise ValueError(f"unknown case {case}")


def run_all(wafer, defects, params: CostParams, seed=0, algorithms=None,
            hc_restarts=3, sa_kwargs=None):
    """Filter defects with the wafer model, then run the chosen algorithms.

    Returns (valid_defects, excluded, {name: SearchResult}, [RunMetrics]).
    """
    algorithms = algorithms or ["naive", "raster", "astar", "hc", "sa"]
    valid, excluded = wafer.filter_defects(defects)
    results, metrics = {}, []

    jobs = []
    if "naive" in algorithms:
        jobs.append((input_order, (valid, params), {}))
    if "raster" in algorithms:
        jobs.append((raster_scan, (valid, params), {}))
    if "astar" in algorithms and len(valid) <= A_STAR_MAX:
        jobs.append((a_star, (valid, params), {}))
    if "hc" in algorithms:
        jobs.append((hill_climbing, (valid, params), {"restarts": hc_restarts, "seed": seed}))
    if "sa" in algorithms:
        jobs.append((simulated_annealing, (valid, params), {"seed": seed, **(sa_kwargs or {})}))

    for fn, args, kw in jobs:
        res, m = measure(fn, *args, **kw)
        results[res.name] = res
        metrics.append(m)
    add_improvement(metrics, BASELINE)
    return valid, excluded, results, metrics


def main():
    ap = argparse.ArgumentParser(description="Wafer path optimizer benchmark")
    ap.add_argument("--case", default="case1", choices=["case1", "synthetic", "wm811k"])
    ap.add_argument("--grid", type=int, default=20)
    ap.add_argument("--defects", type=int, default=30)
    ap.add_argument("--pattern", default="Center")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--alpha", type=float, default=2.0)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--margin", type=float, default=1.0)
    ap.add_argument("--plot", action="store_true", help="save route + convergence plots")
    a = ap.parse_args()

    wafer, defects = load_case(a.case, a.grid, a.defects, a.seed, a.pattern, a.margin)
    valid, excluded, results, metrics = run_all(
        wafer, defects, CostParams(a.alpha, a.beta), seed=a.seed)

    print(f"case={a.case}  grid={wafer.grid_size}  defects={len(defects)}  "
          f"inspectable={len(valid)}  excluded={len(excluded)}")
    if len(valid) > A_STAR_MAX:
        print(f"(A* skipped: more than {A_STAR_MAX} defects)")
    rows = [m.as_row() for m in metrics]
    cols = ["Algorithm", "Total cost", "Distance", "Turns", "Priority delay",
            "Time (ms)", "Nodes expanded", "Iterations", "Improvement vs baseline (%)"]
    widths = [max(len(c), *(len(str(r[c])) for r in rows)) for c in cols]
    print("  ".join(c.ljust(w) for c, w in zip(cols, widths)))
    for r in rows:
        print("  ".join(str(r[c]).ljust(w) for c, w in zip(cols, widths)))

    if a.plot:
        import matplotlib
        matplotlib.use("Agg")
        from viz.plots import plot_routes_grid, plot_convergence
        f1 = plot_routes_grid(wafer, results, excluded)
        f1.savefig(f"routes_{a.case}.png", dpi=130, bbox_inches="tight")
        f2 = plot_convergence(results)
        f2.savefig(f"convergence_{a.case}.png", dpi=130, bbox_inches="tight")
        print(f"saved routes_{a.case}.png and convergence_{a.case}.png")


if __name__ == "__main__":
    main()
