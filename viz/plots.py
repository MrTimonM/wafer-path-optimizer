"""Matplotlib plots: wafer zones + route, and convergence curves."""
from __future__ import annotations

import math

import matplotlib.pyplot as plt
from matplotlib.patches import Circle

from core.cost_function import H

ZONE_VALID = "#cfe3f5"
ZONE_KEEPOUT = "#f6c98a"
OUTSIDE_BG = "#e6e6e6"
ROUTE = "#2e8b57"


def _l_path(points):
    """Expand a die-to-die tour into the actual X/Y stage moves (L-shapes),
    using the same 'keep the current axis first' rule as the cost function."""
    if not points:
        return [], []
    xs, ys = [points[0][0]], [points[0][1]]
    last = None
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        dx, dy = x1 - x0, y1 - y0
        if dx and dy:
            first = last if last is not None else H
            if first == H:
                xs += [x1, x1]; ys += [y0, y1]; last = "V"
            else:
                xs += [x0, x1]; ys += [y1, y1]; last = H
        else:
            xs.append(x1); ys.append(y1)
            if dx:
                last = H
            elif dy:
                last = "V"
    return xs, ys


def plot_wafer(wafer, tour=None, excluded=None, ax=None, title=None,
               show_grid_dies=True, annotate=True):
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 6))
    n = wafer.grid_size
    ax.set_facecolor(OUTSIDE_BG)
    ax.add_patch(Circle((wafer.cx, wafer.cy), wafer.R, color=ZONE_KEEPOUT, zorder=0))
    ax.add_patch(Circle((wafer.cx, wafer.cy), wafer.inner_radius, color=ZONE_VALID, zorder=1))
    ax.add_patch(Circle((wafer.cx, wafer.cy), wafer.R, fill=False, color="#333", lw=1.2, zorder=2))

    if show_grid_dies and n <= 40:
        gx = [x for x in range(n) for _ in range(n)]
        gy = [y for _ in range(n) for y in range(n)]
        ax.scatter(gx, gy, s=4, c="#999", zorder=2)

    if excluded:
        ex = [d for d, _ in excluded]
        ax.scatter([d.x for d in ex], [d.y for d in ex], marker="x", s=70,
                   c="#d62728", linewidths=2, zorder=5, label="Excluded (keep-out / outside)")

    if tour:
        pts = [d.pos for d in tour]
        lx, ly = _l_path(pts)
        ax.plot(lx, ly, c=ROUTE, lw=1.8, zorder=3)
        sev = [d.severity for d in tour]
        sc = ax.scatter([p[0] for p in pts], [p[1] for p in pts], c=sev, cmap="Reds",
                        vmin=0, vmax=10, s=70, edgecolors="#222", zorder=4)
        ax.scatter([pts[0][0]], [pts[0][1]], marker="*", s=220, c="gold",
                   edgecolors="#222", zorder=6, label="Start")
        if annotate and len(pts) <= 30:
            for i, (x, y) in enumerate(pts, start=1):
                ax.annotate(str(i), (x, y), textcoords="offset points", xytext=(5, 5),
                            fontsize=8, zorder=7)
        plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.04, label="severity")

    pad = 0.8
    ax.set_xlim(-pad, n - 1 + pad)
    ax.set_ylim(-pad, n - 1 + pad)
    ax.set_aspect("equal")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    if title:
        ax.set_title(title, fontsize=10)
    if excluded or tour:
        ax.legend(loc="upper right", fontsize=7)
    return ax


def plot_routes_grid(wafer, results: dict, excluded=None):
    names = list(results)
    cols = min(3, len(names)) or 1
    rows = math.ceil(len(names) / cols) or 1
    fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 5 * rows), squeeze=False)
    for ax, name in zip(axes.flat, names):
        r = results[name]
        plot_wafer(wafer, r.tour, excluded, ax=ax,
                   title=f"{name}\nJ={r.cost.total_cost:.1f}  dist={r.cost.distance}  "
                         f"turns={r.cost.turns}")
    for ax in list(axes.flat)[len(names):]:
        ax.axis("off")
    fig.tight_layout()
    return fig


def plot_convergence(results: dict):
    fig, ax = plt.subplots(figsize=(8, 4))
    drew = False
    for name, r in results.items():
        if r.best_history:
            ax.plot(r.best_history, label=f"{name} (best)")
            drew = True
        if r.history and name == "Simulated Annealing":
            ax.plot(r.history, alpha=0.35, label=f"{name} (current)")
    if not drew:
        ax.text(0.5, 0.5, "no local search run", ha="center", transform=ax.transAxes)
    ax.set_xlabel("iteration (HC: improving step, SA: temperature step)")
    ax.set_ylabel("total cost J")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    return fig
