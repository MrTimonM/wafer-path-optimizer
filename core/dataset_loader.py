"""Load defect points (x, y, severity) from the test cases or WM-811K style maps.

WM-811K (LSWMD.pkl) stores every wafer as a 2D array:
    0 = outside the wafer, 1 = normal die, 2 = defective die.
The dataset has no severity, so we estimate it from how clustered a defect is
(more defective neighbours -> higher severity). This is our own assumption.
"""
from __future__ import annotations

import csv
import random
from pathlib import Path

import numpy as np

from .wafer_model import Defect, WaferModel

# ---------------------------------------------------------------- Case 1
# 10x10 grid from the 30% guide. (1,3) and (8,7) fall in the keep-out ring.
CASE1 = [
    (2, 5, 8), (3, 2, 5), (5, 3, 9), (6, 5, 3), (7, 4, 6),
    (1, 3, 7), (8, 7, 4), (4, 6, 2), (5, 6, 10), (3, 4, 1),
]


def load_case1() -> tuple[WaferModel, list[Defect]]:
    wafer = WaferModel(grid_size=10, margin=1.0)
    return wafer, [Defect(x, y, float(s)) for x, y, s in CASE1]


def synthetic_case(grid_size: int = 20, n_defects: int = 30, margin: float = 1.0,
                   seed: int = 0, include_edge: bool = True):
    """Random defects on a circular wafer. Some can land in the keep-out ring
    when include_edge is True so the filter has something to do."""
    rng = random.Random(seed)
    wafer = WaferModel(grid_size=grid_size, margin=margin)
    pool = [p for p, z in wafer.grid_zones().items()
            if z == "valid" or (include_edge and z == "keepout")]
    n = min(n_defects, len(pool))
    picks = rng.sample(pool, n)
    defects = [Defect(x, y, float(rng.randint(1, 10))) for x, y in picks]
    return wafer, defects


# ---------------------------------------------------------------- WM-811K
def defects_from_wafer_map(wafer_map, margin: float = 1.0):
    """Turn a WM-811K style map (0/1/2) into a WaferModel and defect list."""
    arr = np.asarray(wafer_map)
    if arr.ndim != 2:
        raise ValueError("wafer map must be 2D")
    h, w = arr.shape
    size = max(h, w)
    wafer = WaferModel(grid_size=size, margin=margin,
                       center=((w - 1) / 2, (h - 1) / 2),
                       radius=min(h, w) / 2 - 0.5)
    defects = []
    ys, xs = np.nonzero(arr == 2)
    for y, x in zip(ys, xs):
        y0, y1 = max(0, y - 1), min(h, y + 2)
        x0, x1 = max(0, x - 1), min(w, x + 2)
        neighbours = int((arr[y0:y1, x0:x1] == 2).sum()) - 1  # 0..8
        severity = 1 + round(9 * neighbours / 8)
        defects.append(Defect(int(x), int(y), float(severity)))
    return wafer, defects


def wm811k_style_sample(pattern: str = "Center", size: int = 26, seed: int = 0):
    """Small generated map in WM-811K encoding, for when the real pickle is not
    available. Patterns: Center, Edge-Ring, Scratch, Donut, Random."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size]
    c = (size - 1) / 2
    r = np.hypot(xx - c, yy - c)
    R = size / 2 - 0.5
    arr = np.where(r <= R, 1, 0)
    if pattern == "Center":
        mask = r < R * 0.3
        p = 0.6
    elif pattern == "Edge-Ring":
        mask = (r > R * 0.8) & (r <= R)
        p = 0.5
    elif pattern == "Donut":
        mask = (r > R * 0.35) & (r < R * 0.6)
        p = 0.5
    elif pattern == "Scratch":
        mask = (np.abs((yy - c) - 0.7 * (xx - c)) < 0.8) & (r < R * 0.85)
        p = 0.9
    else:  # Random
        mask = r <= R
        p = 0.06
    hits = (rng.random(arr.shape) < p) & mask & (arr == 1)
    arr[hits] = 2
    return arr


def load_wm811k(pkl_path: str | Path, index: int = 0, margin: float = 1.0):
    """Read one wafer from the real LSWMD.pkl (needs pandas)."""
    import pandas as pd
    df = pd.read_pickle(pkl_path)
    return defects_from_wafer_map(df.iloc[index]["waferMap"], margin=margin)


# ---------------------------------------------------------------- CSV
def load_csv(path_or_file, grid_size: int, margin: float = 1.0):
    """CSV with columns x,y,severity (severity optional, default 1)."""
    if isinstance(path_or_file, (str, Path)):
        fh = open(path_or_file, newline="", encoding="utf-8")
    else:
        fh = path_or_file
    try:
        rows = list(csv.DictReader(fh))
    finally:
        if isinstance(path_or_file, (str, Path)):
            fh.close()
    defects = [Defect(int(r["x"]), int(r["y"]), float(r.get("severity") or 1))
               for r in rows]
    return WaferModel(grid_size=grid_size, margin=margin), defects
