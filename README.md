# Semiconductor Wafer Inspection Path Optimizer

CSE 3812 AI Lab project. Finds a good order to visit the defective dies on a
wafer with an AOI camera. It skips dies in the edge keep-out ring and tries to
cut travel distance, 90° stage turns and the delay before critical defects are
checked.

```
J(π) = Σ Manhattan(v_k, v_k+1) + α · N_turns(π) + β · Σ w_i · rank_π(v_i)
```

## Setup

```bash
pip install -r requirements.txt
```

## Run

```bash
# dashboard
streamlit run dashboard/app.py

# command-line benchmark
python -m benchmark.runner --case case1
python -m benchmark.runner --case synthetic --grid 20 --defects 30 --seed 1 --plot
python -m benchmark.runner --case wm811k --pattern Edge-Ring

# tests
python -m pytest -q
```

## Layout

| Path | What it does |
|------|--------------|
| `core/wafer_model.py` | Die grid, circular boundary, keep-out zone, defect filtering |
| `core/cost_function.py` | Manhattan distance, 90° turn count, priority delay, total cost |
| `core/dataset_loader.py` | Case 1, random synthetic cases, WM-811K maps (real pickle or generated pattern), CSV |
| `algorithms/naive.py` | Baselines: input order and raster scan |
| `algorithms/a_star.py` | Exact A* over (die, last axis, visited mask), small cases only |
| `algorithms/hill_climbing.py` | 2-opt + swap best-improvement with random restarts |
| `algorithms/simulated_annealing.py` | 2-opt/swap/insert moves, geometric cooling, auto T0 |
| `benchmark/metrics.py` | Time, peak memory, cost breakdown, nodes expanded, iterations |
| `benchmark/runner.py` | Runs every algorithm on the same input (standalone mode) |
| `viz/plots.py` | Wafer/route plots and convergence curves |
| `dashboard/app.py` | Streamlit dashboard |
| `tests/` | Unit tests for boundary, keep-out, cost and algorithms |

## Modelling notes

- **Turns:** a step that changes both x and y is an L-shaped move with one turn.
  The stage keeps going on its current axis first, so it doesn't pay an extra turn
  at the start of the step.
- **A\* heuristic:** the farthest unvisited die (Manhattan) plus the smallest possible
  priority delay of the remaining dies (heaviest first). Neither part overestimates,
  so A\* is optimal. The state space grows as 2ⁿ, so A\* only runs with 14 or fewer defects.
- **WM-811K severity:** the dataset has no severity. We estimate it from how many of a
  defect's 8 neighbours are also defective (1–10). The real `LSWMD.pkl` can be loaded
  with `dataset_loader.load_wm811k(path, index)`. Without it, `wm811k_style_sample()`
  generates maps in the same 0/1/2 encoding.

## Milestone status (50%)

- [x] Core: wafer model, cost function, dataset loader
- [x] A\*, Hill Climbing, Simulated Annealing (cooling tuned, auto T0)
- [x] Benchmark metrics + standalone runner
- [x] Unit tests
- [x] Streamlit dashboard
- [ ] Warm-start / pipeline mode (HC → SA)
- [ ] α/β tuning study and final report
- [ ] Interactive web visualisation polish
