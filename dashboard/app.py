"""Streamlit dashboard for the wafer inspection path optimizer.
hello world
Run from the project folder:
    streamlit run dashboard/app.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import io

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from core import CostParams, VALID, KEEPOUT, OUTSIDE
from core import dataset_loader as dl
from algorithms import A_STAR_MAX
from benchmark.runner import run_all, BASELINE
from viz.plots import plot_wafer, plot_convergence

st.set_page_config(page_title="Wafer Inspection Path Optimizer", layout="wide")
st.title("Semiconductor Wafer Inspection Path Optimizer")
st.caption("CSE 3812 · AI Lab · 50% milestone dashboard — A*, Hill Climbing, "
           "Simulated Annealing vs naive routes")

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("1. Dataset")
    case = st.selectbox("Case", ["Case 1 (10×10 guide example)", "Synthetic random",
                                 "WM-811K style pattern", "Upload CSV (x,y,severity)"])
    margin = st.slider("Edge keep-out margin", 0.0, 3.0, 1.0, 0.5)
    seed = st.number_input("Random seed", 0, 9999, 0)
    grid, n_def, pattern, upload = 20, 30, "Center", None
    if case == "Synthetic random":
        grid = st.slider("Grid size", 8, 40, 20)
        n_def = st.slider("Number of defects", 4, 60, 25)
    elif case == "WM-811K style pattern":
        pattern = st.selectbox("Pattern", ["Center", "Edge-Ring", "Scratch", "Donut", "Random"])
        grid = st.slider("Map size", 16, 40, 26)
    elif case.startswith("Upload"):
        grid = st.slider("Grid size", 8, 60, 20)
        upload = st.file_uploader("CSV file", type="csv")

    st.header("2. Cost function")
    alpha = st.slider("α  (turn penalty)", 0.0, 10.0, 2.0, 0.5)
    beta = st.slider("β  (priority delay weight)", 0.0, 1.0, 0.1, 0.05)

    st.header("3. Algorithms")
    algos = {
        "naive": st.checkbox("Naive (input order)", True),
        "raster": st.checkbox("Naive (raster)", True),
        "astar": st.checkbox(f"A* (≤ {A_STAR_MAX} defects)", True),
        "hc": st.checkbox("Hill Climbing (2-opt / swap)", True),
        "sa": st.checkbox("Simulated Annealing", True),
    }
    with st.expander("Hill climbing / SA settings"):
        hc_restarts = st.slider("HC random restarts", 0, 10, 3)
        auto_t0 = st.checkbox("Auto T0", True)
        t0 = None if auto_t0 else st.number_input("T0", 0.1, 1000.0, 20.0)
        cooling = st.slider("Cooling rate", 0.90, 0.999, 0.995, 0.001, format="%.3f")
        t_min = st.select_slider("T_min", [1e-4, 1e-3, 1e-2, 1e-1], value=1e-3)

    run = st.button("Run optimizer", type="primary", width="stretch")


# ------------------------------------------------------------------ data
def load():
    if case.startswith("Case 1"):
        w, d = dl.load_case1()
        if margin != 1.0:
            from core import WaferModel
            w = WaferModel(grid_size=10, margin=margin)
        return w, d
    if case == "Synthetic random":
        return dl.synthetic_case(grid, n_def, margin=margin, seed=int(seed))
    if case == "WM-811K style pattern":
        return dl.defects_from_wafer_map(dl.wm811k_style_sample(pattern, grid, int(seed)),
                                         margin=margin)
    if upload is None:
        return None, None
    return dl.load_csv(io.StringIO(upload.getvalue().decode("utf-8")), grid, margin)


try:
    wafer, defects = load()
except Exception as e:  # bad CSV etc.
    st.error(f"Could not load data: {e}")
    st.stop()

if wafer is None:
    st.info("Upload a CSV with columns x, y, severity to start.")
    st.stop()

valid, excluded = wafer.filter_defects(defects)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Grid", f"{wafer.grid_size}×{wafer.grid_size}")
c2.metric("Defects loaded", len(defects))
c3.metric("Inspectable", len(valid))
c4.metric("Excluded (keep-out/outside)", len(excluded))

if len(valid) > A_STAR_MAX and algos["astar"]:
    st.warning(f"{len(valid)} inspectable defects — A* will be skipped "
               f"(its state space grows as 2ⁿ, limit is {A_STAR_MAX}).")

# ------------------------------------------------------------------ run
key = (case, margin, seed, grid, n_def, pattern, alpha, beta, tuple(algos.items()),
       hc_restarts, t0, cooling, t_min, upload.name if upload else None)
if run:
    chosen = [k for k, v in algos.items() if v]
    with st.spinner("Searching for the best inspection route..."):
        out = run_all(wafer, defects, CostParams(alpha, beta), seed=int(seed),
                      algorithms=chosen, hc_restarts=hc_restarts,
                      sa_kwargs={"T0": t0, "cooling": cooling, "T_min": t_min})
    st.session_state["out"] = out
    st.session_state["key"] = key

tab_wafer, tab_routes, tab_cmp, tab_conv = st.tabs(
    ["Wafer & defects", "Routes", "Comparison", "Convergence"])

with tab_wafer:
    left, right = st.columns([3, 2])
    with left:
        fig, ax = plt.subplots(figsize=(6, 6))
        plot_wafer(wafer, None, excluded, ax=ax, title="Wafer zones and excluded defects")
        ax.scatter([d.x for d in valid], [d.y for d in valid], c=[d.severity for d in valid],
                   cmap="Reds", vmin=0, vmax=10, s=70, edgecolors="#222", zorder=4)
        st.pyplot(fig)
        plt.close(fig)
    with right:
        st.markdown(f"""
**Zone rule** (centre = ({wafer.cx:.1f}, {wafer.cy:.1f}))

- Valid: r ≤ {wafer.inner_radius:.2f}
- Keep-out ring: {wafer.inner_radius:.2f} < r ≤ {wafer.R:.2f}
- Outside: r > {wafer.R:.2f}
""")
        rows = [{"x": d.x, "y": d.y, "severity": d.severity,
                 "r": round(wafer.distance(d.x, d.y), 2), "zone": VALID} for d in valid]
        rows += [{"x": d.x, "y": d.y, "severity": d.severity,
                  "r": round(wafer.distance(d.x, d.y), 2), "zone": z} for d, z in excluded]
        st.dataframe(pd.DataFrame(rows).sort_values("r"), hide_index=True,
                     width="stretch", height=380)

out = st.session_state.get("out")
stale = out is not None and st.session_state.get("key") != key

for tab in (tab_routes, tab_cmp, tab_conv):
    with tab:
        if out is None:
            st.info("Pick your settings in the sidebar and press **Run optimizer**.")
        elif stale:
            st.warning("Settings changed since the last run — press **Run optimizer** again.")

if out is not None and not stale:
    _, ex, results, metrics = out

    with tab_routes:
        names = list(results)
        cols = st.columns(min(3, len(names)))
        for i, name in enumerate(names):
            r = results[name]
            with cols[i % len(cols)]:
                fig, ax = plt.subplots(figsize=(5, 5))
                plot_wafer(wafer, r.tour, ex, ax=ax, title=name)
                st.pyplot(fig)
                plt.close(fig)
                b = r.cost
                st.caption(f"J = {b.total_cost:.2f} · distance {b.distance} · "
                           f"turns {b.turns} · priority delay {b.priority_delay:.0f}")

    with tab_cmp:
        df = pd.DataFrame([m.as_row() for m in metrics])
        best = df.loc[df["Total cost"].idxmin()]
        st.success(f"Best route: **{best['Algorithm']}** with J = {best['Total cost']} "
                   f"({best['Improvement vs baseline (%)']}% better than {BASELINE}).")
        st.dataframe(df, hide_index=True, width="stretch")

        g1, g2 = st.columns(2)
        with g1:
            st.markdown("**Cost breakdown (α·turns + distance + β·priority)**")
            br = pd.DataFrame({
                "Distance": df["Distance"],
                "Turn penalty": df["Turns"] * alpha,
                "Priority delay": df["Priority delay"] * beta,
            }, index=df["Algorithm"])
            st.bar_chart(br)
        with g2:
            st.markdown("**Run time (ms, log-ish scale matters!)**")
            st.bar_chart(df.set_index("Algorithm")["Time (ms)"])
        st.download_button("Download metrics CSV", df.to_csv(index=False),
                           "metrics.csv", "text/csv")

    with tab_conv:
        fig = plot_convergence(results)
        st.pyplot(fig)
        plt.close(fig)
        sa = results.get("Simulated Annealing")
        if sa:
            e = sa.extra
            st.markdown(
                f"**SA settings used:** T0 = {e['T0']:.2f}, cooling = {e['cooling']}, "
                f"T_min = {e['T_min']}, moves per temperature = {e['iters_per_temp']}, "
                f"worse moves accepted = {e['accepted_worse']} / {sa.iterations}")
            fig, ax = plt.subplots(figsize=(8, 2.5))
            ax.plot(e["temps"])
            ax.set_yscale("log")
            ax.set_xlabel("temperature step")
            ax.set_ylabel("T")
            ax.grid(alpha=0.3)
            st.pyplot(fig)
            plt.close(fig)
