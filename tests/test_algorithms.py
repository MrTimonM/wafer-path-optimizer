import itertools

import pytest

from core import CostParams, tour_cost, dataset_loader as dl
from algorithms import a_star, hill_climbing, simulated_annealing, raster_scan
from benchmark.runner import run_all

P = CostParams(alpha=2.0, beta=0.1)


@pytest.fixture
def case1_valid():
    wafer, ds = dl.load_case1()
    valid, excluded = wafer.filter_defects(ds)
    assert len(valid) == 8 and len(excluded) == 2
    return valid


def brute_force(ds, p):
    return min(tour_cost(list(t), p).total_cost for t in itertools.permutations(ds))


def test_a_star_is_optimal_small():
    _, ds = dl.synthetic_case(10, 6, seed=3, include_edge=False)
    assert a_star(ds, P).cost.total_cost == pytest.approx(brute_force(ds, P))


def test_a_star_case1_beats_raster(case1_valid):
    a = a_star(case1_valid, P)
    assert a.cost.total_cost < raster_scan(case1_valid, P).cost.total_cost
    assert a.nodes_expanded > 0
    assert sorted(d.pos for d in a.tour) == sorted(d.pos for d in case1_valid)


def test_a_star_rejects_big_input():
    _, ds = dl.synthetic_case(30, 20, seed=0, include_edge=False)
    with pytest.raises(ValueError):
        a_star(ds, P)


@pytest.mark.parametrize("algo", [hill_climbing, simulated_annealing])
def test_local_search_not_worse_than_start(algo, case1_valid):
    start = raster_scan(case1_valid, P)
    res = algo(case1_valid, P, seed=1)
    assert res.cost.total_cost <= start.cost.total_cost
    assert sorted(d.pos for d in res.tour) == sorted(d.pos for d in case1_valid)
    assert res.best_history == sorted(res.best_history, reverse=True)


def test_sa_reaches_optimum_on_case1(case1_valid):
    opt = a_star(case1_valid, P).cost.total_cost
    sa = simulated_annealing(case1_valid, P, seed=0)
    assert sa.cost.total_cost == pytest.approx(opt, rel=0.05)


def test_runner_skips_astar_when_large():
    wafer, ds = dl.synthetic_case(20, 30, seed=1)
    valid, excluded, results, metrics = run_all(wafer, ds, P, algorithms=["raster", "astar", "hc"])
    assert "A*" not in results
    assert {m.algorithm for m in metrics} == {"Naive (raster)", "Hill Climbing"}


def test_wm811k_map_parsing():
    arr = dl.wm811k_style_sample("Center", size=20, seed=0)
    wafer, ds = dl.defects_from_wafer_map(arr)
    assert len(ds) == int((arr == 2).sum())
    assert all(1 <= d.severity <= 10 for d in ds)
