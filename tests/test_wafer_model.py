import pytest
# test wafer model code
from core import WaferModel, Defect, VALID, KEEPOUT, OUTSIDE


@pytest.fixture
def wafer():
    return WaferModel(grid_size=10, margin=1.0)


def test_defaults_match_guide(wafer):
    assert (wafer.cx, wafer.cy) == (4.5, 4.5)
    assert wafer.R == 4.5
    assert wafer.inner_radius == 3.5


@pytest.mark.parametrize("pt,r", [((2, 5), 2.55), ((3, 2), 2.92), ((5, 3), 1.58),
                                  ((6, 5), 1.58), ((7, 4), 2.55), ((1, 3), 3.81),
                                  ((8, 7), 4.30)])
def test_distances_from_guide_table(wafer, pt, r):
    assert wafer.distance(*pt) == pytest.approx(r, abs=0.01)


@pytest.mark.parametrize("pt", [(2, 5), (3, 2), (5, 3), (6, 5), (7, 4)])
def test_valid_points(wafer, pt):
    assert wafer.zone(*pt) == VALID


@pytest.mark.parametrize("pt", [(1, 3), (8, 7)])
def test_keepout_points(wafer, pt):
    assert wafer.zone(*pt) == KEEPOUT


@pytest.mark.parametrize("pt", [(0, 0), (9, 9)])
def test_outside_points(wafer, pt):
    assert wafer.zone(*pt) == OUTSIDE


def test_filter_defects(wafer):
    ds = [Defect(2, 5), Defect(1, 3), Defect(9, 9), Defect(5, 3)]
    keep, dropped = wafer.filter_defects(ds)
    assert [d.pos for d in keep] == [(2, 5), (5, 3)]
    assert {(d.pos, z) for d, z in dropped} == {((1, 3), KEEPOUT), ((9, 9), OUTSIDE)}


def test_off_grid_is_outside(wafer):
    keep, dropped = wafer.filter_defects([Defect(-1, 4), Defect(4, 12)])
    assert keep == [] and len(dropped) == 2


def test_zero_margin_has_no_keepout():
    w = WaferModel(grid_size=10, margin=0.0)
    assert KEEPOUT not in set(w.grid_zones().values())


def test_bad_margin():
    with pytest.raises(ValueError):
        WaferModel(grid_size=10, margin=10)
