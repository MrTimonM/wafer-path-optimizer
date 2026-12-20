import pytest

from core import Defect, CostParams, tour_cost, step_cost, manhattan


def test_manhattan():
    assert manhattan((2, 5), (3, 2)) == 4
    assert manhattan((0, 0), (0, 0)) == 0


def test_straight_steps_no_turn():
    assert step_cost((0, 0), (3, 0), None) == (3, 0, "H")
    assert step_cost((0, 0), (3, 0), "H") == (3, 0, "H")


def test_axis_change_costs_turn():
    assert step_cost((3, 0), (3, 4), "H") == (4, 1, "V")

 
def test_l_move_one_turn_keeps_axis_first():
    # moving H, then diagonal target -> continue H, turn to V
    assert step_cost((0, 0), (2, 3), "H") == (5, 1, "V")
    # moving V -> continue V first, end on H
    assert step_cost((0, 0), (2, 3), "V") == (5, 1, "H")


def test_breakdown_hand_calculated():
    # (0,0) -> (3,0) -> (3,4) -> (1,4)
    # dist = 3 + 4 + 2 = 9 ; axes H, V, H -> 2 turns
    # prio = 1*1 + 2*2 + 3*3 + 4*4 = 30
    tour = [Defect(0, 0, 1), Defect(3, 0, 2), Defect(3, 4, 3), Defect(1, 4, 4)]
    c = tour_cost(tour, CostParams(alpha=2, beta=0.5))
    assert c.distance == 9
    assert c.turns == 2
    assert c.priority_delay == 30
    assert c.total_cost == pytest.approx(9 + 2 * 2 + 0.5 * 30)


def test_high_severity_first_is_cheaper():
    a, b = Defect(0, 0, 10), Defect(1, 0, 1)
    p = CostParams(alpha=0, beta=1)
    assert tour_cost([a, b], p).total_cost < tour_cost([b, a], p).total_cost


def test_start_point_adds_distance():
    tour = [Defect(3, 0, 1)]
    assert tour_cost(tour, CostParams(), start=(0, 0)).distance == 3


def test_empty_tour():
    c = tour_cost([], CostParams())
    assert c.total_cost == 0 and c.turns == 0
