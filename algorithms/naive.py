"""Baselines to compare against."""
from core.cost_function import tour_cost
from .base import SearchResult


def input_order(defects, params=None, start=None):
    """Visit defects in the order they were loaded."""
    tour = list(defects)
    return SearchResult("Naive (input order)", tour, tour_cost(tour, params, start))


def raster_scan(defects, params=None, start=None):
    """Row by row, left to right on every row (what a simple AOI recipe does)."""
    tour = sorted(defects, key=lambda d: (d.y, d.x))
    return SearchResult("Naive (raster)", tour, tour_cost(tour, params, start))
