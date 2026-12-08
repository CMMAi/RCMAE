"""Transposed-lookup fix: exact e2k point / line lookups (DataGeneration/e2k_lookup.py)."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "DataGeneration"))
import e2k_lookup  # noqa: E402

# point 3 is at (0, 2000); point 7 at the transposed location (2000, 0) comes later in e2k order
POINTS = {"1": ["0", "0"], "3": ["0", "2000"], "7": ["2000", "0"], "9": ["2000", "2000"]}
COLUMNS = {"C1": ["1", 0.0], "C3": ["3", 0.0], "C7": ["7", 0.0], "C9": ["9", 0.0]}
BEAMS = {"B1": ["1", "7", 2000.0], "B2": ["1", "3", 2000.0], "B3": ["3", "9", 2000.0], "B4": ["7", "9", 2000.0]}


def test_exact_point_not_transposed():
    # the old code returned "7" here (transposed match, last one wins)
    assert e2k_lookup.find_point(POINTS, 0.0, 2000.0) == "3"
    assert e2k_lookup.find_point(POINTS, 2000.0, 0.0) == "7"
    assert e2k_lookup.find_point(POINTS, 0.0, 2000.0, cast=float) == "3"


def test_missing_or_duplicate_point_raises():
    with pytest.raises(ValueError):
        e2k_lookup.find_point(POINTS, 1000.0, 0.0)
    with pytest.raises(ValueError):
        e2k_lookup.find_point(dict(POINTS, **{"11": ["0", "2000"]}), 0.0, 2000.0)


def test_lines():
    assert e2k_lookup.find_column_line(COLUMNS, 3) == "C3"
    assert e2k_lookup.find_beam_line(BEAMS, 1, 3) == "B2"
    with pytest.raises(ValueError):
        e2k_lookup.find_beam_line(BEAMS, 3, 1)  # direction matters, as in the generators
    with pytest.raises(ValueError):
        e2k_lookup.find_column_line(dict(COLUMNS, C10=["3", 0.0]), 3)
