"""Unit tests of ``postprocessing.contact_interpolation.linear_feature_interpolation``.

Phase 1 of docs/development/plans/active/contact-features-1khz.md (linear
design of 2026-10-02): closed-form values on filled rows, anchors copied
bitwise, NaN elsewhere, and the fail-fast raises.
"""
from __future__ import annotations

import numpy as np
import pytest

from postprocessing.contact_interpolation import (
    LinearGapFill,
    fill_gaps_linearly,
    gap_fractions,
)


def _fill(n_rows, anchor_rows, anchor_values, gaps):
    """``fill_gaps_linearly`` with the morph's fractions for each gap."""
    gaps = np.asarray(gaps, dtype=np.int64).reshape(-1, 2)
    fractions = [np.asarray(gap_fractions(int(r1 - r0 - 1))) for r0, r1 in gaps]
    return fill_gaps_linearly(n_rows, np.asarray(anchor_rows, dtype=np.int64),
                              np.asarray(anchor_values, dtype=np.float64), gaps, fractions)


def _bits(values: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(values, dtype=np.float64).view(np.int64)


# -------------------------------------------------------------- gap_fractions

def test_gap_fractions_are_the_row_fractions_of_the_morph():
    assert gap_fractions(3) == [0.25, 0.5, 0.75]
    assert gap_fractions(32) == [s / 33 for s in range(1, 33)]
    assert gap_fractions(0) == [] and gap_fractions(-1) == []


# ------------------------------------------------------------- closed form

def test_single_gap_gives_the_exact_linear_values():
    out = _fill(9, [2, 6], [[10.0, -4.0], [30.0, 0.0]], [(2, 6)])
    assert isinstance(out, LinearGapFill)
    for row, t in zip((3, 4, 5), (0.25, 0.5, 0.75)):
        np.testing.assert_array_equal(out.values[row], [(1 - t) * 10.0 + t * 30.0,
                                                        (1 - t) * -4.0 + t * 0.0])
    np.testing.assert_array_equal(out.values[3:6, 0], [15.0, 20.0, 25.0])
    np.testing.assert_array_equal(out.values[3:6, 1], [-3.0, -2.0, -1.0])
    np.testing.assert_array_equal(out.is_filled, np.isin(np.arange(9), [3, 4, 5]))
    np.testing.assert_array_equal(out.is_anchor, np.isin(np.arange(9), [2, 6]))


def test_values_use_the_morph_blend_expression_bitwise():
    """``(1 - t) * a + t * b`` evaluated as the depth blend does, on awkward floats."""
    a, b = 0.1 + 0.2, -1.0 / 3.0
    out = _fill(40, [0, 34], [[a], [b]], [(0, 34)])
    t = np.asarray(gap_fractions(33))
    np.testing.assert_array_equal(_bits(out.values[1:34, 0]), _bits((1.0 - t) * a + t * b))


def test_anchors_are_copied_bitwise():
    awkward = np.array([[0.1 + 0.2, np.nextafter(1.0, 2.0), -0.0],
                        [5e-324, 1.7976931348623157e308, 3.626518249511719]])
    out = _fill(5, [1, 4], awkward, [(1, 4)])
    np.testing.assert_array_equal(_bits(out.values[[1, 4]]), _bits(awkward))


def test_rows_outside_anchors_and_filled_gaps_are_nan():
    out = _fill(12, [2, 5, 9], [[1.0], [2.0], [3.0]], [(2, 5)])
    nan_rows = [0, 1, 6, 7, 8, 10, 11]  # lead, the unlisted gap 5-9, tail
    assert np.isnan(out.values[nan_rows]).all()
    assert np.isfinite(out.values[[2, 3, 4, 5, 9]]).all()
    assert not out.is_filled[nan_rows].any()


def test_multiple_gaps_and_an_unlisted_touch_boundary_gap():
    """Two touches: gaps inside each touch are listed, the boundary gap is not."""
    rows = [0, 4, 8, 12, 16]
    values = [[0.0], [4.0], [100.0], [200.0], [600.0]]
    # touch 1 = anchors 0-1, touch 2 = anchors 2-4; the gap 4-8 crosses the boundary.
    out = _fill(17, rows, values, [(0, 4), (8, 12), (12, 16)])
    np.testing.assert_array_equal(out.values[1:4, 0], [1.0, 2.0, 3.0])
    assert np.isnan(out.values[5:8, 0]).all()
    np.testing.assert_array_equal(out.values[9:12, 0], [125.0, 150.0, 175.0])
    np.testing.assert_array_equal(out.values[13:16, 0], [300.0, 400.0, 500.0])
    assert int(out.is_filled.sum()) == 9


def test_nan_anchor_outside_any_gap_stays_nan():
    out = _fill(10, [1, 4, 8], [[np.nan, 1.0], [2.0, 3.0], [4.0, 5.0]], [(4, 8)])
    assert np.isnan(out.values[1, 0]) and out.values[1, 1] == 1.0
    np.testing.assert_array_equal(out.values[5:8, 0], [2.5, 3.0, 3.5])


@pytest.mark.parametrize("bad_anchor", [0, 1])
def test_nan_anchor_bracketing_a_filled_row_raises(bad_anchor):
    values = np.array([[1.0, 2.0], [3.0, 4.0]])
    values[bad_anchor, 1] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        _fill(6, [1, 5], values, [(1, 5)])


def test_empty_block_and_no_gaps():
    out = _fill(0, [], np.empty((0, 5)), [])
    assert out.values.shape == (0, 5) and not out.is_anchor.any() and not out.is_filled.any()
    out = _fill(4, [1, 3], [[1.0], [2.0]], [])
    np.testing.assert_array_equal(out.values[[1, 3], 0], [1.0, 2.0])
    assert np.isnan(out.values[[0, 2], 0]).all() and not out.is_filled.any()


# ------------------------------------------------------------------- raises

@pytest.mark.parametrize("kwargs, match", [
    ({"anchor_rows": [3, 1]}, "strictly increasing"),
    ({"anchor_rows": [1, 10]}, r"\[0, 10\)"),
    ({"anchor_values": [[1.0], [np.inf]]}, "infinite"),
    ({"anchor_values": [[1.0]]}, "anchor value row"),
    ({"anchor_values": np.array([[1, 2]]).T}, "float64"),
    ({"gaps": [(1, 9)], "anchor_rows": [1, 5, 9],
      "anchor_values": [[1.0], [2.0], [3.0]]}, "consecutive anchors"),
    ({"gaps": [(2, 5)]}, "consecutive anchors"),
    ({"fractions": [np.array([0.5])]}, "fraction"),
    ({"fractions": [np.array([0.0, 0.5, 0.75])]}, r"strictly inside \(0, 1\)"),
    ({"fractions": [np.array([0.25, 0.5, 1.0])]}, r"strictly inside \(0, 1\)"),
    ({"fractions": []}, "fraction array"),
    ({"gaps": [(1, 5), (1, 5)], "fractions": [np.full(3, 0.5)] * 2}, "strictly increasing"),
    ({"n_rows": -1}, "n_rows"),
])
def test_invalid_inputs_raise(kwargs, match):
    args = {"n_rows": 10, "anchor_rows": [1, 5], "anchor_values": [[1.0], [2.0]],
            "gaps": [(1, 5)], "fractions": [np.array(gap_fractions(3))]}
    args.update(kwargs)
    with pytest.raises(ValueError, match=match):
        fill_gaps_linearly(args["n_rows"], np.asarray(args["anchor_rows"]),
                           np.asarray(args["anchor_values"]), np.asarray(args["gaps"]),
                           args["fractions"])
