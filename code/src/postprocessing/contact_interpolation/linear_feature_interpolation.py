"""Linear interpolation of per-anchor values across given gaps of a row timeline.

Plan ``docs/development/plans/active/contact-features-1khz.md`` (design change
of 2026-10-02): the 30 Hz contact features are carried to the 1 kHz rows the
contact-point morph fills by a straight line between the two bracketing
anchors.

Pure numpy. The caller decides which rows are anchors, which gaps are filled
and at which fractions (the stage passes the contact morph's own gap list and
row fractions, ``ContactMorphRun.filled_gaps`` and ``gap_fractions``), so this
module knows nothing of files, column names, sessions, touches, the nerve
span or the gap rule.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class LinearGapFill:
    """Values of every row of a timeline after :func:`fill_gaps_linearly`.

    Attributes:
        values: ``(n_rows, C)`` float64. Anchor rows: the anchor values, the
            same float64 bit patterns. Filled rows: the linear values. Every
            other row: NaN.
        is_anchor: ``(n_rows,)`` bool, True on the anchor rows.
        is_filled: ``(n_rows,)`` bool, True on the rows inside a given gap.
    """

    values: np.ndarray
    is_anchor: np.ndarray
    is_filled: np.ndarray


def fill_gaps_linearly(
    n_rows: int,
    anchor_rows: np.ndarray,
    anchor_values: np.ndarray,
    gaps: np.ndarray,
    fractions: Sequence[np.ndarray],
    *,
    nan_columns: Sequence[int] = (),
) -> LinearGapFill:
    """Copy the anchor values and fill the given gaps linearly; NaN elsewhere.

    For the gap ``(r0, r1)`` with fractions ``t_1 … t_n`` (``n = r1 - r0 - 1``),
    row ``r0 + s`` gets ``(1 - t_s) * a + t_s * b`` per column, ``a`` and ``b``
    the values of the anchors at ``r0`` and ``r1``; the expression and its
    evaluation order are those of the morph's depth blend
    (``interpolate_contact_points.blend_path_depths``).

    Args:
        n_rows: Rows of the timeline (>= 0).
        anchor_rows: ``(A,)`` integer rows, strictly increasing, in
            ``[0, n_rows)``.
        anchor_values: ``(A, C)`` float64 values of each anchor. NaN is
            allowed on an anchor that bounds no gap (it is copied); ±inf is
            not.
        gaps: ``(G, 2)`` integer ``(r0, r1)`` pairs, each two consecutive
            anchors, strictly increasing by ``r0``.
        fractions: One array per gap, of length ``r1 - r0 - 1``, each value
            finite and strictly inside (0, 1).
        nan_columns: Columns whose anchors may legitimately hold NaN at a gap's
            ends: the gap's rows then hold NaN in that column, unfilled.

    Returns:
        :class:`LinearGapFill`.

    Raises:
        ValueError: on any violated contract above, or when a gap's start or
            end anchor holds NaN in any column outside ``nan_columns`` (a filled
            row needs both endpoints).
    """
    if isinstance(n_rows, bool) or not isinstance(n_rows, (int, np.integer)) or n_rows < 0:
        raise ValueError(f"n_rows must be an integer >= 0, got {n_rows!r}")
    n_rows = int(n_rows)
    anchor_rows = _integer_array(anchor_rows, "anchor_rows", ndim=1)
    if len(anchor_rows) and (anchor_rows[0] < 0 or anchor_rows[-1] >= n_rows):
        raise ValueError(f"anchor rows must lie in [0, {n_rows}), got "
                         f"{int(anchor_rows.min())}..{int(anchor_rows.max())}")
    if len(anchor_rows) > 1 and (np.diff(anchor_rows) <= 0).any():
        raise ValueError("anchor rows must be strictly increasing")

    anchor_values = np.asarray(anchor_values)
    if anchor_values.ndim != 2 or anchor_values.dtype != np.float64:
        raise ValueError(f"anchor_values must be a 2-D float64 array, got shape "
                         f"{anchor_values.shape} dtype {anchor_values.dtype}")
    if anchor_values.shape[0] != len(anchor_rows):
        raise ValueError(f"{anchor_values.shape[0]} anchor value row(s) for "
                         f"{len(anchor_rows)} anchor(s)")
    if np.isinf(anchor_values).any():
        k = int(np.flatnonzero(np.isinf(anchor_values).any(axis=1))[0])
        raise ValueError(f"anchor row {int(anchor_rows[k])} holds an infinite value")

    gaps = _integer_array(gaps, "gaps", ndim=2)
    if gaps.shape[1] != 2:
        raise ValueError(f"gaps must have shape (G, 2), got {gaps.shape}")
    if len(fractions) != len(gaps):
        raise ValueError(f"{len(fractions)} fraction array(s) for {len(gaps)} gap(s)")
    if len(gaps) > 1 and (np.diff(gaps[:, 0]) <= 0).any():
        raise ValueError("gaps must be strictly increasing by their start row")

    n_columns = anchor_values.shape[1]
    values = np.full((n_rows, n_columns), np.nan, dtype=np.float64)
    is_anchor = np.zeros(n_rows, dtype=bool)
    is_filled = np.zeros(n_rows, dtype=bool)
    values[anchor_rows] = anchor_values
    is_anchor[anchor_rows] = True
    if not len(gaps):
        return LinearGapFill(values=values, is_anchor=is_anchor, is_filled=is_filled)

    # Each gap must join two consecutive anchors.
    k0 = np.searchsorted(anchor_rows, gaps[:, 0])
    bad = (k0 >= len(anchor_rows) - 1)
    bad |= ~bad & (anchor_rows[np.minimum(k0, len(anchor_rows) - 1)] != gaps[:, 0])
    bad |= ~bad & (anchor_rows[np.minimum(k0 + 1, len(anchor_rows) - 1)] != gaps[:, 1])
    if bad.any():
        r0, r1 = (int(v) for v in gaps[int(np.flatnonzero(bad)[0])])
        raise ValueError(f"gap ({r0}, {r1}) does not join two consecutive anchors")
    start, end = anchor_values[k0], anchor_values[k0 + 1]
    required = np.ones(n_columns, dtype=bool)
    required[list(nan_columns)] = False
    missing = (np.isnan(start) | np.isnan(end))[:, required].any(axis=1)
    if missing.any():
        r0, r1 = (int(v) for v in gaps[int(np.flatnonzero(missing)[0])])
        raise ValueError(f"gap ({r0}, {r1}): an anchor value is NaN, so its filled rows "
                         "have no linear value")

    n_inner = gaps[:, 1] - gaps[:, 0] - 1
    t_parts = []
    for g, (fraction, n) in enumerate(zip(fractions, n_inner.tolist())):
        t = np.asarray(fraction, dtype=np.float64)
        if t.shape != (n,):
            raise ValueError(f"gap ({int(gaps[g, 0])}, {int(gaps[g, 1])}): {t.shape} fraction(s) "
                             f"for {n} inner row(s)")
        if n and not (np.isfinite(t).all() and (t > 0.0).all() and (t < 1.0).all()):
            raise ValueError(f"gap ({int(gaps[g, 0])}, {int(gaps[g, 1])}): fractions must lie "
                             "strictly inside (0, 1)")
        t_parts.append(t)
    t = np.concatenate(t_parts)
    gap_of = np.repeat(np.arange(len(gaps)), n_inner)
    first_entry_of_gap = np.cumsum(n_inner) - n_inner
    step = np.arange(len(t)) - first_entry_of_gap[gap_of] + 1  # 1 … n_inner within each gap
    rows = gaps[gap_of, 0] + step
    values[rows] = (1.0 - t)[:, None] * start[gap_of] + t[:, None] * end[gap_of]
    is_filled[rows] = True
    return LinearGapFill(values=values, is_anchor=is_anchor, is_filled=is_filled)


def _integer_array(values, name: str, *, ndim: int) -> np.ndarray:
    """``values`` as an int64 array of ``ndim`` dimensions (an empty input is allowed)."""
    array = np.asarray(values)
    if array.size == 0:
        return np.empty((0,) * (ndim - 1) + (0 if ndim == 1 else 2,), dtype=np.int64)
    if array.ndim != ndim or not np.issubdtype(array.dtype, np.integer):
        raise ValueError(f"{name} must be a {ndim}-D integer array, got shape {array.shape} "
                         f"dtype {array.dtype}")
    return array.astype(np.int64)
