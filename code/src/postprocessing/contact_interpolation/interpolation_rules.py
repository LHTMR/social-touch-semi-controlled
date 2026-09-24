"""Rules shared by the two gap-filling tools of this package.

``interpolate_contact_points.py`` (where the hand touched) and
``interpolate_depth_field.py`` (how hard, per vertex) fill the same gaps under
the same rules. Those rules live here, once:

* the **anchor and gap rule**: which rows anchor a kinect frame, and which gaps
  between two consecutive anchors are interpolated or left empty (and why);
* the **on-surface post-condition**: every point handled lies within a
  distance of a forearm vertex;
* the **reference-forearm checks**: the forearm PLY is the one a depth field's
  ``vertex_id`` indexes, and every id addresses a vertex of it;
* the **depth rules**: one depth per vertex by an order-independent
  aggregation (deepest = ``min`` of the signed depth, as in the depth-field
  viewers), the lookup of a path endpoint's depth, and the bound that an
  interpolated depth stays within its two anchors' measured range. Both tools
  carry depth: the depth-field tool as its payload, the contact tool alongside
  the positions (Decision G of the plan).

Anchor and gap rule
-------------------
An *anchor row* is a row that carries a kinect frame (the CLIs take them from
the rows where ``frame_index`` is not null). The rows strictly between two
consecutive anchors form a gap, and a gap is interpolated only when the two
frame indices differ by exactly 1 **and** both anchors have at least one
contact. Every other gap is left as it is and counted by reason:

* ``frame_skip`` - the frame indices differ by more than 1 (a kinect frame is
  missing, whatever the contacts);
* ``onset``      - adjacent frames, the earlier one has no contact;
* ``offset``     - adjacent frames, the later one has no contact;
* ``no_contact`` - adjacent frames, neither has a contact.

Touch scope (Decision 54 of the plan)
-------------------------------------
A gap that passes the frame and contact rule above is then subject to the
required option ``touch_scope``:

* ``within_touch`` - the gap is filled only when both anchors carry the same
  *validated touch* label (a touch id > 0). Every other such gap (two different
  touches, a touch and no touch, or no touch on either side) is left empty and
  counted as ``touch_boundary``;
* ``any`` - the touch labels are not consulted (the rule before Decision 54);
  ``touch_boundary`` is then 0.

The labels are one integer per anchor, >= 0, where 0 means "not in a validated
touch" (outside a touch, or a rejected one). The caller passes them in as an
array (:func:`touch_ids_at_anchors`); this module does not know which column
they come from. Each row of a block also gets a *touch id per row*
(:func:`touch_id_per_row`): an anchor's own label, carried forward over the
rows after it up to the next anchor, and 0 before the first anchor.

Nerve-recorded span (Decision J of the plan)
--------------------------------------------
The Kinect recording can outlast the nerve recording (or start before it): the
rows outside the nerve recording carry no nerve time (NaN). The *nerve-recorded
span* is the rows from the first to the last row that has a nerve time. Rows
without one are allowed only as a contiguous head and/or tail of the block; a
row without a nerve time between two rows that have one raises. Anchors outside
the span are excluded from the anchor set before the gap rule runs, so no gap is
formed across or into the head or tail. The rows and anchors left out are
counted (``no_nerve_time_rows``, ``no_nerve_time_anchors``). One rule
(:func:`clip_anchors_to_nerve_span`), used by both gap-filling tools, the
review render and the pipeline stage ``interpolate_contacts_on_forearm``.

A *zero head* counts as no nerve time too (Decision P): a leading run of at
least two rows whose nerve time is exactly ``0.0``, followed by strictly
increasing positive times (ST14-02 and ST14-04 block 01 start with 360 and
4 840 such rows). Its rows and anchors are counted in the same
``no_nerve_time_*`` counters. A zero run anywhere else raises.

This module knows arrays, counts and a metadata mapping. It must not know
column names, file paths, sessions or the DAG.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

REFERENCE_VERTEX_COUNT_KEY = "reference_ply_vertex_count"  # depth-field parquet metadata
# Reasons of the frame and contact rule (:func:`classify_gaps`), then the touch
# scope's own reason (:func:`apply_touch_scope`). Every gap left empty is
# counted under exactly one of GAP_REASONS.
FRAME_CONTACT_REASONS = ("onset", "offset", "frame_skip", "no_contact")
TOUCH_BOUNDARY = "touch_boundary"
GAP_REASONS = FRAME_CONTACT_REASONS + (TOUCH_BOUNDARY,)
TOUCH_SCOPES = ("within_touch", "any")
AGGREGATES = ("min", "max", "mean")
# A blended depth (1 - t) * a + t * b can round one ULP past [a, b]; the bound
# check allows this much (1 pm) and no more.
DEPTH_BOUND_TOLERANCE_MM = 1e-9
# A zero head (Decision P) is a *flat* run of 0.0 nerve times: at least two rows.
# A single 0.0 followed by increasing times is a recording starting at t = 0.
# This is the definition of the case, not a tunable parameter.
ZERO_HEAD_MIN_ROWS = 2


# ---------------------------------------------------------------- anchors

@dataclass(frozen=True)
class GapReasonCounts:
    """How the gaps between consecutive anchors of one block were handled.

    Counts are of gaps (spans with at least one row between two anchors), plus
    the number of rows filled. A gap is counted under exactly one of
    ``interpolated``, ``onset``, ``offset``, ``frame_skip``, ``no_contact`` and
    ``touch_boundary`` (an otherwise interpolable gap whose anchors are not in
    one validated touch, under ``touch_scope: within_touch``).
    ``empty_share_single_vertex`` is a subset of ``interpolated``: the gaps
    whose morph gave at least one cluster the single-vertex rule of
    ``surface_morph.nearest_share``.

    ``no_nerve_time_rows`` and ``no_nerve_time_anchors`` are not gaps: they
    count the rows, and among them the anchors (Kinect frames), outside the
    nerve-recorded span, which are neither interpolated nor anchors of a gap
    (:func:`clip_anchors_to_nerve_span`).
    """

    interpolated: int
    onset: int
    offset: int
    frame_skip: int
    no_contact: int
    touch_boundary: int
    rows_interpolated: int
    empty_share_single_vertex: int
    no_nerve_time_rows: int
    no_nerve_time_anchors: int

    def as_dict(self) -> dict:
        return asdict(self)


def anchor_rows_from_frame_index(
    frame_index: Sequence[float],
    source: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """Anchor rows and their kinect frame indices from a frame-index column.

    An anchor row is a row whose frame index is not null (the 1 kHz rows
    between kinect frames carry NaN). The column is passed in as values, so
    this function does not know the column's name.

    Returns ``(rows, frames)``: int64 positional rows, strictly increasing, and
    the int64 frame index of each.

    Raises:
        ValueError: if rows exist but none is an anchor, or if a frame index is
            not integer-valued.
    """
    values = pd.to_numeric(pd.Series(np.asarray(frame_index)), errors="raise").to_numpy(np.float64)
    rows = np.flatnonzero(~np.isnan(values)).astype(np.int64)
    if rows.size == 0 and values.size > 0:
        raise ValueError(
            f"{source}: {values.size} row(s) but no kinect frame index on any of "
            "them, so no row anchors a kinect frame"
        )
    frames = values[rows]
    fractional = frames != np.round(frames)
    if fractional.any():
        row = int(rows[np.flatnonzero(fractional)[0]])
        raise ValueError(f"{source}: row {row}: kinect frame index {values[row]} is not an integer")
    return rows, frames.astype(np.int64)


def validate_anchors(
    n_rows: int, anchor_rows: np.ndarray, anchor_frames: np.ndarray, source: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """Raise unless the anchors are 1-D integer arrays, strictly increasing, in range.

    Strictly increasing frame indices also mean no kinect frame spans two rows.
    Returns both arrays as int64.
    """
    rows = np.asarray(anchor_rows)
    frames = np.asarray(anchor_frames)
    if rows.ndim != 1 or frames.ndim != 1 or len(rows) != len(frames):
        raise ValueError(
            f"{source}: anchor rows {rows.shape} and frame indices {frames.shape} "
            "must be 1-D and of equal length"
        )
    if not (np.issubdtype(rows.dtype, np.integer) and np.issubdtype(frames.dtype, np.integer)):
        raise ValueError(
            f"{source}: anchor rows ({rows.dtype}) and frame indices ({frames.dtype}) "
            "must be integer arrays"
        )
    if rows.size and (rows[0] < 0 or rows[-1] >= n_rows):
        raise ValueError(f"{source}: anchor rows outside [0, {n_rows})")
    step = np.diff(rows)
    if (step <= 0).any():
        k = int(np.flatnonzero(step <= 0)[0])
        raise ValueError(f"{source}: anchor rows not strictly increasing at row {int(rows[k + 1])}")
    frame_step = np.diff(frames)
    if (frame_step <= 0).any():
        k = int(np.flatnonzero(frame_step <= 0)[0])
        raise ValueError(
            f"{source}: kinect frame index not strictly increasing at row {int(rows[k + 1])} "
            f"(frame {int(frames[k])} -> {int(frames[k + 1])})"
        )
    return rows.astype(np.int64), frames.astype(np.int64)


@dataclass(frozen=True)
class NerveSpanAnchors:
    """The anchors of one block inside its nerve-recorded span, and what was left out.

    ``span_start`` / ``span_stop`` delimit the span as a half-open row range.
    ``rows`` / ``frames`` are the anchors inside it; ``excluded_rows`` /
    ``excluded_frames`` those outside it (in the head or tail).
    """

    rows: np.ndarray
    frames: np.ndarray
    excluded_rows: np.ndarray
    excluded_frames: np.ndarray
    span_start: int
    span_stop: int
    no_nerve_time_rows: int

    @property
    def no_nerve_time_anchors(self) -> int:
        return int(len(self.excluded_rows))


def _zero_runs(values: np.ndarray) -> List[Tuple[int, int]]:
    """Half-open ``(start, stop)`` of every run of at least
    :data:`ZERO_HEAD_MIN_ROWS` consecutive values equal to exactly 0.0."""
    is_zero = np.r_[False, values == 0.0, False].astype(np.int8)
    edges = np.flatnonzero(np.diff(is_zero))
    runs = zip(edges[0::2].tolist(), edges[1::2].tolist())
    return [(a, b) for a, b in runs if b - a >= ZERO_HEAD_MIN_ROWS]


def nerve_recorded_span(times: Sequence[float], source: str) -> Tuple[int, int]:
    """``(start, stop)``: the half-open row range of the rows that have a nerve time.

    A row without a nerve time is NaN. Such rows may form a head and/or a tail
    of the block only.

    A **zero head** also counts as no nerve time (Decision P): a run of at least
    :data:`ZERO_HEAD_MIN_ROWS` rows whose time is exactly ``0.0``, at the start
    of the timed rows, followed by strictly increasing positive times. The span
    then starts after it. A run of zeros anywhere else raises. A single leading
    ``0.0`` is an ordinary first sample, not a head: one value cannot be told
    apart from a recording that starts at t = 0.

    Raises:
        ValueError: if ``times`` is not 1-D, holds an infinite value, has no
            timed row, has a row without a nerve time inside the span, has a
            zero head not followed by strictly increasing positive times, or
            has a zero run that is not at the head.
    """
    values = np.asarray(times, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError(f"{source}: times must be 1-D, got shape {values.shape}")
    if np.isinf(values).any():
        row = int(np.flatnonzero(np.isinf(values))[0])
        raise ValueError(f"{source}: row {row}: nerve time is {values[row]}")
    timed = np.flatnonzero(~np.isnan(values))
    if timed.size == 0:
        raise ValueError(f"{source}: none of the {values.size} row(s) has a nerve time")
    start, stop = int(timed[0]), int(timed[-1]) + 1
    hole = np.isnan(values[start:stop])
    if hole.any():
        first = start + int(np.flatnonzero(hole)[0])
        raise ValueError(
            f"{source}: {int(hole.sum())} row(s) without a nerve time inside the "
            f"nerve-recorded span (rows {start}-{stop - 1}; first at row {first}). Rows "
            "without a nerve time are expected only as a head or tail of the block."
        )
    runs = [(start + a, start + b) for a, b in _zero_runs(values[start:stop])]
    if runs and runs[0][0] == start:
        head_stop = runs[0][1]
        after = values[head_stop:stop]
        if after.size == 0:
            raise ValueError(f"{source}: every timed row (rows {start}-{stop - 1}) has a "
                             "nerve time of 0.0")
        if not (after > 0.0).all() or (after.size > 1 and not (np.diff(after) > 0.0).all()):
            raise ValueError(
                f"{source}: rows {start}-{head_stop - 1} have a nerve time of 0.0, but the "
                f"times after them (rows {head_stop}-{stop - 1}) are not strictly increasing "
                "and positive, so the zeros are not a head without a nerve time"
            )
        start = head_stop
        runs = runs[1:]
    if runs:
        a, b = runs[0]
        raise ValueError(
            f"{source}: {b - a} consecutive rows (rows {a}-{b - 1}) have a nerve time of "
            "exactly 0.0 inside the nerve-recorded span; a zero run is expected only as "
            "the head of the block"
        )
    return start, stop


def clip_anchors_to_nerve_span(
    times: Sequence[float], anchor_rows: np.ndarray, anchor_frames: np.ndarray, source: str,
) -> NerveSpanAnchors:
    """Keep only the anchors inside the nerve-recorded span (Decision J).

    Args:
        times: The block's nerve time, one value per row (NaN = no nerve time).
        anchor_rows, anchor_frames: Validated anchors (:func:`validate_anchors`).
        source: Names the block in error messages.

    Raises:
        ValueError: as :func:`nerve_recorded_span`, or if an anchor row lies
            outside ``times``.
    """
    rows = np.asarray(anchor_rows, dtype=np.int64)
    frames = np.asarray(anchor_frames, dtype=np.int64)
    n_rows = len(np.asarray(times))
    if rows.size and (rows[0] < 0 or rows[-1] >= n_rows):
        raise ValueError(f"{source}: anchor rows outside the {n_rows} timed row(s)")
    start, stop = nerve_recorded_span(times, source)
    inside = (rows >= start) & (rows < stop)
    return NerveSpanAnchors(
        rows=rows[inside], frames=frames[inside],
        excluded_rows=rows[~inside], excluded_frames=frames[~inside],
        span_start=start, span_stop=stop, no_nerve_time_rows=n_rows - (stop - start),
    )


def classify_gaps(
    rows: np.ndarray, frames: np.ndarray, contacts_per_anchor: np.ndarray,
) -> Tuple[Dict[str, int], List[int]]:
    """Apply the gap rule to validated anchors.

    Args:
        rows, frames: As returned by :func:`validate_anchors`.
        contacts_per_anchor: Number of contacts on each anchor (0 = none).

    Returns:
        ``(reasons, to_fill)``: the count of left-empty gaps per reason in
        :data:`FRAME_CONTACT_REASONS`, and the anchor positions ``k`` whose gap
        to ``k + 1`` is interpolable under the frame and contact rule (the
        touch scope, :func:`apply_touch_scope`, is applied after it).
        Adjacent anchor rows form no gap and are in neither.
    """
    if len(contacts_per_anchor) != len(rows):
        raise ValueError(
            f"{len(contacts_per_anchor)} contact counts for {len(rows)} anchors"
        )
    reasons = {reason: 0 for reason in FRAME_CONTACT_REASONS}
    to_fill: List[int] = []
    for k in range(len(rows) - 1):
        if rows[k + 1] - rows[k] - 1 <= 0:
            continue  # adjacent rows: no gap
        start_empty = contacts_per_anchor[k] == 0
        end_empty = contacts_per_anchor[k + 1] == 0
        if frames[k + 1] - frames[k] != 1:
            reasons["frame_skip"] += 1
        elif start_empty and end_empty:
            reasons["no_contact"] += 1
        elif start_empty:
            reasons["onset"] += 1
        elif end_empty:
            reasons["offset"] += 1
        else:
            to_fill.append(k)
    return reasons, to_fill


# ------------------------------------------------------------------ touches

def require_touch_scope(touch_scope: str, source: str) -> str:
    """Return ``touch_scope`` if it is one of :data:`TOUCH_SCOPES`, else raise."""
    if touch_scope not in TOUCH_SCOPES:
        raise ValueError(f"{source}: touch_scope {touch_scope!r} not in {TOUCH_SCOPES}")
    return touch_scope


def touch_ids_at_anchors(
    touch_ids: Sequence[float], anchor_rows: np.ndarray, source: str,
) -> np.ndarray:
    """The touch label of each anchor row, validated, as int64.

    Args:
        touch_ids: One value per row of the block (only the anchor rows are
            read; the rows between anchors may hold anything, NaN included).
        anchor_rows: Positional anchor rows.
        source: Names the block in error messages.

    Raises:
        ValueError: if ``touch_ids`` is not 1-D, an anchor row lies outside
            it, or an anchor row's label is missing (NaN), not finite, not
            integer-valued or negative.
    """
    values = np.asarray(touch_ids, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError(f"{source}: touch labels must be 1-D, got shape {values.shape}")
    rows = np.asarray(anchor_rows, dtype=np.int64)
    if rows.size and (rows.min() < 0 or rows.max() >= len(values)):
        raise ValueError(f"{source}: anchor rows outside the {len(values)} touch label(s)")
    at = values[rows]
    bad = ~np.isfinite(at)
    bad[~bad] = (at[~bad] != np.round(at[~bad])) | (at[~bad] < 0)
    if bad.any():
        k = int(np.flatnonzero(bad)[0])
        raise ValueError(
            f"{source}: row {int(rows[k])} (a Kinect-frame row): touch label {at[k]!r} is not "
            f"an integer >= 0 ({int(bad.sum())} anchor row(s) affected); every Kinect-frame "
            "row must carry one (0 = not in a validated touch)"
        )
    return at.astype(np.int64)


def apply_touch_scope(
    to_fill: Sequence[int], anchor_touch_ids: np.ndarray, touch_scope: str,
) -> Tuple[List[int], int]:
    """Keep the interpolable gaps that ``touch_scope`` allows.

    Args:
        to_fill: Anchor positions ``k`` interpolable under the frame and
            contact rule (:func:`classify_gaps`).
        anchor_touch_ids: The label of each anchor (:func:`touch_ids_at_anchors`).
        touch_scope: ``'within_touch'`` keeps a gap only if both anchors hold
            the same label > 0; ``'any'`` keeps every gap.

    Returns:
        ``(kept, n_touch_boundary)``: the gaps to fill, in order, and the
        number left empty (counted as ``touch_boundary``).
    """
    require_touch_scope(touch_scope, "apply_touch_scope")
    ids = np.asarray(anchor_touch_ids, dtype=np.int64)
    if touch_scope == "any":
        return [int(k) for k in to_fill], 0
    kept = [int(k) for k in to_fill if ids[k] > 0 and ids[k] == ids[k + 1]]
    return kept, len(to_fill) - len(kept)


def touch_id_per_row(
    n_rows: int, anchor_rows: np.ndarray, anchor_touch_ids: np.ndarray,
) -> np.ndarray:
    """The touch id of every row: each anchor's label carried forward.

    A Kinect-frame (anchor) row holds its own label; the rows after it, up to
    the next anchor, hold that label too; the rows before the first anchor
    hold 0. Pass all of the block's anchors, those outside the nerve-recorded
    span included, so the rows of a head or tail without a nerve time keep the
    carried value.

    Returns:
        int64, one value per row, >= 0.
    """
    rows = np.asarray(anchor_rows, dtype=np.int64)
    ids = np.asarray(anchor_touch_ids, dtype=np.int64)
    if rows.ndim != 1 or rows.shape != ids.shape:
        raise ValueError(f"anchor rows {rows.shape} and touch ids {ids.shape} must be 1-D "
                         "and of equal length")
    if rows.size and (rows[0] < 0 or rows[-1] >= n_rows or (np.diff(rows) <= 0).any()):
        raise ValueError(f"anchor rows must be strictly increasing inside [0, {n_rows})")
    if (ids < 0).any():
        raise ValueError("touch ids must be >= 0")
    last = np.searchsorted(rows, np.arange(n_rows, dtype=np.int64), side="right") - 1
    out = np.zeros(n_rows, dtype=np.int64)
    has = last >= 0
    out[has] = ids[last[has]]
    return out


# -------------------------------------------------------- on the surface

def require_on_surface(
    coords: np.ndarray, tree: cKDTree, max_distance_mm: float, what: str,
) -> None:
    """Raise unless every point lies within ``max_distance_mm`` of a vertex."""
    if len(coords) == 0:
        return
    distances, _ = tree.query(coords)
    worst = float(np.max(distances))
    if worst > max_distance_mm:
        raise ValueError(
            f"{what}: {int(np.count_nonzero(distances > max_distance_mm))} point(s) lie "
            f"more than {max_distance_mm} mm from the nearest forearm vertex "
            f"(max {worst:.2f} mm). The contacts and the forearm are probably not in "
            "the same coordinate space."
        )


# ------------------------------------------------------ reference forearm

def check_reference_vertex_count(
    n_vertices: int, metadata: Mapping[str, str], source: str,
) -> None:
    """Raise unless ``metadata`` declares exactly ``n_vertices`` PLY vertices."""
    if REFERENCE_VERTEX_COUNT_KEY not in metadata:
        raise ValueError(
            f"{source}: metadata has no '{REFERENCE_VERTEX_COUNT_KEY}', so the forearm "
            f"PLY cannot be proved to be the one this block was written against. "
            f"Keys found: {sorted(metadata)}"
        )
    raw = metadata[REFERENCE_VERTEX_COUNT_KEY]
    try:
        declared = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{source}: '{REFERENCE_VERTEX_COUNT_KEY}' is {raw!r}, not an integer"
        ) from exc
    if declared != n_vertices:
        raise ValueError(
            f"{source}: written against a forearm PLY of {declared} vertices, but the "
            f"PLY given has {n_vertices}. They are not the same forearm."
        )


def check_vertex_ids_in_range(vertex_ids: np.ndarray, n_vertices: int, source: str) -> None:
    """Raise unless every id addresses a vertex of a forearm of ``n_vertices``.

    The count check (:func:`check_reference_vertex_count`) runs first: ids that
    happen to stay in range after a renumbered forearm are the dangerous case.
    Same logic as ``contact_depth_field_io.validate_vertex_ids_against_reference``,
    which cannot be imported here without pulling Open3D, OpenCV and PyQt5 in
    through the ``preprocessing`` package root.
    """
    ids = np.asarray(vertex_ids)
    if not np.issubdtype(ids.dtype, np.integer):
        raise ValueError(f"{source}: vertex_id has dtype {ids.dtype}, not an integer type")
    bad = (ids < 0) | (ids >= n_vertices)
    if bad.any():
        raise ValueError(
            f"{source}: {int(np.count_nonzero(bad))} vertex_id(s) outside [0, {n_vertices}) "
            f"(first: {int(ids[np.flatnonzero(bad)[0]])}); they do not address this forearm"
        )


# ------------------------------------------------------------------ depths

def aggregate_by_key(
    keys: np.ndarray, depths: np.ndarray, how: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """Reduce ``depths`` to one value per distinct key, order-independently.

    The values of each key are sorted before the reduction, so the result is a
    function of the multiset of ``(key, depth)`` pairs only: permuting the input
    gives the same output bit for bit, ``mean`` included.

    Args:
        keys: int64 keys (a vertex id, or any integer encoding of one).
        depths: float64 depths, same length.
        how: ``'min'``, ``'max'`` or ``'mean'`` (sum / count).

    Returns:
        ``(unique_keys, values)``, sorted by key.
    """
    if how not in AGGREGATES:
        raise ValueError(f"aggregate {how!r} not in {AGGREGATES}")
    keys = np.asarray(keys, dtype=np.int64)
    depths = np.asarray(depths, dtype=np.float64)
    if keys.ndim != 1 or keys.shape != depths.shape:
        raise ValueError(f"keys {keys.shape} and depths {depths.shape} must be 1-D and equal length")
    if keys.size == 0:
        return keys.copy(), depths.copy()

    # By key, then value, then sign bit (so -0.0 and 0.0 have a fixed order too).
    order = np.lexsort((np.signbit(depths), depths, keys))
    keys, depths = keys[order], depths[order]
    starts = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
    if how == "min":
        values = np.minimum.reduceat(depths, starts)
    elif how == "max":
        values = np.maximum.reduceat(depths, starts)
    else:
        counts = np.diff(np.r_[starts, keys.size])
        values = np.add.reduceat(depths, starts) / counts
    return keys[starts], values


def depths_at_vertices(
    ids: np.ndarray, anchor_ids: np.ndarray, anchor_depths: np.ndarray, what: str,
) -> np.ndarray:
    """Depths of ``ids`` looked up in an anchor's sorted, unique ``anchor_ids``.

    Raises ``RuntimeError`` if an id is not one of the anchor's vertices (a path
    endpoint that is not a measured contact).
    """
    ids = np.asarray(ids, dtype=np.int64)
    at = np.searchsorted(anchor_ids, ids)
    found = at < len(anchor_ids)
    found[found] = anchor_ids[at[found]] == ids[found]
    if not found.all():
        raise RuntimeError(f"{what}: vertex {int(ids[~found][0])} is not one of the anchor's contacts")
    return anchor_depths[at]


def require_depths_within(
    values: np.ndarray, start_depths: np.ndarray, end_depths: np.ndarray, what: str,
) -> None:
    """Raise unless every interpolated depth lies in the two anchors' [min, max].

    The range is that of all measured depths of both anchors, widened by
    :data:`DEPTH_BOUND_TOLERANCE_MM` for the rounding of the linear blend.
    """
    low = min(float(np.min(start_depths)), float(np.min(end_depths))) - DEPTH_BOUND_TOLERANCE_MM
    high = max(float(np.max(start_depths)), float(np.max(end_depths))) + DEPTH_BOUND_TOLERANCE_MM
    values = np.asarray(values, dtype=np.float64)
    if ((values < low) | (values > high)).any():
        raise ValueError(f"{what}: an interpolated depth lies outside the anchors' "
                         f"range [{low:.6f}, {high:.6f}] mm")
