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
GAP_REASONS = ("onset", "offset", "frame_skip", "no_contact")
AGGREGATES = ("min", "max", "mean")
# A blended depth (1 - t) * a + t * b can round one ULP past [a, b]; the bound
# check allows this much (1 pm) and no more.
DEPTH_BOUND_TOLERANCE_MM = 1e-9


# ---------------------------------------------------------------- anchors

@dataclass(frozen=True)
class GapReasonCounts:
    """How the gaps between consecutive anchors of one block were handled.

    Counts are of gaps (spans with at least one row between two anchors), plus
    the number of rows filled. A gap is counted under exactly one of
    ``interpolated``, ``onset``, ``offset``, ``frame_skip`` and ``no_contact``.
    ``empty_share_single_vertex`` is a subset of ``interpolated``: the gaps
    whose morph gave at least one cluster the single-vertex rule of
    ``surface_morph.nearest_share``.
    """

    interpolated: int
    onset: int
    offset: int
    frame_skip: int
    no_contact: int
    rows_interpolated: int
    empty_share_single_vertex: int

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


def classify_gaps(
    rows: np.ndarray, frames: np.ndarray, contacts_per_anchor: np.ndarray,
) -> Tuple[Dict[str, int], List[int]]:
    """Apply the gap rule to validated anchors.

    Args:
        rows, frames: As returned by :func:`validate_anchors`.
        contacts_per_anchor: Number of contacts on each anchor (0 = none).

    Returns:
        ``(reasons, to_fill)``: the count of left-empty gaps per reason in
        :data:`GAP_REASONS`, and the anchor positions ``k`` whose gap to
        ``k + 1`` is interpolable. Adjacent anchor rows form no gap and are in
        neither.
    """
    if len(contacts_per_anchor) != len(rows):
        raise ValueError(
            f"{len(contacts_per_anchor)} contact counts for {len(rows)} anchors"
        )
    reasons = {reason: 0 for reason in GAP_REASONS}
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
