#!/usr/bin/env python
"""Geodesic interpolation of contact points across kinect->neural merge gaps.

When the kinect contact data is merged with the higher-rate neural recording,
each kinect frame lands on one row and the rows in between are empty (a gap of
~33 rows). This script fills those gaps by morphing the contact set from one
kinect frame to the next *along the forearm surface*.

Every interpolated point is an actual vertex of the forearm point cloud, so no
interpolated contact can ever fall outside the point-cloud domain (no cutting
through the arm, no floating points).

The surface machinery — kNN graph, on-demand geodesics, clustering, contact-mode
detection, cluster pairing and the morph itself — lives in ``surface_morph.py``
and is shared with ``interpolate_depth_field.py``. See that module for the
method and for how one-finger and whole-hand blocks are told apart. This file
holds only what is specific to the ``contact_points`` column: reading it,
walking the morph into positions, and writing it back.

Anchor and gap rule
-------------------
An *anchor row* is a row that carries a kinect frame; the caller passes the
anchor rows and their kinect frame indices in (the CLI takes them from the
rows where ``frame_index`` is not null). The rows strictly between two
consecutive anchors form a gap, and a gap is interpolated only when the two
frame indices differ by exactly 1 **and** both anchors have at least one
contact point. Every other gap is left as it is and counted by reason:

* ``frame_skip`` - the frame indices differ by more than 1 (a kinect frame is
  missing, whatever the contacts);
* ``onset``      - adjacent frames, the earlier one has no contact;
* ``offset``     - adjacent frames, the later one has no contact;
* ``no_contact`` - adjacent frames, neither has a contact.

The rule is implemented once, in ``interpolation_rules.py``, and shared with
``interpolate_depth_field.py``.

Rows before the first and after the last anchor are never filled (no
extrapolation). Rows without a nerve time (a head or tail of the block outside
the nerve recording) are left out, their anchors included, before the gap rule
runs; they are counted as ``no_nerve_time_rows`` and ``no_nerve_time_anchors``
(Decision J; ``interpolation_rules.clip_anchors_to_nerve_span``). Anchor rows are copied through verbatim, and the
``<column>_is_interpolated`` flag marks the filled rows.

Depth
-----
The penetration depth is carried with the positions (Decision G of the plan).
The block's depth-field rows (``*_contact_depth_field_*.parquet``, read by the
caller) hold one row per contact point of each contacting frame, in the order
of that frame's ``contact_points`` cell; the join is by that order, and both
the count and the ``vertex_id`` of every point are asserted
(:func:`align_measured_depths`). Duplicate vertices of an anchor keep the
deepest depth. Along each morph path the depth is blended linearly between the
path's two endpoint depths, converging paths keep the deepest, and every
blended depth must lie within its two anchors' measured range. The output
column (``contact_depths_interpolated`` in the CLI) holds, per row, the signed
depth of each point of ``<column>_interpolated`` in the same order, at full
float64 precision: the measured depths on anchor rows, the blended depths on
filled rows.

An interpolated gap whose morph needed the single-vertex rule of
``surface_morph.nearest_share`` (an empty nearest-cluster share, whole-hand
blocks) is still interpolated, and additionally counted under
``empty_share_single_vertex``.

Usage
-----
``interpolate_contact_column`` is the pure entry point (DataFrame + anchors +
surface in, DataFrame + gap counts out). ``main()`` is a thin CLI over it, run
as a module with ``code/src`` importable (``pip install -e .``)::

    python -m postprocessing.contact_interpolation.interpolate_contact_points \\
        --ply <forearm.ply> --contacts <block.csv> ... \\
        --depth-fields <block_contact_depth_field.parquet> ... --outdir <dir>
"""
from __future__ import annotations

import argparse
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .interpolation_rules import (
    GAP_REASONS,
    GapReasonCounts,
    aggregate_by_key,
    anchor_rows_from_frame_index,
    check_reference_vertex_count,
    check_vertex_ids_in_range,
    classify_gaps,
    clip_anchors_to_nerve_span,
    depths_at_vertices,
    require_depths_within,
    require_on_surface,
    validate_anchors,
)
from .interpolate_depth_field import load_depth_field
from .surface_morph import (
    DEFAULT_CLUSTER_EPS,
    DEFAULT_K,
    DEFAULT_MIN_CLUSTER,
    GeodesicCache,
    Point,
    SurfaceModel,
    build_surface_model,
    detect_contact_mode,
    load_forearm_vertices,
    morph_paths,
    parse_contact_point_cells,
    serialize_contact_points,
    walk_fractions,
)

logger = logging.getLogger(__name__)

# CLI defaults only; the pure functions below take every parameter explicitly.
CONTACT_COL = "contact_points"
DEPTH_OUTPUT_COL = "contact_depths_interpolated"  # signed depth of each output point
AREA_COL = "contact_area_metadata"  # optional; logged as a cross-check on the detected mode
DEFAULT_FRAME_COL = "frame_index"  # non-null exactly on kinect-frame (anchor) rows
DEFAULT_PRECISION = 1  # decimals; matches the input's ~0.1 mm precision
DEFAULT_TIME_COL = "time_nerve"  # dense (neural-rate) time column carried into the output
# Plan contact-interpolation-import, Success Criteria; precedent in the
# knowledge-base note bug-rf-explorer-nearest-vertex-distance.md.
DEFAULT_MAX_SURFACE_DISTANCE_MM = 15.0
DEFAULT_GEODESIC_CACHE_SOURCES = 2000  # ~430 MB of cached rows at 17 929 vertices
CONTACT_MODES = ("auto", "single", "multi")
# Several depths on one vertex (duplicate contact points of an anchor, or morph
# paths converging inside a gap) keep the deepest, i.e. the minimum signed depth:
# the rule of the depth-field viewers (np.maximum.at on the penetration, in
# merging/contact_depth_field_series.py) and the default of interpolate_depth_field.
DEPTH_AGGREGATE = "min"


class VertexDepths(NamedTuple):
    """One anchor's measured depth per contact vertex: ids sorted and unique."""

    vertex_id: np.ndarray  # int64, strictly increasing
    signed_depth_mm: np.ndarray  # float64, negative = penetrating


class AlignedDepths(NamedTuple):
    """The measured depth of every anchor contact point (:func:`align_measured_depths`).

    ``vertex_id`` and ``signed_depth_mm`` are aligned with the parsed anchor
    points (cell order, duplicates kept); ``per_vertex`` holds one
    :class:`VertexDepths` per anchor.
    """

    vertex_id: np.ndarray  # int64
    signed_depth_mm: np.ndarray  # float64
    per_vertex: List[VertexDepths]


@dataclass(frozen=True)
class MeasuredDepths:
    """The depth-field rows of one block, in the depth field's own row order.

    One row per measured contact point, keyed by kinect frame. Within a frame
    the rows must follow the order of that anchor's ``contact_points`` cell
    (checked by :func:`align_measured_depths`). The caller reads them from the
    depth-field parquet; this module does not know that file.
    """

    frame_index: np.ndarray
    vertex_id: np.ndarray
    signed_depth_mm: np.ndarray


def blend_path_depths(d_source: np.ndarray, d_target: np.ndarray,
                      fractions: Sequence[float]) -> np.ndarray:
    """Depth along each path at each fraction: ``(1 - t) * d_source + t * d_target``.

    Returns a (paths, fractions) array; ``t = 0`` gives ``d_source`` and
    ``t = 1`` gives ``d_target`` exactly.
    """
    d_source = np.asarray(d_source, dtype=np.float64)
    d_target = np.asarray(d_target, dtype=np.float64)
    t = np.asarray(fractions, dtype=np.float64)
    return (1.0 - t)[None, :] * d_source[:, None] + t[None, :] * d_target[:, None]


def interpolate_between(
    vertices: np.ndarray,
    geodesics: GeodesicCache,
    tree: cKDTree,
    start_points: Sequence[Point],
    end_points: Sequence[Point],
    n_inner: int,
    cluster_eps: Optional[float] = None,
    min_cluster_size: int = DEFAULT_MIN_CLUSTER,
    *,
    start_depths: VertexDepths,
    end_depths: VertexDepths,
) -> Tuple[List[np.ndarray], List[np.ndarray], int]:
    """Morph ``start_points`` into ``end_points`` over ``n_inner`` rows.

    Depth is carried along each path: the vertex a path reaches at fraction
    ``t`` gets ``(1 - t) * d_source + t * d_target``, where ``d_source`` and
    ``d_target`` are the measured depths of the path's two endpoint vertices.
    Several paths landing on one vertex keep the deepest (:data:`DEPTH_AGGREGATE`,
    order-independent). Every blended depth must lie within the two anchors'
    measured range.

    Returns the ``n_inner`` vertex-id arrays (int64, sorted and unique: the
    vertices the contacts occupy on that row), the matching ``n_inner``
    signed-depth arrays (one per vertex, same order) and the number of cluster
    shares that needed the single-vertex rule (see
    ``surface_morph.nearest_share``). The positions are ``vertices[ids]``.
    """
    if n_inner <= 0:
        return [], [], 0

    morph = morph_paths(vertices, geodesics, tree, start_points, end_points,
                        cluster_eps, min_cluster_size)
    paths = morph.paths
    if not paths:
        raise ValueError(
            f"no morph path between {len(start_points)} start and {len(end_points)} end "
            "contact(s); both endpoints of an interpolated gap must carry contacts"
        )

    fractions = [step / (n_inner + 1) for step in range(1, n_inner + 1)]
    # One walk per path across every fraction, so each path's arc length is
    # measured once instead of once per row.
    landed = np.array([walk_fractions(path, vertices, fractions) for path in paths],
                      dtype=np.int64).reshape(len(paths), n_inner)

    d_source = depths_at_vertices(np.array([p[0] for p in paths]), *start_depths, "path start")
    d_target = depths_at_vertices(np.array([p[-1] for p in paths]), *end_depths, "path end")
    blended = blend_path_depths(d_source, d_target, fractions)

    step_ids: List[np.ndarray] = []
    depths: List[np.ndarray] = []
    for step in range(n_inner):
        # Sorted unique ids: the same vertex list as sorted(set(landed)).
        ids, values = aggregate_by_key(landed[:, step], blended[:, step], DEPTH_AGGREGATE)
        require_depths_within(values, start_depths.signed_depth_mm, end_depths.signed_depth_mm,
                              f"row {step + 1} of {n_inner}")
        step_ids.append(ids)
        depths.append(values)
    return step_ids, depths, morph.empty_share_single_vertex


def align_measured_depths(
    coords: np.ndarray,
    offsets: np.ndarray,
    anchor_frames: np.ndarray,
    measured: MeasuredDepths,
    tree: cKDTree,
    source: str,
) -> "AlignedDepths":
    """Attach the measured depth to every contact point of every anchor.

    The depth field holds, for each contacting kinect frame, one row per point
    of that frame's ``contact_points`` cell, in the same order. The join is by
    that order, never by coordinate value (the two store the same point to
    within ~0.1 mm). Both halves of the claim are asserted: each anchor has as
    many depth rows as contact points, and the k-th depth row's ``vertex_id``
    is the forearm vertex nearest to the k-th contact point.

    Args:
        coords, offsets: The parsed anchor cells (``parse_contact_point_cells``).
        anchor_frames: Kinect frame index of each anchor, strictly increasing.
        measured: The block's depth-field rows.
        tree: KD-tree over the forearm vertices ``vertex_id`` indexes.
        source: Names the block in error messages.

    Returns:
        :class:`AlignedDepths`: the ``vertex_id`` and signed depth of each
        parsed point (aligned with ``coords``, i.e. the depth-field rows of
        each frame in file order), and per anchor its :class:`VertexDepths`
        (duplicate vertices reduced by :data:`DEPTH_AGGREGATE`).

    Raises:
        ValueError: on unequal array lengths, a non-finite depth, a depth row
            whose frame is not an anchor, a count mismatch, or a misaligned
            ``vertex_id``.
    """
    frame_of = np.asarray(measured.frame_index)
    ids = np.asarray(measured.vertex_id)
    depths = np.asarray(measured.signed_depth_mm, dtype=np.float64)
    if not (frame_of.ndim == ids.ndim == depths.ndim == 1
            and len(frame_of) == len(ids) == len(depths)):
        raise ValueError(f"{source}: measured depth arrays must be 1-D and of equal length "
                         f"({frame_of.shape}, {ids.shape}, {depths.shape})")
    check_vertex_ids_in_range(ids, len(tree.data), source)
    if not np.isfinite(depths).all():
        bad = int(np.flatnonzero(~np.isfinite(depths))[0])
        raise ValueError(f"{source}: non-finite measured depth {depths[bad]} at frame {frame_of[bad]}")
    orphan = np.setdiff1d(np.unique(frame_of), anchor_frames)
    if orphan.size:
        raise ValueError(f"{source}: {orphan.size} depth-field frame(s) have no anchor row "
                         f"(first: {orphan[:5].tolist()})")

    # Group by frame; the stable sort keeps each frame's rows in file order.
    order = np.argsort(frame_of, kind="stable")
    frame_sorted = frame_of[order].astype(np.int64)
    lo = np.searchsorted(frame_sorted, anchor_frames, side="left")
    hi = np.searchsorted(frame_sorted, anchor_frames, side="right")
    n_points = np.diff(offsets)
    mismatch = (hi - lo) != n_points
    if mismatch.any():
        k = int(np.flatnonzero(mismatch)[0])
        raise ValueError(
            f"{source}: frame {int(anchor_frames[k])} has {int(n_points[k])} contact point(s) "
            f"but {int(hi[k] - lo[k])} depth-field row(s); they must match one to one"
        )
    ids_aligned = np.empty(len(coords), dtype=np.int64)
    point_depths = np.empty(len(coords), dtype=np.float64)
    for k in np.flatnonzero(n_points).tolist():
        take = order[lo[k]:hi[k]]
        ids_aligned[offsets[k]:offsets[k + 1]] = ids[take]
        point_depths[offsets[k]:offsets[k + 1]] = depths[take]
    if len(coords):
        _, nearest = tree.query(coords)
        misaligned = nearest != ids_aligned
        if misaligned.any():
            i = int(np.flatnonzero(misaligned)[0])
            k = int(np.searchsorted(offsets, i, side="right")) - 1
            raise ValueError(
                f"{source}: frame {int(anchor_frames[k])}, point {i - int(offsets[k])}: the "
                f"depth row names vertex {int(ids_aligned[i])} but the contact point's "
                f"nearest vertex is {int(nearest[i])} ({int(misaligned.sum())} misaligned "
                "point(s)); the depth field and the contact column are not in the same order"
            )
    per_vertex = [
        VertexDepths(*aggregate_by_key(ids_aligned[offsets[k]:offsets[k + 1]],
                                       point_depths[offsets[k]:offsets[k + 1]], DEPTH_AGGREGATE))
        for k in range(len(anchor_frames))
    ]
    return AlignedDepths(ids_aligned, point_depths, per_vertex)


_DEPTH_CELL = re.compile(r"\[([^\[\]]*)\]")


def serialize_depths(depths: np.ndarray) -> str:
    """``[d1 d2 ...]`` at full precision: ``repr`` round-trips every float64."""
    return "[" + " ".join(repr(value) for value in np.asarray(depths, np.float64).tolist()) + "]"


def parse_depth_cells(cells: Sequence, labels: Sequence[str]) -> Tuple[np.ndarray, np.ndarray]:
    """Parse :func:`serialize_depths` cells into one flat array plus offsets.

    Raises ``ValueError`` (naming the cell's label) on a non-string or
    malformed cell, or a non-finite value.
    """
    if len(cells) != len(labels):
        raise ValueError(f"{len(cells)} cells but {len(labels)} labels")
    parts: List[np.ndarray] = []
    offsets = np.zeros(len(cells) + 1, dtype=np.int64)
    for i, (cell, label) in enumerate(zip(cells, labels)):
        match = _DEPTH_CELL.fullmatch(cell.strip()) if isinstance(cell, str) else None
        if match is None:
            raise ValueError(f"{label}: depth cell {cell!r} is not of the form '[d1 d2 ...]'")
        try:
            values = np.array([float(v) for v in match.group(1).split()], dtype=np.float64)
        except ValueError as exc:
            raise ValueError(f"{label}: depth cell {cell!r}: {exc}") from exc
        if not np.isfinite(values).all():
            raise ValueError(f"{label}: depth cell {cell!r} holds a non-finite value")
        parts.append(values)
        offsets[i + 1] = offsets[i] + len(values)
    flat = np.concatenate(parts) if parts else np.empty(0, dtype=np.float64)
    return flat, offsets


def drop_measured_frames(measured: MeasuredDepths, frames: np.ndarray) -> Tuple[MeasuredDepths, int]:
    """``measured`` without the rows of ``frames``, and how many rows were dropped."""
    frame_of = np.asarray(measured.frame_index)
    drop = np.isin(frame_of, np.asarray(frames))
    kept = MeasuredDepths(frame_of[~drop], np.asarray(measured.vertex_id)[~drop],
                          np.asarray(measured.signed_depth_mm)[~drop])
    return kept, int(drop.sum())


# --------------------------------------------------------------------- driver

# Columns of the long-form morph table (:class:`ContactMorph`).
MORPH_ROW_COL = "row"
MORPH_VERTEX_COL = "vertex_id"
MORPH_DEPTH_COL = "signed_depth_mm"
MORPH_MEASURED_COL = "is_measured"
MORPH_TABLE_COLUMNS = (MORPH_ROW_COL, MORPH_VERTEX_COL, MORPH_DEPTH_COL, MORPH_MEASURED_COL)


@dataclass(frozen=True)
class ContactMorph:
    """Everything the contact morph of one block produced.

    ``table`` is the long form, the one record both outputs derive from
    (Decision M of the plan): one row per contact point, columns
    :data:`MORPH_TABLE_COLUMNS` (``row`` int64 positional row of the block,
    ``vertex_id`` int64 forearm vertex, ``signed_depth_mm`` float64,
    ``is_measured`` bool), stably sorted by ``row``.

    * Measured rows (``is_measured``): every contact point of every anchor
      inside the nerve-recorded span, in the order of its ``contact_points``
      cell (= the depth-field rows of that frame, in file order), duplicates
      kept; ``vertex_id`` and depth as measured.
    * Filled rows: every row of an interpolated gap, one entry per distinct
      vertex the morph occupies (ids sorted), with the blended depth.

    ``columns`` holds the three string columns of the review harness
    (``<column>_interpolated``, ``<column>_is_interpolated`` and the depth
    column), derived from ``table`` by :func:`contact_cells_from_morph`.
    ``contact_mode`` is the mode the morph used (``None`` when no gap was
    interpolable, so no mode was needed or detected).
    """

    columns: pd.DataFrame
    table: pd.DataFrame
    counts: GapReasonCounts
    contact_mode: Optional[str]


def _morph_table(rows: Sequence[np.ndarray], ids: Sequence[np.ndarray],
                 depths: Sequence[np.ndarray], measured: Sequence[np.ndarray]) -> pd.DataFrame:
    """Concatenate table parts and sort them stably by row."""
    row = np.concatenate([np.asarray(r, np.int64) for r in rows])
    vertex = np.concatenate([np.asarray(v, np.int64) for v in ids])
    depth = np.concatenate([np.asarray(d, np.float64) for d in depths])
    flag = np.concatenate([np.asarray(m, bool) for m in measured])
    if not (len(row) == len(vertex) == len(depth) == len(flag)):
        raise ValueError(f"morph table parts of unequal length ({len(row)}, {len(vertex)}, "
                         f"{len(depth)}, {len(flag)})")
    order = np.argsort(row, kind="stable")
    return pd.DataFrame({MORPH_ROW_COL: row[order], MORPH_VERTEX_COL: vertex[order],
                         MORPH_DEPTH_COL: depth[order], MORPH_MEASURED_COL: flag[order]})


def contact_cells_from_morph(
    table: pd.DataFrame,
    n_rows: int,
    anchor_rows: np.ndarray,
    anchor_cells: np.ndarray,
    vertices: np.ndarray,
    precision: Optional[int],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The review harness's string cells, derived from the morph table.

    Args:
        table: :attr:`ContactMorph.table`.
        n_rows: Rows of the block.
        anchor_rows: The anchors inside the nerve-recorded span.
        anchor_cells: Their input ``contact_points`` cells, copied verbatim.
        vertices: The forearm ``vertex_id`` indexes.
        precision: Decimals of the filled coordinates (``None`` = full).

    Returns:
        ``(points, depths, is_interpolated)`` over all ``n_rows`` rows. Anchor
        rows: the input cell (the same string object) and the measured depths
        of its points in cell order (``[]`` for an anchor without contact).
        Filled rows: ``vertices[ids]`` serialised at ``precision`` and the
        blended depths, and the flag True. Every other row: NaN and False.

    Raises:
        ValueError: if the table is not sorted by row, mixes measured and
            filled entries on one row, or has measured entries off an anchor
            (or filled entries on one).
    """
    points = np.full(n_rows, np.nan, dtype=object)
    depth_cells = np.full(n_rows, np.nan, dtype=object)
    filled = np.zeros(n_rows, dtype=bool)
    anchor_rows = np.asarray(anchor_rows, dtype=np.int64)
    points[anchor_rows] = anchor_cells
    depth_cells[anchor_rows] = "[]"  # an anchor without contact has no table entry

    row = table[MORPH_ROW_COL].to_numpy(np.int64)
    ids = table[MORPH_VERTEX_COL].to_numpy(np.int64)
    depths = table[MORPH_DEPTH_COL].to_numpy(np.float64)
    measured = table[MORPH_MEASURED_COL].to_numpy(bool)
    if len(row) and (np.diff(row) < 0).any():
        raise ValueError("morph table is not sorted by row")
    starts = np.flatnonzero(np.r_[True, row[1:] != row[:-1]]) if len(row) else np.empty(0, np.int64)
    stops = np.r_[starts[1:], len(row)].astype(np.int64)
    is_anchor = np.zeros(n_rows, dtype=bool)
    is_anchor[anchor_rows] = True
    for a, b in zip(starts.tolist(), stops.tolist()):
        r = int(row[a])
        kinds = measured[a:b]
        if kinds.all() != kinds.any():
            raise ValueError(f"row {r}: the morph table mixes measured and filled entries")
        if bool(kinds[0]) != bool(is_anchor[r]):
            raise ValueError(f"row {r}: {'measured' if kinds[0] else 'filled'} morph entries, "
                             f"but the row {'is not' if kinds[0] else 'is'} an anchor")
        depth_cells[r] = serialize_depths(depths[a:b])
        if not kinds[0]:
            points[r] = serialize_contact_points(vertices[ids[a:b]], precision=precision)
            filled[r] = True
    return points, depth_cells, filled


def interpolate_contact_morph(
    frame: pd.DataFrame,
    anchor_rows: np.ndarray,
    anchor_frames: np.ndarray,
    surface: SurfaceModel,
    *,
    times: np.ndarray,
    column: str,
    precision: Optional[int],
    contact_mode: str,
    cluster_eps: float,
    min_cluster_size: int,
    max_surface_distance_mm: float,
    measured_depths: MeasuredDepths,
    depth_output_column: str,
    source: str,
) -> ContactMorph:
    """Fill the interpolable gaps of ``frame[column]`` along the forearm surface.

    Depth is carried with the positions (Decision G of the plan): every point
    of every anchor gets its measured depth (:func:`align_measured_depths`),
    and every filled point the depth blended along its morph path
    (:func:`interpolate_between`). The morph is recorded once, as the long-form
    table of :class:`ContactMorph`; the string columns are derived from it
    (:func:`contact_cells_from_morph`), so the pipeline stage's parquet (built
    from the table) and the review CSV (the columns) cannot disagree.

    Args:
        frame: One block, rows in file order. Only ``frame[column]`` is read.
        anchor_rows: Positional rows that carry a kinect frame, strictly
            increasing (see :func:`anchor_rows_from_frame_index`).
        anchor_frames: The kinect frame index of each anchor row, strictly
            increasing.
        surface: The forearm the contacts lie on (:func:`build_surface_model`).
        times: The block's nerve time, one value per row (NaN outside the
            nerve recording). Anchors outside the nerve-recorded span are left
            out (``interpolation_rules.clip_anchors_to_nerve_span``).
        column: The contact-points column.
        precision: Decimals of the filled coordinates (``None`` = full).
        contact_mode: ``'auto'``, ``'single'`` or ``'multi'``.
        cluster_eps: Patch clustering distance, in the data's units (mm).
        min_cluster_size: Patches smaller than this are absorbed.
        max_surface_distance_mm: Every morph endpoint and every filled point
            must lie within this distance of a forearm vertex.
        measured_depths: The block's depth-field rows (one per anchor contact
            point, in cell order within a frame).
        depth_output_column: Name of the output depth column.
        source: Names the block in error and log messages.

    Returns:
        :class:`ContactMorph`. Its ``columns`` frame has ``frame``'s index and
        three columns: ``<column>_interpolated`` (anchor rows: the input cell,
        the same string object; filled rows: the morphed contacts; every other
        row: NaN), ``<column>_is_interpolated`` (bool, True only on filled
        rows) and ``depth_output_column`` (the signed depth, mm, of each point
        of ``<column>_interpolated``, in the same order, as ``[d1 d2 ...]``:
        the measured depths on anchor rows, the blended depths on filled rows,
        NaN elsewhere). Anchor rows outside the nerve-recorded span are treated
        like other unfilled rows: NaN in both output columns, flag False, and
        no table entry. The row count is that of ``frame``.

    Raises:
        ValueError: on invalid anchors, a row without a nerve time inside the
            nerve-recorded span, an unparsable or non-string anchor cell,
            a contact value on a non-anchor row, an unknown ``contact_mode``, or
            a point off the surface, depth rows that do not match the anchor
            points one to one, or a blended depth outside its anchors' range.
        RuntimeError: when two contacts cannot be joined over the surface.
    """
    if column not in frame.columns:
        raise KeyError(f"{source}: '{column}' not found. Columns: {list(frame.columns)}")
    if contact_mode not in CONTACT_MODES:
        raise ValueError(f"{source}: contact_mode {contact_mode!r} not in {CONTACT_MODES}")
    all_rows, all_frames = validate_anchors(len(frame), anchor_rows, anchor_frames, source)
    if len(np.asarray(times)) != len(frame):
        raise ValueError(f"{source}: {len(np.asarray(times))} times for {len(frame)} rows")
    span = clip_anchors_to_nerve_span(times, all_rows, all_frames, source)
    rows, frames = span.rows, span.frames
    measured_depths, n_depth_rows_dropped = drop_measured_frames(measured_depths,
                                                                 span.excluded_frames)

    cells = frame[column].to_numpy(dtype=object)
    off_anchor = np.ones(len(cells), dtype=bool)
    off_anchor[all_rows] = False
    stray = off_anchor & ~pd.isna(cells)
    if stray.any():
        row = int(np.flatnonzero(stray)[0])
        raise ValueError(
            f"{source}: row {row} is not a kinect-frame row but carries {column} = "
            f"{cells[row]!r}; the anchor rows and the contact column disagree"
        )

    labels = [f"{source}: row {r} (frame {f})" for r, f in zip(rows.tolist(), frames.tolist())]
    coords, offsets = parse_contact_point_cells(cells[rows], labels=labels)
    counts_per_anchor = np.diff(offsets)
    aligned = align_measured_depths(coords, offsets, frames, measured_depths, surface.tree, source)

    def anchor_points(k: int) -> np.ndarray:
        return coords[offsets[k]:offsets[k + 1]]

    # Classify every gap first, so the mode is detected only when needed.
    reasons, to_fill = classify_gaps(rows, frames, counts_per_anchor)

    # Measured entries: every anchor point, in cell order, duplicates kept.
    part_rows = [np.repeat(rows, counts_per_anchor)]
    part_ids = [aligned.vertex_id]
    part_depths = [aligned.signed_depth_mm]
    part_measured = [np.ones(len(coords), dtype=bool)]
    n_rows_filled = 0
    n_empty_share_gaps = 0
    mode_used: Optional[str] = None

    if to_fill:
        # One decision per block, held for the whole block.
        mode = contact_mode
        if mode == "auto":
            mode = detect_contact_mode(
                [anchor_points(k) for k in range(len(rows))], cluster_eps, min_cluster_size,
            )
        else:
            logger.info("  contact mode forced to '%s'", mode)
        mode_used = mode
        eps = cluster_eps if mode == "multi" else None

        for k in to_fill:
            r0, r1, f0, f1 = int(rows[k]), int(rows[k + 1]), int(frames[k]), int(frames[k + 1])
            where = f"{source}: gap rows {r0 + 1}-{r1 - 1} (frames {f0} -> {f1})"
            start, end = anchor_points(k), anchor_points(k + 1)
            require_on_surface(np.vstack([start, end]), surface.tree,
                                max_surface_distance_mm, f"{where}, endpoint contacts")
            n_inner = r1 - r0 - 1
            try:
                step_ids, step_depths, n_single_vertex = interpolate_between(
                    surface.vertices, surface.geodesics, surface.tree,
                    start, end, n_inner, cluster_eps=eps, min_cluster_size=min_cluster_size,
                    start_depths=aligned.per_vertex[k], end_depths=aligned.per_vertex[k + 1],
                )
            except (ValueError, RuntimeError) as exc:
                raise type(exc)(f"{where}: {exc}") from exc
            n_empty_share_gaps += int(n_single_vertex > 0)

            gap_ids = np.concatenate(step_ids)
            emitted_coords = surface.vertices[gap_ids]
            if precision is not None:
                emitted_coords = np.round(emitted_coords, precision)  # as written
            require_on_surface(emitted_coords, surface.tree, max_surface_distance_mm,
                                f"{where}, interpolated contacts")
            part_rows.append(np.repeat(np.arange(r0 + 1, r1, dtype=np.int64),
                                       [len(ids) for ids in step_ids]))
            part_ids.append(gap_ids)
            part_depths.append(np.concatenate(step_depths))
            part_measured.append(np.zeros(len(gap_ids), dtype=bool))
            n_rows_filled += n_inner

    table = _morph_table(part_rows, part_ids, part_depths, part_measured)
    output, depth_output, filled = contact_cells_from_morph(
        table, len(cells), rows, cells[rows], surface.vertices, precision)
    if int(filled.sum()) != n_rows_filled:
        raise RuntimeError(f"{source}: {int(filled.sum())} row(s) flagged interpolated but "
                           f"{n_rows_filled} row(s) filled")

    counts = GapReasonCounts(interpolated=len(to_fill), rows_interpolated=n_rows_filled,
                             empty_share_single_vertex=n_empty_share_gaps,
                             no_nerve_time_rows=span.no_nerve_time_rows,
                             no_nerve_time_anchors=span.no_nerve_time_anchors, **reasons)
    logger.info(
        "%s: %d anchors; %d gaps interpolated (%d rows; %d with an empty cluster share "
        "given the single nearest vertex); left empty: %s",
        source, len(rows), counts.interpolated, counts.rows_interpolated,
        counts.empty_share_single_vertex,
        ", ".join(f"{reason}={reasons[reason]}" for reason in GAP_REASONS),
    )
    if span.no_nerve_time_rows:
        logger.warning(
            "%s: %d row(s) without a nerve time outside rows %d-%d, left out with their %d "
            "anchor(s) (Kinect frames %s) and %d depth-field row(s)",
            source, span.no_nerve_time_rows, span.span_start, span.span_stop - 1,
            span.no_nerve_time_anchors, _frame_range(span.excluded_frames),
            n_depth_rows_dropped,
        )
    columns = pd.DataFrame(
        {f"{column}_interpolated": output, f"{column}_is_interpolated": filled,
         depth_output_column: depth_output},
        index=frame.index,
    )
    return ContactMorph(columns=columns, table=table, counts=counts, contact_mode=mode_used)


def interpolate_contact_column(
    frame: pd.DataFrame,
    anchor_rows: np.ndarray,
    anchor_frames: np.ndarray,
    surface: SurfaceModel,
    **options,
) -> Tuple[pd.DataFrame, GapReasonCounts]:
    """:func:`interpolate_contact_morph`, returning only ``(columns, counts)``.

    The review harness's entry point; the keyword arguments are those of
    :func:`interpolate_contact_morph`, all required.
    """
    morph = interpolate_contact_morph(frame, anchor_rows, anchor_frames, surface, **options)
    return morph.columns, morph.counts


def _frame_range(frames: np.ndarray) -> str:
    return f"{int(frames[0])}-{int(frames[-1])}" if len(frames) else "none"


# ---------------------------------------------------------------------- I/O

def read_parquet_metadata(parquet_path: Path) -> dict:
    """The key/value metadata of a parquet file, decoded to str."""
    import pyarrow.parquet as pq

    raw = pq.ParquetFile(parquet_path).schema_arrow.metadata or {}
    return {key.decode(): value.decode() for key, value in raw.items()}


def read_measured_depths(parquet_path: Path) -> MeasuredDepths:
    """The depth-field rows of one block, in file order.

    Read through ``load_depth_field``, which asserts the sidecar's contract
    (schema version with ``vertex_id``, ``units = mm``, ``sign_convention =
    negative_is_penetrating``, column dtypes).
    """
    table, _ = load_depth_field(parquet_path)
    return MeasuredDepths(
        frame_index=table["frame_index"].to_numpy(np.int64),
        vertex_id=table["vertex_id"].to_numpy(np.int64),
        signed_depth_mm=table["signed_depth_mm"].to_numpy(np.float64),
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ply", required=True, type=Path,
                        help="Forearm point cloud of the same stage as the CSVs "
                             "(e.g. forearm_rf_centered/<session>_forearm.ply)")
    parser.add_argument("--contacts", required=True, nargs="+", type=Path,
                        help="One or more block CSVs containing the contact column")
    parser.add_argument("--depth-fields", required=True, nargs="+", type=Path,
                        help="The *_contact_depth_field_*.parquet of each block, in the same "
                             "order as --contacts: its reference_ply_vertex_count and its "
                             "per-point signed_depth_mm (carried into the output)")
    parser.add_argument("--outdir", required=True, type=Path, help="Output directory")
    parser.add_argument("--column", default=CONTACT_COL, help=f"Contact column (default: {CONTACT_COL})")
    parser.add_argument("--frame-col", default=DEFAULT_FRAME_COL,
                        help=f"Kinect frame-index column, non-null on anchor rows "
                             f"(default: {DEFAULT_FRAME_COL})")
    parser.add_argument("-k", type=int, default=DEFAULT_K, help=f"kNN neighbours (default: {DEFAULT_K})")
    parser.add_argument("--geodesic-cache-sources", type=int, default=DEFAULT_GEODESIC_CACHE_SOURCES,
                        help=f"Single-source geodesic rows kept in memory "
                             f"(default: {DEFAULT_GEODESIC_CACHE_SOURCES})")
    parser.add_argument("--precision", type=int, default=DEFAULT_PRECISION,
                        help=f"Decimals to round output coords (default: {DEFAULT_PRECISION}; -1 = full precision)")
    parser.add_argument("--time-col", default=DEFAULT_TIME_COL,
                        help=f"Dense time column to include as the first output column; it must "
                             f"exist (default: {DEFAULT_TIME_COL})")
    parser.add_argument("--contact-mode", choices=CONTACT_MODES, default="auto",
                        help="'single' = one contact patch per frame (one finger tip); "
                             "'multi' = several finger patches, morphed cluster-by-cluster "
                             "(whole hand); 'auto' (default) decides once per block")
    parser.add_argument("--cluster-eps", type=float, default=DEFAULT_CLUSTER_EPS,
                        help=f"Distance below which contact points join the same patch, in the "
                             f"data's units (default: {DEFAULT_CLUSTER_EPS} mm)")
    parser.add_argument("--min-cluster-size", type=int, default=DEFAULT_MIN_CLUSTER,
                        help=f"Patches smaller than this are absorbed into their nearest "
                             f"neighbour (default: {DEFAULT_MIN_CLUSTER} points)")
    parser.add_argument("--max-surface-distance-mm", type=float,
                        default=DEFAULT_MAX_SURFACE_DISTANCE_MM,
                        help=f"Raise if a morph endpoint or a filled point lies further than this "
                             f"from the forearm (default: {DEFAULT_MAX_SURFACE_DISTANCE_MM} mm)")
    args = parser.parse_args(argv)
    precision = None if args.precision is not None and args.precision < 0 else args.precision
    if len(args.depth_fields) != len(args.contacts):
        parser.error(f"{len(args.depth_fields)} --depth-fields for {len(args.contacts)} --contacts")

    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

    vertices = load_forearm_vertices(args.ply)
    for parquet in args.depth_fields:
        check_reference_vertex_count(len(vertices), read_parquet_metadata(parquet), parquet.name)
    surface = build_surface_model(vertices, k=args.k,
                                  max_cached_sources=args.geodesic_cache_sources)

    args.outdir.mkdir(parents=True, exist_ok=True)
    for csv_path, parquet in zip(args.contacts, args.depth_fields):
        frame = pd.read_csv(csv_path, low_memory=False)
        for required in (args.frame_col, args.time_col):
            if required not in frame.columns:
                raise KeyError(f"'{required}' not found in {csv_path.name}. Columns: {list(frame.columns)}")
        if AREA_COL in frame.columns:  # cross-check only; never drives the algorithm
            recorded = frame[AREA_COL].dropna().unique()
            logger.info("  (%s says: %s)", AREA_COL, ", ".join(map(str, recorded[:4])) or "-")

        rows, frames = anchor_rows_from_frame_index(frame[args.frame_col], csv_path.name)
        interpolated, _ = interpolate_contact_column(
            frame, rows, frames, surface,
            times=frame[args.time_col].to_numpy(np.float64),
            column=args.column, precision=precision, contact_mode=args.contact_mode,
            cluster_eps=args.cluster_eps, min_cluster_size=args.min_cluster_size,
            max_surface_distance_mm=args.max_surface_distance_mm,
            measured_depths=read_measured_depths(parquet), depth_output_column=DEPTH_OUTPUT_COL,
            source=csv_path.name,
        )
        result = pd.concat([frame[[args.time_col, args.frame_col]], interpolated], axis=1)
        destination = args.outdir / f"{csv_path.stem}_contact-interpolated.csv"
        result.to_csv(destination, index=False)
        logger.info("Wrote %s (%d rows)", destination.name, len(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
