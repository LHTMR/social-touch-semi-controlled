#!/usr/bin/env python
"""Geodesic interpolation of the contact *depth field* across merge gaps.

The companion to ``interpolate_contact_points.py``. That tool fills the gaps in
*where* the hand touched; this one fills the gaps in *how hard*, per point.

The depth field (``*_contact_depth_field_pca-xyz.parquet``) is long form: one row
per contact sample, carrying ``signed_depth_mm`` and the ``vertex_id`` of the
forearm vertex it sits on. Like the contact points it exists only on kinect
frames, so on the neural timeline it is a value every ~33 rows and nothing in
between.

Method
------
The morph used for contact points, from ``surface_morph.py``: cluster each
frame's contacts into patches, pair the patches, match contacts within a pair,
and walk each matched pair along the surface. The one addition is that each path
also carries a value. ``morph_paths`` gives paths whose first vertex is the
source and whose last is the target, so at fraction ``t`` along a path the
interpolated depth is

    (1 - t) * depth_at_source  +  t * depth_at_target

blended linearly while the *position* follows the geodesic. A point therefore
gets deeper or shallower as it slides across the arm, and never leaves it. Every
interpolated depth lies within [min, max] of the two anchors' depths; this is
asserted per gap.

Anchor and gap rule
-------------------
The rule of the contact tool, from ``interpolation_rules.py``. Anchors are the
merged-CSV rows whose ``frame_index`` is not null; an anchor's contacts are the
depth-field rows of that ``frame_index``. A gap between two consecutive anchors
is interpolated only when their frame indices differ by exactly 1 and both carry
contacts; every other gap is left empty and counted by reason (``onset``,
``offset``, ``frame_skip``, ``no_contact``). Gaps whose morph used the
single-vertex rule of ``surface_morph.nearest_share`` are still interpolated and
also counted under ``empty_share_single_vertex``.

Aggregation (duplicates and converging paths)
---------------------------------------------
A morph needs one value per vertex, and two situations give several:

* the input carries several rows for one ``(frame_index, vertex_id)`` at the
  same position but with different depths (8-19% of pairs; projection is a
  per-point nearest-vertex lookup with no uniqueness constraint);
* several morph paths land on one vertex at the same interpolated row.

Both are reduced by the same rule, ``aggregate``:

* ``min`` (the CLI default) = deepest, since negative is penetrating. It is the
  pipeline's own reading of "how hard was this piece of skin pressed": the
  merged CSV's ``contact_depth`` is ``-min(signed_depth_mm)`` over the frame, and
  the depth-field viewer keeps the deepest with ``np.maximum.at`` on
  penetration (``postprocessing/gui/stage_depth_field.py``,
  ``forearm_depth_scalars``). ``min`` of signed depth is ``max`` of penetration.
* ``max`` = shallowest.
* ``mean`` = sum / count per vertex.

All three are order-independent, bit for bit: the values of one vertex are
sorted before they are reduced, so a permuted input gives the same output.

Sign convention and units
-------------------------
``signed_depth_mm``, negative = penetrating, millimetres. The input must declare
``units = mm`` and ``sign_convention = negative_is_penetrating`` in its parquet
metadata, or reading it raises; both are carried into the output metadata.

Output
------
One parquet per block, long form like the input, schema
``contact_depth_field_interpolated`` version ``1`` (:data:`OUTPUT_COLUMN_DTYPES`):

    row              int32    index into the merged CSV / neural timeline
    time_nerve       float64  dense timestamp, for aligning to the nerve signal
    x, y, z          float32  forearm PLY vertex position (same space as the PLY)
    signed_depth_mm  float64  negative = penetrating, as the input
    vertex_id        int32    index into the reference forearm PLY
    is_measured      bool     True on anchor rows, False on interpolated rows

The table is unique on ``(row, vertex_id)`` and sorted by it. ``is_measured``
is the complement of the contact tool's ``contact_points_is_interpolated`` on
the rows present: anchor rows carry the input depths (aggregated per vertex;
with no duplicate, the input value itself), interpolated rows carry the morph,
and rows of a gap left empty carry no row at all. The writer follows the
conventions of ``contact_depth_field_io.py`` (``signed_depth_mm`` float64,
``x/y/z`` float32, ``vertex_id`` int32, schema and version in the metadata,
atomic write) and the reader raises on an unknown schema or version. That module
itself is not imported: its package root pulls in Open3D, OpenCV and PyQt5.

The metadata carries the input's forward (its ``schema_version`` and
``produced_by`` renamed ``source_schema_version`` and ``source_produced_by``),
plus the interpolation parameters, the gap-reason counts and the source commit
of Haonan's algorithm, ``e4c2649``. To view one with Haonan's plotting script,
rename ``row`` -> ``frame_index`` and ``time_nerve`` -> ``time_s``.

Known limitation: vertex sets differ from the contact tool on whole-hand blocks
-------------------------------------------------------------------------------
This tool clusters the *unique vertex ids* of a frame, after aggregation. The
contact tool clusters the raw CSV points, duplicates and ~0.1 mm offsets
included. Patch clustering, the minimum patch size and the matching therefore
see slightly different point sets, and on whole-hand (multi-patch) blocks the
two tools land on different vertex sets in ~3% of interpolated rows: ST13-01
block 02, 1670 of 56 361 rows, median Jaccard 0.94 on the rows that differ.
Single-finger blocks agree exactly (ST13-01 block 01: 28 515 of 28 515 rows).
The review video does not use this tool; depth for it is carried through the
contact morph. Documented in
``docs/development/plans/ideas/harden-depth-field-interpolation.md``.

Usage
-----
``interpolate_depth_table`` is the pure entry point (depth table + anchors +
times + surface in; table, gap counts and resolved contact mode out).
``main()`` is a thin CLI over it, with required paths only::

    python -m postprocessing.contact_interpolation.interpolate_depth_field \\
        --ply <forearm.ply> --fields <block_contact_depth_field.parquet> ... \\
        --merged <block_merged_data.csv> ... --outdir <dir>

Algorithm by Haonan (source commit ``e4c2649``); hardened to the fail-fast rules
by Basil, 2026-09-23.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .interpolation_rules import (
    GAP_REASONS,
    GapReasonCounts,
    anchor_rows_from_frame_index,
    check_reference_vertex_count,
    check_vertex_ids_in_range,
    classify_gaps,
    require_on_surface,
    validate_anchors,
)
from .surface_morph import (
    DEFAULT_CLUSTER_EPS,
    DEFAULT_K,
    DEFAULT_MIN_CLUSTER,
    SurfaceModel,
    build_surface_model,
    detect_contact_mode,
    load_forearm_vertices,
    morph_paths,
    walk_fractions,
)

logger = logging.getLogger(__name__)

DEPTH_COL = "signed_depth_mm"
VERTEX_COL = "vertex_id"
FRAME_COL = "frame_index"  # depth-field frame and merged-CSV anchor column
TIME_COL = "time_nerve"  # dense time column: required in the merged CSV, named so in the output
ROW_COL = "row"
MEASURED_COL = "is_measured"

AGGREGATES = ("min", "max", "mean")
CONTACT_MODES = ("auto", "single", "multi")
SOURCE_COMMIT = "e4c2649"  # Haonan's branch tip the algorithm was imported from
PRODUCED_BY = "postprocessing.contact_interpolation.interpolate_depth_field"

# Input: the contact-depth-field sidecar (contact_depth_field_io.py), schema
# versions that carry vertex_id.
INPUT_SCHEMA_VERSIONS = frozenset({"2"})
UNITS = "mm"
SIGN_CONVENTION = "negative_is_penetrating"
INPUT_COLUMN_DTYPES: Dict[str, np.dtype] = {
    FRAME_COL: np.dtype(np.int32),
    "time_s": np.dtype(np.float64),
    "x": np.dtype(np.float32),
    "y": np.dtype(np.float32),
    "z": np.dtype(np.float32),
    DEPTH_COL: np.dtype(np.float64),
    VERTEX_COL: np.dtype(np.int32),
}

# Output.
OUTPUT_SCHEMA = "contact_depth_field_interpolated"
OUTPUT_SCHEMA_VERSION = "1"
SUPPORTED_OUTPUT_SCHEMA_VERSIONS = frozenset({OUTPUT_SCHEMA_VERSION})
OUTPUT_COLUMN_DTYPES: Dict[str, np.dtype] = {
    ROW_COL: np.dtype(np.int32),
    TIME_COL: np.dtype(np.float64),
    "x": np.dtype(np.float32),
    "y": np.dtype(np.float32),
    "z": np.dtype(np.float32),
    DEPTH_COL: np.dtype(np.float64),
    VERTEX_COL: np.dtype(np.int32),
    MEASURED_COL: np.dtype(bool),
}
_OUTPUT_ARROW_SCHEMA = pa.schema([
    pa.field(ROW_COL, pa.int32()),
    pa.field(TIME_COL, pa.float64()),
    pa.field("x", pa.float32()),
    pa.field("y", pa.float32()),
    pa.field("z", pa.float32()),
    pa.field(DEPTH_COL, pa.float64()),
    pa.field(VERTEX_COL, pa.int32()),
    pa.field(MEASURED_COL, pa.bool_()),
])

# A blended depth (1 - t) * a + t * b can round one ULP past [a, b]; the bound
# check allows this much (1 pm) and no more.
DEPTH_BOUND_TOLERANCE_MM = 1e-9

# CLI defaults only; the pure functions take every parameter explicitly.
DEFAULT_AGGREGATE = "min"  # deepest; see the module docstring
# Plan contact-interpolation-import, Success Criteria (same bound as the contact tool).
DEFAULT_MAX_SURFACE_DISTANCE_MM = 15.0
DEFAULT_GEODESIC_CACHE_SOURCES = 2000  # ~430 MB of cached rows at 17 929 vertices
BLOCK_TAG = re.compile(r"block-order-?(\d+)")


# ------------------------------------------------------------- aggregation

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


def aggregate_duplicates(
    frames: np.ndarray, vertex_ids: np.ndarray, depths: np.ndarray, how: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One depth per ``(frame, vertex)``, sorted by frame then vertex."""
    frames = np.asarray(frames, dtype=np.int64)
    vertex_ids = np.asarray(vertex_ids, dtype=np.int64)
    if frames.size == 0:
        return frames.copy(), vertex_ids.copy(), np.asarray(depths, dtype=np.float64).copy()
    if frames.min() < 0 or vertex_ids.min() < 0:
        raise ValueError("frame indices and vertex ids must be non-negative")
    stride = int(vertex_ids.max()) + 1
    keys, values = aggregate_by_key(frames * stride + vertex_ids, depths, how)
    return keys // stride, keys % stride, values


# ------------------------------------------------------------------- morph

def _anchor_slices(
    frames_sorted: np.ndarray, anchor_frames: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """``[lo, hi)`` rows of ``frames_sorted`` holding each anchor's frame."""
    lo = np.searchsorted(frames_sorted, anchor_frames, side="left")
    hi = np.searchsorted(frames_sorted, anchor_frames, side="right")
    return lo, hi


def _depth_at(ids: np.ndarray, anchor_ids: np.ndarray, anchor_depths: np.ndarray, what: str) -> np.ndarray:
    """Depths of ``ids`` looked up in an anchor's sorted, unique ``anchor_ids``."""
    at = np.searchsorted(anchor_ids, ids)
    found = at < len(anchor_ids)
    found[found] = anchor_ids[at[found]] == ids[found]
    if not found.all():
        raise RuntimeError(f"{what}: vertex {int(ids[~found][0])} is not one of the anchor's contacts")
    return anchor_depths[at]


def interpolate_depth_table(
    table: pd.DataFrame,
    anchor_rows: np.ndarray,
    anchor_frames: np.ndarray,
    times: np.ndarray,
    surface: SurfaceModel,
    *,
    aggregate: str,
    contact_mode: str,
    cluster_eps: float,
    min_cluster_size: int,
    max_surface_distance_mm: float,
    source: str,
) -> Tuple[pd.DataFrame, GapReasonCounts, Optional[str]]:
    """Fill the interpolable gaps of one block's depth field along the forearm.

    Args:
        table: The block's depth field, long form, with at least
            ``frame_index``, ``x``, ``y``, ``z``, ``signed_depth_mm`` and
            ``vertex_id`` (as returned by :func:`load_depth_field`). Row order
            does not matter.
        anchor_rows: Merged-CSV rows that carry a kinect frame, strictly
            increasing (see ``anchor_rows_from_frame_index``).
        anchor_frames: The kinect frame index of each anchor row, strictly
            increasing (so no kinect frame spans two rows).
        times: The merged CSV's dense time column, one value per CSV row.
        surface: The forearm the ``vertex_id`` index (``build_surface_model``).
        aggregate: ``'min'``, ``'max'`` or ``'mean'``; see the module docstring.
        contact_mode: ``'auto'``, ``'single'`` or ``'multi'``.
        cluster_eps: Patch clustering distance, mm.
        min_cluster_size: Patches smaller than this are absorbed.
        max_surface_distance_mm: Every input point must lie within this
            distance of the PLY vertex its ``vertex_id`` names, and every
            emitted point within this distance of a vertex.
        source: Names the block in error and log messages.

    Returns:
        ``(result, counts, mode)``: the output table (columns and dtypes of
        :data:`OUTPUT_COLUMN_DTYPES`, unique and sorted on ``(row,
        vertex_id)``), the gap-reason counts, and the contact mode used
        (``None`` when no gap was interpolable, so no mode was needed).

    Raises:
        KeyError: on a missing column.
        ValueError: on invalid anchors, a contacting frame with no anchor row,
            a vertex id outside the forearm, a non-finite depth or time, an
            input point off its vertex, an unknown option, an empty morph, or
            an interpolated depth outside its anchors' range.
        RuntimeError: when two contacts cannot be joined over the surface.
    """
    if aggregate not in AGGREGATES:
        raise ValueError(f"{source}: aggregate {aggregate!r} not in {AGGREGATES}")
    if contact_mode not in CONTACT_MODES:
        raise ValueError(f"{source}: contact_mode {contact_mode!r} not in {CONTACT_MODES}")
    for column in (FRAME_COL, "x", "y", "z", DEPTH_COL, VERTEX_COL):
        if column not in table.columns:
            raise KeyError(f"{source}: '{column}' not found. Columns: {list(table.columns)}")
    vertices, tree = surface.vertices, surface.tree
    times = np.asarray(times, dtype=np.float64)
    if times.ndim != 1:
        raise ValueError(f"{source}: times must be 1-D, got shape {times.shape}")
    rows, frames = validate_anchors(len(times), anchor_rows, anchor_frames, source)

    # --- input contract
    in_frames = table[FRAME_COL].to_numpy(np.int64)
    in_ids = table[VERTEX_COL].to_numpy()
    in_depths = table[DEPTH_COL].to_numpy(np.float64)
    check_vertex_ids_in_range(in_ids, len(vertices), source)
    in_ids = in_ids.astype(np.int64)
    if not np.isfinite(in_depths).all():
        bad = int(np.flatnonzero(~np.isfinite(in_depths))[0])
        raise ValueError(f"{source}: non-finite {DEPTH_COL} {in_depths[bad]} at frame {in_frames[bad]}")
    stored = table[["x", "y", "z"]].to_numpy(np.float64)
    offset = np.linalg.norm(stored - vertices[in_ids], axis=1) if len(stored) else np.empty(0)
    if (offset > max_surface_distance_mm).any():
        raise ValueError(
            f"{source}: {int(np.count_nonzero(offset > max_surface_distance_mm))} depth-field "
            f"point(s) lie more than {max_surface_distance_mm} mm from the vertex their "
            f"{VERTEX_COL} names (max {offset.max():.2f} mm). The depth field and the "
            "forearm are probably not in the same coordinate space."
        )
    orphan = np.setdiff1d(np.unique(in_frames), frames)
    if orphan.size:
        raise ValueError(
            f"{source}: {orphan.size} contacting frame(s) have no anchor row in the merged "
            f"CSV (first: {orphan[:5].tolist()}); the depth field and the CSV disagree"
        )

    # --- one depth per (frame, vertex)
    red_frames, red_ids, red_depths = aggregate_duplicates(in_frames, in_ids, in_depths, aggregate)
    if len(red_ids) != len(in_ids):
        logger.info("%s: %d rows -> %d unique (frame, vertex) by '%s'",
                    source, len(in_ids), len(red_ids), aggregate)
    lo, hi = _anchor_slices(red_frames, frames)
    contacts_per_anchor = hi - lo

    reasons, to_fill = classify_gaps(rows, frames, contacts_per_anchor)

    out_row: List[np.ndarray] = [rows[np.searchsorted(frames, red_frames)]]
    out_vertex: List[np.ndarray] = [red_ids]
    out_depth: List[np.ndarray] = [red_depths]
    out_measured: List[np.ndarray] = [np.ones(len(red_ids), dtype=bool)]

    n_rows_filled = 0
    n_empty_share_gaps = 0
    mode: Optional[str] = None
    if to_fill:
        # One decision per block, held for the whole block, as in the contact tool.
        mode = contact_mode
        if mode == "auto":
            mode = detect_contact_mode(
                [vertices[red_ids[lo[k]:hi[k]]] for k in range(len(rows))],
                cluster_eps, min_cluster_size,
            )
        else:
            logger.info("  contact mode forced to '%s'", mode)
        eps = cluster_eps if mode == "multi" else None
        stride = len(vertices)

        for k in to_fill:
            r0, r1, f0, f1 = int(rows[k]), int(rows[k + 1]), int(frames[k]), int(frames[k + 1])
            where = f"{source}: gap rows {r0 + 1}-{r1 - 1} (frames {f0} -> {f1})"
            start_ids, start_depths = red_ids[lo[k]:hi[k]], red_depths[lo[k]:hi[k]]
            end_ids, end_depths = red_ids[lo[k + 1]:hi[k + 1]], red_depths[lo[k + 1]:hi[k + 1]]
            n_inner = r1 - r0 - 1
            try:
                morph = morph_paths(vertices, surface.geodesics, tree,
                                    vertices[start_ids], vertices[end_ids], eps, min_cluster_size)
            except (ValueError, RuntimeError) as exc:
                raise type(exc)(f"{where}: {exc}") from exc
            if not morph.paths:
                raise ValueError(
                    f"{where}: no morph path between {len(start_ids)} start and "
                    f"{len(end_ids)} end contact(s)"
                )
            n_empty_share_gaps += int(morph.empty_share_single_vertex > 0)

            # The anchors' ids are sorted and unique, so each path end has one depth.
            path_start = np.array([p[0] for p in morph.paths], dtype=np.int64)
            path_end = np.array([p[-1] for p in morph.paths], dtype=np.int64)
            d_start = _depth_at(path_start, start_ids, start_depths, f"{where}, path start")
            d_end = _depth_at(path_end, end_ids, end_depths, f"{where}, path end")

            t = np.arange(1, n_inner + 1, dtype=np.float64) / (n_inner + 1)
            landed = np.array([walk_fractions(p, vertices, t.tolist()) for p in morph.paths],
                              dtype=np.int64)  # (paths, n_inner)
            blended = (1.0 - t)[None, :] * d_start[:, None] + t[None, :] * d_end[:, None]
            step = np.broadcast_to(np.arange(n_inner, dtype=np.int64), landed.shape)
            keys, values = aggregate_by_key((step * stride + landed).ravel(), blended.ravel(), aggregate)
            ids = keys % stride

            low = min(start_depths.min(), end_depths.min()) - DEPTH_BOUND_TOLERANCE_MM
            high = max(start_depths.max(), end_depths.max()) + DEPTH_BOUND_TOLERANCE_MM
            if ((values < low) | (values > high)).any():
                raise ValueError(f"{where}: an interpolated depth lies outside the anchors' "
                                 f"range [{low:.6f}, {high:.6f}] mm")
            require_on_surface(vertices[np.unique(ids)], tree, max_surface_distance_mm,
                               f"{where}, interpolated contacts")

            out_row.append(r0 + 1 + keys // stride)
            out_vertex.append(ids)
            out_depth.append(values)
            out_measured.append(np.zeros(len(ids), dtype=bool))
            n_rows_filled += n_inner

    counts = GapReasonCounts(interpolated=len(to_fill), rows_interpolated=n_rows_filled,
                             empty_share_single_vertex=n_empty_share_gaps, **reasons)
    logger.info(
        "%s: %d anchors; %d gaps interpolated (%d rows; %d with an empty cluster share "
        "given the single nearest vertex); left empty: %s",
        source, len(rows), counts.interpolated, counts.rows_interpolated,
        counts.empty_share_single_vertex,
        ", ".join(f"{reason}={reasons[reason]}" for reason in GAP_REASONS),
    )

    row = np.concatenate(out_row)
    vertex = np.concatenate(out_vertex)
    depth = np.concatenate(out_depth)
    measured = np.concatenate(out_measured)
    order = np.lexsort((vertex, row))
    row, vertex, depth, measured = row[order], vertex[order], depth[order], measured[order]
    step_row, step_vertex = np.diff(row), np.diff(vertex)
    if not ((step_row > 0) | ((step_row == 0) & (step_vertex > 0))).all():
        raise RuntimeError(f"{source}: output is not unique on ({ROW_COL}, {VERTEX_COL})")
    out_times = times[row]
    if not np.isfinite(out_times).all():
        bad = int(row[np.flatnonzero(~np.isfinite(out_times))[0]])
        raise ValueError(f"{source}: the time column is not finite at CSV row {bad}")
    positions = vertices[vertex]

    result = pd.DataFrame({
        ROW_COL: row.astype(np.int32),
        TIME_COL: out_times,
        "x": positions[:, 0].astype(np.float32),
        "y": positions[:, 1].astype(np.float32),
        "z": positions[:, 2].astype(np.float32),
        DEPTH_COL: depth.astype(np.float64),
        VERTEX_COL: vertex.astype(np.int32),
        MEASURED_COL: measured,
    })
    return result, counts, mode


# ---------------------------------------------------------------------- I/O

def _decode_metadata(schema: pa.Schema) -> Dict[str, str]:
    raw = schema.metadata or {}
    return {k.decode(): v.decode() for k, v in raw.items() if k != b"pandas"}


def _require_metadata(metadata: Mapping[str, str], key: str, expected: str, source: str) -> None:
    if key not in metadata:
        raise ValueError(f"{source}: metadata has no '{key}' (expected {expected!r}). "
                         f"Keys found: {sorted(metadata)}")
    if metadata[key] != expected:
        raise ValueError(f"{source}: metadata declares {key}={metadata[key]!r}, expected {expected!r}")


def _require_columns(frame: pd.DataFrame, dtypes: Mapping[str, np.dtype], source: str) -> None:
    missing = [c for c in dtypes if c not in frame.columns]
    if missing:
        raise ValueError(f"{source}: missing column(s) {missing}. Columns: {list(frame.columns)}")
    for column, dtype in dtypes.items():
        if frame[column].dtype != dtype:
            raise ValueError(f"{source}: column '{column}' has dtype {frame[column].dtype}, "
                             f"expected {dtype}")


def load_depth_field(path: Path) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """Read a contact-depth-field sidecar and assert its contract.

    Raises unless the file declares a schema version that carries
    ``vertex_id``, ``units = mm`` and ``sign_convention =
    negative_is_penetrating``, and holds the sidecar's columns at their dtypes.
    """
    path = Path(path)
    handle = pq.ParquetFile(path)
    meta = _decode_metadata(handle.schema_arrow)
    if meta.get("schema_version") not in INPUT_SCHEMA_VERSIONS:
        raise ValueError(f"{path.name}: schema_version {meta.get('schema_version')!r} is not one "
                         f"that carries {VERTEX_COL} ({sorted(INPUT_SCHEMA_VERSIONS)})")
    _require_metadata(meta, "units", UNITS, path.name)
    _require_metadata(meta, "sign_convention", SIGN_CONVENTION, path.name)
    table = handle.read().to_pandas()
    _require_columns(table, INPUT_COLUMN_DTYPES, path.name)
    logger.info("  %s: %d rows over %d contacting frames",
                path.name, len(table), table[FRAME_COL].nunique())
    return table[list(INPUT_COLUMN_DTYPES)], meta


def build_output_metadata(
    input_metadata: Mapping[str, str],
    *,
    interpolated_from: str,
    merged_csv: str,
    n_csv_rows: int,
    params: Mapping[str, object],
    counts: GapReasonCounts,
    contact_mode: Optional[str],
) -> Dict[str, str]:
    """The input's metadata carried forward, plus how it was interpolated.

    ``contact_mode`` is ``"none"`` when no gap was interpolable (no mode was
    needed, so none was detected).
    """
    out = {k: str(v) for k, v in input_metadata.items()}
    for key in ("schema_version", "produced_by"):
        if key in out:
            out[f"source_{key}"] = out.pop(key)
    out.update({
        "schema": OUTPUT_SCHEMA,
        "schema_version": OUTPUT_SCHEMA_VERSION,
        "produced_by": PRODUCED_BY,
        "source_commit": SOURCE_COMMIT,
        "units": UNITS,
        "sign_convention": SIGN_CONVENTION,
        "interpolated_from": interpolated_from,
        "merged_csv": merged_csv,
        "row_index": f"index into {merged_csv} (0..{n_csv_rows - 1})",
        "contact_mode": contact_mode if contact_mode is not None else "none",
        "gap_counts": json.dumps(counts.as_dict()),
    })
    out.update({f"param_{k}": str(v) for k, v in params.items()})
    return out


def write_interpolated_depth_field(table: pd.DataFrame, metadata: Mapping[str, str], path: Path) -> None:
    """Write an output table atomically, refusing anything off-schema.

    Columns must be exactly :data:`OUTPUT_COLUMN_DTYPES`, in order and at their
    dtypes (nothing is cast), the table must not be empty, and the metadata
    must be str -> str and declare this schema and version.
    """
    path = Path(path)
    if list(table.columns) != list(OUTPUT_COLUMN_DTYPES):
        raise ValueError(f"{path.name}: columns {list(table.columns)} are not exactly "
                         f"{list(OUTPUT_COLUMN_DTYPES)}")
    _require_columns(table, OUTPUT_COLUMN_DTYPES, path.name)
    if len(table) == 0:
        raise ValueError(f"{path.name}: refusing to write a zero-row table")
    for key, value in metadata.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise ValueError(f"{path.name}: metadata {key!r}: {value!r} is not str -> str")
    _require_metadata(metadata, "schema", OUTPUT_SCHEMA, path.name)
    _require_metadata(metadata, "schema_version", OUTPUT_SCHEMA_VERSION, path.name)

    arrow = pa.Table.from_pandas(table, schema=_OUTPUT_ARROW_SCHEMA, preserve_index=False)
    arrow = arrow.replace_schema_metadata(dict(metadata))
    temp = path.with_name(path.name + ".partial")
    try:
        pq.write_table(arrow, temp, compression="zstd")
        os.replace(temp, path)
    finally:
        if temp.exists():
            temp.unlink()


def read_interpolated_depth_field(path: Path) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """Read an output of this tool; raise on an unknown schema or version."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"interpolated depth field not found: {path}")
    arrow = pq.read_table(path)
    meta = _decode_metadata(arrow.schema)
    _require_metadata(meta, "schema", OUTPUT_SCHEMA, path.name)
    if meta.get("schema_version") not in SUPPORTED_OUTPUT_SCHEMA_VERSIONS:
        raise ValueError(f"{path.name}: schema_version {meta.get('schema_version')!r} not in "
                         f"{sorted(SUPPORTED_OUTPUT_SCHEMA_VERSIONS)}; refusing to decode it on a guess")
    table = arrow.to_pandas()
    if list(table.columns) != list(OUTPUT_COLUMN_DTYPES):
        raise ValueError(f"{path.name}: columns {list(table.columns)} are not exactly "
                         f"{list(OUTPUT_COLUMN_DTYPES)}")
    _require_columns(table, OUTPUT_COLUMN_DTYPES, path.name)
    return table, meta


def block_tag(path: Path) -> str:
    """The ``NN`` of ``block-order-NN`` in a file name; raise if absent."""
    found = BLOCK_TAG.search(Path(path).name)
    if found is None:
        raise ValueError(f"{Path(path).name}: no 'block-order-NN' in the file name")
    return found.group(1)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ply", required=True, type=Path,
                        help="Reference forearm PLY the vertex_ids index "
                             "(must match reference_ply_vertex_count)")
    parser.add_argument("--fields", required=True, nargs="+", type=Path,
                        help="One or more *_contact_depth_field_*.parquet")
    parser.add_argument("--merged", required=True, nargs="+", type=Path,
                        help=f"The merged CSV of each block, in the same order as --fields "
                             f"(anchor rows from '{FRAME_COL}', times from '{TIME_COL}')")
    parser.add_argument("--outdir", required=True, type=Path, help="Output directory")
    parser.add_argument("-k", type=int, default=DEFAULT_K, help=f"kNN neighbours (default: {DEFAULT_K})")
    parser.add_argument("--geodesic-cache-sources", type=int, default=DEFAULT_GEODESIC_CACHE_SOURCES,
                        help=f"Single-source geodesic rows kept in memory "
                             f"(default: {DEFAULT_GEODESIC_CACHE_SOURCES})")
    parser.add_argument("--contact-mode", choices=CONTACT_MODES, default="auto",
                        help="'single' = one contact patch per frame; 'multi' = several finger "
                             "patches morphed cluster-by-cluster; 'auto' decides once per block")
    parser.add_argument("--cluster-eps", type=float, default=DEFAULT_CLUSTER_EPS,
                        help=f"Patch clustering distance (default: {DEFAULT_CLUSTER_EPS} mm)")
    parser.add_argument("--min-cluster-size", type=int, default=DEFAULT_MIN_CLUSTER,
                        help=f"Patches smaller than this are absorbed (default: {DEFAULT_MIN_CLUSTER})")
    parser.add_argument("--max-surface-distance-mm", type=float,
                        default=DEFAULT_MAX_SURFACE_DISTANCE_MM,
                        help=f"Raise if a depth-field point lies further than this from its vertex "
                             f"(default: {DEFAULT_MAX_SURFACE_DISTANCE_MM} mm)")
    parser.add_argument("--aggregate", choices=AGGREGATES, default=DEFAULT_AGGREGATE,
                        help=f"How to reduce several depths on one vertex, for duplicate input "
                             f"rows and converging paths alike (default: {DEFAULT_AGGREGATE} = deepest)")
    args = parser.parse_args(argv)
    if len(args.merged) != len(args.fields):
        parser.error(f"{len(args.merged)} --merged for {len(args.fields)} --fields")
    for parquet, csv_path in zip(args.fields, args.merged):
        if block_tag(parquet) != block_tag(csv_path):
            parser.error(f"{parquet.name} and {csv_path.name} are not the same block")

    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

    vertices = load_forearm_vertices(args.ply)
    loaded = []
    for parquet in args.fields:
        table, meta = load_depth_field(parquet)
        check_reference_vertex_count(len(vertices), meta, parquet.name)
        loaded.append((table, meta))
    surface = build_surface_model(vertices, k=args.k, max_cached_sources=args.geodesic_cache_sources)

    params = {
        "aggregate": args.aggregate,
        "contact_mode_requested": args.contact_mode,
        "cluster_eps_mm": args.cluster_eps,
        "min_cluster_size": args.min_cluster_size,
        "k_neighbours": args.k,
        "max_surface_distance_mm": args.max_surface_distance_mm,
        "reference_ply": args.ply.name,
    }
    args.outdir.mkdir(parents=True, exist_ok=True)
    for parquet, csv_path, (table, meta) in zip(args.fields, args.merged, loaded):
        frame = pd.read_csv(csv_path, usecols=lambda c: c in (FRAME_COL, TIME_COL), low_memory=False)
        for required in (FRAME_COL, TIME_COL):
            if required not in frame.columns:
                raise KeyError(f"'{required}' not found in {csv_path.name}")
        rows, frames = anchor_rows_from_frame_index(frame[FRAME_COL], csv_path.name)
        result, counts, mode = interpolate_depth_table(
            table, rows, frames, frame[TIME_COL].to_numpy(np.float64), surface,
            aggregate=args.aggregate, contact_mode=args.contact_mode,
            cluster_eps=args.cluster_eps, min_cluster_size=args.min_cluster_size,
            max_surface_distance_mm=args.max_surface_distance_mm, source=parquet.name,
        )
        out_meta = build_output_metadata(
            meta, interpolated_from=parquet.name, merged_csv=csv_path.name,
            n_csv_rows=len(frame), params=params, counts=counts, contact_mode=mode,
        )
        destination = args.outdir / f"{parquet.stem}_interpolated.parquet"
        write_interpolated_depth_field(result, out_meta, destination)
        logger.info("  wrote %s (%d rows over %d timeline rows, %.1f MB)",
                    destination.name, len(result), result[ROW_COL].nunique(),
                    destination.stat().st_size / 1e6)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
