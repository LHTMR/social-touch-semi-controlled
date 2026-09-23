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
extrapolation). Anchor rows are copied through verbatim, and the
``<column>_is_interpolated`` flag marks the filled rows.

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
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .interpolation_rules import (
    GAP_REASONS,
    GapReasonCounts,
    anchor_rows_from_frame_index,
    check_reference_vertex_count,
    classify_gaps,
    require_on_surface,
    validate_anchors,
)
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
AREA_COL = "contact_area_metadata"  # optional; logged as a cross-check on the detected mode
DEFAULT_FRAME_COL = "frame_index"  # non-null exactly on kinect-frame (anchor) rows
DEFAULT_PRECISION = 1  # decimals; matches the input's ~0.1 mm precision
DEFAULT_TIME_COL = "time_nerve"  # dense (neural-rate) time column carried into the output
# Plan contact-interpolation-import, Success Criteria; precedent in the
# knowledge-base note bug-rf-explorer-nearest-vertex-distance.md.
DEFAULT_MAX_SURFACE_DISTANCE_MM = 15.0
DEFAULT_GEODESIC_CACHE_SOURCES = 2000  # ~430 MB of cached rows at 17 929 vertices
CONTACT_MODES = ("auto", "single", "multi")


def interpolate_between(
    vertices: np.ndarray,
    geodesics: GeodesicCache,
    tree: cKDTree,
    start_points: Sequence[Point],
    end_points: Sequence[Point],
    n_inner: int,
    cluster_eps: Optional[float] = None,
    min_cluster_size: int = DEFAULT_MIN_CLUSTER,
) -> Tuple[List[List[Point]], int]:
    """Morph ``start_points`` into ``end_points`` over ``n_inner`` rows.

    Returns the ``n_inner`` point lists and the number of cluster shares that
    needed the single-vertex rule (see ``surface_morph.nearest_share``).
    """
    if n_inner <= 0:
        return [], 0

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
    per_path = [walk_fractions(path, vertices, fractions) for path in paths]

    frames: List[List[Point]] = []
    for step in range(n_inner):
        reached = {landed[step] for landed in per_path}
        frames.append([tuple(vertices[i]) for i in sorted(reached)])
    return frames, morph.empty_share_single_vertex


# --------------------------------------------------------------------- driver

def interpolate_contact_column(
    frame: pd.DataFrame,
    anchor_rows: np.ndarray,
    anchor_frames: np.ndarray,
    surface: SurfaceModel,
    *,
    column: str,
    precision: Optional[int],
    contact_mode: str,
    cluster_eps: float,
    min_cluster_size: int,
    max_surface_distance_mm: float,
    source: str,
) -> Tuple[pd.DataFrame, GapReasonCounts]:
    """Fill the interpolable gaps of ``frame[column]`` along the forearm surface.

    Args:
        frame: One block, rows in file order. Only ``frame[column]`` is read.
        anchor_rows: Positional rows that carry a kinect frame, strictly
            increasing (see :func:`anchor_rows_from_frame_index`).
        anchor_frames: The kinect frame index of each anchor row, strictly
            increasing.
        surface: The forearm the contacts lie on (:func:`build_surface_model`).
        column: The contact-points column.
        precision: Decimals of the filled coordinates (``None`` = full).
        contact_mode: ``'auto'``, ``'single'`` or ``'multi'``.
        cluster_eps: Patch clustering distance, in the data's units (mm).
        min_cluster_size: Patches smaller than this are absorbed.
        max_surface_distance_mm: Every morph endpoint and every filled point
            must lie within this distance of a forearm vertex.
        source: Names the block in error and log messages.

    Returns:
        A frame with ``frame``'s index and two columns:
        ``<column>_interpolated`` (anchor rows: the input cell, the same string
        object; filled rows: the morphed contacts; every other row: the input
        cell, i.e. NaN) and ``<column>_is_interpolated`` (bool, True only on
        filled rows), plus the gap-reason counts.

    Raises:
        ValueError: on invalid anchors, an unparsable or non-string anchor cell,
            a contact value on a non-anchor row, an unknown ``contact_mode``, or
            a point off the surface.
        RuntimeError: when two contacts cannot be joined over the surface.
    """
    if column not in frame.columns:
        raise KeyError(f"{source}: '{column}' not found. Columns: {list(frame.columns)}")
    if contact_mode not in CONTACT_MODES:
        raise ValueError(f"{source}: contact_mode {contact_mode!r} not in {CONTACT_MODES}")
    rows, frames = validate_anchors(len(frame), anchor_rows, anchor_frames, source)

    cells = frame[column].to_numpy(dtype=object)
    off_anchor = np.ones(len(cells), dtype=bool)
    off_anchor[rows] = False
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

    def anchor_points(k: int) -> np.ndarray:
        return coords[offsets[k]:offsets[k + 1]]

    # Classify every gap first, so the mode is detected only when needed.
    reasons, to_fill = classify_gaps(rows, frames, counts_per_anchor)

    output = cells.copy()  # anchor cells stay the very same string objects
    filled = np.zeros(len(cells), dtype=bool)
    n_rows_filled = 0
    n_empty_share_gaps = 0

    if to_fill:
        # One decision per block, held for the whole block.
        mode = contact_mode
        if mode == "auto":
            mode = detect_contact_mode(
                [anchor_points(k) for k in range(len(rows))], cluster_eps, min_cluster_size,
            )
        else:
            logger.info("  contact mode forced to '%s'", mode)
        eps = cluster_eps if mode == "multi" else None

        for k in to_fill:
            r0, r1, f0, f1 = int(rows[k]), int(rows[k + 1]), int(frames[k]), int(frames[k + 1])
            where = f"{source}: gap rows {r0 + 1}-{r1 - 1} (frames {f0} -> {f1})"
            start, end = anchor_points(k), anchor_points(k + 1)
            require_on_surface(np.vstack([start, end]), surface.tree,
                                max_surface_distance_mm, f"{where}, endpoint contacts")
            n_inner = r1 - r0 - 1
            try:
                inner, n_single_vertex = interpolate_between(
                    surface.vertices, surface.geodesics, surface.tree,
                    start, end, n_inner, cluster_eps=eps, min_cluster_size=min_cluster_size,
                )
            except (ValueError, RuntimeError) as exc:
                raise type(exc)(f"{where}: {exc}") from exc
            n_empty_share_gaps += int(n_single_vertex > 0)

            emitted = []
            for offset, points in enumerate(inner, start=1):
                output[r0 + offset] = serialize_contact_points(points, precision=precision)
                emitted.append(np.asarray(points, dtype=np.float64).reshape(-1, 3))
            emitted_coords = np.vstack(emitted)
            if precision is not None:
                emitted_coords = np.round(emitted_coords, precision)  # as written
            require_on_surface(emitted_coords, surface.tree, max_surface_distance_mm,
                                f"{where}, interpolated contacts")
            filled[r0 + 1:r1] = True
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
    result = pd.DataFrame(
        {f"{column}_interpolated": output, f"{column}_is_interpolated": filled},
        index=frame.index,
    )
    return result, counts


# ---------------------------------------------------------------------- I/O

def read_parquet_metadata(parquet_path: Path) -> dict:
    """The key/value metadata of a parquet file, decoded to str."""
    import pyarrow.parquet as pq

    raw = pq.ParquetFile(parquet_path).schema_arrow.metadata or {}
    return {key.decode(): value.decode() for key, value in raw.items()}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ply", required=True, type=Path,
                        help="Forearm point cloud of the same stage as the CSVs "
                             "(e.g. forearm_rf_centered/<session>_forearm.ply)")
    parser.add_argument("--contacts", required=True, nargs="+", type=Path,
                        help="One or more block CSVs containing the contact column")
    parser.add_argument("--depth-fields", required=True, nargs="+", type=Path,
                        help="The *_contact_depth_field_*.parquet of each block, in the same "
                             "order as --contacts; only its reference_ply_vertex_count is read")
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
    for csv_path in args.contacts:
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
            column=args.column, precision=precision, contact_mode=args.contact_mode,
            cluster_eps=args.cluster_eps, min_cluster_size=args.min_cluster_size,
            max_surface_distance_mm=args.max_surface_distance_mm, source=csv_path.name,
        )
        result = pd.concat([frame[[args.time_col, args.frame_col]], interpolated], axis=1)
        destination = args.outdir / f"{csv_path.stem}_contact-interpolated.csv"
        result.to_csv(destination, index=False)
        logger.info("Wrote %s (%d rows)", destination.name, len(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
