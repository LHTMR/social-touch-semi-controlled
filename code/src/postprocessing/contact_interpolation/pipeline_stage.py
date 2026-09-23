"""File-level task of the canonical postprocessing stage ``interpolate_contacts_on_forearm``.

One block of ``blocks_rf_centered/`` in, four files of
``blocks_contact_interpolated/`` out (Decision M of the plan):

1. the block CSV under its input name, byte-identical to the input except for
   one appended column, ``contact_points_is_interpolated`` (bool): every other
   column, ``contact_points`` included, is copied as text, never re-serialised;
2. the measured depth-field sidecar, as a byte copy under its own name, so
   ``depth_field_path_for_csv``, the shared reader and the viewers keep working
   on the new folder;
3. the interpolated depth field (``interpolated_depth_field_io``, schema
   ``contact_depth_field_interpolated`` v2), built from the contact morph's
   long-form table (``interpolate_contact_points.ContactMorph``), so the CSV
   flag and the parquet are consistent by construction; both are also asserted
   per row against the morph's string cells;
4. ``<block>_interpolation_report.json``.

A pure processor in the sense of the workflow conventions: it receives
resolved paths and parameters and writes its outputs. Whether to run
(idempotency), where the files live and which blocks exist is the stage
driver's job (``code/scripts/_5_postprocessing/interpolate_contacts_on_forearm.py``).
Haonan's standalone ``interpolate_depth_field.py`` is not used here.
"""
from __future__ import annotations

import filecmp
import json
import logging
import os
import shutil
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .interpolate_contact_points import (
    CONTACT_COL,
    DEFAULT_FRAME_COL,
    DEFAULT_TIME_COL,
    DEPTH_AGGREGATE,
    DEPTH_OUTPUT_COL,
    MORPH_DEPTH_COL,
    MORPH_MEASURED_COL,
    MORPH_ROW_COL,
    MORPH_VERTEX_COL,
    ContactMorph,
    MeasuredDepths,
    interpolate_contact_morph,
)
from .interpolate_depth_field import load_depth_field
from .interpolated_depth_field_io import (
    BLOCK_COLUMN_DTYPES,
    build_block_metadata,
    write_block_depth_field,
)
from .interpolation_params import InterpolationParams
from .interpolation_rules import (
    GapReasonCounts,
    anchor_rows_from_frame_index,
    check_reference_vertex_count,
)
from .surface_morph import SurfaceModel, parse_contact_point_cells

logger = logging.getLogger(__name__)

IS_INTERPOLATED_COL = f"{CONTACT_COL}_is_interpolated"
INTERPOLATED_COL = f"{CONTACT_COL}_interpolated"
SOURCE_COMMIT = "e4c2649"  # tip of Haonan's origin/dev-haonan-interpolate-contact-point


@dataclass(frozen=True)
class BlockStageOutputs:
    """The four output paths of one block (resolved by the stage driver)."""

    csv: Path
    depth_field: Path  # byte copy of the measured sidecar
    interpolated_depth_field: Path
    report: Path

    def as_list(self) -> list:
        return [self.csv, self.depth_field, self.interpolated_depth_field, self.report]


# --------------------------------------------------------------- CSV (text)

def append_column_to_csv_text(source: Path, destination: Path, column: str,
                              values: np.ndarray) -> None:
    """Copy ``source`` to ``destination`` as text, appending one boolean column.

    Every existing byte of every line is kept; only ``,<column>`` is appended
    to the header and ``,True`` / ``,False`` to each data line (pandas' own
    spelling of a bool), before the line's own terminator. Written atomically.

    Raises:
        ValueError: if ``column`` is already in the header, the file has no
            header, or its line count differs from ``len(values) + 1`` (a
            quoted multi-line field or a blank line would break the one line
            per row assumption; the CSV writers of this pipeline emit neither).
    """
    raw = Path(source).read_bytes().decode("utf-8")
    lines = raw.splitlines(keepends=True)
    if not lines:
        raise ValueError(f"{Path(source).name}: empty file, no header")
    header_fields = lines[0].rstrip("\r\n").split(",")
    if column in header_fields:
        raise ValueError(f"{Path(source).name}: already has a '{column}' column")
    if len(lines) != len(values) + 1:
        raise ValueError(f"{Path(source).name}: {len(lines) - 1} data line(s) for "
                         f"{len(values)} row(s); one line per row is required")
    flags = ["True" if bool(v) else "False" for v in np.asarray(values, dtype=bool)]
    out = []
    for line, suffix in zip(lines, [column] + flags):
        body = line.rstrip("\r\n")
        out.append(f"{body},{suffix}{line[len(body):]}")
    temp = destination.with_name(destination.name + ".partial")
    try:
        temp.write_bytes("".join(out).encode("utf-8"))
        os.replace(temp, destination)
    finally:
        if temp.exists():
            temp.unlink()


def copy_file_bytes(source: Path, destination: Path) -> None:
    """Byte copy, atomically, then compared byte for byte.

    ``shutil.copyfile`` rather than ``copy2``: ``copy2`` would carry the
    source's modification time, older than the stage's other inputs, and make
    ``should_process_task`` see this output as permanently stale.
    """
    temp = destination.with_name(destination.name + ".partial")
    try:
        shutil.copyfile(source, temp)
        os.replace(temp, destination)
    finally:
        if temp.exists():
            temp.unlink()
    if not filecmp.cmp(source, destination, shallow=False):
        raise IOError(f"{destination.name}: the copy differs from {source}")


# --------------------------------------------------------- depth-field table

def build_interpolated_depth_table(
    morph: ContactMorph,
    measured_rows: pd.DataFrame,
    anchor_row_of_frame: dict,
    times: np.ndarray,
    vertices: np.ndarray,
    source: str,
) -> pd.DataFrame:
    """The v2 table of one block from its contact morph.

    Args:
        morph: The block's contact morph.
        measured_rows: The input sidecar (``load_depth_field``), file order.
        anchor_row_of_frame: Kinect frame -> CSV row, for the anchors inside
            the nerve-recorded span.
        times: The CSV's ``time_nerve``, one value per row.
        vertices: The forearm the ids index.
        source: Names the block in error messages.

    Measured rows are the sidecar's rows of the morph's measured frames,
    verbatim and in file order; their ``vertex_id`` and depth must equal the
    morph table's measured entries one to one (the morph read them from the
    same rows). Filled rows are the morph's filled entries with the vertex
    position. Sorted stably by row.
    """
    table = morph.table
    measured = table[table[MORPH_MEASURED_COL].to_numpy(bool)]
    filled = table[~table[MORPH_MEASURED_COL].to_numpy(bool)]

    measured_frames = np.asarray(sorted(anchor_row_of_frame), dtype=np.int64)
    frame_of = measured_rows["frame_index"].to_numpy(np.int64)
    keep = np.isin(frame_of, measured_frames)
    verbatim = measured_rows[keep]
    # Grouped by frame (= by row), each frame's rows in file order.
    verbatim = verbatim.iloc[np.argsort(verbatim["frame_index"].to_numpy(np.int64), kind="stable")]
    rows = np.array([anchor_row_of_frame[int(f)] for f in verbatim["frame_index"].tolist()],
                    dtype=np.int64)
    if not (np.array_equal(rows, measured[MORPH_ROW_COL].to_numpy(np.int64))
            and np.array_equal(verbatim["vertex_id"].to_numpy(np.int64),
                               measured[MORPH_VERTEX_COL].to_numpy(np.int64))
            and np.array_equal(verbatim["signed_depth_mm"].to_numpy(np.float64).view(np.int64),
                               measured[MORPH_DEPTH_COL].to_numpy(np.float64).view(np.int64))):
        raise RuntimeError(f"{source}: the sidecar's measured rows and the contact morph's "
                           "measured entries differ (row, vertex_id or depth)")

    filled_rows = filled[MORPH_ROW_COL].to_numpy(np.int64)
    filled_ids = filled[MORPH_VERTEX_COL].to_numpy(np.int64)
    xyz = vertices[filled_ids].astype(np.float32).reshape(-1, 3)
    parts = pd.concat([
        pd.DataFrame({
            "row": rows, "time_nerve": times[rows],
            "x": verbatim["x"].to_numpy(np.float32), "y": verbatim["y"].to_numpy(np.float32),
            "z": verbatim["z"].to_numpy(np.float32),
            "signed_depth_mm": verbatim["signed_depth_mm"].to_numpy(np.float64),
            "vertex_id": verbatim["vertex_id"].to_numpy(np.int64),
            "is_measured": np.ones(len(rows), dtype=bool),
        }),
        pd.DataFrame({
            "row": filled_rows, "time_nerve": times[filled_rows],
            "x": xyz[:, 0], "y": xyz[:, 1], "z": xyz[:, 2],
            "signed_depth_mm": filled[MORPH_DEPTH_COL].to_numpy(np.float64),
            "vertex_id": filled_ids,
            "is_measured": np.zeros(len(filled_rows), dtype=bool),
        }),
    ], ignore_index=True)
    parts = parts.iloc[np.argsort(parts["row"].to_numpy(), kind="stable")].reset_index(drop=True)
    if len(parts) and (parts["row"].max() > np.iinfo(np.int32).max
                       or parts["vertex_id"].max() > np.iinfo(np.int32).max):
        raise ValueError(f"{source}: row or vertex_id exceeds int32")
    return parts.astype({column: dtype for column, dtype in BLOCK_COLUMN_DTYPES.items()})


def check_table_matches_cells(
    table: pd.DataFrame,
    contact_cells: np.ndarray,
    interpolated_cells: np.ndarray,
    is_interpolated: np.ndarray,
    anchor_rows: np.ndarray,
    vertices: np.ndarray,
    tree,
    precision: int,
    source: str,
) -> None:
    """Assert, per row, that the parquet table and the CSV cells describe one contact set.

    * Filled rows: the rows flagged interpolated are exactly the table's filled
      rows, and on each the set of vertex positions (rounded to ``precision``,
      as written) equals the points of that row's interpolated cell.
    * Measured rows: on every anchor inside the nerve-recorded span, the
      number of table entries equals the number of points of the CSV
      ``contact_points`` cell, and their vertex set equals the set of the
      cell points' nearest vertices.

    Raises:
        RuntimeError: on the first disagreement.
    """
    measured_mask = table["is_measured"].to_numpy(bool)
    t_rows = table["row"].to_numpy(np.int64)
    t_ids = table["vertex_id"].to_numpy(np.int64)

    # --- filled rows
    flagged = np.flatnonzero(is_interpolated)
    filled_rows = np.unique(t_rows[~measured_mask])
    if not np.array_equal(flagged, filled_rows):
        raise RuntimeError(f"{source}: {len(flagged)} row(s) flagged interpolated, "
                           f"{len(filled_rows)} row(s) filled in the depth field")
    if len(flagged):
        coords, offsets = parse_contact_point_cells(
            list(interpolated_cells[flagged]), [f"{source}: row {r}" for r in flagged.tolist()])
        cell_rows = np.repeat(flagged, np.diff(offsets))
        table_xyz = np.round(vertices[t_ids[~measured_mask]], precision)
        _require_same_point_sets(t_rows[~measured_mask], table_xyz, cell_rows, coords,
                                 f"{source}: interpolated rows")

    # --- measured rows
    anchor_rows = np.asarray(anchor_rows, dtype=np.int64)
    coords, offsets = parse_contact_point_cells(
        list(contact_cells[anchor_rows]), [f"{source}: row {r}" for r in anchor_rows.tolist()])
    counts_csv = np.diff(offsets)
    counts_table = _counts_at(t_rows[measured_mask], anchor_rows)  # the table is sorted by row
    if not np.array_equal(counts_csv, counts_table):
        k = int(np.flatnonzero(counts_csv != counts_table)[0])
        raise RuntimeError(f"{source}: row {int(anchor_rows[k])}: {int(counts_csv[k])} contact "
                           f"point(s) in the CSV but {int(counts_table[k])} measured depth-field row(s)")
    if len(coords):
        _, nearest = tree.query(coords)
        cell_keys = np.unique(np.repeat(anchor_rows, counts_csv) * len(vertices) + nearest)
        table_keys = np.unique(t_rows[measured_mask] * len(vertices) + t_ids[measured_mask])
        if not np.array_equal(cell_keys, table_keys):
            raise RuntimeError(f"{source}: measured rows: the depth-field vertex sets differ from "
                               "the CSV contact points' nearest vertices")


def _counts_at(rows: np.ndarray, at: np.ndarray) -> np.ndarray:
    """How many times each value of ``at`` occurs in ``rows`` (``rows`` sorted)."""
    return (np.searchsorted(rows, at, side="right")
            - np.searchsorted(rows, at, side="left")).astype(np.int64)


def _require_same_point_sets(rows_a, xyz_a, rows_b, xyz_b, what: str) -> None:
    """Raise unless the (row, x, y, z) multisets are equal; each side's rows distinct points."""
    def canonical(rows, xyz):
        rows = np.asarray(rows, dtype=np.float64)
        xyz = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
        order = np.lexsort((xyz[:, 2], xyz[:, 1], xyz[:, 0], rows))
        return np.column_stack([rows[order], xyz[order]])

    a, b = canonical(rows_a, xyz_a), canonical(rows_b, xyz_b)
    if a.shape != b.shape or not np.array_equal(a, b):
        bad = (np.flatnonzero((a != b).any(axis=1))[:1] if a.shape == b.shape else [0])
        row = int(a[bad[0], 0]) if len(a) else -1
        raise RuntimeError(f"{what}: the depth-field vertex positions and the CSV cells differ "
                           f"({len(a)} vs {len(b)} point(s); first difference at row {row})")


# -------------------------------------------------------------------- task

def interpolate_block_on_forearm(
    block_csv: Path,
    depth_field_parquet: Path,
    forearm_ply: Path,
    surface: SurfaceModel,
    params: InterpolationParams,
    outputs: BlockStageOutputs,
    *,
    session: str,
    block: str,
) -> GapReasonCounts:
    """Interpolate one block's contacts; write the four stage outputs.

    Args:
        block_csv: ``blocks_rf_centered/<block>_merged_data_pca-xyz.csv``.
        depth_field_parquet: Its measured sidecar.
        forearm_ply: ``forearm_rf_centered/<session>_forearm.ply`` (recorded in
            the report only; ``surface`` is built from it by the caller).
        surface: The forearm surface model.
        params: The interpolation options.
        outputs: Where to write.
        session, block: Name the block in messages and the report.

    Raises:
        ValueError, KeyError, RuntimeError: on any violated contract; nothing
            is written for a block that raises before its first write, and the
            driver cleans partial outputs before a rerun.
    """
    started = time.perf_counter()
    source = f"{session} {block}"
    depth_table, input_metadata = load_depth_field(depth_field_parquet)
    check_reference_vertex_count(len(surface.vertices), input_metadata, depth_field_parquet.name)
    frame = pd.read_csv(block_csv, low_memory=False)
    for required in (DEFAULT_FRAME_COL, DEFAULT_TIME_COL, CONTACT_COL):
        if required not in frame.columns:
            raise KeyError(f"'{required}' not found in {block_csv.name}")
    if IS_INTERPOLATED_COL in frame.columns:
        raise ValueError(f"{block_csv.name} already has '{IS_INTERPOLATED_COL}'")
    times = frame[DEFAULT_TIME_COL].to_numpy(np.float64)
    rows, frames = anchor_rows_from_frame_index(frame[DEFAULT_FRAME_COL], block_csv.name)
    measured = MeasuredDepths(
        frame_index=depth_table["frame_index"].to_numpy(np.int64),
        vertex_id=depth_table["vertex_id"].to_numpy(np.int64),
        signed_depth_mm=depth_table["signed_depth_mm"].to_numpy(np.float64),
    )
    morph = interpolate_contact_morph(
        frame, rows, frames, surface,
        times=times, column=CONTACT_COL, precision=int(params.precision_decimals),
        contact_mode=params.contact_mode, cluster_eps=float(params.cluster_eps_mm),
        min_cluster_size=int(params.min_cluster_size),
        max_surface_distance_mm=float(params.max_surface_distance_mm),
        measured_depths=measured, depth_output_column=DEPTH_OUTPUT_COL, source=source,
    )

    # Anchors inside the nerve-recorded span are exactly those whose cell the
    # morph carried (the others are NaN in its output).
    carried = morph.columns[INTERPOLATED_COL].to_numpy(dtype=object)
    span_anchors = rows[~pd.isna(carried[rows])]
    span_frames = frames[~pd.isna(carried[rows])]
    anchor_row_of_frame = dict(zip(span_frames.tolist(), span_anchors.tolist()))
    table = build_interpolated_depth_table(morph, depth_table, anchor_row_of_frame, times,
                                           surface.vertices, source)
    is_interpolated = morph.columns[IS_INTERPOLATED_COL].to_numpy(bool)
    check_table_matches_cells(
        table, frame[CONTACT_COL].to_numpy(dtype=object), carried, is_interpolated,
        span_anchors, surface.vertices, surface.tree, int(params.precision_decimals), source)

    counts = morph.counts
    metadata = build_block_metadata(
        input_metadata, merged_csv=outputs.csv.name, params=asdict(params),
        gap_counts=counts.as_dict(),
        contact_mode=morph.contact_mode if morph.contact_mode is not None else "none",
        source_commit=SOURCE_COMMIT, source=depth_field_parquet.name)

    for path in outputs.as_list():
        path.parent.mkdir(parents=True, exist_ok=True)
    append_column_to_csv_text(block_csv, outputs.csv, IS_INTERPOLATED_COL, is_interpolated)
    copy_file_bytes(depth_field_parquet, outputs.depth_field)
    write_block_depth_field(table, metadata, outputs.interpolated_depth_field)

    n_measured = int(table["is_measured"].sum())
    report = {
        "session": session,
        "block": block,
        "created": datetime.now().isoformat(timespec="seconds"),
        "runtime_s": round(time.perf_counter() - started, 1),
        "source_commit": SOURCE_COMMIT,
        "inputs": {"block_csv": str(block_csv), "depth_field_parquet": str(depth_field_parquet),
                   "forearm_ply": str(forearm_ply)},
        "outputs": {"csv": str(outputs.csv), "depth_field": str(outputs.depth_field),
                    "interpolated_depth_field": str(outputs.interpolated_depth_field)},
        "forearm_vertex_count": int(len(surface.vertices)),
        "n_rows": int(len(frame)),
        "n_anchor_rows": int(len(rows)),
        "n_rows_interpolated": int(is_interpolated.sum()),
        "interpolated_depth_field_rows": {"measured": n_measured,
                                          "filled": int(len(table) - n_measured)},
        "gap_counts": counts.as_dict(),
        "contact_mode": metadata["contact_mode"],
        "params": asdict(params),
        "coordinate_space": metadata["coordinate_space"],
        "depth": {"units": "mm", "sign": "negative_is_penetrating",
                  "per_vertex_aggregate": DEPTH_AGGREGATE,
                  "along_path": "linear blend of the two endpoint depths"},
    }
    temp = outputs.report.with_name(outputs.report.name + ".partial")
    temp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    os.replace(temp, outputs.report)
    logger.info("%s: %d rows, %d interpolated; depth field %d measured + %d filled rows (%.0f s)",
                source, len(frame), int(is_interpolated.sum()), n_measured,
                len(table) - n_measured, report["runtime_s"])
    return counts
