"""File-level task of the canonical postprocessing stage ``interpolate_contacts_on_forearm``.

One block of ``blocks_rf_centered/`` in, four files of
``blocks_contact_interpolated/`` out (Decision M of the plan):

1. the block CSV under its input name, byte-identical to the input except for
   seven appended columns, ``contact_points_is_interpolated`` (bool),
   ``in_valid_touch`` (int, Decision 54) and the five 1 kHz contact features
   :data:`FEATURE_1KHZ_COLUMNS` (float, see below): every other column,
   ``contact_points`` included, is copied as text, never re-serialised;
2. the measured depth-field sidecar, as a byte copy under its own name, so
   ``depth_field_path_for_csv``, the shared reader and the viewers keep working
   on the new folder;
3. the interpolated depth field (``interpolated_depth_field_io``, schema
   ``contact_depth_field_interpolated`` v3), built from the contact morph's
   long-form table (``interpolate_contact_points.ContactMorph``), so the CSV
   flag and the parquet are consistent by construction; both are also asserted
   per row against the morph's string cells;
4. ``<block>_interpolation_report.json``.

``in_valid_touch`` (Decision 54) is the validated touch each row belongs to,
0 = none: on a Kinect-frame row it is that row's ``single_touch_id``; on the
1 kHz rows after it, up to the next Kinect frame, it is carried forward from
it; the rows before the first Kinect frame hold 0. The rows outside the
nerve-recorded span keep the carried value (they are neither interpolated nor
emitted, but the column is defined on every row). The parquet's ``touch_id``
is ``in_valid_touch`` of each entry's row. With ``touch_scope: within_touch``
every interpolated row has ``in_valid_touch > 0`` (asserted).

The 1 kHz contact features (plan ``contact-features-1khz``, linear design of
2026-10-02): ``<name>_1khz`` for each ``<name>`` of
:data:`FEATURE_SOURCE_COLUMNS`. On an anchor inside the nerve-recorded span it
is the 30 Hz cell's text, copied; on a row the morph fills (flagged
``contact_points_is_interpolated``) it is ``(1 - t) * a + t * b``, ``a`` and
``b`` the two bracketing anchors' values and ``t`` the morph's row fraction
(``linear_feature_interpolation``); every other row is empty (NaN). The
morph's gap list drives the fill, and the filled rows are asserted equal to
the flagged rows. It uses no geometry: the location is a straight chord
between two anchors and may leave the curved forearm (measured per session in
the plan's Phase 3).

Memory (Decision U): a whole-hand block holds over 100 M table rows, which do
not fit in memory with their per-row strings. The morph therefore runs as a
stream of anchor segments (``ContactMorphRun``); the stage groups them into
chunks of about ``chunk_rows`` entries (never splitting a row), builds, checks
and writes each chunk (``BlockDepthFieldWriter``), and keeps across chunks
only per-CSV-row arrays. The files are those of a whole-block run; only the
parquet's row groups may differ.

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
from typing import Iterable, Iterator, Tuple

import numpy as np
import pandas as pd

from .interpolate_contact_points import (
    CONTACT_COL,
    DEFAULT_FRAME_COL,
    DEFAULT_TIME_COL,
    DEFAULT_TOUCH_COL,
    DEPTH_AGGREGATE,
    MORPH_DEPTH_COL,
    MORPH_MEASURED_COL,
    MORPH_ROW_COL,
    MORPH_VERTEX_COL,
    ContactMorph,
    MeasuredDepths,
    MorphSegment,
    gap_fractions,
    morph_row_cells,
    morph_table_from_segments,
    prepare_contact_morph,
)
from .interpolate_depth_field import load_depth_field
from .interpolated_depth_field_io import (
    BLOCK_COLUMN_DTYPES,
    STREAM_CHUNK_ROWS,
    BlockDepthFieldWriter,
    build_block_metadata,
)
from .interpolation_params import InterpolationParams
from .linear_feature_interpolation import LinearGapFill, fill_gaps_linearly
from .interpolation_rules import (
    GapReasonCounts,
    anchor_rows_from_frame_index,
    check_reference_vertex_count,
    touch_id_per_row,
    touch_ids_at_anchors,
)
from .surface_morph import SurfaceModel, parse_contact_point_cells

logger = logging.getLogger(__name__)

IS_INTERPOLATED_COL = f"{CONTACT_COL}_is_interpolated"
IN_VALID_TOUCH_COL = "in_valid_touch"  # Decision 54
SOURCE_COMMIT = "e4c2649"  # tip of Haonan's origin/dev-haonan-interpolate-contact-point
# The 30 Hz contact features carried to the 1 kHz rows (plan contact-features-1khz,
# decision L1: these, by name; not an option). The sixth, contact_depth_along_normal,
# was added under plan contact-depth-along-fixed-direction, as Basil approved.
DEPTH_ALONG_NORMAL_COLUMN = "contact_depth_along_normal"
FEATURE_SOURCE_COLUMNS = ("contact_area", "contact_depth", "contact_location_x",
                          "contact_location_y", "contact_location_z", DEPTH_ALONG_NORMAL_COLUMN)
FEATURE_1KHZ_SUFFIX = "_1khz"
FEATURE_1KHZ_COLUMNS = tuple(f"{name}{FEATURE_1KHZ_SUFFIX}" for name in FEATURE_SOURCE_COLUMNS)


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

def bool_cells(values: np.ndarray) -> list:
    """``True`` / ``False`` per value (pandas' own spelling of a bool in a CSV)."""
    return ["True" if bool(v) else "False" for v in np.asarray(values, dtype=bool)]


def int_cells(values: np.ndarray) -> list:
    """Decimal text per value of an integer array (pandas' spelling of an int64)."""
    values = np.asarray(values)
    if not np.issubdtype(values.dtype, np.integer):
        raise ValueError(f"integer values required, got dtype {values.dtype}")
    return [str(int(v)) for v in values]


def append_columns_to_csv_text(source: Path, destination: Path, columns: dict) -> None:
    """Copy ``source`` to ``destination`` as text, appending columns of ready-made cells.

    Every existing byte of every line is kept; only ``,<name>`` per column is
    appended to the header and ``,<cell>`` per column to each data line (cells
    from :func:`bool_cells` / :func:`int_cells` /
    :func:`contact_feature_1khz_cells`), in the order of ``columns``,
    before the line's own terminator. Written atomically.

    Args:
        columns: ``{name: cells}``, one text cell per data row.

    Raises:
        ValueError: if no column is given, a column is already in the header,
            the file has no header, the columns differ in length, or the line
            count differs from the row count + 1 (a quoted multi-line field or
            a blank line would break the one line per row assumption; the CSV
            writers of this pipeline emit neither).
    """
    if not columns:
        raise ValueError(f"{Path(source).name}: no column to append")
    raw = Path(source).read_bytes().decode("utf-8")
    lines = raw.splitlines(keepends=True)
    if not lines:
        raise ValueError(f"{Path(source).name}: empty file, no header")
    header_fields = lines[0].rstrip("\r\n").split(",")
    for column in columns:
        if column in header_fields:
            raise ValueError(f"{Path(source).name}: already has a '{column}' column")
    lengths = {len(cells) for cells in columns.values()}
    if len(lengths) != 1:
        raise ValueError(f"{Path(source).name}: the appended columns differ in length {lengths}")
    n_values = lengths.pop()
    if len(lines) != n_values + 1:
        raise ValueError(f"{Path(source).name}: {len(lines) - 1} data line(s) for "
                         f"{n_values} row(s); one line per row is required")
    suffixes = [",".join(columns)] + [",".join(cells) for cells in zip(*columns.values())]
    out = []
    for line, suffix in zip(lines, suffixes):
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


# ------------------------------------------------------- 1 kHz contact features

def csv_header_columns(path: Path) -> list:
    """The column names of a CSV's header line (this pipeline's names hold no comma)."""
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return handle.readline().rstrip("\r\n").split(",")


def read_feature_source_cells(block_csv: Path, n_rows: int, anchor_rows: np.ndarray,
                              source: str) -> np.ndarray:
    """The text of the 30 Hz feature cells of a block, ``(n_rows, C)`` object, ``""`` = empty.

    The columns are :data:`FEATURE_SOURCE_COLUMNS`, in that order. The text is
    kept so an anchor's ``_1khz`` cell can be the very same text.

    Args:
        block_csv: The block CSV.
        n_rows: Its row count (as read by the stage).
        anchor_rows: Every Kinect-frame row of the block.
        source: Names the block in error messages.

    Raises:
        KeyError: if a source column is missing.
        ValueError: if the row count differs, or a non-anchor row holds a
            value (the 30 Hz features must live on the Kinect frames only, or
            "the anchor's value" would be ambiguous).
    """
    header = csv_header_columns(block_csv)
    missing = [name for name in FEATURE_SOURCE_COLUMNS if name not in header]
    if missing:
        raise KeyError(f"{source}: {Path(block_csv).name} has no {missing} column(s), needed "
                       "for the 1 kHz contact features")
    cells = pd.read_csv(block_csv, usecols=list(FEATURE_SOURCE_COLUMNS), dtype=str,
                        na_filter=False, low_memory=False)
    cells = cells[list(FEATURE_SOURCE_COLUMNS)].to_numpy(dtype=object)
    if len(cells) != n_rows:
        raise ValueError(f"{source}: {len(cells)} feature row(s) for {n_rows} row(s)")
    off_anchor = np.ones(n_rows, dtype=bool)
    off_anchor[np.asarray(anchor_rows, dtype=np.int64)] = False
    stray = (cells != "") & off_anchor[:, None]
    if stray.any():
        row, column = (int(v) for v in np.argwhere(stray)[0])
        raise ValueError(f"{source}: row {row} is not a Kinect-frame row but holds "
                         f"{FEATURE_SOURCE_COLUMNS[column]} = {cells[row, column]!r}")
    return cells


def parse_feature_cells(cells: np.ndarray, rows: np.ndarray, source: str) -> np.ndarray:
    """``float(text)`` of each cell (correctly rounded, as ``round_trip``); ``""`` -> NaN.

    Args:
        cells: ``(R, C)`` text cells.
        rows: The block row of each, for messages.
        source: Names the block in error messages.

    Returns:
        ``(R, C)`` float64.

    Raises:
        ValueError: on a cell that is not a number, naming its row and column.
    """
    values = np.full(cells.shape, np.nan, dtype=np.float64)
    for (i, j), text in np.ndenumerate(cells):
        if text == "":
            continue
        try:
            values[i, j] = float(text)
        except ValueError as exc:
            raise ValueError(f"{source}: row {int(rows[i])}: {FEATURE_SOURCE_COLUMNS[j]} = "
                             f"{text!r} is not a number") from exc
    return values


def fill_contact_features_1khz(source_cells: np.ndarray, anchor_rows: np.ndarray,
                               gaps: np.ndarray, source: str) -> LinearGapFill:
    """The 1 kHz contact features of a block (:func:`fill_gaps_linearly` on the 30 Hz cells).

    Args:
        source_cells: :func:`read_feature_source_cells`.
        anchor_rows: The anchors inside the nerve-recorded span.
        gaps: ``ContactMorphRun.filled_gaps()``; filled at the morph's
            fractions (:func:`gap_fractions`).
        source: Names the block in error messages.

    Raises:
        ValueError: as :func:`fill_gaps_linearly` (a NaN or infinite anchor
            value bracketing a filled gap, among others), with the block named.
    """
    anchor_rows = np.asarray(anchor_rows, dtype=np.int64)
    anchor_values = parse_feature_cells(source_cells[anchor_rows], anchor_rows, source)
    fractions = [np.asarray(gap_fractions(int(r1 - r0 - 1)), dtype=np.float64)
                 for r0, r1 in np.asarray(gaps, dtype=np.int64).reshape(-1, 2).tolist()]
    try:
        # A contact frame whose lines all have no value holds an empty new depth. Its
        # gaps stay empty in that one column; every other column still needs both ends.
        return fill_gaps_linearly(
            len(source_cells), anchor_rows, anchor_values, gaps, fractions,
            nan_columns=(FEATURE_SOURCE_COLUMNS.index(DEPTH_ALONG_NORMAL_COLUMN),))
    except ValueError as exc:
        raise ValueError(f"{source}: 1 kHz contact features: {exc}") from exc


def contact_feature_1khz_cells(fill: LinearGapFill, source_cells: np.ndarray) -> dict:
    """``{<name>_1khz: cells}``: anchor text copied, ``repr`` on filled rows, ``""`` elsewhere.

    ``repr`` of a float64 is its shortest round-trip text (what
    ``DataFrame.to_csv`` writes), so a filled value reads back bitwise with a
    round-trip parser.
    """
    n_rows, n_columns = fill.values.shape
    if source_cells.shape != (n_rows, n_columns):
        raise ValueError(f"{source_cells.shape} source cells for values of shape "
                         f"{fill.values.shape}")
    cells = np.full((n_rows, n_columns), "", dtype=object)
    cells[fill.is_anchor] = source_cells[fill.is_anchor]
    filled = fill.values[fill.is_filled]
    cells[fill.is_filled] = np.array([repr(v) if v == v else "" for v in filled.ravel().tolist()],
                                     dtype=object).reshape(filled.shape)
    return {name: cells[:, j].tolist() for j, name in enumerate(FEATURE_1KHZ_COLUMNS)}


def contact_feature_1khz_counts(fill: LinearGapFill) -> dict:
    """Per ``_1khz`` column: rows ``anchor`` (finite copy), ``anchor_nan``, ``filled``, ``nan``.

    ``nan`` counts every NaN row, ``anchor_nan`` included, so ``anchor +
    filled + nan`` is the row count (asserted).
    """
    n_rows = len(fill.values)
    counts = {}
    for j, name in enumerate(FEATURE_1KHZ_COLUMNS):
        nan = np.isnan(fill.values[:, j])
        entry = {"anchor": int((fill.is_anchor & ~nan).sum()),
                 "anchor_nan": int((fill.is_anchor & nan).sum()),
                 "filled": int((fill.is_filled & ~nan).sum()),
                 "nan": int(nan.sum())}
        if entry["anchor"] + entry["filled"] + entry["nan"] != n_rows:
            raise RuntimeError(f"{name}: row counts {entry} do not add up to {n_rows} rows")
        counts[name] = entry
    return counts


# --------------------------------------------------------- depth-field table

def measured_rows_in_row_order(
    measured_rows: pd.DataFrame,
    anchor_row_of_frame: dict,
    source: str,
) -> Tuple[np.ndarray, pd.DataFrame]:
    """The sidecar rows of the anchors inside the nerve-recorded span, in row order.

    Args:
        measured_rows: The input sidecar (``load_depth_field``), file order.
        anchor_row_of_frame: Kinect frame -> CSV row, for those anchors.
        source: Names the block in error messages.

    Returns:
        ``(rows, verbatim)``: the sidecar rows of those frames, grouped by
        frame (= by row), each frame's rows in file order, and the CSV row of
        each. ``rows`` is sorted.
    """
    measured_frames = np.asarray(sorted(anchor_row_of_frame), dtype=np.int64)
    frame_of = measured_rows["frame_index"].to_numpy(np.int64)
    keep = np.isin(frame_of, measured_frames)
    verbatim = measured_rows[keep]
    # Grouped by frame (= by row), each frame's rows in file order.
    verbatim = verbatim.iloc[np.argsort(verbatim["frame_index"].to_numpy(np.int64), kind="stable")]
    rows = np.array([anchor_row_of_frame[int(f)] for f in verbatim["frame_index"].tolist()],
                    dtype=np.int64)
    if len(rows) and (np.diff(rows) < 0).any():
        raise RuntimeError(f"{source}: anchor rows do not increase with the Kinect frame")
    return rows, verbatim.reset_index(drop=True)


def build_depth_table_chunk(
    morph_table: pd.DataFrame,
    verbatim_rows: np.ndarray,
    verbatim: pd.DataFrame,
    times: np.ndarray,
    row_touch_ids: np.ndarray,
    vertices: np.ndarray,
    source: str,
) -> pd.DataFrame:
    """The v3 table of consecutive whole rows of a block, from its contact morph.

    Args:
        morph_table: The morph table of those rows (all of them, or a chunk
            of whole anchor segments, :func:`iter_morph_chunks`).
        verbatim_rows, verbatim: The part of :func:`measured_rows_in_row_order`
            on the same anchors.
        times: The CSV's ``time_nerve``, one value per row.
        row_touch_ids: The CSV's ``in_valid_touch``, one value per row
            (``touch_id`` of each entry).
        vertices: The forearm the ids index.
        source: Names the block in error messages.

    Measured rows are the sidecar rows verbatim, in that order; their
    ``row``, ``vertex_id`` and depth must equal the morph table's measured
    entries one to one (the morph read them from the same rows). Filled rows
    are the morph's filled entries with the vertex position. Sorted stably by
    row.
    """
    measured_mask = morph_table[MORPH_MEASURED_COL].to_numpy(bool)
    measured = morph_table[measured_mask]
    filled = morph_table[~measured_mask]
    rows = np.asarray(verbatim_rows, dtype=np.int64)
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
            "touch_id": row_touch_ids[rows],
        }),
        pd.DataFrame({
            "row": filled_rows, "time_nerve": times[filled_rows],
            "x": xyz[:, 0], "y": xyz[:, 1], "z": xyz[:, 2],
            "signed_depth_mm": filled[MORPH_DEPTH_COL].to_numpy(np.float64),
            "vertex_id": filled_ids,
            "is_measured": np.zeros(len(filled_rows), dtype=bool),
            "touch_id": row_touch_ids[filled_rows],
        }),
    ], ignore_index=True)
    parts = parts.iloc[np.argsort(parts["row"].to_numpy(), kind="stable")].reset_index(drop=True)
    if len(parts) and (parts["row"].max() > np.iinfo(np.int32).max
                       or parts["vertex_id"].max() > np.iinfo(np.int32).max
                       or parts["touch_id"].max() > np.iinfo(np.int32).max):
        raise ValueError(f"{source}: row, vertex_id or touch_id exceeds int32")
    return parts.astype({column: dtype for column, dtype in BLOCK_COLUMN_DTYPES.items()})


def build_interpolated_depth_table(
    morph: ContactMorph,
    measured_rows: pd.DataFrame,
    anchor_row_of_frame: dict,
    times: np.ndarray,
    row_touch_ids: np.ndarray,
    vertices: np.ndarray,
    source: str,
) -> pd.DataFrame:
    """The whole v3 table of one block (the stage builds it chunk by chunk instead)."""
    verbatim_rows, verbatim = measured_rows_in_row_order(measured_rows, anchor_row_of_frame, source)
    return build_depth_table_chunk(morph.table, verbatim_rows, verbatim, times, row_touch_ids,
                                   vertices, source)


def iter_morph_chunks(
    segments: Iterable[MorphSegment],
    chunk_rows: int,
) -> Iterator[Tuple[np.ndarray, pd.DataFrame]]:
    """Group consecutive morph segments into chunks of at least ``chunk_rows`` entries.

    A segment (one anchor and the gap after it) is never split, so a CSV row
    is never split across chunks and every chunk holds whole anchors; the
    last chunk may be smaller, and a single segment larger than
    ``chunk_rows`` is a chunk of its own.

    Yields:
        ``(anchor_rows, morph_table)``: the chunk's anchor rows and its
        morph table (:func:`morph_table_from_segments`).
    """
    if isinstance(chunk_rows, bool) or not isinstance(chunk_rows, int) or chunk_rows < 1:
        raise ValueError(f"chunk_rows must be a positive integer, got {chunk_rows!r}")
    buffer: list = []
    n = 0
    for segment in segments:
        buffer.append(segment)
        n += len(segment)
        if n >= chunk_rows:
            yield (np.array([s.anchor_row for s in buffer], dtype=np.int64),
                   morph_table_from_segments(buffer))
            buffer, n = [], 0
    if buffer:
        yield (np.array([s.anchor_row for s in buffer], dtype=np.int64),
               morph_table_from_segments(buffer))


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
    chunk_rows: int = STREAM_CHUNK_ROWS,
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
        chunk_rows: Morph-table entries built, checked and written at a time
            (Decision U; whole anchor segments, so a chunk may exceed it).
            Bounds the memory; no output value depends on it.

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
    for required in (DEFAULT_FRAME_COL, DEFAULT_TIME_COL, CONTACT_COL, DEFAULT_TOUCH_COL):
        if required not in frame.columns:
            raise KeyError(f"'{required}' not found in {block_csv.name}")
    for added in (IS_INTERPOLATED_COL, IN_VALID_TOUCH_COL, *FEATURE_1KHZ_COLUMNS):
        if added in frame.columns:
            raise ValueError(f"{block_csv.name} already has '{added}'")
    times = frame[DEFAULT_TIME_COL].to_numpy(np.float64)
    touch_ids = frame[DEFAULT_TOUCH_COL].to_numpy(np.float64)
    rows, frames = anchor_rows_from_frame_index(frame[DEFAULT_FRAME_COL], block_csv.name)
    # Read and checked before the morph, so a bad input fails in seconds.
    feature_cells = read_feature_source_cells(block_csv, len(frame), rows, source)
    # in_valid_touch (Decision 54), from every anchor, those outside the nerve span included.
    in_valid_touch = touch_id_per_row(len(frame), rows,
                                      touch_ids_at_anchors(touch_ids, rows, source))
    measured = MeasuredDepths(
        frame_index=depth_table["frame_index"].to_numpy(np.int64),
        vertex_id=depth_table["vertex_id"].to_numpy(np.int64),
        signed_depth_mm=depth_table["signed_depth_mm"].to_numpy(np.float64),
    )
    precision = int(params.precision_decimals)
    run = prepare_contact_morph(
        frame, rows, frames, surface,
        times=times, touch_ids=touch_ids, touch_scope=params.touch_scope,
        column=CONTACT_COL, precision=precision,
        contact_mode=params.contact_mode, cluster_eps=float(params.cluster_eps_mm),
        min_cluster_size=int(params.min_cluster_size),
        max_surface_distance_mm=float(params.max_surface_distance_mm),
        measured_depths=measured, source=source,
    )

    # The anchors inside the nerve-recorded span (the others have no entry).
    anchor_row_of_frame = dict(zip(run.frames.tolist(), run.rows.tolist()))
    verbatim_rows, verbatim = measured_rows_in_row_order(depth_table, anchor_row_of_frame, source)
    contact_cells = frame[CONTACT_COL].to_numpy(dtype=object)
    n_rows = len(frame)
    is_anchor = np.zeros(n_rows, dtype=bool)
    is_anchor[run.rows] = True
    is_interpolated = np.zeros(n_rows, dtype=bool)
    n_measured = n_entries = consumed = 0

    for path in outputs.as_list():
        path.parent.mkdir(parents=True, exist_ok=True)
    # Decision U: the long-form table is built, checked and written one chunk
    # of whole anchor segments at a time; every check runs on every chunk.
    with BlockDepthFieldWriter(outputs.interpolated_depth_field) as writer:
        for chunk_anchors, morph_chunk in iter_morph_chunks(run.segments(), chunk_rows):
            lo = int(np.searchsorted(verbatim_rows, chunk_anchors[0], side="left"))
            hi = int(np.searchsorted(verbatim_rows, chunk_anchors[-1], side="right"))
            if lo != consumed:
                raise RuntimeError(f"{source}: sidecar rows {consumed}-{lo - 1} belong to no "
                                   "anchor of the contact morph")
            consumed = hi
            table = build_depth_table_chunk(morph_chunk, verbatim_rows[lo:hi],
                                            verbatim.iloc[lo:hi], times, in_valid_touch,
                                            surface.vertices, source)
            cell_rows, point_cells, _, filled = morph_row_cells(
                morph_chunk, is_anchor, surface.vertices, precision, with_depths=False)
            chunk_flags = np.zeros(n_rows, dtype=bool)
            chunk_flags[cell_rows[filled]] = True
            interpolated_cells = np.full(n_rows, np.nan, dtype=object)
            interpolated_cells[cell_rows[filled]] = point_cells[filled]
            check_table_matches_cells(table, contact_cells, interpolated_cells, chunk_flags,
                                      chunk_anchors, surface.vertices, surface.tree, precision,
                                      source)
            if (is_interpolated & chunk_flags).any():
                raise RuntimeError(f"{source}: a row was filled in two chunks")
            is_interpolated |= chunk_flags
            n_measured += int(table["is_measured"].sum())
            n_entries += len(table)
            writer.write_chunk(table)
            del table, morph_chunk, cell_rows, point_cells, interpolated_cells
        if consumed != len(verbatim_rows):
            raise RuntimeError(f"{source}: {len(verbatim_rows) - consumed} sidecar row(s) after "
                               "the last anchor of the contact morph")
        if int(is_interpolated.sum()) != run.n_rows_filled:
            raise RuntimeError(f"{source}: {int(is_interpolated.sum())} row(s) flagged "
                               f"interpolated but {run.n_rows_filled} row(s) filled")
        outside = is_interpolated & (in_valid_touch <= 0)
        if params.touch_scope == "within_touch" and outside.any():
            raise RuntimeError(f"{source}: row {int(np.flatnonzero(outside)[0])} was interpolated "
                               "outside a validated touch under touch_scope 'within_touch'")
        feature_fill = fill_contact_features_1khz(feature_cells, run.rows, run.filled_gaps(),
                                                  source)
        if not np.array_equal(feature_fill.is_filled, is_interpolated):
            raise RuntimeError(f"{source}: the rows filled with 1 kHz contact features differ "
                               "from the rows flagged interpolated")
        required_columns = [j for j, name in enumerate(FEATURE_SOURCE_COLUMNS)
                            if name != DEPTH_ALONG_NORMAL_COLUMN]
        if not np.isfinite(feature_fill.values[feature_fill.is_filled][:, required_columns]).all():
            raise RuntimeError(f"{source}: a filled 1 kHz contact feature is not finite")
        counts = run.finish()
        metadata = build_block_metadata(
            input_metadata, merged_csv=outputs.csv.name, params=asdict(params),
            gap_counts=counts.as_dict(),
            contact_mode=run.mode if run.mode is not None else "none",
            source_commit=SOURCE_COMMIT, source=depth_field_parquet.name)

        append_columns_to_csv_text(block_csv, outputs.csv, {
            IS_INTERPOLATED_COL: bool_cells(is_interpolated),
            IN_VALID_TOUCH_COL: int_cells(in_valid_touch),
            **contact_feature_1khz_cells(feature_fill, feature_cells),
        })
        copy_file_bytes(depth_field_parquet, outputs.depth_field)
        writer.close(metadata)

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
        "n_rows": int(n_rows),
        "n_anchor_rows": int(len(rows)),
        "n_rows_interpolated": int(is_interpolated.sum()),
        "n_rows_in_valid_touch": int((in_valid_touch > 0).sum()),
        "interpolated_depth_field_rows": {"measured": n_measured,
                                          "filled": int(n_entries - n_measured)},
        "gap_counts": counts.as_dict(),
        "contact_mode": metadata["contact_mode"],
        "params": asdict(params),
        "coordinate_space": metadata["coordinate_space"],
        "depth": {"units": "mm", "sign": "negative_is_penetrating",
                  "per_vertex_aggregate": DEPTH_AGGREGATE,
                  "along_path": "linear blend of the two endpoint depths"},
        "contact_features_1khz": {
            "source_columns": list(FEATURE_SOURCE_COLUMNS),
            "columns": list(FEATURE_1KHZ_COLUMNS),
            "anchor_rows": "Kinect-frame rows inside the nerve-recorded span: the 30 Hz "
                           "cell's text, copied",
            "filled_rows": "rows flagged contact_points_is_interpolated: (1 - t) * a + t * b, "
                           "a and b the bracketing anchors' values, t = step / (n_inner + 1)",
            "other_rows": "empty (NaN)",
            "rows": contact_feature_1khz_counts(feature_fill),
        },
    }
    temp = outputs.report.with_name(outputs.report.name + ".partial")
    temp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    os.replace(temp, outputs.report)
    logger.info("%s: %d rows, %d interpolated; depth field %d measured + %d filled rows (%.0f s)",
                source, n_rows, int(is_interpolated.sum()), n_measured,
                n_entries - n_measured, report["runtime_s"])
    return counts
