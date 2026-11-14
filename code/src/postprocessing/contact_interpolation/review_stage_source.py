"""Review-video contacts read from the pipeline stage's outputs (review source ``pipeline_stage``).

Decision 39 of docs/development/plans/active/contact-interpolation-import.md.
The review harness can render what the canonical stage
``interpolate_contacts_on_forearm`` wrote instead of interpolating on its own.
Per block, in ``3_merged/<session>/blocks_contact_interpolated/``:

* ``<block>_merged_data_pca-xyz.csv`` - ``time_nerve``, ``frame_index``,
  ``contact_points`` (measured), ``contact_points_is_interpolated`` and
  ``in_valid_touch`` (Decision 54);
* ``<block>_contact_depth_field_interpolated_pca-xyz.parquet`` - schema
  ``contact_depth_field_interpolated`` v3 (``interpolated_depth_field_io``;
  older versions are refused with a message to recompute);
* ``<block>_contact_depth_field_pca-xyz.parquet`` - the measured sidecar (colour
  range and camera contacts);
* ``<block>_merged_data_pca-xyz_interpolation_report.json`` - the stage's
  counts, cross-checked against the files.

What the frames show:

* held panel - the ``is_measured`` rows of the last anchor at or before the
  sampled row (its measured contacts and depths);
* interpolated panel - the parquet rows of the sampled row: the measured rows
  on an anchor, the filled rows inside a filled gap, nothing elsewhere.

A block's parquet reaches 115-150 M rows, so it is never loaded whole: it is
read one row group at a time (``interpolated_depth_field_io.iter_block_row_groups``),
once for the checks (``row``, ``is_measured`` and ``touch_id`` only, every group) and once,
alongside the sampled rows, for the frames (only the groups whose ``row`` range
holds a sampled row: a video of selected touches, Decision 43, skips the rest
unread).

This module knows the stage's file names and schemas. It does not know
sessions, the DAG, idempotency or how the frames are drawn (``review_video``).
"""
from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterator, Tuple

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .interpolate_depth_field import INPUT_COLUMN_DTYPES, INPUT_SCHEMA_VERSIONS, SIGN_CONVENTION, UNITS
from .interpolated_depth_field_io import iter_block_row_groups, read_block_depth_field_metadata
from .interpolation_params import InterpolationParams
from .interpolation_rules import check_reference_vertex_count
from .review_video import FrameContacts
from .surface_morph import parse_contact_point_cells

logger = logging.getLogger(__name__)

STAGE_FOLDER = "blocks_contact_interpolated"
CONTACT_COL = "contact_points"
FRAME_COL = "frame_index"
TIME_COL = "time_nerve"
IS_INTERPOLATED_COL = f"{CONTACT_COL}_is_interpolated"
IN_VALID_TOUCH_COL = "in_valid_touch"  # Decision 54
# The v3 columns the frames need, and the ones the checks need.
FRAME_COLUMNS = ("row", "x", "y", "z", "signed_depth_mm", "is_measured")
CHECK_COLUMNS = ("row", "is_measured", "touch_id")
REPORT_KEYS = ("n_rows", "n_rows_interpolated", "interpolated_depth_field_rows", "gap_counts",
               "params", "inputs")


# ----------------------------------------------------------------- files

@dataclass(frozen=True)
class StageBlockFiles:
    """The stage's four files of one block (all in :data:`STAGE_FOLDER`)."""

    csv: Path
    sidecar: Path
    interpolated: Path
    report: Path

    @classmethod
    def from_csv(cls, csv: Path) -> "StageBlockFiles":
        # Imported here: depth_field_stage_io is postprocessing's, not this package's.
        from postprocessing.depth_field_stage_io import (
            depth_field_path_for_csv,
            interpolated_depth_field_path_for_csv,
        )

        csv = Path(csv)
        return cls(csv=csv, sidecar=depth_field_path_for_csv(csv),
                   interpolated=interpolated_depth_field_path_for_csv(csv),
                   report=csv.with_name(f"{csv.stem}_interpolation_report.json"))

    def as_list(self) -> list:
        return [self.csv, self.sidecar, self.interpolated, self.report]


def read_stage_columns(stage_csv: Path) -> pd.DataFrame:
    """``time_nerve``, ``frame_index``, ``contact_points``, the flag and ``in_valid_touch``."""
    columns = [TIME_COL, FRAME_COL, CONTACT_COL, IS_INTERPOLATED_COL, IN_VALID_TOUCH_COL]
    header = pd.read_csv(stage_csv, nrows=0).columns
    if IS_INTERPOLATED_COL in header and IN_VALID_TOUCH_COL not in header:
        raise KeyError(f"{Path(stage_csv).name}: no '{IN_VALID_TOUCH_COL}' column; it was "
                       "written before Decision 54. Recompute it: rerun "
                       "interpolate_contacts_on_forearm with force_processing: true")
    missing = [c for c in columns if c not in header]
    if missing:
        raise KeyError(f"{Path(stage_csv).name}: column(s) {missing} not found")
    frame = pd.read_csv(stage_csv, usecols=columns, low_memory=False)[columns]
    if frame[IS_INTERPOLATED_COL].dtype != bool:
        raise ValueError(f"{IS_INTERPOLATED_COL} of {Path(stage_csv).name} is "
                         f"{frame[IS_INTERPOLATED_COL].dtype}, expected bool")
    if frame[IN_VALID_TOUCH_COL].dtype != np.int64 or (frame[IN_VALID_TOUCH_COL] < 0).any():
        raise ValueError(f"{IN_VALID_TOUCH_COL} of {Path(stage_csv).name} is not an "
                         f"integer >= 0 on every row (dtype {frame[IN_VALID_TOUCH_COL].dtype})")
    return frame


@dataclass(frozen=True)
class StageReport:
    """The counts of one block's ``interpolation_report.json``."""

    n_rows: int
    n_rows_interpolated: int
    measured_entries: int
    filled_entries: int
    gap_counts: Dict[str, int]
    params: dict
    forearm_ply: Path


def read_stage_report(path: Path) -> StageReport:
    """Read the stage's report of one block; raise on a missing key."""
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    missing = [k for k in REPORT_KEYS if k not in report]
    if missing:
        raise KeyError(f"{Path(path).name}: key(s) {missing} missing from the stage report")
    entries = report["interpolated_depth_field_rows"]
    if "forearm_ply" not in report["inputs"]:
        raise KeyError(f"{Path(path).name}: inputs.forearm_ply missing from the stage report")
    return StageReport(
        n_rows=int(report["n_rows"]),
        n_rows_interpolated=int(report["n_rows_interpolated"]),
        measured_entries=int(entries["measured"]),
        filled_entries=int(entries["filled"]),
        gap_counts={k: int(v) for k, v in report["gap_counts"].items()},
        params=dict(report["params"]),
        forearm_ply=Path(report["inputs"]["forearm_ply"]),
    )


# ---------------------------------------------------------------- checks

def check_stage_block(
    files: StageBlockFiles,
    columns: pd.DataFrame,
    anchor_rows: np.ndarray,
    forearm_ply: Path,
    n_vertices: int,
    params: InterpolationParams,
    source: str,
) -> StageReport:
    """Check one block's stage outputs against each other, before any frame is drawn.

    Args:
        files: The block's stage files.
        columns: :func:`read_stage_columns` of ``files.csv``.
        anchor_rows: The anchors inside the nerve-recorded span (the ones the
            stage emitted measured rows for).
        forearm_ply: The forearm the review draws.
        n_vertices: Its vertex count.
        params: The review YAML's interpolation options.
        source: Names the block in messages.

    Checks: the parquet's metadata and vertex count; the report's row count,
    flagged-row count, entry counts, gap counts, parameters and forearm PLY;
    per row, measured entries only on the span anchors and as many as the
    CSV cell's points, filled entries exactly on the flagged rows, and every
    entry's ``touch_id`` equal to its row's ``in_valid_touch``.

    Returns:
        The report.
    """
    report = read_stage_report(files.report)
    metadata = read_block_depth_field_metadata(files.interpolated)
    check_reference_vertex_count(n_vertices, metadata, files.interpolated.name)
    if metadata["merged_csv"] != files.csv.name:
        raise ValueError(f"{source}: {files.interpolated.name} was written for "
                         f"{metadata['merged_csv']}, not {files.csv.name}")
    flags = columns[IS_INTERPOLATED_COL].to_numpy(bool)
    n_rows = len(columns)
    expected = {
        "rows": (report.n_rows, n_rows),
        "rows interpolated": (report.n_rows_interpolated, int(flags.sum())),
        "gap counts": (report.gap_counts, json.loads(metadata["gap_counts"])),
        "interpolation parameters": (report.params, asdict(params)),
        "forearm PLY": (report.forearm_ply.parts[-2:], Path(forearm_ply).parts[-2:]),
    }
    for what, (in_report, found) in expected.items():
        if in_report != found:
            raise ValueError(f"{source}: {what}: the stage report has {in_report}, "
                             f"the review finds {found}")

    measured_count = np.zeros(n_rows, dtype=np.int64)
    filled_count = np.zeros(n_rows, dtype=np.int64)
    row_touch = columns[IN_VALID_TOUCH_COL].to_numpy(np.int64)
    for group in iter_block_row_groups(files.interpolated, CHECK_COLUMNS):
        rows = group["row"].astype(np.int64)
        if len(rows) and int(rows[-1]) >= n_rows:
            raise ValueError(f"{source}: parquet row {int(rows[-1])} beyond the CSV's {n_rows} rows")
        differs = group["touch_id"].astype(np.int64) != row_touch[rows]
        if differs.any():
            row = int(rows[np.flatnonzero(differs)[0]])
            raise ValueError(f"{source}: row {row}: parquet touch_id differs from the CSV's "
                             f"{IN_VALID_TOUCH_COL} ({int(row_touch[row])})")
        measured = group["is_measured"]
        measured_count += np.bincount(rows[measured], minlength=n_rows)
        filled_count += np.bincount(rows[~measured], minlength=n_rows)
    if (int(measured_count.sum()), int(filled_count.sum())) != (report.measured_entries,
                                                                report.filled_entries):
        raise ValueError(f"{source}: the parquet holds {int(measured_count.sum())} measured and "
                         f"{int(filled_count.sum())} filled entries, the report "
                         f"{report.measured_entries} and {report.filled_entries}")
    filled_rows = filled_count > 0
    if not np.array_equal(filled_rows, flags):
        row = int(np.flatnonzero(filled_rows != flags)[0])
        raise ValueError(f"{source}: row {row}: {int(filled_count[row])} filled parquet entries "
                         f"but {IS_INTERPOLATED_COL} is {bool(flags[row])}")
    anchor_rows = np.asarray(anchor_rows, dtype=np.int64)
    on_anchor = np.zeros(n_rows, dtype=bool)
    on_anchor[anchor_rows] = True
    off_anchor = np.flatnonzero((measured_count > 0) & ~on_anchor)
    if len(off_anchor):
        raise ValueError(f"{source}: measured parquet entries on row {int(off_anchor[0])}, "
                         "which is not an anchor of the nerve-recorded span")
    if (filled_rows & on_anchor).any():
        raise ValueError(f"{source}: filled parquet entries on anchor row "
                         f"{int(np.flatnonzero(filled_rows & on_anchor)[0])}")
    cells = columns[CONTACT_COL].to_numpy(dtype=object)
    _, offsets = parse_contact_point_cells([cells[r] for r in anchor_rows],
                                           [f"{source} row {r}" for r in anchor_rows.tolist()])
    counts = np.diff(offsets)
    if not np.array_equal(counts, measured_count[anchor_rows]):
        k = int(np.flatnonzero(counts != measured_count[anchor_rows])[0])
        raise ValueError(f"{source}: anchor row {int(anchor_rows[k])}: {int(counts[k])} contact "
                         f"point(s) in the CSV but {int(measured_count[anchor_rows[k]])} measured "
                         "parquet entries")
    return report


# ---------------------------------------------------------------- frames

RowEntries = Tuple[int, np.ndarray, np.ndarray, np.ndarray]  # row, xyz, depths, is_measured


def _split_by_row(rows, xyz, depths, measured) -> Iterator[RowEntries]:
    if not len(rows):
        return
    starts = np.flatnonzero(np.r_[True, rows[1:] != rows[:-1]])
    stops = np.r_[starts[1:], len(rows)]
    for a, b in zip(starts.tolist(), stops.tolist()):
        yield int(rows[a]), xyz[a:b], depths[a:b], measured[a:b]


def iter_sampled_row_entries(path: Path, sampled_rows: np.ndarray) -> Iterator[RowEntries]:
    """The parquet entries of the sampled rows, one row at a time, in row order.

    Reads one row group at a time and keeps only the entries of the sampled
    rows. A row group whose ``row`` range holds no sampled row (e.g. between
    the touches of a cut video) is skipped without being read. A row whose
    entries run over the end of a row group is held back (only its own
    entries) until the next group completes it; the groups it spans all hold
    it, so none of them is skipped. Rows without an entry are not yielded.

    Yields:
        ``(row, xyz, signed_depth_mm, is_measured)``: ``xyz`` (N, 3) float64
        from the stored float32, entries in file order.
    """
    sampled = np.asarray(sampled_rows, dtype=np.int64)
    if len(sampled) and (np.diff(sampled) <= 0).any():
        raise ValueError("sampled rows must be strictly increasing")
    carry = None  # the sampled entries of the last row of the previous group
    for group in iter_block_row_groups(path, FRAME_COLUMNS, wanted_rows=sampled):
        rows = group["row"].astype(np.int64)
        if not len(rows):
            continue
        position = np.minimum(np.searchsorted(sampled, rows), max(len(sampled) - 1, 0))
        keep = sampled[position] == rows if len(sampled) else np.zeros(len(rows), bool)
        part = (rows[keep],
                np.column_stack([group["x"][keep], group["y"][keep],
                                 group["z"][keep]]).astype(np.float64),
                group["signed_depth_mm"][keep].astype(np.float64),
                group["is_measured"][keep])
        last = int(rows[-1])
        del group, rows, keep
        if carry is not None:
            part = tuple(np.concatenate([c, p]) for c, p in zip(carry, part))
        done = part[0] < last
        yield from _split_by_row(*(p[done] for p in part))
        carry = tuple(p[~done] for p in part)
    if carry is not None:
        yield from _split_by_row(*carry)


def stage_frame_contacts(
    path: Path,
    *,
    anchor_rows: np.ndarray,
    is_interpolated: np.ndarray,
    sampled_rows: np.ndarray,
) -> Iterator[FrameContacts]:
    """The frames of one block from its interpolated parquet, streamed.

    One :class:`~.review_video.FrameContacts` per row of ``sampled_rows``
    (the video's data rows, ``review_video.segment_rows``: the whole block's
    ``aligned_sample_rows``, or runs of them). On an anchor the parquet's
    measured entries become the held contacts and are also shown; on a
    flagged row its filled entries are shown; any other row shows nothing.
    Row groups holding no sampled row are not read.

    Raises:
        ValueError: if an anchor is flagged or has a filled entry, a flagged
            row has no entry or a measured one, an unflagged row has an entry,
            the first sampled row is not an anchor, or the parquet holds an
            entry past the last sampled row.
    """
    anchor_rows = np.asarray(anchor_rows, dtype=np.int64)
    rows = np.asarray(sampled_rows, dtype=np.int64)
    flags = np.asarray(is_interpolated, dtype=bool)
    anchor_set = set(anchor_rows.tolist())
    empty = (np.empty((0, 3), np.float64), np.empty(0, np.float64), np.empty(0, bool))
    entries = iter_sampled_row_entries(path, rows)
    pending = next(entries, None)
    held = None
    held_row = -1
    for r in rows.tolist():
        if pending is not None and pending[0] < r:
            raise ValueError(f"parquet row {pending[0]} is out of step with the sampled rows")
        if pending is not None and pending[0] == r:
            points, depths, measured = pending[1:]
            pending = next(entries, None)
        else:
            points, depths, measured = empty
        if r in anchor_set:
            if flags[r] or not measured.all():
                raise ValueError(f"row {r} is an anchor but is flagged or has filled entries")
            held = (points, depths)
            held_row = r
            status = "MEASURED"
        elif flags[r]:
            if not len(points) or measured.any():
                raise ValueError(f"row {r} is flagged interpolated but has "
                                 f"{'measured' if len(points) else 'no'} entries")
            status = "INTERPOLATED"
        else:
            if len(points):
                raise ValueError(f"row {r} is not flagged interpolated but has {len(points)} "
                                 "parquet entries")
            status = "NOT FILLED"
        if held is None:
            raise ValueError(f"row {r} comes before the first sampled anchor")
        last_anchor = int(anchor_rows[np.searchsorted(anchor_rows, r, side="right") - 1])
        if held_row != last_anchor:  # a run of rows must start on an anchor
            raise ValueError(f"row {r}: its last anchor, row {last_anchor}, is not a sampled row")
        yield FrameContacts(row=r, held_points=held[0], held_depths=held[1],
                            shown_points=points, shown_depths=depths, status=status)
    if pending is not None:
        raise ValueError(f"parquet row {pending[0]} lies after the last sampled row")


# ---------------------------------------------------------------- camera

def sidecar_contact_positions(sidecar: Path) -> np.ndarray:
    """The distinct measured contact positions of one block's sidecar, (M, 3) float64.

    Read one row group at a time (``x``, ``y``, ``z`` only) and de-duplicated
    as it goes, so memory stays bounded by the distinct positions. The
    sidecar's contract is checked as ``load_depth_field`` checks it (schema
    version, units, sign convention, column dtypes).
    """
    sidecar = Path(sidecar)
    with pq.ParquetFile(sidecar) as file:
        raw = file.schema_arrow.metadata or {}
        meta = {k.decode(): v.decode() for k, v in raw.items() if k != b"pandas"}
        if meta.get("schema_version") not in INPUT_SCHEMA_VERSIONS:
            raise ValueError(f"{sidecar.name}: schema_version {meta.get('schema_version')!r} "
                             f"not in {sorted(INPUT_SCHEMA_VERSIONS)}")
        for key, value in (("units", UNITS), ("sign_convention", SIGN_CONVENTION)):
            if meta.get(key) != value:
                raise ValueError(f"{sidecar.name}: metadata {key}={meta.get(key)!r}, "
                                 f"expected {value!r}")
        names = file.schema_arrow.names
        if names != list(INPUT_COLUMN_DTYPES):
            raise ValueError(f"{sidecar.name}: columns {names} are not {list(INPUT_COLUMN_DTYPES)}")
        unique = np.empty((0, 3), np.float32)
        for group in range(file.num_row_groups):
            table = file.read_row_group(group, columns=["x", "y", "z"])
            xyz = [table.column(c).to_numpy() for c in ("x", "y", "z")]
            for c, values in zip(("x", "y", "z"), xyz):
                if values.dtype != INPUT_COLUMN_DTYPES[c]:
                    raise ValueError(f"{sidecar.name}: column '{c}' has dtype {values.dtype}")
                if not np.isfinite(values).all():
                    raise ValueError(f"{sidecar.name}: column '{c}' holds a non-finite value")
            unique = np.unique(np.concatenate([unique, np.column_stack(xyz)]), axis=0)
    return unique.astype(np.float64)
