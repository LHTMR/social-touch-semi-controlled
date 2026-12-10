"""Writer/reader pairs of the interpolated contact depth fields of the pipeline stage.

Two artifacts, both parquet (``note-artifact-serialization-formats.md``: long
form, ragged per row, self-describing, consumed by downstream analyses):

1. **Per block**, ``<block>_contact_depth_field_interpolated_pca-xyz.parquet`` in
   ``3_merged/<session>/blocks_contact_interpolated/``, schema
   ``contact_depth_field_interpolated`` version ``3`` (:data:`BLOCK_COLUMN_DTYPES`)::

       row              int32    positional row of the block CSV (the neural timeline)
       time_nerve       float64  the CSV's time_nerve on that row
       x, y, z          float32  measured rows: as in the input sidecar; filled rows:
                                 the forearm PLY vertex
       signed_depth_mm  float64  negative = penetrating
       vertex_id        int32    index into the reference forearm PLY
       is_measured      bool     True on anchor (Kinect-frame) rows
       touch_id         int32    the stage CSV's ``in_valid_touch`` on that row: the
                                 validated touch the row belongs to, 0 = none
                                 (Decision 54)

   Measured rows are the input sidecar's rows of that Kinect frame, verbatim and
   in file order, duplicates included, with ``row`` set to the anchor's CSV row.
   Filled rows hold one entry per distinct ``(row, vertex_id)`` the contact morph
   occupies, with the depth blended along the morph (deepest wins). Rows of a
   gap left empty, and rows outside the nerve-recorded span, have no entry.
   Version 1 of the same schema name is the standalone depth-field tool's output
   (``interpolate_depth_field.py``: per-vertex aggregated anchors, its own
   morph); the two readers refuse each other's version. Version 2 is this
   stage's output before Decision 54 (no ``touch_id``, and gaps filled across
   touch boundaries); the reader refuses it with a message to recompute.

2. **Per session**, ``<session>_semicontrolled_aggregated_contact_depth_field_interpolated.parquet``
   in ``3_merged/<session>/``, schema ``contact_depth_field_interpolated_session``
   version ``2`` (version 1: before Decision 54, no ``touch_id``; refused, with
   a message to recompute): the blocks' tables concatenated in block order, ``row`` kept
   per block, plus ``source_block_file`` (the block parquet's file name) and
   ``block_order_id`` (the ``NN`` of ``block-order-NN``, a string, as in the
   aggregated CSV). The metadata lists the blocks with their gap counts.

Metadata carried from the input sidecar without restamping
(:data:`CARRIED_KEYS`): ``coordinate_space``, ``reference_ply``,
``reference_ply_vertex_count``, ``dedup_epsilon``, ``units``,
``sign_convention``, ``pipeline_stage``. ``coordinate_space`` is
``pca_calibrated`` for sessions whose RF centring passed the data through
(``rf_center_origin`` status ``no_cluster_found``) and ``rf_centered``
otherwise; both are valid in ``blocks_rf_centered/`` and nothing else is.

Both tables are written in bounded pieces (Decision U: a whole-hand block
holds over 100 M rows): the block table chunk by chunk
(:class:`BlockDepthFieldWriter`), the session table record batch by record
batch; the files are those a whole-table write gives, row groups aside.

Writes are atomic (temporary file + ``os.replace``). Readers raise on an
unknown schema, version, column set, dtype or metadata value, rather than
decode on a guess. The shared ``contact_depth_field_io`` reader cannot read
these files (it requires a non-null ``frame_index``), and this module does not
import it: its package root pulls in Open3D, OpenCV and PyQt5.

This module knows parquet, the schemas and their metadata. It must not know
sessions, folders, the DAG or the algorithm.
"""
from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

BLOCK_SCHEMA = "contact_depth_field_interpolated"
BLOCK_SCHEMA_VERSION = "3"
# Version 4 is version 3 plus the column ``is_edge_projected``: the stage
# ``project_contact_edges`` rewrites a block's table as version 4 when it adds the
# projected rows at the touch edges. Both versions are read; the session table of
# version 4 blocks is session version 3 (a session never mixes the two).
EDGE_BLOCK_SCHEMA_VERSION = "4"
EDGE_FLAG_COLUMN = "is_edge_projected"
SUPPORTED_BLOCK_SCHEMA_VERSIONS = frozenset({BLOCK_SCHEMA_VERSION, EDGE_BLOCK_SCHEMA_VERSION})
SESSION_SCHEMA = "contact_depth_field_interpolated_session"
SESSION_SCHEMA_VERSION = "2"
EDGE_SESSION_SCHEMA_VERSION = "3"
SESSION_VERSION_OF_BLOCK = {BLOCK_SCHEMA_VERSION: SESSION_SCHEMA_VERSION,
                            EDGE_BLOCK_SCHEMA_VERSION: EDGE_SESSION_SCHEMA_VERSION}
SUPPORTED_SESSION_SCHEMA_VERSIONS = frozenset({SESSION_SCHEMA_VERSION, EDGE_SESSION_SCHEMA_VERSION})
# Earlier versions of the stage's own outputs (Decision 54 added touch_id and the
# within-touch gap rule). They are refused with a message to recompute, never read.
# Block version 1 is the standalone depth-field tool's schema, not an older stage output.
OUTDATED_BLOCK_SCHEMA_VERSIONS = frozenset({"2"})
OUTDATED_SESSION_SCHEMA_VERSIONS = frozenset({"1"})
RECOMPUTE_HINT = ("it was written before Decision 54 (no touch_id column; gaps filled across "
                  "touch boundaries). Recompute it: rerun interpolate_contacts_on_forearm "
                  "with force_processing: true, then aggregate_session")
PRODUCED_BY = "postprocessing.contact_interpolation.pipeline_stage"
SESSION_PRODUCED_BY = "_4_merging.aggregate_blocks_session"

UNITS = "mm"
SIGN_CONVENTION = "negative_is_penetrating"
# The spaces a blocks_rf_centered sidecar can declare: rf_centered, or
# pca_calibrated when RF centring passed the session through unchanged.
COORDINATE_SPACES = frozenset({"pca_calibrated", "rf_centered"})
CONTACT_MODES = frozenset({"single", "multi", "none"})  # "none": no gap was interpolable
# Input sidecar metadata carried forward verbatim (Decision M).
CARRIED_KEYS = ("coordinate_space", "reference_ply", "reference_ply_vertex_count",
                "dedup_epsilon", "units", "sign_convention", "pipeline_stage")
BLOCK_REQUIRED_KEYS = CARRIED_KEYS + (
    "schema", "schema_version", "source_schema_version", "produced_by", "source_commit",
    "merged_csv", "contact_mode", "gap_counts")
SESSION_REQUIRED_KEYS = CARRIED_KEYS + ("schema", "schema_version", "produced_by", "blocks")

ROW_COL = "row"
SOURCE_BLOCK_FILE_COL = "source_block_file"
BLOCK_ORDER_ID_COL = "block_order_id"
BLOCK_COLUMN_DTYPES: Dict[str, np.dtype] = {
    ROW_COL: np.dtype(np.int32),
    "time_nerve": np.dtype(np.float64),
    "x": np.dtype(np.float32),
    "y": np.dtype(np.float32),
    "z": np.dtype(np.float32),
    "signed_depth_mm": np.dtype(np.float64),
    "vertex_id": np.dtype(np.int32),
    "is_measured": np.dtype(bool),
    "touch_id": np.dtype(np.int32),
}
BLOCK_COLUMN_DTYPES_V4: Dict[str, np.dtype] = {**BLOCK_COLUMN_DTYPES,
                                                EDGE_FLAG_COLUMN: np.dtype(bool)}
_BLOCK_ARROW_SCHEMA = pa.schema([
    pa.field(ROW_COL, pa.int32()),
    pa.field("time_nerve", pa.float64()),
    pa.field("x", pa.float32()),
    pa.field("y", pa.float32()),
    pa.field("z", pa.float32()),
    pa.field("signed_depth_mm", pa.float64()),
    pa.field("vertex_id", pa.int32()),
    pa.field("is_measured", pa.bool_()),
    pa.field("touch_id", pa.int32()),
])
# Rows held in memory at a time by the streaming writers (Decision U): the
# pipeline stage's chunks of the block table and the session concatenation's
# record batches. A memory bound only; no output value depends on it.
STREAM_CHUNK_ROWS = 2_000_000
# pyarrow's default maximum row-group length, which a whole-table write uses.
_ROW_GROUP_ROWS = 1024 * 1024
_BLOCK_ARROW_SCHEMA_V4 = _BLOCK_ARROW_SCHEMA.append(pa.field(EDGE_FLAG_COLUMN, pa.bool_()))
_SESSION_TAIL = [pa.field(SOURCE_BLOCK_FILE_COL, pa.string()), pa.field(BLOCK_ORDER_ID_COL, pa.string())]
SESSION_COLUMNS = tuple(BLOCK_COLUMN_DTYPES) + (SOURCE_BLOCK_FILE_COL, BLOCK_ORDER_ID_COL)
SESSION_COLUMNS_V3 = tuple(BLOCK_COLUMN_DTYPES_V4) + (SOURCE_BLOCK_FILE_COL, BLOCK_ORDER_ID_COL)
_SESSION_ARROW_SCHEMA = pa.schema(list(_BLOCK_ARROW_SCHEMA) + _SESSION_TAIL)
_SESSION_ARROW_SCHEMA_V3 = pa.schema(list(_BLOCK_ARROW_SCHEMA_V4) + _SESSION_TAIL)


def _block_dtypes(version: str) -> Dict[str, np.dtype]:
    return BLOCK_COLUMN_DTYPES_V4 if version == EDGE_BLOCK_SCHEMA_VERSION else BLOCK_COLUMN_DTYPES


def _block_arrow_schema(version: str) -> pa.Schema:
    return _BLOCK_ARROW_SCHEMA_V4 if version == EDGE_BLOCK_SCHEMA_VERSION else _BLOCK_ARROW_SCHEMA


# ---------------------------------------------------------------- metadata

def _decode_metadata(schema: pa.Schema) -> Dict[str, str]:
    raw = schema.metadata or {}
    return {k.decode(): v.decode() for k, v in raw.items() if k != b"pandas"}


def _require_keys(metadata: Mapping[str, str], keys: Sequence[str], source: str) -> None:
    missing = [key for key in keys if key not in metadata]
    if missing:
        raise ValueError(f"{source}: metadata lacks {missing}. Keys found: {sorted(metadata)}")


def _require_value(metadata: Mapping[str, str], key: str, allowed, source: str) -> None:
    allowed = {allowed} if isinstance(allowed, str) else set(allowed)
    if metadata[key] not in allowed:
        raise ValueError(f"{source}: metadata declares {key}={metadata[key]!r}, "
                         f"expected one of {sorted(allowed)}")


def _require_carried_values(metadata: Mapping[str, str], source: str) -> None:
    _require_value(metadata, "units", UNITS, source)
    _require_value(metadata, "sign_convention", SIGN_CONVENTION, source)
    _require_value(metadata, "coordinate_space", COORDINATE_SPACES, source)


def build_block_metadata(
    input_metadata: Mapping[str, str],
    *,
    merged_csv: str,
    params: Mapping[str, object],
    gap_counts: Mapping[str, int],
    contact_mode: str,
    source_commit: str,
    source: str,
) -> Dict[str, str]:
    """The metadata of a block table.

    :data:`CARRIED_KEYS` are copied from the input sidecar as they are (a
    missing one raises; ``units``, ``sign_convention`` and ``coordinate_space``
    must hold a known value). The input's ``schema_version`` becomes
    ``source_schema_version``. Parameters are stored as ``param_<name>``.
    """
    _require_keys(input_metadata, CARRIED_KEYS + ("schema_version",), source)
    _require_carried_values(input_metadata, source)
    if contact_mode not in CONTACT_MODES:
        raise ValueError(f"{source}: contact_mode {contact_mode!r} not in {sorted(CONTACT_MODES)}")
    out = {key: str(input_metadata[key]) for key in CARRIED_KEYS}
    out.update({
        "schema": BLOCK_SCHEMA,
        "schema_version": BLOCK_SCHEMA_VERSION,
        "source_schema_version": str(input_metadata["schema_version"]),
        "produced_by": PRODUCED_BY,
        "source_commit": source_commit,
        "merged_csv": merged_csv,
        "contact_mode": contact_mode,
        "gap_counts": json.dumps({k: int(v) for k, v in gap_counts.items()}),
    })
    out.update({f"param_{k}": str(v) for k, v in params.items()})
    return out


def _require_schema_version(version: str, supported, outdated, source: str) -> None:
    """Raise on an outdated version with the recompute hint; others fall through."""
    if version in outdated:
        raise ValueError(f"{source}: schema_version {version!r} is outdated (this reader "
                         f"accepts only {sorted(supported)}); {RECOMPUTE_HINT}")


def _validate_block_metadata(metadata: Mapping[str, str], source: str) -> None:
    _require_keys(metadata, BLOCK_REQUIRED_KEYS, source)
    _require_value(metadata, "schema", BLOCK_SCHEMA, source)
    _require_schema_version(metadata["schema_version"], SUPPORTED_BLOCK_SCHEMA_VERSIONS,
                            OUTDATED_BLOCK_SCHEMA_VERSIONS, source)
    if metadata["schema_version"] not in SUPPORTED_BLOCK_SCHEMA_VERSIONS:
        raise ValueError(f"{source}: schema_version {metadata['schema_version']!r} not in "
                         f"{sorted(SUPPORTED_BLOCK_SCHEMA_VERSIONS)}; refusing to decode it on a guess")
    _require_carried_values(metadata, source)
    _require_value(metadata, "contact_mode", CONTACT_MODES, source)
    counts = json.loads(metadata["gap_counts"])
    if not isinstance(counts, dict) or not all(isinstance(v, int) for v in counts.values()):
        raise ValueError(f"{source}: gap_counts {metadata['gap_counts']!r} is not a mapping of counts")


# ------------------------------------------------------------------ tables

def _require_columns(frame: pd.DataFrame, dtypes: Mapping[str, np.dtype], source: str) -> None:
    if list(frame.columns) != list(dtypes):
        raise ValueError(f"{source}: columns {list(frame.columns)} are not exactly {list(dtypes)}")
    for column, dtype in dtypes.items():
        if frame[column].dtype != dtype:
            raise ValueError(f"{source}: column '{column}' has dtype {frame[column].dtype}, "
                             f"expected {dtype}")


def _validate_block_table(table: pd.DataFrame, source: str,
                          version: str = BLOCK_SCHEMA_VERSION) -> None:
    _require_columns(table, _block_dtypes(version), source)
    rows = table[ROW_COL].to_numpy()
    if len(rows) and ((rows < 0).any() or (np.diff(rows) < 0).any()):
        raise ValueError(f"{source}: '{ROW_COL}' must be non-negative and sorted")
    for column in ("time_nerve", "x", "y", "z", "signed_depth_mm"):
        if not np.isfinite(table[column].to_numpy()).all():
            raise ValueError(f"{source}: column '{column}' holds a non-finite value")
    if (table["vertex_id"].to_numpy() < 0).any():
        raise ValueError(f"{source}: negative vertex_id")
    if (table["touch_id"].to_numpy() < 0).any():
        raise ValueError(f"{source}: negative touch_id")


def _write_atomically(arrow: pa.Table, path: Path) -> None:
    temp = path.with_name(path.name + ".partial")
    try:
        pq.write_table(arrow, temp, compression="zstd")
        os.replace(temp, path)
    finally:
        if temp.exists():
            temp.unlink()


def write_block_depth_field(table: pd.DataFrame, metadata: Mapping[str, str], path: Path) -> None:
    """Write a block table atomically, refusing anything off-schema.

    Columns must be exactly :data:`BLOCK_COLUMN_DTYPES`, in order and at their
    dtypes (nothing is cast); the metadata must be str -> str and pass the
    reader's checks.
    """
    path = Path(path)
    for key, value in metadata.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise ValueError(f"{path.name}: metadata {key!r}: {value!r} is not str -> str")
    _validate_block_metadata(metadata, path.name)
    version = metadata["schema_version"]
    _validate_block_table(table, path.name, version)
    arrow = pa.Table.from_pandas(table, schema=_block_arrow_schema(version), preserve_index=False)
    _write_atomically(arrow.replace_schema_metadata(dict(metadata)), path)


class BlockDepthFieldWriter:
    """Write a block table chunk by chunk, so memory stays bounded (Decision U).

    The file is the one :func:`write_block_depth_field` writes from the whole
    table: same schema, metadata, row order and values; only the row-group
    layout may differ. The metadata (it holds the gap counts) is known only
    once the last chunk is built, and parquet keeps the Arrow schema metadata
    in the footer written at open time by ``pq.ParquetWriter``
    (``add_key_value_metadata`` does not reach ``schema_arrow.metadata``).
    The chunks are therefore spilled to an LZ4-compressed Arrow IPC file in a
    temporary directory of the system temp folder, and :meth:`close`
    transcodes it batch by batch into the parquet, written atomically.

    Every chunk is validated as :func:`write_block_depth_field` validates a
    whole table, and ``row`` must not decrease across chunks. Use as a context
    manager: leaving the block on an exception removes the spill and writes
    nothing.
    """

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._spill_dir = Path(tempfile.mkdtemp(prefix="contact_depth_field_"))
        self._spill = self._spill_dir / "chunks.arrow"
        self._sink = pa.OSFile(str(self._spill), "wb")
        self._ipc = pa.ipc.new_file(self._sink, _BLOCK_ARROW_SCHEMA,
                                    options=pa.ipc.IpcWriteOptions(compression="lz4"))
        self._last_row = -1
        self.n_rows = 0
        self._open = True

    def write_chunk(self, table: pd.DataFrame) -> None:
        """Append consecutive rows of the block table (columns and dtypes as the whole)."""
        if not self._open:
            raise RuntimeError(f"{self.path.name}: writer already closed")
        _validate_block_table(table, self.path.name)
        rows = table[ROW_COL].to_numpy()
        if len(rows) and int(rows[0]) < self._last_row:
            raise ValueError(f"{self.path.name}: chunk starts at {ROW_COL} {int(rows[0])}, "
                             f"after a chunk that ended at {self._last_row}; "
                             f"'{ROW_COL}' must be sorted across chunks")
        arrow = pa.Table.from_pandas(table, schema=_BLOCK_ARROW_SCHEMA, preserve_index=False)
        self._ipc.write_table(arrow.replace_schema_metadata(None))
        if len(rows):
            self._last_row = int(rows[-1])
        self.n_rows += len(rows)

    def close(self, metadata: Mapping[str, str]) -> None:
        """Write the parquet with ``metadata`` (validated as the whole-table writer does)."""
        if not self._open:
            raise RuntimeError(f"{self.path.name}: writer already closed")
        for key, value in metadata.items():
            if not isinstance(key, str) or not isinstance(value, str):
                raise ValueError(f"{self.path.name}: metadata {key!r}: {value!r} is not str -> str")
        _validate_block_metadata(metadata, self.path.name)
        self._close_spill()
        temp = self.path.with_name(self.path.name + ".partial")
        try:
            schema = _BLOCK_ARROW_SCHEMA.with_metadata(dict(metadata))
            n_read = 0
            with pa.OSFile(str(self._spill), "rb") as source:
                reader = pa.ipc.open_file(source)
                with pq.ParquetWriter(temp, schema, compression="zstd") as writer:
                    # Re-cut the chunks into full row groups, as a whole-table write
                    # would: every group _ROW_GROUP_ROWS rows but the last.
                    pending = pa.Table.from_batches([], schema=_BLOCK_ARROW_SCHEMA)
                    for i in range(reader.num_record_batches):
                        batch = reader.get_batch(i)
                        n_read += batch.num_rows
                        pending = pa.concat_tables([pending, pa.Table.from_batches([batch])])
                        full = (pending.num_rows // _ROW_GROUP_ROWS) * _ROW_GROUP_ROWS
                        if full:
                            writer.write_table(pending.slice(0, full).replace_schema_metadata(
                                dict(metadata)), row_group_size=_ROW_GROUP_ROWS)
                            pending = pending.slice(full)
                    if pending.num_rows or n_read == 0:
                        writer.write_table(pending.replace_schema_metadata(dict(metadata)),
                                           row_group_size=_ROW_GROUP_ROWS)
            if n_read != self.n_rows:
                raise RuntimeError(f"{self.path.name}: read {n_read} spilled rows, "
                                   f"wrote {self.n_rows}")
            os.replace(temp, self.path)
        finally:
            if temp.exists():
                temp.unlink()
            self._remove_spill()

    def abort(self) -> None:
        """Drop everything written so far; nothing reaches ``path``."""
        if self._open:
            self._close_spill()
        self._remove_spill()

    def _close_spill(self) -> None:
        self._open = False
        self._ipc.close()
        self._sink.close()

    def _remove_spill(self) -> None:
        if self._spill_dir.exists():
            shutil.rmtree(self._spill_dir)

    def __enter__(self) -> "BlockDepthFieldWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is not None:
            self.abort()
        elif self._open:
            self.abort()
            raise RuntimeError(f"{self.path.name}: writer left without close(metadata); "
                               "nothing was written")


def read_block_depth_field_metadata(path: Path) -> Dict[str, str]:
    """The validated metadata of a block table, without reading its rows."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"interpolated depth field not found: {path}")
    metadata = _decode_metadata(pq.ParquetFile(path).schema_arrow)
    _validate_block_metadata(metadata, path.name)
    return metadata


def read_block_depth_field(path: Path) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """Read a block table; raise on an unknown schema, version, column or value."""
    path = Path(path)
    metadata = read_block_depth_field_metadata(path)
    table = pq.read_table(path).to_pandas()
    _validate_block_table(table, path.name, metadata["schema_version"])
    return table, metadata


def _row_group_row_ranges(file: "pq.ParquetFile", name: str) -> List[Tuple[int, int]]:
    """``(min row, max row)`` of every row group, from the parquet statistics only.

    Raises if a non-empty group has no min/max statistics on ``row``, or if
    the ranges are not in order (``min`` of a group below ``max`` of the
    previous one): the ranges decide which groups are skipped unread, so they
    must be trustworthy without reading the data.
    """
    column = file.schema_arrow.get_field_index(ROW_COL)
    ranges: List[Tuple[int, int]] = []
    previous_max = -1
    for group in range(file.num_row_groups):
        meta = file.metadata.row_group(group)
        if meta.num_rows == 0:
            ranges.append((previous_max, previous_max))
            continue
        stats = meta.column(column).statistics
        if stats is None or not stats.has_min_max:
            raise ValueError(f"{name}: row group {group} has no min/max statistics on "
                             f"'{ROW_COL}'; row groups cannot be skipped unread")
        low, high = int(stats.min), int(stats.max)
        if low < 0 or low > high or low < previous_max:
            raise ValueError(f"{name}: row group {group} holds rows {low}-{high} after rows up to "
                             f"{previous_max}; '{ROW_COL}' must be non-negative and sorted")
        ranges.append((low, high))
        previous_max = high
    return ranges


def iter_block_row_groups(path: Path, columns: Sequence[str], *,
                          wanted_rows: Optional[np.ndarray] = None,
                          ) -> Iterator[Dict[str, np.ndarray]]:
    """Some columns of a block table, one parquet row group at a time, in file order.

    For readers that cannot hold a whole block (a whole-hand block reaches
    100-150 M rows): only one row group is read at a time
    (``ParquetFile.read_row_group``). The metadata and the Arrow schema are
    validated once, as :func:`read_block_depth_field` does; each group's
    requested columns get that reader's value checks (finite floats,
    non-negative ids), and ``row`` must be non-negative and sorted within and
    across groups.

    Args:
        path: The block table.
        columns: The columns to read, a subset of :data:`BLOCK_COLUMN_DTYPES`
            that includes ``row``.
        wanted_rows: If given (strictly increasing), a row group whose ``row``
            range (min to max, from the parquet statistics) holds none of
            these rows is skipped without being read, and not yielded. The
            statistics must exist and be in order (else it raises). ``None``
            reads every group.

    Yields:
        ``{column: numpy array}`` for each row group read, at the schema dtypes.
    """
    path = Path(path)
    columns = list(columns)
    metadata = read_block_depth_field_metadata(path)
    dtypes = _block_dtypes(metadata["schema_version"])
    unknown = [c for c in columns if c not in dtypes]
    if unknown or ROW_COL not in columns or len(set(columns)) != len(columns):
        raise ValueError(f"columns {columns} must be distinct block columns including "
                         f"'{ROW_COL}' ({list(dtypes)})")
    if wanted_rows is not None:
        wanted_rows = np.asarray(wanted_rows, dtype=np.int64)
        if (np.diff(wanted_rows) <= 0).any():
            raise ValueError("wanted_rows must be strictly increasing")
    arrow_schema = _block_arrow_schema(metadata["schema_version"])
    last_row = -1
    with pq.ParquetFile(path) as file:
        if not file.schema_arrow.remove_metadata().equals(arrow_schema):
            raise ValueError(f"{path.name}: schema {file.schema_arrow.remove_metadata()} is not "
                             f"{arrow_schema}")
        ranges = (_row_group_row_ranges(file, path.name) if wanted_rows is not None else None)
        for group in range(file.num_row_groups):
            if ranges is not None:
                low, high = ranges[group]
                first = int(np.searchsorted(wanted_rows, low))
                if first >= len(wanted_rows) or wanted_rows[first] > high:
                    continue  # no wanted row in this group: not read
            table = file.read_row_group(group, columns=columns)
            arrays = {c: table.column(c).to_numpy() for c in columns}
            del table
            for column, values in arrays.items():
                if values.dtype != dtypes[column]:
                    raise ValueError(f"{path.name}: column '{column}' has dtype {values.dtype}, "
                                     f"expected {dtypes[column]}")
                if values.dtype.kind == "f" and not np.isfinite(values).all():
                    raise ValueError(f"{path.name}: column '{column}' holds a non-finite value")
            if "vertex_id" in arrays and (arrays["vertex_id"] < 0).any():
                raise ValueError(f"{path.name}: negative vertex_id")
            if "touch_id" in arrays and (arrays["touch_id"] < 0).any():
                raise ValueError(f"{path.name}: negative touch_id")
            rows = arrays[ROW_COL]
            if len(rows):
                if int(rows[0]) < 0 or int(rows[0]) < last_row or (np.diff(rows) < 0).any():
                    raise ValueError(f"{path.name}: '{ROW_COL}' must be non-negative and "
                                     f"sorted (row group {group})")
                last_row = int(rows[-1])
            yield arrays


# ----------------------------------------------------------------- session

def _iter_block_batches(path: Path, batch_rows: int, version: str = BLOCK_SCHEMA_VERSION):
    """The rows of a block table as record batches of at most ``batch_rows`` rows.

    Each batch passes the checks :func:`read_block_depth_field` applies to the
    whole table (schema, dtypes, finite values, non-negative ids), and ``row``
    must be sorted across batches as well as within them.
    """
    last_row = -1
    arrow_schema = _block_arrow_schema(version)
    with pq.ParquetFile(path) as file:
        if not file.schema_arrow.remove_metadata().equals(arrow_schema):
            raise ValueError(f"{path.name}: schema {file.schema_arrow.remove_metadata()} is not "
                             f"{arrow_schema}")
        for batch in file.iter_batches(batch_size=batch_rows):
            frame = batch.to_pandas()
            _validate_block_table(frame, path.name, version)
            rows = frame[ROW_COL].to_numpy()
            if len(rows) and int(rows[0]) < last_row:
                raise ValueError(f"{path.name}: '{ROW_COL}' must be non-negative and sorted")
            if len(rows):
                last_row = int(rows[-1])
            yield batch


def write_session_depth_field(
    block_parquets: Sequence[Path],
    block_order_ids: Sequence[str],
    path: Path,
    *,
    batch_rows: int = STREAM_CHUNK_ROWS,
) -> Dict[str, str]:
    """Concatenate block tables into the session table, streaming by record batch.

    Peak memory is bounded by ``batch_rows`` (Decision U), not by a block's
    or the session's size; the output does not depend on it.

    Args:
        block_parquets: The blocks' interpolated depth fields, in block order.
        block_order_ids: The ``NN`` of each block (string), same order.
        path: The session parquet.
        batch_rows: Rows read, checked and written at a time.

    Returns:
        The metadata written.

    Raises:
        ValueError: if the lists are empty or of unequal length, a block id is
            repeated, or the blocks disagree on a carried metadata key (they
            must describe one forearm in one space).
    """
    path = Path(path)
    if isinstance(batch_rows, bool) or not isinstance(batch_rows, int) or batch_rows < 1:
        raise ValueError(f"{path.name}: batch_rows must be a positive integer, got {batch_rows!r}")
    if not block_parquets:
        raise ValueError(f"{path.name}: no block depth field to aggregate")
    if len(block_parquets) != len(block_order_ids):
        raise ValueError(f"{path.name}: {len(block_parquets)} block parquet(s) for "
                         f"{len(block_order_ids)} block id(s)")
    if len(set(block_order_ids)) != len(block_order_ids):
        raise ValueError(f"{path.name}: repeated block_order_id in {list(block_order_ids)}")

    block_meta = [read_block_depth_field_metadata(p) for p in block_parquets]
    carried = {key: block_meta[0][key] for key in CARRIED_KEYS}
    for parquet, meta in zip(block_parquets, block_meta):
        differs = [key for key in CARRIED_KEYS if meta[key] != carried[key]]
        if differs:
            raise ValueError(f"{Path(parquet).name} disagrees with {Path(block_parquets[0]).name} "
                             f"on {differs}; the blocks of a session must share them")
    blocks = [{
        BLOCK_ORDER_ID_COL: block_id,
        SOURCE_BLOCK_FILE_COL: Path(parquet).name,
        "merged_csv": meta["merged_csv"],
        "contact_mode": meta["contact_mode"],
        "gap_counts": json.loads(meta["gap_counts"]),
        "n_rows": int(pq.ParquetFile(parquet).metadata.num_rows),
    } for parquet, block_id, meta in zip(block_parquets, block_order_ids, block_meta)]
    versions = {meta["schema_version"] for meta in block_meta}
    if len(versions) != 1:
        raise ValueError(f"{path.name}: the blocks mix schema versions {sorted(versions)}; run "
                         "project_contact_edges on every block of the session or on none")
    block_version = versions.pop()
    metadata = {**carried, "schema": SESSION_SCHEMA,
                "schema_version": SESSION_VERSION_OF_BLOCK[block_version],
                "produced_by": SESSION_PRODUCED_BY, "blocks": json.dumps(blocks)}
    schema = (_SESSION_ARROW_SCHEMA_V3 if block_version == EDGE_BLOCK_SCHEMA_VERSION
              else _SESSION_ARROW_SCHEMA).with_metadata(metadata)

    temp = path.with_name(path.name + ".partial")
    try:
        with pq.ParquetWriter(temp, schema, compression="zstd") as writer:
            for parquet, block_id, entry in zip(block_parquets, block_order_ids, blocks):
                n = 0
                for batch in _iter_block_batches(Path(parquet), batch_rows, block_version):
                    k = batch.num_rows
                    arrow = pa.Table.from_batches([batch]).replace_schema_metadata(None)
                    repeat = pa.array(np.zeros(k, dtype=np.int32))
                    arrow = arrow.append_column(
                        SOURCE_BLOCK_FILE_COL,
                        pa.array([entry[SOURCE_BLOCK_FILE_COL]], pa.string()).take(repeat))
                    arrow = arrow.append_column(
                        BLOCK_ORDER_ID_COL, pa.array([block_id], pa.string()).take(repeat))
                    writer.write_table(arrow.replace_schema_metadata(metadata))
                    n += k
                if n != entry["n_rows"]:
                    raise RuntimeError(f"{Path(parquet).name}: read {n} rows, footer says {entry['n_rows']}")
        os.replace(temp, path)
    finally:
        if temp.exists():
            temp.unlink()
    return metadata


def read_session_depth_field(path: Path) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """Read a session table; raise on an unknown schema, version, column or value."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"aggregated interpolated depth field not found: {path}")
    arrow = pq.read_table(path)
    metadata = _decode_metadata(arrow.schema)
    _require_keys(metadata, SESSION_REQUIRED_KEYS, path.name)
    _require_value(metadata, "schema", SESSION_SCHEMA, path.name)
    _require_schema_version(metadata["schema_version"], SUPPORTED_SESSION_SCHEMA_VERSIONS,
                            OUTDATED_SESSION_SCHEMA_VERSIONS, path.name)
    if metadata["schema_version"] not in SUPPORTED_SESSION_SCHEMA_VERSIONS:
        raise ValueError(f"{path.name}: schema_version {metadata['schema_version']!r} not in "
                         f"{sorted(SUPPORTED_SESSION_SCHEMA_VERSIONS)}; refusing to decode it on a guess")
    _require_carried_values(metadata, path.name)
    table = arrow.to_pandas()
    edge = metadata["schema_version"] == EDGE_SESSION_SCHEMA_VERSION
    expected_columns = SESSION_COLUMNS_V3 if edge else SESSION_COLUMNS
    if list(table.columns) != list(expected_columns):
        raise ValueError(f"{path.name}: columns {list(table.columns)} are not exactly "
                         f"{list(expected_columns)}")
    dtypes = BLOCK_COLUMN_DTYPES_V4 if edge else BLOCK_COLUMN_DTYPES
    _require_columns(table[list(dtypes)], dtypes, path.name)
    blocks: List[dict] = json.loads(metadata["blocks"])
    known = {b[BLOCK_ORDER_ID_COL] for b in blocks}
    found = set(table[BLOCK_ORDER_ID_COL].unique().tolist())
    if not found <= known:
        raise ValueError(f"{path.name}: block_order_id(s) {sorted(found - known)} are not "
                         "listed in the metadata")
    return table, metadata
