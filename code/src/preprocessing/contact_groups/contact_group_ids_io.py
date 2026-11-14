"""Writer and reader of ``<stem>_contact_group_ids.parquet``.

Schema ``contact_group_ids`` version ``1``, one row per contact point::

    frame_index       int32  Kinect frame, as in the source CSV
    point_index       int32  0-based position in that frame's contact_points cell
    contact_group_id  int32  0-based group number, unique only within the frame

Rows are sorted by ``(frame_index, point_index)``. A frame with no contact has
no rows. The join is ``(block, frame_index, point_index)`` against the source
CSV's cell, valid only while that CSV's SHA-256 equals ``source_sha256``.

Writes are atomic. The reader raises on an unknown schema, version, column,
dtype or metadata value. This module knows parquet and the schema; it must not
know clustering, sessions, folders or the DAG.
"""
from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path
from typing import Dict, Mapping, Tuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

SCHEMA_NAME = "contact_group_ids"
SCHEMA_VERSION = "1"
PRODUCED_BY = "label_contact_groups"
OUTPUT_SUFFIX = "_contact_group_ids.parquet"

COLUMN_DTYPES: Dict[str, np.dtype] = {
    "frame_index": np.dtype("int32"),
    "point_index": np.dtype("int32"),
    "contact_group_id": np.dtype("int32"),
}
_ARROW_SCHEMA = pa.schema([(name, pa.int32()) for name in COLUMN_DTYPES])

REQUIRED_METADATA = (
    "schema",
    "schema_version",
    "produced_by",
    "source_csv",
    "source_sha256",
    "cluster_eps_mm",
    "min_cluster_size",
    "code_commit",
)
_SHA256 = re.compile(r"[0-9a-f]{64}")
_GIT_COMMIT = re.compile(r"[0-9a-f]{40}")


def build_metadata(
    *,
    source_csv: str,
    source_sha256: str,
    cluster_eps_mm: float,
    min_cluster_size: int,
    code_commit: str,
) -> Dict[str, str]:
    """The file's required metadata, validated."""
    metadata = {
        "schema": SCHEMA_NAME,
        "schema_version": SCHEMA_VERSION,
        "produced_by": PRODUCED_BY,
        "source_csv": source_csv,
        "source_sha256": source_sha256,
        "cluster_eps_mm": repr(float(cluster_eps_mm)),
        "min_cluster_size": str(int(min_cluster_size)),
        "code_commit": code_commit,
    }
    _validate_metadata(metadata, "build_metadata")
    return metadata


def _validate_metadata(metadata: Mapping[str, str], source: str) -> None:
    missing = [key for key in REQUIRED_METADATA if key not in metadata]
    if missing:
        raise ValueError(f"{source}: metadata lacks {missing}. Keys found: {sorted(metadata)}")
    if metadata["schema"] != SCHEMA_NAME:
        raise ValueError(f"{source}: unknown schema {metadata['schema']!r}")
    if metadata["schema_version"] != SCHEMA_VERSION:
        raise ValueError(
            f"{source}: unknown schema_version {metadata['schema_version']!r}, "
            f"this reader knows {SCHEMA_VERSION!r}"
        )
    if metadata["produced_by"] != PRODUCED_BY:
        raise ValueError(f"{source}: unknown produced_by {metadata['produced_by']!r}")
    if not metadata["source_csv"]:
        raise ValueError(f"{source}: empty source_csv")
    if not _SHA256.fullmatch(metadata["source_sha256"]):
        raise ValueError(f"{source}: bad source_sha256 {metadata['source_sha256']!r}")
    if not _GIT_COMMIT.fullmatch(metadata["code_commit"]):
        raise ValueError(f"{source}: bad code_commit {metadata['code_commit']!r}")
    if not float(metadata["cluster_eps_mm"]) > 0:
        raise ValueError(f"{source}: bad cluster_eps_mm {metadata['cluster_eps_mm']!r}")
    if not int(metadata["min_cluster_size"]) >= 1:
        raise ValueError(f"{source}: bad min_cluster_size {metadata['min_cluster_size']!r}")


def _validate_table(table: pd.DataFrame, source: str) -> None:
    if list(table.columns) != list(COLUMN_DTYPES):
        raise ValueError(f"{source}: columns {list(table.columns)}, expected {list(COLUMN_DTYPES)}")
    for name, dtype in COLUMN_DTYPES.items():
        if table[name].dtype != dtype:
            raise ValueError(f"{source}: column {name} is {table[name].dtype}, expected {dtype}")
    if table.empty:
        return

    frames = table["frame_index"].to_numpy()
    points = table["point_index"].to_numpy()
    groups = table["contact_group_id"].to_numpy()
    if frames.min() < 0 or groups.min() < 0:
        raise ValueError(f"{source}: negative frame_index or contact_group_id")
    if np.any(np.diff(frames) < 0):
        raise ValueError(f"{source}: frame_index is not sorted")

    # Row offset of each frame's first row, then each row's distance from it.
    frame_starts = np.flatnonzero(np.r_[True, frames[1:] != frames[:-1]])
    frame_sizes = np.diff(np.r_[frame_starts, len(frames)])
    expected_points = np.arange(len(frames)) - np.repeat(frame_starts, frame_sizes)
    if not np.array_equal(points, expected_points):
        raise ValueError(
            f"{source}: point_index must be contiguous from 0 within each frame, "
            "which also rules out duplicate (frame_index, point_index)"
        )

    per_frame = pd.DataFrame({"frame": frames, "group": groups}).groupby("frame")["group"]
    if not (per_frame.max() + 1 == per_frame.nunique()).all():
        raise ValueError(f"{source}: contact_group_id is not contiguous 0..k-1 within a frame")


def write_contact_group_ids(table: pd.DataFrame, metadata: Mapping[str, str], path: Path) -> None:
    """Write atomically: temporary file in the same folder, then ``os.replace``."""
    path = Path(path)
    _validate_table(table, str(path))
    _validate_metadata(metadata, str(path))
    arrow = pa.Table.from_pandas(table, schema=_ARROW_SCHEMA, preserve_index=False).replace_schema_metadata(
        {key.encode(): value.encode() for key, value in metadata.items()}
    )
    descriptor, temp_name = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    os.close(descriptor)
    try:
        pq.write_table(arrow, temp_name, compression="zstd")
        os.replace(temp_name, path)
    except BaseException:
        if os.path.exists(temp_name):
            os.unlink(temp_name)
        raise


def read_contact_group_ids(path: Path) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """The table and metadata, or ``ValueError`` if anything is not as written."""
    path = Path(path)
    arrow = pq.read_table(path)
    raw = arrow.schema.metadata
    if raw is None:
        raise ValueError(f"{path}: no metadata")
    metadata = {key.decode(): value.decode() for key, value in raw.items()}
    _validate_metadata(metadata, str(path))
    table = arrow.to_pandas()
    _validate_table(table, str(path))
    return table, metadata
