"""Shift the camera-derived columns of one block against its nerve columns.

Pure table operations plus the block-level file transform. A shift of ``k``
milliseconds is ``k`` rows of the 1 kHz block: row ``r`` of a camera column
takes the value of row ``r - k`` of the input, rows with no source become
missing, and the nerve columns are untouched. A shift of 0 copies the input
files byte for byte.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from postprocessing.contact_interpolation.interpolated_depth_field_io import (
    read_block_depth_field,
    write_block_depth_field,
)

from .column_classification import SIDE_CAMERA, ColumnRules, classify_columns

TIME_COLUMN = "time_nerve"
PROVENANCE_KEY = "manual_alignment_shift_ms"   # footer metadata of a shifted depth field
DEPTH_FIELD_ROW_COLUMN = "row"
DEPTH_FIELD_TIME_COLUMN = "time_nerve"


def shift_camera_columns(frame: pd.DataFrame, shift_rows: int, rules: ColumnRules) -> pd.DataFrame:
    """A copy of ``frame`` with its camera columns moved ``shift_rows`` rows later."""
    sides = classify_columns(list(frame.columns), rules)
    if shift_rows == 0:
        return frame.copy()
    shifted = frame.copy()
    camera = sides[SIDE_CAMERA]
    if camera:
        # DataFrame.shift fills with missing values; int and bool columns become float / object.
        shifted[camera] = frame[camera].shift(periods=int(shift_rows))
    return shifted


def shift_depth_field(depth_field: pd.DataFrame, shift_rows: int, nerve_time: np.ndarray) -> pd.DataFrame:
    """The interpolated depth field of a shifted block.

    Each record belongs to a CSV row (``row``); it follows the camera signals,
    so its row moves by ``shift_rows`` and its nerve time is re-read from the
    unchanged nerve clock. Records that leave the block are dropped.
    """
    if shift_rows == 0:
        return depth_field.copy()
    new_rows = depth_field[DEPTH_FIELD_ROW_COLUMN].to_numpy(np.int64) + int(shift_rows)
    keep = (new_rows >= 0) & (new_rows < len(nerve_time))
    out = depth_field.loc[keep].copy()
    out[DEPTH_FIELD_ROW_COLUMN] = new_rows[keep].astype(depth_field[DEPTH_FIELD_ROW_COLUMN].dtype)
    out[DEPTH_FIELD_TIME_COLUMN] = nerve_time[new_rows[keep]]
    return out.reset_index(drop=True)


def align_block_files(csv_in: Path, parquet_in: Path, csv_out: Path, parquet_out: Path,
                      shift_ms: int, rules: ColumnRules, *, rows_per_ms: int) -> None:
    """Write the aligned block CSV and depth field.

    ``rows_per_ms`` is the block's row rate (1 for the 1 kHz blocks), kept as an
    argument so the unit is stated by the caller's configuration.
    """
    csv_out.parent.mkdir(parents=True, exist_ok=True)
    # Classify the header first so an unknown column fails even for a shift of 0.
    classify_columns(list(pd.read_csv(csv_in, nrows=0).columns), rules)
    if shift_ms == 0:
        shutil.copyfile(csv_in, csv_out)
        shutil.copyfile(parquet_in, parquet_out)
        return
    shift_rows = int(shift_ms) * int(rows_per_ms)
    frame = pd.read_csv(csv_in, low_memory=False)
    shifted = shift_camera_columns(frame, shift_rows, rules)
    shifted.to_csv(csv_out, index=False)
    # The depth field carries its schema metadata in the parquet footer; the
    # block-table reader/writer keep and validate it, a plain pandas round trip drops it.
    depth_field, metadata = read_block_depth_field(parquet_in)
    shifted_field = shift_depth_field(depth_field, shift_rows, frame[TIME_COLUMN].to_numpy(float))
    write_block_depth_field(shifted_field, {**metadata, PROVENANCE_KEY: str(int(shift_ms))}, parquet_out)
