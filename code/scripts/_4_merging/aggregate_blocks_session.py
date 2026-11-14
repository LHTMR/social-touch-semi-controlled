"""Aggregate a session's fully processed blocks into session-level files.

Last task of the postprocess workflow (``aggregate_session``). Inputs are the
``blocks_contact_interpolated/`` outputs of ``interpolate_contacts_on_forearm``
(Decision N of docs/development/plans/active/contact-interpolation-import.md).
Writes, in ``3_merged/<session>/``:

* ``<session>_semicontrolled_aggregated_session.csv`` - the block CSVs
  concatenated in input order, plus ``source_block_file`` (the block CSV's name)
  and ``block_order_id`` (the ``NN`` of ``block-order-NN``, a string such as
  ``"04"``), written one block at a time (:func:`write_aggregated_csv`);
* ``<session>_semicontrolled_aggregated_contact_depth_field_interpolated.parquet``
  - the blocks' interpolated depth fields concatenated the same way, ``row``
  kept per block (``interpolated_depth_field_io.write_session_depth_field``);
* ``<session>_forearm.ply`` - a byte copy of the session's forearm PLY.

Every input is required: no block list, an unreadable block, a file name
without ``block-order-NN`` or a missing PLY raises.
"""
import logging
import os
import re
import shutil
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from postprocessing.contact_interpolation.interpolated_depth_field_io import (
    write_session_depth_field,
)
from utils.should_process_task import should_process_task, clean_task_outputs

logger = logging.getLogger(__name__)

BLOCK_ORDER = re.compile(r"block-order-(\d+)")
AGGREGATED_CSV_SUFFIX = "_semicontrolled_aggregated_session.csv"


def block_order_id(path: Path) -> str:
    """The ``NN`` of ``block-order-NN`` in a file name; raise if absent."""
    found = BLOCK_ORDER.search(Path(path).name)
    if found is None:
        raise ValueError(f"{Path(path).name}: no 'block-order-NN' in the file name, so its "
                         "block_order_id cannot be set")
    return found.group(1)


def _read_block(path: Path, block_id: str, session_id: str) -> pd.DataFrame:
    """One block CSV plus ``source_block_file`` and ``block_order_id``."""
    try:
        frame = pd.read_csv(path, low_memory=False)
    except Exception as exc:
        raise RuntimeError(f"{session_id}: failed to read block {path}: {exc}") from exc
    frame["source_block_file"] = path.name
    frame["block_order_id"] = block_id
    return frame


def _dtype_proxy(frame: pd.DataFrame) -> pd.DataFrame:
    """A few rows of ``frame`` that ``pd.concat`` types exactly as the whole frame.

    ``pd.concat`` chooses each column's dtype from the blocks' dtypes, and
    ignores a block whose column is empty or all-NA (pandas 2.x). Row 0 plus
    the first non-NA row of every column keep, per column, the dtype, whether
    the block is empty and whether the column is all-NA.
    """
    if frame.empty:
        return frame.iloc[:0]
    notna = frame.notna().to_numpy()
    firsts = notna.argmax(axis=0)[notna.any(axis=0)]
    return frame.iloc[np.unique(np.r_[0, firsts])]


def write_aggregated_csv(input_paths: Sequence[Path], block_ids: Sequence[str],
                         output_path: Path, session_id: str) -> int:
    """Write the session CSV one block at a time (Decision U); return its row count.

    The file is byte-identical to ``pd.concat(blocks, ignore_index=True)
    .to_csv(output_path, index=False)``, without holding the session in
    memory: a first pass reads each block only to learn the column set and the
    dtypes ``pd.concat`` would give (:func:`_dtype_proxy`); the second pass
    re-reads each block, aligns it to those columns and dtypes and appends it.
    Written atomically.
    """
    proxies = [_dtype_proxy(_read_block(path, block_id, session_id))
               for path, block_id in zip(input_paths, block_ids)]
    template = pd.concat(proxies, ignore_index=True)
    columns, dtypes = template.columns, template.dtypes.to_dict()
    del proxies, template

    n_rows = 0
    temp = output_path.with_name(output_path.name + ".partial")
    try:
        for i, (path, block_id) in enumerate(zip(input_paths, block_ids)):
            frame = _read_block(path, block_id, session_id).reindex(columns=columns)
            frame = frame.astype(dtypes)
            frame.to_csv(temp, index=False, mode="w" if i == 0 else "a", header=i == 0)
            n_rows += len(frame)
            del frame
        os.replace(temp, output_path)
    finally:
        if temp.exists():
            temp.unlink()
    return n_rows


def aggregate_session_blocks(
    input_paths: Sequence[Path],
    output_path: Path,
    *,
    input_parquets: Sequence[Path],
    aggregated_parquet_path: Path,
    forearm_ply_path: Path,
    force_processing: bool = False,
) -> Path:
    """Aggregate the block CSVs and interpolated depth fields of one session.

    Args:
        input_paths: The block CSVs, in block order.
        output_path: ``<session>_semicontrolled_aggregated_session.csv``.
        input_parquets: Each block's interpolated depth field, index-aligned
            with ``input_paths``.
        aggregated_parquet_path: The session parquet.
        forearm_ply_path: The session's forearm PLY, copied beside the CSV.
        force_processing: Rewrite even when the outputs are up to date.

    Returns:
        ``output_path``.

    Raises:
        ValueError: on an empty or mismatched input list, a repeated block, a
            file name without ``block-order-NN``, or an output name that does
            not carry the session id.
        FileNotFoundError: if the forearm PLY (or any input) is missing.
        RuntimeError: if a block CSV cannot be read.
    """
    input_paths = [Path(p) for p in input_paths]
    input_parquets = [Path(p) for p in input_parquets]
    output_path = Path(output_path)
    if not input_paths:
        raise ValueError(f"{output_path.name}: no block CSV to aggregate")
    if len(input_parquets) != len(input_paths):
        raise ValueError(f"{output_path.name}: {len(input_parquets)} interpolated depth field(s) "
                         f"for {len(input_paths)} block CSV(s); they are matched by position")
    block_ids = [block_order_id(p) for p in input_paths]
    parquet_ids = [block_order_id(p) for p in input_parquets]
    if parquet_ids != block_ids:
        raise ValueError(f"{output_path.name}: block CSVs {block_ids} and depth fields "
                         f"{parquet_ids} are not in the same block order")
    if len(set(block_ids)) != len(block_ids):
        raise ValueError(f"{output_path.name}: repeated block_order_id in {block_ids}")
    if forearm_ply_path is None or not Path(forearm_ply_path).exists():
        raise FileNotFoundError(f"{output_path.name}: forearm PLY not found: {forearm_ply_path}")
    forearm_ply_path = Path(forearm_ply_path)
    if not output_path.name.endswith(AGGREGATED_CSV_SUFFIX):
        raise ValueError(f"{output_path.name}: expected '<session>{AGGREGATED_CSV_SUFFIX}'")
    session_id = output_path.name[: -len(AGGREGATED_CSV_SUFFIX)]
    forearm_ply_dest = output_path.parent / f"{session_id}_forearm.ply"
    outputs = [output_path, Path(aggregated_parquet_path), forearm_ply_dest]

    if not should_process_task(
        input_paths=input_paths + input_parquets + [forearm_ply_path],
        output_paths=outputs,
        force=force_processing,
    ):
        logger.info("%s: aggregated outputs up to date", session_id)
        return output_path
    clean_task_outputs(outputs)

    logger.info("Aggregating %d blocks into %s", len(input_paths), output_path.name)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    n_rows = write_aggregated_csv(input_paths, block_ids, output_path, session_id)
    logger.info("Aggregated %d blocks (%d rows) into %s", len(input_paths), n_rows,
                output_path.name)

    write_session_depth_field(input_parquets, block_ids, Path(aggregated_parquet_path))
    logger.info("Aggregated %d interpolated depth fields into %s", len(input_parquets),
                Path(aggregated_parquet_path).name)

    # copyfile, not copy2: copy2 keeps the source mtime, older than the block
    # inputs, which would make should_process_task see the copy as stale forever.
    shutil.copyfile(forearm_ply_path, forearm_ply_dest)
    logger.info("Copied forearm PLY to %s", forearm_ply_dest.name)
    return output_path
