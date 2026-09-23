"""Aggregate a session's fully processed blocks into session-level files.

Last task of the postprocess workflow (``aggregate_session``). Inputs are the
``blocks_contact_interpolated/`` outputs of ``interpolate_contacts_on_forearm``
(Decision N of docs/development/plans/active/contact-interpolation-import.md).
Writes, in ``3_merged/<session>/``:

* ``<session>_semicontrolled_aggregated_session.csv`` - the block CSVs
  concatenated in input order, plus ``source_block_file`` (the block CSV's name)
  and ``block_order_id`` (the ``NN`` of ``block-order-NN``, a string such as
  ``"04"``);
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
from typing import List, Sequence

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
    frames: List[pd.DataFrame] = []
    for path, block_id in zip(input_paths, block_ids):
        try:
            frame = pd.read_csv(path, low_memory=False)
        except Exception as exc:
            raise RuntimeError(f"{session_id}: failed to read block {path}: {exc}") from exc
        frame["source_block_file"] = path.name
        frame["block_order_id"] = block_id
        frames.append(frame)
    merged = pd.concat(frames, ignore_index=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp = output_path.with_name(output_path.name + ".partial")
    try:
        merged.to_csv(temp, index=False)
        os.replace(temp, output_path)
    finally:
        if temp.exists():
            temp.unlink()
    logger.info("Aggregated %d blocks (%d rows) into %s", len(frames), len(merged),
                output_path.name)

    write_session_depth_field(input_parquets, block_ids, Path(aggregated_parquet_path))
    logger.info("Aggregated %d interpolated depth fields into %s", len(input_parquets),
                Path(aggregated_parquet_path).name)

    # copyfile, not copy2: copy2 keeps the source mtime, older than the block
    # inputs, which would make should_process_task see the copy as stale forever.
    shutil.copyfile(forearm_ply_path, forearm_ply_dest)
    logger.info("Copied forearm PLY to %s", forearm_ply_dest.name)
    return output_path
