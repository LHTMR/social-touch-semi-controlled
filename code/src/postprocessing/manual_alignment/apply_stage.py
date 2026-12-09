"""Apply stage: write the manually aligned blocks.

Reads each block's ``review_completed`` alignment decision and writes, under
``output_dir``, the block CSV and interpolated depth field with the camera
columns shifted by the decided number of 1 kHz rows against the unchanged nerve
columns (:mod:`.shift_block`). A block with shift 0 is a byte copy.

The stage refuses to run when any block is not ``review_completed``: nothing is
written and the error lists every unreviewed block. There is no option to treat
a missing decision as shift 0.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Sequence

from utils.should_process_task import clean_task_outputs, should_process_task

from .alignment_decision import (
    AlignmentLimits,
    block_label_of,
    decision_path,
    require_all_reviewed,
)
from .column_classification import ColumnRules
from .shift_block import align_block_files

logger = logging.getLogger(__name__)


def apply_manual_alignment(
    input_files: Sequence[Path],
    input_parquets: Sequence[Path],
    output_dir: Path,
    decisions_dir: Path,
    *,
    limits: AlignmentLimits,
    rules: ColumnRules,
    rows_per_ms: int,
    force_processing: bool = False,
) -> tuple[list[Path], list[Path]]:
    """Return ``(aligned_csvs, aligned_depth_fields)``, named like their inputs."""
    input_files = [Path(p) for p in input_files]
    input_parquets = [Path(p) for p in input_parquets]
    if not input_files:
        raise ValueError("apply_manual_alignment: no block CSV")
    if len(input_parquets) != len(input_files):
        raise ValueError(f"apply_manual_alignment: {len(input_parquets)} depth field(s) for "
                         f"{len(input_files)} block CSV(s); they are matched by position")
    output_dir, decisions_dir = Path(output_dir), Path(decisions_dir)

    blocks = [block_label_of(p) for p in input_files]
    decisions = require_all_reviewed(decisions_dir, blocks, limits)

    out_csvs = [output_dir / p.name for p in input_files]
    out_parquets = [output_dir / p.name for p in input_parquets]
    inputs = input_files + input_parquets + [decision_path(decisions_dir, b) for b in blocks]
    if not should_process_task(input_paths=inputs, output_paths=out_csvs + out_parquets,
                               force=force_processing):
        logger.info("Manual alignment up-to-date in %s. Skipping.", output_dir)
        return out_csvs, out_parquets
    clean_task_outputs(out_csvs + out_parquets)

    for block, csv_in, pq_in, csv_out, pq_out in zip(blocks, input_files, input_parquets,
                                                    out_csvs, out_parquets):
        shift_ms = decisions[block].shift_ms
        align_block_files(csv_in, pq_in, csv_out, pq_out, shift_ms, rules, rows_per_ms=rows_per_ms)
        logger.info("%s: camera columns shifted by %+d ms", block, shift_ms)
    return out_csvs, out_parquets
