"""Postprocessing step 6: interpolate the contact points along the forearm surface.

Between ``center_on_receptive_field`` and ``aggregate_session`` (Decision L of
docs/development/plans/active/contact-interpolation-import.md). Kinect runs at
30 Hz and the merged CSVs at the 1 kHz neural rate, so ~33 rows follow each
Kinect anchor with no contact data. This stage fills the interpolable gaps with
Haonan's geodesic morph (``postprocessing.contact_interpolation``) and records
the result without touching what was measured:

* ``blocks_contact_interpolated/<block>_merged_data_pca-xyz.csv`` - the input
  CSV, byte for byte, plus seven columns: ``contact_points_is_interpolated``,
  ``in_valid_touch`` (the validated touch of each row, 0 = none; Decision 54)
  and the 1 kHz contact features ``contact_area_1khz``, ``contact_depth_1khz``,
  ``contact_location_{x,y,z}_1khz`` (the 30 Hz values on the anchors, linear
  between them on the filled rows, NaN elsewhere; plan contact-features-1khz).
  ``contact_points`` and the 30 Hz columns are never overwritten;
* ``<block>_contact_depth_field_pca-xyz.parquet`` - the measured sidecar, a
  byte copy, so ``depth_field_path_for_csv`` pairs it with the CSV as before;
* ``<block>_contact_depth_field_interpolated_pca-xyz.parquet`` - measured and
  filled contacts, long form, with depth and ``touch_id`` (schema
  ``contact_depth_field_interpolated`` v3);
* ``<block>_interpolation_report.json``.

Inputs: ``blocks_rf_centered/`` (CSV + sidecar per block) and
``forearm_rf_centered/<session>_forearm.ply``. No forearm folder is written.

The option ``touch_scope`` (required) decides which gaps may be filled:
``within_touch`` only between two Kinect frames of the same validated touch,
``any`` regardless of the touch labels (Decision 54).

Idempotency is per block and by modification time only
(``should_process_task``): a change of an interpolation option or of the code
is not seen, so set ``force_processing: true`` on this task to recompute. A
block reported up to date whose output CSV lacks the 1 kHz feature columns
(written by an earlier version of the stage) raises instead of being skipped.
"""
from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import List, Mapping, Optional, Sequence, Tuple

from postprocessing.contact_interpolation import (
    InterpolationParams,
    build_surface_model,
    load_forearm_vertices,
)
from postprocessing.contact_interpolation.pipeline_stage import (
    FEATURE_1KHZ_COLUMNS,
    BlockStageOutputs,
    csv_header_columns,
    interpolate_block_on_forearm,
)
from postprocessing.depth_field_stage_io import (
    depth_field_path_for_csv,
    interpolated_depth_field_path_for_csv,
)
from utils.should_process_task import clean_task_outputs, should_process_task

logger = logging.getLogger(__name__)

TASK_NAME = "interpolate_contacts_on_forearm"
BLOCK_ORDER = re.compile(r"block-order-(\d+)")


def interpolation_report_path(output_csv: Path) -> Path:
    return output_csv.with_name(f"{output_csv.stem}_interpolation_report.json")


def block_stage_outputs(input_csv: Path, input_parquet: Path, output_dir: Path) -> BlockStageOutputs:
    """The four outputs of one block in ``output_dir``."""
    out_csv = output_dir / input_csv.name
    return BlockStageOutputs(
        csv=out_csv,
        depth_field=output_dir / input_parquet.name,
        interpolated_depth_field=interpolated_depth_field_path_for_csv(out_csv),
        report=interpolation_report_path(out_csv),
    )


def require_current_stage_csv(output_csv: Path, source: str) -> None:
    """Raise if an up-to-date output CSV predates the 1 kHz contact feature columns.

    ``should_process_task`` compares modification times only, so outputs of
    an earlier version of the stage look up to date; skipping them would
    silently leave the session without the columns.
    """
    header = csv_header_columns(output_csv)
    missing = [name for name in FEATURE_1KHZ_COLUMNS if name not in header]
    if missing:
        raise RuntimeError(
            f"{source}: {output_csv.name} is up to date by file times but was produced before "
            f"the 1 kHz contact feature columns ({', '.join(missing)} missing); set "
            f"force_processing: true on {TASK_NAME} to recompute it"
        )


def interpolate_contacts_on_forearm(
    input_files: Sequence[Path],
    forearm_ply_path: Path,
    output_dir: Path,
    *,
    session_id: str,
    interpolation_options: Mapping,
    input_parquets: Optional[Sequence[Path]] = None,
    force_processing: bool,
) -> Tuple[List[Path], List[Path]]:
    """Run the stage over one session's blocks.

    Args:
        input_files: ``blocks_rf_centered/`` CSVs.
        forearm_ply_path: ``forearm_rf_centered/<session>_forearm.ply``.
        output_dir: ``blocks_contact_interpolated/``.
        session_id: Names the session in messages and reports.
        interpolation_options: The task's DAG options without
            ``force_processing``; exactly the fields of ``InterpolationParams``.
        input_parquets: Each block's sidecar, index-aligned with
            ``input_files``; ``None`` derives them from the CSV names.
        force_processing: Recompute every block.

    Returns:
        ``(csvs, interpolated_depth_fields)`` in ``output_dir``, in input order.

    Raises:
        ValueError: on no input, a length mismatch, a file name without
            ``block-order-NN``, or an invalid option.
        FileNotFoundError: if a CSV, a sidecar or the forearm PLY is missing.
        RuntimeError: if a block is up to date but its output CSV lacks the
            1 kHz contact feature columns (:func:`require_current_stage_csv`).
    """
    params = InterpolationParams.from_options(interpolation_options, f"tasks.{TASK_NAME}.options")
    if not isinstance(force_processing, bool):
        raise TypeError(f"tasks.{TASK_NAME}.options.force_processing must be a bool, "
                        f"got {force_processing!r}")
    input_files = [Path(p) for p in input_files]
    if not input_files:
        raise ValueError(f"{session_id}: {TASK_NAME} received no block CSV")
    if input_parquets is None:
        input_parquets = [depth_field_path_for_csv(p) for p in input_files]
    input_parquets = [Path(p) for p in input_parquets]
    if len(input_parquets) != len(input_files):
        raise ValueError(f"{session_id}: {len(input_parquets)} depth field sidecar(s) for "
                         f"{len(input_files)} block CSV(s); they are matched by position")
    forearm_ply_path = Path(forearm_ply_path)
    missing = [p for p in [*input_files, *input_parquets, forearm_ply_path] if not p.exists()]
    if missing:
        raise FileNotFoundError(f"{session_id}: {TASK_NAME} input(s) missing: "
                                + ", ".join(str(p) for p in missing))

    output_dir.mkdir(parents=True, exist_ok=True)
    surface = None
    out_csvs: List[Path] = []
    out_parquets: List[Path] = []
    for csv, parquet in zip(input_files, input_parquets):
        found = BLOCK_ORDER.search(csv.name)
        if found is None:
            raise ValueError(f"{csv.name}: no 'block-order-NN' in the file name")
        block = f"block-order-{found.group(1)}"
        outputs = block_stage_outputs(csv, parquet, output_dir)
        out_csvs.append(outputs.csv)
        out_parquets.append(outputs.interpolated_depth_field)
        if not should_process_task(input_paths=[csv, parquet, forearm_ply_path],
                                   output_paths=outputs.as_list(), force=force_processing):
            require_current_stage_csv(outputs.csv, f"{session_id} {block}")
            logger.info("%s %s: contact interpolation up to date", session_id, block)
            continue
        clean_task_outputs(outputs.as_list())
        if surface is None:  # built once per session, only when a block needs it
            surface = build_surface_model(load_forearm_vertices(forearm_ply_path),
                                          k=params.k_neighbours,
                                          max_cached_sources=params.geodesic_cache_sources)
        interpolate_block_on_forearm(csv, parquet, forearm_ply_path, surface, params, outputs,
                                     session=session_id, block=block)
    return out_csvs, out_parquets
