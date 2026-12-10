import argparse
import os
import logging
from pathlib import Path
from datetime import datetime
import shutil
import time
import traceback
from multiprocessing import Queue, freeze_support
from typing import List, Dict, Tuple, Any, Optional
from collections import defaultdict

import pandas as pd
import numpy as np
import open3d as o3d
# sklearn is assumed to be present in the Anaconda environment
from sklearn.decomposition import PCA

# Setup a basic logger
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Mocking utils for template completeness - Replace with actual imports
from utils import path_tools
from utils import (
    DagConfigHandler,
    PipelineMonitor,
    TaskExecutor
)
from utils.pipeline.session_config_resolver import resolve_session_configs
from utils.should_process_task import should_process_task, clean_task_outputs
from primary_processing import (
    KinectConfigFileHandler,
    KinectConfig,
)


from _5_postprocessing import (
    EPSILON_SOURCE_DAG_CONFIG,
    EPSILON_SOURCE_INTERACTIVE_MONITOR,
    fetch_forearm_of_reference,
    apply_icp_registration,
    calibrate_pca_xyz,
    depth_field_path_for_csv,
    project_contacts_onto_forearm,
    center_on_receptive_field,
    interpolate_contacts_on_forearm,
    project_contact_edges,
    deduplicate_forearm_ply,
    deduplicate_contact_depth_field,
    deduplicate_contact_points_csv,
    forearm_dedup_metadata_path,
    monitor_deduplicate_xy_interactive,
    write_forearm_dedup_metadata,
)
from _4_merging.aggregate_blocks_session import aggregate_session_blocks
from postprocessing.manual_alignment.alignment_decision import AlignmentLimits
from postprocessing.manual_alignment.apply_stage import apply_manual_alignment
from postprocessing.manual_alignment.column_classification import ColumnRules
from _4_merging.block_selection import block_label, split_blocks

# --- Post-Processing Sub-Flows ---

def fetch_forearm_of_reference_flow(
    session_configs: List[KinectConfig],
    output_dir: Path,
    force_processing: bool = False,
) -> Path:
    """Fetch and stage the session forearm PLY into forearm_source/."""
    print(f"[{output_dir.name}] Fetching forearm-of-reference PLY...")
    return fetch_forearm_of_reference(
        session_configs, output_dir,
        force_processing=force_processing,
    )


def apply_icp_registration_flow(
    input_files: List[Path],
    session_configs: List[KinectConfig],
    output_dir: Path,
    force_processing: bool = False,
    *,
    input_parquets: Optional[List[Path]] = None,
) -> Tuple[List[Path], List[Path]]:
    """Apply ICP registration to merged CSVs and their contact depth fields.

    ``input_parquets`` is the ``blocks_filtered/`` depth field sidecar of each
    block, index-aligned with *input_files*.  It is threaded explicitly rather
    than left to the stage's own derivation so that the workflow's dataflow is
    visible in one place; ``None`` means "derive from the CSV paths", which is
    the same set of paths.

    Returns ``(registered_csvs, registered_depth_fields)``.  The stage's
    ``outputs`` list binds positionally, so the CSVs stay in first position and
    ``registered_files`` keeps its meaning.
    """
    print(f"[{output_dir.name}] Applying ICP registration to {len(input_files)} files...")
    return apply_icp_registration(
        input_files, session_configs, output_dir,
        input_parquets=input_parquets,
        force_processing=force_processing,
    )

def calibrate_pca_xyz_flow(
    input_files: List[Path],
    output_dir: Path,
    forearm_ply_path: Path,
    forearm_output_dir: Path,
    force_processing: bool = False,
    *,
    input_parquets: Optional[List[Path]] = None,
) -> Tuple[List[Path], Path, Path, List[Path]]:
    """Apply PCA calibration to block CSVs, the forearm PLY and the depth fields.

    Returns ``(pca_csvs, output_dir, pca_forearm, pca_depth_fields)``.  The
    stage's ``outputs`` list binds positionally, so the first three slots keep
    their meaning and the fourth carries the sidecars.
    """
    print(f"[{output_dir.name}] Calibrating PCA XYZ reference on {len(input_files)} files...")
    return calibrate_pca_xyz(
        input_files, output_dir, forearm_ply_path, forearm_output_dir,
        input_parquets=input_parquets,
        monitor=False,
        monitor_segment=False,
        force_processing=force_processing,
    )


def deduplicate_xy_flow(
    input_files: List[Path],
    forearm_ply_path: Path,
    output_dir: Path,
    forearm_output_dir: Path,
    force_processing: bool = False,
    *,
    monitor: bool,
    epsilon: float,
    input_parquets: Optional[List[Path]] = None,
) -> Tuple[List[Path], Optional[Path], List[Path]]:
    """Deduplicate the unified forearm PLY and contact points in registered CSVs.

    ``monitor`` and ``epsilon`` are deliberately required keyword arguments with
    no defaults. Every vertex index into the deduplicated forearm PLY is defined
    relative to the epsilon that produced it, so a default here would let the
    dedup radius — and with it the whole vertex numbering — change silently when
    the DAG config key is dropped. Both are supplied by the
    ``deduplicate_xy.options`` block of the postprocess DAG config.

    Each block's contact depth field sidecar is reduced here too, and it must be
    reduced **in this function**: under ``monitor: true`` the effective epsilon
    is chosen interactively below and exists in no config file, so the only way
    to guarantee the sidecar and the CSV were collapsed by the same clustering
    is to hand the sidecar the mapping the CSV run just returned.

    ``input_parquets`` is each block's registered sidecar, index-aligned with
    *input_files*.  ``None`` means "derive from the CSV paths" — the sidecar
    sits beside its CSV — which is the same set of paths the caller resolves.

    Returns:
        ``(deduped_csvs, deduped_forearm_ply, deduped_depth_fields)``. The
        stage's ``outputs`` list binds positionally, so the first two slots keep
        their existing meaning and the third carries the sidecars.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    forearm_output_dir.mkdir(parents=True, exist_ok=True)

    if not isinstance(monitor, bool):
        raise TypeError(
            f"deduplicate_xy 'monitor' option must be a bool, got {type(monitor).__name__} "
            f"({monitor!r}). Check the postprocess DAG config."
        )

    epsilon = float(epsilon)
    if not np.isfinite(epsilon) or epsilon <= 0.0:
        raise ValueError(
            f"deduplicate_xy 'epsilon' option must be a positive finite value, got {epsilon!r}. "
            f"Check the postprocess DAG config."
        )

    # The sidecar sits beside its CSV; every stage writes its CSV under the
    # input's own name, so the registered parquet is named from the registered
    # CSV. Absence is an error, not a skip: the depth field is a hard input of
    # postprocessing and a missing block would leave a gap nothing notices.
    if input_parquets is None:
        input_parquets = [depth_field_path_for_csv(f) for f in input_files]
    else:
        input_parquets = [Path(p) for p in input_parquets]
        if len(input_parquets) != len(input_files):
            raise ValueError(
                f"deduplicate_xy received {len(input_parquets)} depth field "
                f"sidecar(s) for {len(input_files)} block CSV(s). The two lists "
                "are matched by position, one sidecar per block, so a length "
                "mismatch would deduplicate a block against another block's field."
            )
    missing_parquets = [p for p in input_parquets if not p.exists()]
    if missing_parquets:
        raise FileNotFoundError(
            "Contact depth field sidecar(s) missing: "
            f"{[str(p) for p in missing_parquets]}. The per-vertex depth field "
            "is a required input of the deduplicate_xy stage — it is written "
            "beside the registered CSV by apply_icp_registration. Re-run that "
            "stage for the affected block(s) rather than deduplicating without it."
        )

    expected_output_csvs = [output_dir / f.name for f in input_files]
    expected_output_parquets = [output_dir / p.name for p in input_parquets]
    expected_forearm_out = forearm_output_dir / forearm_ply_path.name
    expected_metadata_out = forearm_dedup_metadata_path(expected_forearm_out)
    all_outputs = (
        expected_output_csvs
        + expected_output_parquets
        + [expected_forearm_out, expected_metadata_out]
    )

    # Idempotency stays at this stage's own boundary — the session — with both
    # artifacts on both sides, so deleting either regenerates the whole session
    # and the two can never be produced out of step.
    if not should_process_task(
        input_paths=list(input_files) + input_parquets + [forearm_ply_path],
        output_paths=all_outputs,
        force=force_processing,
    ):
        logging.info("Deduplication up-to-date. Skipping.")
        return expected_output_csvs, expected_forearm_out, expected_output_parquets

    clean_task_outputs(all_outputs)

    epsilon_source = EPSILON_SOURCE_DAG_CONFIG
    if monitor:
        try:
            pcd = o3d.io.read_point_cloud(str(forearm_ply_path))
            vertices = np.asarray(pcd.points, dtype=np.float64)
            if len(vertices) > 0:
                epsilon = float(monitor_deduplicate_xy_interactive(vertices, initial_epsilon=epsilon))
                epsilon_source = EPSILON_SOURCE_INTERACTIVE_MONITOR
                logging.info("User selected epsilon = %.4f from interactive monitor.", epsilon)
            else:
                logging.warning("Forearm PLY has 0 points, skipping monitor.")
        except KeyboardInterrupt:
            logging.info("Monitor aborted by user. Using configured epsilon=%.4f.", epsilon)

    # Deduplicate the single forearm PLY
    forearm_out = forearm_output_dir / forearm_ply_path.name
    forearm_stats = deduplicate_forearm_ply(forearm_ply_path, forearm_out, epsilon=epsilon)
    logging.info(
        "Forearm dedup: %d → %d (removed %d)",
        forearm_stats["n_original"],
        forearm_stats["n_deduped"],
        forearm_stats["n_removed"],
    )

    # Persist the *effective* epsilon and the resulting vertex count. Under
    # monitor=True the epsilon is chosen interactively and exists nowhere else;
    # the DAG config is not part of the mtime staleness check either. This
    # sidecar is what lets a later vertex index be validated against the PLY it
    # claims to index.
    metadata_out = write_forearm_dedup_metadata(
        forearm_out,
        source_ply=forearm_ply_path,
        epsilon=epsilon,
        epsilon_source=epsilon_source,
        stats=forearm_stats,
    )
    logging.info(
        "Recorded dedup provenance (epsilon=%.4f from %s, %d deduped vertices) → %s",
        epsilon,
        epsilon_source,
        forearm_stats["n_deduped"],
        metadata_out.name,
    )

    # Deduplicate contact points in each registered CSV, and its depth field by
    # the very mapping that CSV run produced — never by a re-run of DBSCAN
    # against the sidecar's own float32 coordinates.
    deduped_csv_paths: List[Path] = []
    deduped_parquet_paths: List[Path] = []
    for input_csv, input_parquet in zip(input_files, input_parquets):
        csv_out = output_dir / input_csv.name
        parquet_out = output_dir / input_parquet.name
        stats = deduplicate_contact_points_csv(input_csv, csv_out, epsilon=epsilon)
        logging.info(
            "CSV dedup (%s): %d rows, %d → %d contact points",
            input_csv.stem,
            stats["n_rows_processed"],
            stats["total_points_before"],
            stats["total_points_after"],
        )
        deduped_csv_paths.append(csv_out)

        deduplicate_contact_depth_field(
            input_parquet, parquet_out, csv_out, stats["frame_mappings"]
        )
        logging.info("Depth field dedup (%s) → %s", input_csv.stem, parquet_out.name)
        deduped_parquet_paths.append(parquet_out)

    return deduped_csv_paths, forearm_out, deduped_parquet_paths


def project_contacts_onto_registered_forearm_flow(
    input_files: List[Path],
    forearm_ply_path: Path,
    output_dir: Path,
    projection_stats_path: Path,
    force_processing: bool = False,
    *,
    input_parquets: Optional[List[Path]] = None,
) -> Tuple[List[Path], List[Path]]:
    """Project contact points onto the deduplicated forearm surface.

    Args:
        input_files: Per-block deduplicated CSVs from ``blocks_registered_deduped/``.
        forearm_ply_path: Deduplicated forearm PLY to project onto.
        output_dir: Destination directory (``blocks_registered_projected/``).
        projection_stats_path: Path for the combined projection-stats CSV.
        force_processing: Re-run even when outputs are already up-to-date.
        input_parquets: Per-block deduplicated depth field sidecars, index-aligned
            with *input_files*.  ``None`` derives them from the CSV paths.

    Returns:
        ``(projected_csvs, projected_depth_fields)``. The stage's ``outputs``
        list binds positionally, so ``projected_files`` keeps pointing at the
        CSVs and the second slot carries the sidecars.
    """
    print(f"[{output_dir.name}] Projecting {len(input_files)} blocks onto forearm surface...")

    output_files, output_parquets = project_contacts_onto_forearm(
        input_files=input_files,
        forearm_ply_path=forearm_ply_path,
        output_dir=output_dir,
        projection_stats_path=projection_stats_path,
        input_parquets=input_parquets,
        force_processing=force_processing,
    )
    if not output_files:
        raise RuntimeError(
            f"project_contacts_onto_forearm returned no outputs — "
            f"expected {len(input_files)} output CSVs."
        )
    return output_files, output_parquets


def center_on_receptive_field_flow(
    input_files: List[Path],
    forearm_ply_path: Optional[Path],
    output_dir: Path,
    forearm_output_dir: Path,
    rf_origin_path: Path,
    force_processing: bool = False,
    *,
    input_parquets: Optional[List[Path]] = None,
) -> Tuple[List[Path], List[Path]]:
    """Center block CSVs, forearm PLY and depth fields on the RF origin.

    ``input_parquets`` is each block's PCA-calibrated sidecar, index-aligned
    with *input_files*.  ``None`` derives them from the CSV paths.

    Returns ``(rf_centered_csvs, rf_centered_depth_fields)``.  The stage's
    ``outputs`` list binds positionally, so the CSVs stay in first position and
    ``rf_files`` keeps its meaning.
    """
    print(f"[{output_dir.name}] Centering spatial data on receptive field origin...")
    return center_on_receptive_field(
        input_files, forearm_ply_path, output_dir, forearm_output_dir, rf_origin_path,
        input_parquets=input_parquets,
        force_processing=force_processing,
    )


def interpolate_contacts_on_forearm_flow(
    input_files: List[Path],
    forearm_ply_path: Path,
    output_dir: Path,
    session_id: str,
    interpolation_options: Dict[str, Any],
    force_processing: bool = False,
    *,
    input_parquets: Optional[List[Path]] = None,
) -> Tuple[List[Path], List[Path]]:
    """Fill the contact gaps of every block along the forearm surface.

    Also writes the 1 kHz contact feature columns (``*_1khz``) of each block
    CSV, see ``interpolate_contacts_on_forearm``.

    ``interpolation_options`` is the task's DAG options block without
    ``force_processing``; every interpolation option is required there.

    Returns ``(interpolated_csvs, interpolated_depth_fields)``, bound
    positionally by the stage's ``outputs`` list.
    """
    print(f"[{output_dir.name}] Interpolating contacts of {len(input_files)} blocks...")
    return interpolate_contacts_on_forearm(
        input_files, forearm_ply_path, output_dir,
        session_id=session_id,
        interpolation_options=interpolation_options,
        input_parquets=input_parquets,
        force_processing=force_processing,
    )


def project_contact_edges_flow(
    input_files: List[Path],
    input_parquets: List[Path],
    session_id: str,
    session_configs: List[KinectConfig],
    forearm_rf_centered_ply: Path,
    forearm_deduped_ply: Path,
    session_output_dir: Path,
    edge_options: Dict[str, Any],
    force_processing: bool = False,
) -> Tuple[List[Path], List[Path]]:
    """Project the contact points at the touch edges of every block, in place.

    The inputs besides the step 6 outputs are located here from the session's
    configs: each block's stabilised hand motion, the session's registration
    transforms (absent = single-forearm session) and the forearm mesh OBJ
    (absent = no contact area on projected rows). See ``project_contact_edges``.

    ``edge_options`` is the task's DAG options block without
    ``force_processing``; every option is required there.

    Returns ``(interpolated_csvs, interpolated_depth_fields)``: the same paths
    as the input, rewritten.
    """
    print(f"[{session_id}] Projecting the touch edges of {len(input_files)} blocks...")
    first = session_configs[0]
    hand_motion_files = [
        config.video_processed_output_dir / "kinematics_analysis"
        / f"{config.source_video.stem}_handmodel_motion_stabilised.npz"
        for config in session_configs
    ]
    return project_contact_edges(
        input_files, input_parquets,
        session_id=session_id,
        hand_motion_files=hand_motion_files,
        forearm_rf_centered_ply=forearm_rf_centered_ply,
        forearm_deduped_ply=forearm_deduped_ply,
        registration_transforms_path=(first.session_processed_output_dir / "forearm_pointclouds"
                                      / f"{session_id}_registration_transforms.json"),
        forearm_mesh_obj=session_output_dir / f"{session_id}_forearm_mesh_bpa.obj",
        edge_options=edge_options,
        force_processing=force_processing,
    )


def aggregate_session_blocks_flow(
    input_files: List[Path],
    input_parquets: List[Path],
    output_path: Path,
    aggregated_parquet_path: Path,
    forearm_ply_path: Path,
    force_processing: bool = False,
) -> Path:
    """Aggregate the fully processed block CSVs and interpolated depth fields."""
    print(f"[{output_path.name}] Aggregating {len(input_files)} blocks...")
    return aggregate_session_blocks(
        input_paths=input_files,
        output_path=output_path,
        input_parquets=input_parquets,
        aggregated_parquet_path=aggregated_parquet_path,
        forearm_ply_path=forearm_ply_path,
        force_processing=force_processing,
    )


def apply_manual_alignment_flow(
    input_files: List[Path],
    input_parquets: List[Path],
    output_dir: Path,
    session_output_dir: Path,
    session_id: str,
    forearm_ply_path: Path,
    alignment_options: Dict[str, Any],
    force_processing: bool = False,
) -> Path:
    """Write the manually aligned blocks and re-aggregate the session.

    Refuses (nothing written) while any block's decision in
    ``<session>/<decisions_dirname>/`` is not ``review_completed``; there is no
    option to treat a missing decision as shift 0. The aggregated files carry
    ``aggregate_label`` in their name so the step-7 files are left untouched.

    ``alignment_options`` is the task's DAG options block without
    ``force_processing``; every option is required there.
    """
    print(f"[{session_id}] Applying manual alignment to {len(input_files)} blocks...")
    aligned_csvs, aligned_parquets = apply_manual_alignment(
        input_files, input_parquets, output_dir,
        session_output_dir / alignment_options["decisions_dirname"],
        limits=AlignmentLimits.from_options(alignment_options),
        rules=ColumnRules.from_options(alignment_options),
        rows_per_ms=int(alignment_options["rows_per_ms"]),
        force_processing=force_processing,
    )
    label = f"{session_id}_{alignment_options['aggregate_label']}"
    return aggregate_session_blocks(
        input_paths=aligned_csvs,
        output_path=session_output_dir / f"{label}_semicontrolled_aggregated_session.csv",
        input_parquets=aligned_parquets,
        aggregated_parquet_path=session_output_dir / (
            f"{label}_semicontrolled_aggregated_contact_depth_field_interpolated.parquet"),
        forearm_ply_path=forearm_ply_path,
        force_processing=force_processing,
    )


def _rf_centered_forearm(session_output_dir: Path, pca_forearm: Optional[Path]) -> Path:
    """``forearm_rf_centered/<name of the PCA forearm>``; raise without a PCA forearm."""
    if pca_forearm is None:
        raise ValueError(
            "calibrate_pca_xyz returned no forearm PLY, so forearm_rf_centered/ has none; "
            "interpolate_contacts_on_forearm and aggregate_session need it"
        )
    return session_output_dir / "forearm_rf_centered" / Path(pca_forearm).name


def require_nonempty_list_params(task_name: str, params: Dict[str, Any]) -> None:
    """Raise if any list parameter of a stage is empty.

    An empty list used to ``continue`` inside ``with executor:``, which let the
    executor mark the skipped stage completed and the next stage run on the
    previous stage's outputs. Raising inside the executor marks it FAILED and
    aborts the session instead (Decision O).
    """
    empty = [name for name, value in params.items() if isinstance(value, list) and len(value) == 0]
    if empty:
        raise ValueError(
            f"Empty input list(s) {empty} for task {task_name}; refusing to run or skip it"
        )


# --- Worker Flow ---

def _nonempty_list(paths: Optional[List[Path]]) -> Optional[List[Path]]:
    """Normalise an optional path list so it can never reach the executor empty.

    The stage-execution loop below fails a task when any of its ``list``
    parameters has length zero (:func:`require_nonempty_list_params`; it used
    to skip the stage and let the executor mark it completed). That guard
    exists to catch an empty *primary* input, but it does not know which
    parameter is primary.  An optional list that is legitimately absent must
    therefore reach it as ``None``, not ``[]``.

    Passing ``None`` instead means "not supplied": every stage derives the
    sidecar paths from its CSV paths in that case and then *requires* them to
    exist, so an absent field is a named ``FileNotFoundError`` rather than a
    skipped stage.
    """
    if not paths:
        return None
    return list(paths)


def run_single_session_postprocessing(
    session_id: str,
    session_configs: List[KinectConfig],
    dag_handler: DagConfigHandler,
    *,
    monitor_queue: Queue = None,
    report_file_path: Path = None
):
    print(f"🚀 Starting postprocessing for session: {session_id}")
    # Assuming all configs in a session share the same merged output dir root
    session_output_dir = session_configs[0].session_merged_output_dir

    # Resolve input files from Configs
    # We look for the specific file expected from the video processing stage
    session_input_files = []
    session_source_parquets = []
    for config in session_configs:
        input_dir = config.session_merged_output_dir / "blocks_filtered"
        input_path = input_dir / f"{config.session_id}_semicontrolled_{config.block_id}_merged_data.csv"
        if not input_path.exists():
            raise FileNotFoundError(
                f"Filtered merged block CSV not found: {input_path}. "
                f"Run the merging pipeline's filter_by_neural_quality task to "
                f"produce blocks_filtered/ before running postprocessing."
            )
        session_input_files.append(input_path)

        # The per-vertex contact depth field is a **hard input** of
        # postprocessing, not an optional extra: it is what the five spatial
        # stages carry into the RF-centred frame, and a block without one cannot
        # produce the terminal artifact. It is therefore resolved and proven to
        # exist here, index-aligned with the CSV it belongs to, exactly as the
        # CSV is — a session missing one must be excluded from the DAG's
        # 'kinect_configs' list rather than discovered mid-run.
        parquet_path = depth_field_path_for_csv(input_path)
        if not parquet_path.exists():
            raise FileNotFoundError(
                f"Contact depth field sidecar not found: {parquet_path}. "
                f"The per-vertex depth field is a required input of "
                f"postprocessing; it is written beside the filtered CSV by the "
                f"merging pipeline's filter_contact_depth_field_by_neural_quality "
                f"task. Re-run merging for this block, or remove this session "
                f"from the postprocess DAG config's 'kinect_configs' list."
            )
        session_source_parquets.append(parquet_path)

    if monitor_queue is not None:
        monitor = PipelineMonitor(
            report_path=report_file_path, stages=list(dag_handler.tasks.keys()), data_queue=monitor_queue
        )
    else:
        monitor = None

    # Initialize context with the raw list of files AND the session configs
    context = {
        "source_files": session_input_files,
        "source_parquets": session_source_parquets,
        "session_configs": session_configs
    }

    # Pipeline stages in execution order
    pipeline_stages = [
        # Step 0: Fetch forearm-of-reference — copies the canonical forearm PLY into forearm_source/
        {
            "name": "fetch_forearm_of_reference",
            "func": fetch_forearm_of_reference_flow,
            "params": lambda: {
                "session_configs": context.get("session_configs"),
                "output_dir": session_output_dir / "forearm_source",
            },
            "outputs": ["source_forearm"]
        },
        # Step 1: ICP Registration — aligns all blocks into a common coordinate frame
        {
            "name": "apply_icp_registration",
            "func": apply_icp_registration_flow,
            "params": lambda: {
                "input_files": context.get("source_files"),
                "input_parquets": _nonempty_list(context.get("source_parquets")),
                "session_configs": context.get("session_configs"),
                "output_dir": session_output_dir / "blocks_registered",
            },
            "outputs": ["registered_files", "registered_depth_fields"]
        },
        # Step 2: Deduplicate (x,y) in the unified forearm PLY and contact CSVs
        {
            "name": "deduplicate_xy",
            "func": deduplicate_xy_flow,
            "params": lambda: {
                "input_files": context.get("registered_files"),
                "input_parquets": _nonempty_list(context.get("registered_depth_fields")),
                "forearm_ply_path": context.get("source_forearm"),
                "output_dir": session_output_dir / "blocks_deduped",
                "forearm_output_dir": session_output_dir / "forearm_deduped",
            },
            "outputs": ["deduped_files", "deduped_forearm", "deduped_depth_fields"]
        },
        # Step 3: Project contact points onto the deduplicated forearm surface
        {
            "name": "project_contacts_onto_forearm",
            "func": project_contacts_onto_registered_forearm_flow,
            "params": lambda: {
                "input_files": context.get("deduped_files"),
                "input_parquets": _nonempty_list(context.get("deduped_depth_fields")),
                "forearm_ply_path": context.get("deduped_forearm"),
                "output_dir": session_output_dir / "blocks_projected",
                "projection_stats_path": session_output_dir / "blocks_projected" / "projection_stats.csv",
            },
            "outputs": ["projected_files", "projected_depth_fields"]
        },
        # Step 4: PCA XYZ Calibration — applies PCA transform to CSVs and forearm PLY
        {
            "name": "calibrate_pca_xyz",
            "func": calibrate_pca_xyz_flow,
            "params": lambda: {
                "input_files": context.get("projected_files"),
                "input_parquets": _nonempty_list(context.get("projected_depth_fields")),
                "output_dir": session_output_dir / "blocks_pca_calibrated",
                "forearm_ply_path": context.get("deduped_forearm"),
                "forearm_output_dir": session_output_dir / "forearm_pca_calibrated",
            },
            "outputs": ["pca_files", "pca_output_dir", "pca_forearm", "pca_depth_fields"]
        },
        # Step 5: Center spatial data on the receptive field origin
        {
            "name": "center_on_receptive_field",
            "func": center_on_receptive_field_flow,
            "params": lambda: {
                "input_files": context.get("pca_files"),
                "input_parquets": _nonempty_list(context.get("pca_depth_fields")),
                "forearm_ply_path": context.get("pca_forearm"),
                "output_dir": session_output_dir / "blocks_rf_centered",
                "forearm_output_dir": session_output_dir / "forearm_rf_centered",
                "rf_origin_path": session_output_dir / "rf_center_origin.json",
            },
            "outputs": ["rf_files", "rf_depth_fields"]
        },
        # Step 6: Interpolate contact points along the forearm surface (Decision L)
        {
            "name": "interpolate_contacts_on_forearm",
            "func": interpolate_contacts_on_forearm_flow,
            "params": lambda: {
                "input_files": context.get("rf_files"),
                "input_parquets": _nonempty_list(context.get("rf_depth_fields")),
                "forearm_ply_path": _rf_centered_forearm(session_output_dir,
                                                         context.get("pca_forearm")),
                "output_dir": session_output_dir / "blocks_contact_interpolated",
                "session_id": session_id,
            },
            # The whole options block (minus force_processing) is handed over
            # and validated by the stage: every interpolation option is required.
            "options_param": "interpolation_options",
            "outputs": ["interpolated_files", "interpolated_depth_fields"]
        },
        # Step 6b: Project the contact points at the touch edges (in place, see the DAG YAML)
        {
            "name": "project_contact_edges",
            "func": project_contact_edges_flow,
            "params": lambda: {
                "input_files": context.get("interpolated_files"),
                "input_parquets": context.get("interpolated_depth_fields"),
                "session_id": session_id,
                "session_configs": context.get("session_configs"),
                "forearm_rf_centered_ply": _rf_centered_forearm(session_output_dir,
                                                                context.get("pca_forearm")),
                "forearm_deduped_ply": context.get("deduped_forearm"),
                "session_output_dir": session_output_dir,
            },
            "options_param": "edge_options",
            "outputs": ["interpolated_files", "interpolated_depth_fields"]
        },
        # Step 7: Aggregate fully-processed blocks into session-level files
        {
            "name": "aggregate_session",
            "func": aggregate_session_blocks_flow,
            "params": lambda: {
                "input_files": context.get("interpolated_files"),
                "input_parquets": context.get("interpolated_depth_fields"),
                "output_path": session_output_dir / f"{session_id}_semicontrolled_aggregated_session.csv",
                "aggregated_parquet_path": session_output_dir / (
                    f"{session_id}_semicontrolled_aggregated_contact_depth_field_interpolated.parquet"),
                "forearm_ply_path": _rf_centered_forearm(session_output_dir,
                                                         context.get("pca_forearm")),
            },
            "outputs": ["aggregated_file"]
        },
        # Step 8: Manual alignment (last stage). Applies the per-block decisions of the
        # alignment review window; refuses while any block is not review_completed.
        {
            "name": "apply_manual_alignment",
            "func": apply_manual_alignment_flow,
            "params": lambda: {
                "input_files": context.get("interpolated_files"),
                "input_parquets": context.get("interpolated_depth_fields"),
                "output_dir": session_output_dir / "blocks_manually_aligned",
                "session_output_dir": session_output_dir,
                "session_id": session_id,
                "forearm_ply_path": _rf_centered_forearm(session_output_dir,
                                                         context.get("pca_forearm")),
            },
            "options_param": "alignment_options",
            "outputs": ["manually_aligned_file"]
        },
    ]

    for stage in pipeline_stages:
        task_name = stage["name"]
        # Use session_id as block_name equivalent here for the executor
        executor = TaskExecutor(task_name, session_id, dag_handler, monitor)

        with executor:
            if not executor.can_run: continue
            
            # Retrieve options from DAG handler (e.g. force_processing)
            options = dag_handler.get_task_options(task_name)
            
            # Resolve parameters lazily from context. A failure raises inside
            # the executor, which records it and aborts the session; it must
            # never `continue`, which would mark the stage completed.
            try:
                params = stage["params"]()
            except KeyError as e:
                raise KeyError(f"Missing dependency in context for {task_name}: {e}") from e

            # Inject options into params when supported by the flow
            if 'force_processing' in options:
                params['force_processing'] = options['force_processing']
            if 'monitor' in options:
                params['monitor'] = options['monitor']
            if 'epsilon' in options:
                params['epsilon'] = options['epsilon']
            if "options_param" in stage:
                params[stage["options_param"]] = {
                    key: value for key, value in options.items() if key != "force_processing"
                }

            # Every optional path list above is routed through _nonempty_list(),
            # which yields None rather than []; an empty required list (the
            # CSVs, the session configs) raises inside the executor, so the
            # stage is marked FAILED, never completed while skipped.
            require_nonempty_list_params(task_name, params)

            result = stage["func"](**params)

            if "outputs" in stage:
                outputs = stage["outputs"]
                # Ensure result is iterable/tuple for unpacking
                if not isinstance(result, tuple): 
                    result = (result,)
                
                for i, key in enumerate(outputs):
                    if key and i < len(result): 
                        context[key] = result[i]

        if executor.error_msg:
            print(f"🛑 Failure in {task_name}. Aborting session.")
            return {"status": "failed", "error": executor.error_msg}

    print(f"✅ Postprocessing finished for: {session_id}")
    return {"status": "success", "completed_tasks": list(dag_handler.completed_tasks)}

def select_session_blocks(
    session_map: Dict[str, List[KinectConfig]],
    *,
    exclude_failed_placement: bool,
    manually_excluded: List[str],
) -> Dict[str, List[KinectConfig]]:
    """
    Leaves out blocks whose frame placement failed (sidecar status 'fail') and the
    blocks named in the DAG's 'excluded_blocks', logging each with its reason.
    A session left with no block is dropped from the run.
    """
    if not exclude_failed_placement and not manually_excluded:
        return session_map
    all_labels = {
        block_label(c.session_id, c.block_id) for configs in session_map.values() for c in configs
    }
    for name in sorted(set(manually_excluded) - all_labels):
        logging.warning("excluded_blocks entry matches no selected block: %s", name)

    selected: Dict[str, List[KinectConfig]] = {}
    for session_id, configs in session_map.items():
        by_label = {block_label(c.session_id, c.block_id): c for c in configs}
        kept, excluded = split_blocks(
            [(label, c.session_merged_output_dir) for label, c in by_label.items()],
            exclude_failed_placement=exclude_failed_placement,
            manually_excluded=manually_excluded,
        )
        for item in excluded:
            logging.warning("Excluded from postprocessing: %s (%s)", item.label, item.reason)
        if kept:
            selected[session_id] = [by_label[label] for label in kept]
        else:
            logging.warning("Session %s has no block left after exclusions; skipped.", session_id)
    return selected


def run_batch_postprocessing(
    block_files: list[Path],
    project_data_root: Path,
    dag_config_path: Path,
    monitor_queue: Queue,
    report_file_path: Path,
    parallel: bool
):
    """
    Loads all block configurations, groups them by session_id, and triggers postprocessing per session.

    `parallel` is still read from the DAG config so existing YAML stays valid, but
    the parallel execution path has been removed; enabling it raises immediately.
    """
    if parallel:
        raise NotImplementedError(
            "parallel_execution is not supported: the parallel batch path was removed "
            "along with Prefect. It never functioned -- it was disabled in every shipped "
            "config, unreachable from the GUI, and broken or empty at three of its four "
            "call sites. Set 'parallel_execution: false' in the DAG config. "
            "See docs/development/plans/active/remove-prefect-orchestration.md."
        )

    # 1. Load Configs
    dag_handler_template = DagConfigHandler(dag_config_path)
    if not block_files:
        logging.warning("No config files found.")
        return

    # 2. Group by Session ID
    # Dictionary structure: { "session_id": [KinectConfig_Block1, KinectConfig_Block2, ...] }
    session_map: Dict[str, List[KinectConfig]] = defaultdict(list)
    
    logging.info(f"Scanning {len(block_files)} config files...")

    # Merged root the per-block configs are redirected to (None keeps the
    # session_merged_output_dir written in each config, i.e. 3_merged/<session>).
    merged_root_dirname = dag_handler_template.get_parameter('merged_root_dirname')
    
    for block_file in block_files:
        try:
            config_data = KinectConfigFileHandler.load_and_resolve_config(block_file)
            # Initialize config object to resolve paths and IDs
            config = KinectConfig(
                config_data=config_data, database_path=project_data_root
            ).with_merged_root(merged_root_dirname)
            session_map[config.session_id].append(config)
        except Exception as e:
            logging.error(f"Failed to load config {block_file}: {e}")

    session_map = select_session_blocks(
        session_map,
        exclude_failed_placement=bool(
            dag_handler_template.get_parameter('exclude_failed_frame_placement', False)
        ),
        manually_excluded=dag_handler_template.get_parameter('excluded_blocks', None) or [],
    )

    logging.info(f"Found {len(session_map)} unique sessions to process.")

    # 3. Execute Pipeline per Session
    dag_handler_template = DagConfigHandler(dag_config_path)
    
    logging.info("🚀 Starting postprocessing batch in SEQUENTIAL mode.")

    # A failed session does not stop the batch: the remaining sessions still
    # run, then the failures are summarised and the batch raises (Decision O).
    failures: Dict[str, str] = {}
    for session_id, session_configs in session_map.items():
        dag_handler_instance = dag_handler_template.copy()
        try:
            result = run_single_session_postprocessing(
                session_id=session_id,
                session_configs=session_configs,
                dag_handler=dag_handler_instance,
                monitor_queue=monitor_queue,
                report_file_path=report_file_path
            )
        except Exception as exc:
            logging.error("Session %s raised:\n%s", session_id, traceback.format_exc())
            failures[session_id] = f"{type(exc).__name__}: {exc}"
            continue
        if result.get("status") != "success":
            failures[session_id] = str(result.get("error"))

    if failures:
        summary = "\n".join(f"  {sid}: {error}" for sid, error in failures.items())
        logging.error("%d of %d session(s) failed:\n%s", len(failures), len(session_map), summary)
        raise RuntimeError(
            f"{len(failures)} of {len(session_map)} postprocessing session(s) failed: "
            f"{sorted(failures)}"
        )
    logging.info("✅ All postprocessing tasks finished.")

# --- Main ---

def setup_environment():
    project_data_root = path_tools.get_project_data_root()
    configs_dir = Path("configs")

    print("🛠️  Setting up environment...")
    reports_dir = Path("reports")
    reports_dir.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M")
    report_file_path = reports_dir / f"{timestamp}_postprocess_workflow_kinect_auto_status.xlsx"
    if report_file_path.exists():
        report_file_path.unlink()
        print("🧹 File with the same name found, removing it.")
    return project_data_root, configs_dir, report_file_path

def main():
    freeze_support()
    parser = argparse.ArgumentParser()
    parser.add_argument("--dag-config", type=Path, required=True)
    args = parser.parse_args()
    dag_config_path = args.dag_config
    project_data_root, configs_dir, report_file_path = setup_environment()

    try:
        main_dag_handler = DagConfigHandler(dag_config_path)
        is_parallel = main_dag_handler.get_parameter('parallel_execution', False)
        entries = main_dag_handler.get_parameter('kinect_configs')
        block_files = resolve_session_configs(entries, configs_dir / "kinect_configs")
    except FileNotFoundError:
        print(f"❌ Error: Configuration file '{dag_config_path}' not found.")
        exit(1)

    print("📊 Initializing pipeline monitor...")
    pipeline_stages = list(main_dag_handler.tasks.keys())
    main_monitor = PipelineMonitor(report_path=str(report_file_path), stages=pipeline_stages, live_plotting=True)
    main_monitor.show_dashboard()

    try:
        run_batch_postprocessing(
            block_files=block_files,
            project_data_root=project_data_root,
            dag_config_path=dag_config_path,
            monitor_queue=main_monitor.queue,
            report_file_path=report_file_path,
            parallel=is_parallel,
        )
        print("\n🏁 All pipeline tasks have completed.")
        print("✨ Dashboard will close automatically in 10 seconds...")
        time.sleep(10)
    finally:
        main_monitor.close_dashboard(block=True)
        print(f"👋 Processing finished. Final report saved to {report_file_path}")

if __name__ == "__main__":
    main()