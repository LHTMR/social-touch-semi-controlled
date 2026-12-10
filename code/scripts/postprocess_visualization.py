"""
postprocess_visualization.py
----------------------------
Workflow script for the PostprocessedSceneViewer — a read-only visualization
tool for PCA-calibrated postprocessed data (contact points on forearm surface,
optional sticker spheres and hand mesh).

Paths are resolved entirely from the standard KinectConfig system.
Point the DAG config to the desired kinect_configs entry.

Usage:
    python code/scripts/postprocess_visualization.py --dag-config configs/postprocess_visualization_dag.yaml

DAG config: configs/postprocess_visualization_dag.yaml

Tasks:
  view_postprocessed_simple   — forearm PLY + contact points + neural panels
  view_postprocessed_advanced — adds sticker spheres + hand mesh (ICP+PCA)
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from PyQt5.QtWidgets import QApplication
from PyQt5.QtCore import QCoreApplication

# ---------------------------------------------------------------------------
# CuPy early-init — MUST happen before any preprocessing import.
# See: docs/development/knowledge-base/note-cupy-import-order.md
# ---------------------------------------------------------------------------
try:
    import cupy  # noqa: F401  — early-init only
except Exception:
    pass

import utils.path_tools as path_tools
from utils.pipeline.pipeline_config_manager import DagConfigHandler
from utils.pipeline.session_config_resolver import resolve_session_configs
from primary_processing import (
    KinectConfigFileHandler,
    KinectConfig,
)

from preprocessing.forearm_extraction import (
    get_transform_schedule,
    ForearmFrameParametersFileHandler,
    ForearmCatalog,
    get_forearms_with_fallback,
)

from postprocessing.gui import (
    PostprocessedSceneViewer,
    ForearmStageInspector,
    PostprocessingStageViewer,
    StagePaths,
    STAGE_LABELS,
)
from postprocessing.gui.forearm_stage_inspector import resolve_all_session_stage_paths
from postprocessing.gui.stage_selection import (
    BlockEntry,
    build_session_block_index,
)
from postprocessing.xyz_reference_from_gestures.calibration_pca_engine import CalibrationResult
from postprocessing.depth_field_stage_io import depth_field_path_for_csv

from merging.contact_depth_field_series import (
    BoundedContactDepthFieldCache,
    ContactDepthFieldLoader,
    make_contact_depth_field_loader,
)


# ---------------------------------------------------------------------------
# Path resolution
# ---------------------------------------------------------------------------

def resolve_postprocessed_paths(config: KinectConfig) -> Dict[str, Optional[Path]]:
    """Derive all paths required by PostprocessedSceneViewer from a KinectConfig.

    Expected pipeline outputs:
      - contact_projected_csv : session_merged_output_dir/blocks_pca_calibrated/{merged_csv_name}
      - forearm_pca_ply       : session_merged_output_dir/forearm_pca_calibrated/{session_id}_forearm.ply
      - pca_calib_json        : session_merged_output_dir/blocks_pca_calibrated/pca-xyz_transformation-matrices.json
      - hand_motion_path      : video_processed_output_dir/kinematics_analysis/{stem}_handmodel_motion.npz
      - forearm_metadata_path : session_processed_output_dir/forearm_pointclouds/{session_id}_arm_roi_metadata.json
    """
    stem = config.source_video.stem
    merged_name = (
        f"{config.session_id}_semicontrolled_{config.block_id}_merged_data_pca-xyz.csv"
    )

    contact_projected_csv: Optional[Path] = None
    forearm_pca_ply: Optional[Path] = None
    pca_calib_json: Optional[Path] = None
    if config.session_merged_output_dir:
        contact_projected_csv = (
            config.session_merged_output_dir / "blocks_pca_calibrated" / merged_name
        )
        forearm_pca_ply = (
            config.session_merged_output_dir
            / "forearm_pca_calibrated"
            / f"{config.session_id}_forearm.ply"
        )
        pca_calib_json = (
            config.session_merged_output_dir
            / "blocks_pca_calibrated"
            / "pca-xyz_transformation-matrices.json"
        )

    forearm_dir = config.session_processed_output_dir / "forearm_pointclouds"

    return {
        "recording_name": stem,
        "contact_projected_csv": contact_projected_csv,
        "forearm_pca_ply": forearm_pca_ply,
        "pca_calib_json": pca_calib_json,
        "hand_motion_path": (
            config.video_processed_output_dir
            / "kinematics_analysis"
            / f"{stem}_handmodel_motion.npz"
        ),
        "forearm_metadata_path": forearm_dir / f"{config.session_id}_arm_roi_metadata.json",
        "forearm_pointcloud_dir": forearm_dir,
    }


def _load_per_video_forearm(config: KinectConfig):
    """Return the reference forearm (frame 0) as an Open3D PointCloud, or None.

    Loads forearm metadata for the current block via ForearmCatalog and returns
    the frame-0 reference pointcloud using get_forearms_with_fallback().
    Returns None when the metadata file is missing or loading fails.
    """
    forearm_dir = config.session_processed_output_dir / "forearm_pointclouds"
    metadata_path = forearm_dir / f"{config.session_id}_arm_roi_metadata.json"
    if not metadata_path.exists():
        print(f"  Warning: forearm metadata not found at {metadata_path} — step 1 before-forearm unavailable.")
        return None
    try:
        forearm_params = ForearmFrameParametersFileHandler.load(metadata_path)
        catalog = ForearmCatalog(forearm_params, forearm_dir)
        forearms = get_forearms_with_fallback(catalog, config.source_video.name)
        return forearms.get(0)
    except Exception as exc:
        print(f"  Warning: could not load per-video forearm: {exc}")
        return None


def _load_unified_forearm(config: KinectConfig) -> Optional[Path]:
    """Return the path to the unified registered PLY, or a single-forearm fallback.

    Mirrors the _find_forearm_ply() pattern from export_forearm_pca_calibrated.py.
    Returns None when no PLY is found.
    """
    forearm_dir = config.session_processed_output_dir / "forearm_pointclouds"
    unified = forearm_dir / f"{config.session_id}_unified_registered.ply"
    if unified.exists():
        return unified
    plies = sorted(forearm_dir.glob("*.ply"))
    if plies:
        print(f"  No unified registered PLY found; using fallback: {plies[0].name}")
        return plies[0]
    return None

def _resolve_deduped_forearm(config: KinectConfig) -> Optional[Path]:
    """Return the path to the deduplicated unified forearm PLY, or None."""
    if config.session_merged_output_dir is None:
        return None
    deduped_dir = config.session_merged_output_dir / "forearm_deduped"
    if not deduped_dir.exists():
        return None
    plies = sorted(deduped_dir.glob("*.ply"))
    return plies[0] if plies else None


def _resolve_source_forearm(config: KinectConfig) -> Optional[Path]:
    """Return the path to the fetched source forearm PLY from forearm_source/, or None."""
    if config.session_merged_output_dir is None:
        return None
    source_ply = (
        config.session_merged_output_dir
        / "forearm_source"
        / f"{config.session_id}_forearm.ply"
    )
    return source_ply if source_ply.exists() else None


# ---------------------------------------------------------------------------
# Contact depth field
# ---------------------------------------------------------------------------

# One block's six stages are wired together and the user walks them back and
# forth from the stage dropdown, so the cache is sized to hold a full sweep:
# every stage the user returns to is then one read, not two.  It is a *bound*
# rather than an unlimited memo because a stage's sidecar is ~12 MB on disk
# (Phase 9 sizing table of propagate-contact-depth-field-through-postprocessing)
# and appreciably larger once parsed into per-frame arrays — residency has to be
# a property of this constant, not of how long the window stays open.
STAGE_DEPTH_FIELD_CACHE_SIZE = len(STAGE_LABELS)


def _resolve_stage_sidecar_path(
    stage_label: str,
    csv_path: Optional[Path],
) -> Optional[Path]:
    """Return where one stage's depth-field sidecar would live.

    **Nothing is read here**, and nothing is checked for existence: the path is
    derived from the stage CSV by name, and whether the file is there is the
    loader's business.

    A CSV *name* that cannot be paired with a sidecar is a broken pipeline
    naming contract, so the resolver's ``ValueError`` is re-raised with the
    stage that produced it, never swallowed.

    Args:
        stage_label: The dropdown label, used only to locate a naming failure.
        csv_path: The stage CSV, or ``None`` when no merged output dir exists.

    Returns:
        The sidecar path, or ``None`` when there is no CSV to pair with.

    Raises:
        ValueError: If *csv_path* does not conform to the stage-CSV naming
            contract that pairs it with its sidecar.
    """
    if csv_path is None:
        return None
    try:
        return depth_field_path_for_csv(csv_path)
    except ValueError as exc:
        raise ValueError(
            f"Stage {stage_label!r}: cannot pair {csv_path} with its contact "
            f"depth field sidecar. {exc}"
        ) from exc


def _build_stage_depth_field_loader(
    sidecar_path: Optional[Path],
    cache: BoundedContactDepthFieldCache,
    report: Callable[[str], None],
) -> Optional[ContactDepthFieldLoader]:
    """Return the lazy depth-field loader for one stage's sidecar path.

    **Nothing is read here.**  Building the loader is a closure over the path;
    the parquet is opened only when the viewer opens that stage.

    A stage whose sidecar simply does not exist is not an error: stage 0 reads
    ``blocks_merged/``, written *before* the depth field is filtered by neural
    quality, so its sidecar legitimately never exists and the loader resolves to
    the ordinary absent state.

    Args:
        sidecar_path: From :func:`_resolve_stage_sidecar_path`.
        cache: Shared bounded cache; see ``STAGE_DEPTH_FIELD_CACHE_SIZE``.
        report: Where the resolution message goes when a read happens.

    Returns:
        A zero-argument loader, or ``None`` when there is no sidecar path.
    """
    if sidecar_path is None:
        return None
    return make_contact_depth_field_loader(sidecar_path, report, cache)


def resolve_stage_paths(
    config: KinectConfig,
    depth_field_cache: BoundedContactDepthFieldCache,
) -> List[StagePaths]:
    """Return one StagePaths instance per postprocessing stage.

    Always returns a list of exactly 6 entries (one per label in STAGE_LABELS).
    CSV paths are set to None when config.session_merged_output_dir is None;
    otherwise the path is set regardless of whether the file exists yet —
    the viewer handles missing files gracefully.

    Each stage also carries a lazy contact-depth-field loader derived from its
    own CSV path, and the sidecar path that loader was built from.  The path is
    carried alongside because the loader hides it and the viewer must not derive
    one of its own, yet a wrong-space or absent field has to be able to name the
    file it is about.  The six loaders share one bounded cache, and building
    them reads nothing.

    Args:
        config: The block to resolve.  **This call is not free**: it loads the
            block's reference forearm as an in-memory Open3D point cloud, which
            is why the session-level viewer calls it for the selected block only.
        depth_field_cache: The bounded cache the six loaders close over.
            **Required, not defaulted.**  The viewer walks up to 99 blocks x 6
            stages, so a cache created per call would mean the ceiling on
            resident depth fields was one-per-visited-block rather than a
            property of ``STAGE_DEPTH_FIELD_CACHE_SIZE``; making the caller pass
            one makes that sharing visible at the single call site instead of
            depending on a default nobody reads.
    """
    base = config.session_merged_output_dir
    session_id = config.session_id
    block_id = config.block_id

    raw_name = f"{session_id}_semicontrolled_{block_id}_merged_data.csv"
    pca_name = f"{session_id}_semicontrolled_{block_id}_merged_data_pca-xyz.csv"

    per_video_forearm = _load_per_video_forearm(config)
    source_forearm_ply = _resolve_source_forearm(config)
    unified_forearm_ply = source_forearm_ply or _load_unified_forearm(config)
    deduped_forearm = _resolve_deduped_forearm(config)

    if base is not None:
        forearm_pca_ply = base / "forearm_pca_calibrated" / f"{session_id}_forearm.ply"
        forearm_rf_ply = base / "forearm_rf_centered" / f"{session_id}_forearm.ply"
    else:
        forearm_pca_ply = None
        forearm_rf_ply = None

    stage_csv_paths: List[Optional[Path]] = [
        base / "blocks_merged" / raw_name if base is not None else None,
        base / "blocks_registered" / raw_name if base is not None else None,
        base / "blocks_deduped" / raw_name if base is not None else None,
        base / "blocks_projected" / raw_name if base is not None else None,
        base / "blocks_pca_calibrated" / pca_name if base is not None else None,
        base / "blocks_rf_centered" / pca_name if base is not None else None,
    ]

    block_name = config.source_video.name

    def _report(message: str) -> None:
        # Same console channel the rest of this script prints on, so an absent
        # sidecar announces itself once, where the user is already looking.
        print(f"[{block_name}] {message}")

    depth_field_paths: List[Optional[Path]] = [
        _resolve_stage_sidecar_path(label, csv)
        for label, csv in zip(STAGE_LABELS, stage_csv_paths)
    ]
    depth_field_loaders: List[Optional[ContactDepthFieldLoader]] = [
        _build_stage_depth_field_loader(sidecar, depth_field_cache, _report)
        for sidecar in depth_field_paths
    ]

    return [
        StagePaths(
            stage_label=STAGE_LABELS[0],
            csv_path=stage_csv_paths[0],
            forearm=per_video_forearm,
            coordinate_frame="camera",
            depth_field_loader=depth_field_loaders[0],
            depth_field_path=depth_field_paths[0],
        ),
        StagePaths(
            stage_label=STAGE_LABELS[1],
            csv_path=stage_csv_paths[1],
            forearm=unified_forearm_ply,
            coordinate_frame="camera",
            depth_field_loader=depth_field_loaders[1],
            depth_field_path=depth_field_paths[1],
        ),
        StagePaths(
            stage_label=STAGE_LABELS[2],
            csv_path=stage_csv_paths[2],
            forearm=deduped_forearm or unified_forearm_ply,
            coordinate_frame="camera",
            depth_field_loader=depth_field_loaders[2],
            depth_field_path=depth_field_paths[2],
        ),
        StagePaths(
            stage_label=STAGE_LABELS[3],
            csv_path=stage_csv_paths[3],
            forearm=deduped_forearm or unified_forearm_ply,
            coordinate_frame="camera",
            depth_field_loader=depth_field_loaders[3],
            depth_field_path=depth_field_paths[3],
        ),
        StagePaths(
            stage_label=STAGE_LABELS[4],
            csv_path=stage_csv_paths[4],
            forearm=forearm_pca_ply,
            coordinate_frame="pca",
            depth_field_loader=depth_field_loaders[4],
            depth_field_path=depth_field_paths[4],
        ),
        StagePaths(
            stage_label=STAGE_LABELS[5],
            csv_path=stage_csv_paths[5],
            forearm=forearm_rf_ply,
            coordinate_frame="pca",
            depth_field_loader=depth_field_loaders[5],
            depth_field_path=depth_field_paths[5],
        ),
    ]


def _load_icp_schedule(
    config: KinectConfig,
    forearm_pointcloud_dir: Path,
) -> Optional[List[Tuple[int, np.ndarray]]]:
    """Load the ICP transform schedule for the current video block.

    Loads the registration transforms JSON file directly and passes the raw
    dict data to get_transform_schedule(), matching the pattern used by
    apply_icp_registration.py.

    Returns None if registration transforms are unavailable.
    """
    transforms_path = forearm_pointcloud_dir / f"{config.session_id}_registration_transforms.json"
    if not transforms_path.exists():
        return None
    try:
        with open(transforms_path) as fh:
            raw = json.load(fh)
    except Exception as exc:
        print(f"  Warning: could not load registration transforms: {exc}")
        return None

    schedule = get_transform_schedule(
        raw["transforms"],
        config.source_video.stem,
        max_frame=1_000_000,
    )
    return schedule if schedule else None


def _load_pca_calib(pca_calib_json: Optional[Path]) -> Optional[CalibrationResult]:
    """Load PCA calibration matrices from JSON.  Returns None on error."""
    if pca_calib_json is None or not pca_calib_json.exists():
        return None
    try:
        with open(pca_calib_json) as fh:
            data = json.load(fh)
        return CalibrationResult.from_dict(data)
    except Exception as exc:
        print(f"  Warning: could not load PCA calibration JSON: {exc}")
        return None


# ---------------------------------------------------------------------------
# Per-block viewer launches
# ---------------------------------------------------------------------------

def run_single_session_pipeline(
    config: KinectConfig,
    dag_handler: DagConfigHandler,
) -> None:
    """Launch PostprocessedSceneViewer in simple mode for one block."""
    task_name = "view_postprocessed_simple"
    block_name = config.source_video.name
    print(f"[{block_name}] ==> Checking task: {task_name}")

    if not dag_handler.can_run(task_name):
        print(f"[{block_name}] Task disabled — skipping.")
        return

    paths = resolve_postprocessed_paths(config)

    for key in ("contact_projected_csv", "forearm_pca_ply"):
        p = paths[key]
        if p is None or not p.exists():
            print(f"[{block_name}] Missing required file '{key}': {p}  — skipping.")
            return

    pca_calib = _load_pca_calib(paths["pca_calib_json"])
    if pca_calib is not None:
        print(f"[{block_name}] PCA calibration loaded.")
    else:
        print(f"[{block_name}] No PCA calibration — using default camera orientation.")

    print(f"[{block_name}] Launching PostprocessedSceneViewer (simple mode)...")
    app = QApplication.instance() or QApplication(sys.argv)

    viewer = PostprocessedSceneViewer(
        postprocessed_csv_path=paths["contact_projected_csv"],
        forearm_ply_path=paths["forearm_pca_ply"],
        recording_name=paths["recording_name"],
        mode="simple",
        pca_calib=pca_calib,
    )
    viewer.show()
    app.exec_()
    QCoreApplication.processEvents()

    dag_handler.mark_completed(task_name)


def run_single_session_pipeline_advanced(
    config: KinectConfig,
    dag_handler: DagConfigHandler,
) -> None:
    """Launch PostprocessedSceneViewer in advanced mode for one block.

    Skips (with a warning) when:
    - The task is disabled in the DAG config.
    - Required postprocessed CSV or forearm PLY are missing.
    Advanced features degrade gracefully:
    - Missing hand motion NPZ → hand mesh disabled.
    - Missing registration transforms → hand mesh rendered without ICP.
    - Missing PCA calib JSON → hand mesh rendered without PCA transform.
    """
    task_name = "view_postprocessed_advanced"
    block_name = config.source_video.name
    print(f"[{block_name}] ==> Checking task: {task_name}")

    if not dag_handler.can_run(task_name):
        print(f"[{block_name}] Task disabled — skipping.")
        return

    paths = resolve_postprocessed_paths(config)

    for key in ("contact_projected_csv", "forearm_pca_ply"):
        p = paths[key]
        if p is None or not p.exists():
            print(f"[{block_name}] Missing required file '{key}': {p}  — skipping.")
            return

    # Load optional advanced artifacts (graceful degradation on failure)
    icp_schedule = _load_icp_schedule(
        config,
        paths["forearm_pointcloud_dir"],
    )
    if icp_schedule:
        print(f"[{block_name}] ICP schedule loaded ({len(icp_schedule)} entries).")
    else:
        print(f"[{block_name}] No ICP schedule — hand mesh will not be ICP-transformed.")

    pca_calib = _load_pca_calib(paths["pca_calib_json"])
    if pca_calib is not None:
        print(f"[{block_name}] PCA calibration loaded.")
    else:
        print(f"[{block_name}] No PCA calibration — hand mesh will not be PCA-transformed.")

    hand_motion_path: Optional[Path] = paths["hand_motion_path"]
    if hand_motion_path is None or not hand_motion_path.exists():
        print(f"[{block_name}] No hand motion NPZ — hand mesh disabled.")
        hand_motion_path = None
    else:
        print(f"[{block_name}] Hand motion NPZ found.")

    print(f"[{block_name}] Launching PostprocessedSceneViewer (advanced mode)...")
    app = QApplication.instance() or QApplication(sys.argv)

    viewer = PostprocessedSceneViewer(
        postprocessed_csv_path=paths["contact_projected_csv"],
        forearm_ply_path=paths["forearm_pca_ply"],
        recording_name=paths["recording_name"],
        mode="advanced",
        hand_motion_path=hand_motion_path,
        icp_schedule=icp_schedule,
        pca_calib=pca_calib,
    )
    viewer.show()
    app.exec_()
    QCoreApplication.processEvents()

    dag_handler.mark_completed(task_name)


# ---------------------------------------------------------------------------
# Session-level viewers
# ---------------------------------------------------------------------------


def run_postprocessing_stage_viewer(
    session_map: Dict[str, List[KinectConfig]],
    dag_handler: DagConfigHandler,
) -> None:
    """Launch PostprocessingStageViewer once for the whole batch.

    Session-level, like ``run_forearm_stage_inspector`` beside it: one window
    with session, block and stage dropdowns, rather than one window per block
    opened sequentially (99 of them for the full 11-session DAG).

    **Nothing is read here.**  The index carries identifiers only; a block's
    stage paths — including the Open3D load of its reference forearm — are
    resolved by the closure below when the user selects that block, and the six
    depth-field loaders it builds still read nothing until a stage is opened.
    """
    task_name = "view_postprocessing_stages"
    print(f"==> Checking task: {task_name}")
    if not dag_handler.can_run(task_name):
        print(f"Task '{task_name}' disabled — skipping.")
        return

    block_index = build_session_block_index(session_map)

    # ONE bounded cache for the whole window, sized to the number of *stages*.
    # Deliberately not one per block: 99 blocks x 6 stages is 594 sidecars at
    # ~12 MB each, and a per-block cache would make residency a property of how
    # many blocks the user browsed rather than of this constant.
    depth_field_cache = BoundedContactDepthFieldCache(
        maxsize=STAGE_DEPTH_FIELD_CACHE_SIZE
    )

    def _resolve_selected_block(entry: BlockEntry) -> List[StagePaths]:
        return resolve_stage_paths(entry.config, depth_field_cache)

    print(
        f"Launching PostprocessingStageViewer for {block_index.n_sessions} "
        f"session(s), {len(block_index)} block(s)..."
    )
    app = QApplication.instance() or QApplication(sys.argv)
    viewer = PostprocessingStageViewer(block_index, _resolve_selected_block)
    viewer.show()
    app.exec_()
    QCoreApplication.processEvents()
    dag_handler.mark_completed(task_name)


def run_forearm_stage_inspector(
    session_map: Dict[str, List[KinectConfig]],
    dag_handler: DagConfigHandler,
) -> None:
    """Launch ForearmStageInspector for all sessions in *session_map*.

    Checks can_run("view_forearm_stage_inspector") before opening the viewer.
    Resolves all PLY paths from the session map and opens a single window
    that lets the user navigate sessions and stages via dropdowns.
    """
    task_name = "view_forearm_stage_inspector"
    if not dag_handler.can_run(task_name):
        print(f"Task '{task_name}' disabled — skipping.")
        return

    stage_index = resolve_all_session_stage_paths(session_map)
    print(
        f"Launching ForearmStageInspector for {len(stage_index)} session(s)..."
    )
    app = QApplication.instance() or QApplication(sys.argv)
    viewer = ForearmStageInspector(stage_index)
    viewer.show()
    app.exec_()
    QCoreApplication.processEvents()
    dag_handler.mark_completed(task_name)


# ---------------------------------------------------------------------------
# Batch dispatcher
# ---------------------------------------------------------------------------

def run_batch_sequentially(
    block_files: list[Path],
    project_data_root: Path,
    dag_config_path: Path,
) -> None:
    """Run the viewer for each block config file sequentially."""
    from collections import defaultdict

    dag_handler_template = DagConfigHandler(dag_config_path)

    # First pass: load all configs and group by session_id for session-level tasks.
    session_map: Dict[str, List[KinectConfig]] = defaultdict(list)
    loaded_configs: List[tuple] = []
    for block_file in block_files:
        try:
            config_data = KinectConfigFileHandler.load_and_resolve_config(block_file)
            config = KinectConfig(config_data=config_data, database_path=project_data_root)
            session_map[config.session_id].append(config)
            loaded_configs.append((block_file, config))
        except Exception as exc:
            print(f"Failed to initialise session {block_file.name}: {exc}")

    # Session-level viewers (one window each, for all sessions)
    run_forearm_stage_inspector(dict(session_map), dag_handler_template)
    run_postprocessing_stage_viewer(dict(session_map), dag_handler_template)

    # Per-block viewers
    for block_file, config in loaded_configs:
        print(f"--- Opening block: {block_file.name} ---")
        dag_handler_instance = dag_handler_template.copy()
        run_single_session_pipeline(config, dag_handler_instance)
        run_single_session_pipeline_advanced(config, dag_handler_instance)

    print("All postprocessed viewer sessions completed.")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    _parser = argparse.ArgumentParser()
    _parser.add_argument("--dag-config", type=Path, required=True)
    _args = _parser.parse_args()

    project_data_root = path_tools.get_project_data_root()
    configs_dir = Path("configs")
    dag_config_path = _args.dag_config

    try:
        main_dag_handler = DagConfigHandler(dag_config_path)
        entries = main_dag_handler.get_parameter("kinect_configs")
        block_files = resolve_session_configs(entries, configs_dir / "kinect_configs")
    except FileNotFoundError:
        print(f"DAG config not found at '{dag_config_path}'.")
        sys.exit(1)

    print("Launching Postprocessed Viewer batch (sequential).")
    run_batch_sequentially(
        block_files=block_files,
        project_data_root=project_data_root,
        dag_config_path=dag_config_path,
    )
