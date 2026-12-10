import argparse
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional
from multiprocessing import freeze_support

# Setup a basic logger
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

import utils.path_tools as path_tools
from utils import DagConfigHandler

from utils.pipeline.session_config_resolver import resolve_session_configs
from primary_processing import (
    KinectConfigFileHandler,
    KinectConfig,
)
from _4_merging import (
    BlockFiles,
    FramePlacementTaskConfig,
    MergedBlockFiles,
    MergedOutputConfig,
    align_and_merge_neural_and_kinect,
    place_frames_on_nerve_ttl_blocks,
    filter_block_by_neural_quality,
    filter_contact_depth_field_by_neural_quality,
)

# --- Data Structures ---

@dataclass
class PipelineResult:
    """
    Structured return object for the session pipeline.
    Eliminates raw dictionary passing.
    """
    status: str
    session_id: str
    block_name: str
    session_merged_output_dir: Path
    block_output_path: Optional[Path] = None
    error: Optional[str] = None

# --- Helper Functions ---

MERGE_METHOD_FRAME_PLACEMENT = "frame_placement"
MERGE_METHOD_LEGACY = "legacy"
MERGE_METHODS = (MERGE_METHOD_FRAME_PLACEMENT, MERGE_METHOD_LEGACY)


def resolve_merge_method(dag_handler: DagConfigHandler) -> str:
    """
    Merge method of the DAG parameter `merge_method` (default: frame_placement).

    frame_placement: `place_frames_on_nerve_ttl` places each camera frame on the nerve
    TTL; outputs go under the DAG's `merged_root_dirname` (3_merged).
    legacy: `align_and_merge_neural_and_kinect` (whole-recording lag); outputs go
    under the DAG's `legacy_merged_root_dirname` (3_merged_legacy), never under
    `merged_root_dirname`.
    """
    method = dag_handler.get_parameter("merge_method", MERGE_METHOD_FRAME_PLACEMENT)
    if method not in MERGE_METHODS:
        raise ValueError(f"merge_method {method!r} not in {MERGE_METHODS}")
    return method


def _required_root(dag_handler: DagConfigHandler, key: str, needed_for: str) -> str:
    """DAG parameter naming a root folder; a missing or empty value is an error."""
    root = dag_handler.get_parameter(key)
    if not root:
        raise ValueError(f"{key} is required when {needed_for}")
    return root


def resolve_legacy_merged_root_dirname(dag_handler: DagConfigHandler) -> str:
    """
    Root of the legacy (whole-recording-lag) merge output, `legacy_merged_root_dirname`.

    Raises when it is missing or equal to `merged_root_dirname`: the legacy merge
    must never write into the root of the frame placement dataset.
    """
    legacy_root = _required_root(dag_handler, "legacy_merged_root_dirname", "merge_method is legacy")
    if legacy_root == dag_handler.get_parameter("merged_root_dirname"):
        raise ValueError(
            f"legacy_merged_root_dirname {legacy_root!r} equals merged_root_dirname: "
            "the legacy merge would overwrite the frame placement dataset"
        )
    return legacy_root


def resolve_merged_root_dirname(dag_handler: DagConfigHandler) -> str:
    """
    Merged root every output of the run goes under: `merged_root_dirname` for
    frame_placement, `legacy_merged_root_dirname` for legacy (guarded to differ
    from `merged_root_dirname`).
    """
    if resolve_merge_method(dag_handler) == MERGE_METHOD_LEGACY:
        return resolve_legacy_merged_root_dirname(dag_handler)
    root = _required_root(dag_handler, "merged_root_dirname", "merge_method is frame_placement")
    if root == dag_handler.get_parameter("legacy_merged_root_dirname"):
        resolve_legacy_merged_root_dirname(dag_handler)  # raises the equal-roots error
    return root


def resolve_schema_reference_root_dirname(dag_handler: DagConfigHandler) -> str:
    """
    Root holding the column-header reference merged CSVs, `schema_reference_root_dirname`
    (the legacy merge output, 3_merged_legacy). No fallback when it is missing.
    """
    return _required_root(dag_handler, "schema_reference_root_dirname", "frame placement writes a merged CSV")


def resolve_session_merged_dir(
    config: KinectConfig, merged_root_dirname: Optional[str] = None
) -> Path:
    """
    Session output directory of the merging stage.

    Without `merged_root_dirname` this is the configured `session_merged_output_dir`
    (`3_merged/<session>`). With it, the same session folder under another merged
    root of the project data root (e.g. `3_merged_legacy`).
    """
    session_dir = config.session_merged_output_dir
    if merged_root_dirname is None:
        return session_dir
    return session_dir.parent.parent / merged_root_dirname / session_dir.name


def resolve_filenames(
    config: KinectConfig,
    merged_root_dirname: Optional[str] = None,
    schema_reference_root_dirname: Optional[str] = None,
) -> Dict[str, Path]:
    """
    Centralizes all file naming conventions. 
    Decouples logic from string formatting.

    `merged_root_dirname` (DAG parameter, read once by the caller) moves every
    merging output (merged, filtered, depth field, frame-placement sidecar) to
    that root; None keeps the configured `session_merged_output_dir`. Inputs stay
    where they are. The header-only column reference (`schema_reference_path`) is read
    from `schema_reference_root_dirname` (None keeps the configured session dir).
    """
    session_merged_dir = resolve_session_merged_dir(config, merged_root_dirname)
    block_label = f"{config.session_id}_semicontrolled_{config.block_id}"

    # Input: Nerve Data
    nerve_name = f"{config.session_id}_semicontrolled_{config.block_id}_nerve.csv"
    
    # Input: Kinect Data — prefer registered version when available
    registered_name = f"{config.source_video.stem}_unified_registered.csv"
    registered_path = config.video_processed_output_dir / registered_name
    if registered_path.exists():
        kinect_path = registered_path
    else:
        kinect_name = f"{config.source_video.stem}_unified.csv"
        kinect_path = config.video_processed_output_dir / kinect_name

    # Output: Merged Block Data
    output_name = f"{config.session_id}_semicontrolled_{config.block_id}_merged_data.csv"

    # Output: Merged Block Data, stripped of Not2Use trials
    filtered_dir = session_merged_dir / "blocks_filtered"

    # Input: Space-1 per-vertex contact depth field sidecar (preprocessing artifact).
    # Note the two block-id spellings are BOTH config attributes and are used as-is:
    # `source_video.stem` carries `block-order02` while `config.block_id` carries
    # `block-order-02`. No string surgery converts between them.
    depth_field_name = f"{config.source_video.stem}_contact_depth_field.parquet"

    # Output: the same depth field reduced to the neurally usable frames
    depth_field_output_name = (
        f"{config.session_id}_semicontrolled_{config.block_id}_contact_depth_field.parquet"
    )

    # Frame placement inputs: the nerve CSV before the conduction-velocity
    # adjustment (the fit reads the unshifted TTL; the merged writer applies the
    # rounded lag itself), and the LED ROI clip beside the LED analysis.
    nerve_block_order_path = (
        config.nerve_processed_dir.parent.parent / "2_block-order" / config.session_id / nerve_name
    )
    roi_clip_path = (
        config.video_processed_output_dir / "temporal_segmentation" / "LED"
        / f"{config.source_video.stem}_LED_roi.mp4"
    )

    return {
        "session_merged_dir": session_merged_dir,
        "nerve_path": config.nerve_processed_dir / nerve_name,
        "nerve_block_order_path": nerve_block_order_path,
        "roi_clip_path": roi_clip_path,
        "frame_placement_sidecar_path": (
            session_merged_dir / "frame_placement" / f"{block_label}_frame_placement.csv"
        ),
        # Header-only column reference for the new merged CSV: the legacy merge.
        "schema_reference_path": (
            resolve_session_merged_dir(config, schema_reference_root_dirname)
            / "blocks_merged" / output_name
        ),
        "kinect_path": kinect_path,
        "output_path": session_merged_dir / "blocks_merged" / output_name,
        "filtered_csv_path": filtered_dir / output_name,
        "depth_field_path": (
            config.video_processed_output_dir / "kinematics_analysis" / depth_field_name
        ),
        "depth_field_output_path": filtered_dir / depth_field_output_name,
    }

# --- Individual Flows ---

# Stage 9: Unify Dataset
def unify_dataset(
    kinect_data_path: Path,
    nerve_data_path: Path,
    output_file_path: Path,
    *,
    force_processing: bool = False
) -> Path:
    """
    Merges Kinect contact data with Nerve data (Block-level Unification).
    """
    
    # Create parent directory if it doesn't exist
    output_file_path.parent.mkdir(parents=True, exist_ok=True)

    logger.info(f"[{output_file_path.parent.name}] Merging datasets...")
    logger.info(f"   - Kinect: {kinect_data_path.name}")
    logger.info(f"   - Nerve:  {nerve_data_path.name}")
    
    align_and_merge_neural_and_kinect(
        kinect_data_path,
        nerve_data_path,
        output_file_path,
        force_processing=force_processing
    )
    return output_file_path


# Stage 9 (alternative): Place camera frames on the nerve TTL
def place_frames_on_nerve_ttl_flow(
    paths: Dict[str, Path],
    dag_handler: DagConfigHandler,
    *,
    force_processing: bool = False,
) -> Path:
    """
    Fits the frame offset of one block and writes its sidecar and merged CSV.

    Every parameter comes from the DAG config. Raises FramePlacementError when
    the block fails acceptance (no merged CSV is written then).
    """
    parameters = dag_handler.parameters
    metadata_param = parameters.get("nerve_metadata_csv")
    if not metadata_param:
        raise ValueError("nerve_metadata_csv parameter is not configured in DAG YAML")
    metadata_csv = Path(metadata_param)
    if not metadata_csv.is_absolute():
        # session dir is <data root>/<merged root>/<session>
        metadata_csv = paths["session_merged_dir"].parents[1] / metadata_csv

    nerve_csv = paths["nerve_block_order_path"]
    block = BlockFiles(
        label=paths["output_path"].name.removesuffix("_merged_data.csv"),
        camera_csv=paths["kinect_path"],
        nerve_csv=nerve_csv,
        roi_clip=paths["roi_clip_path"],
        sidecar_csv=paths["frame_placement_sidecar_path"],
        merge=MergedBlockFiles(
            merged_csv=paths["output_path"],
            schema_reference_csv=paths["schema_reference_path"],
            nerve_metadata_csv=metadata_csv,
            # Same unit-name rule as the conduction-velocity step.
            unit_name=nerve_csv.stem.split("_")[1],
        ),
    )
    place_frames_on_nerve_ttl_blocks(
        [block],
        FramePlacementTaskConfig.from_parameters(parameters),
        MergedOutputConfig.from_parameters(parameters),
        force_processing=force_processing,
    )
    return paths["output_path"]


def run_frame_placement_task(
    paths: Dict[str, Path],
    dag_handler: DagConfigHandler,
    *,
    force_processing: bool = False,
) -> Path:
    """Checks the frame placement inputs exist, then fits and writes one block."""
    for key in ("kinect_path", "nerve_block_order_path", "roi_clip_path"):
        if not paths[key].exists():
            raise FileNotFoundError(f"Input not found ({key}): {paths[key]}")
    return place_frames_on_nerve_ttl_flow(
        paths, dag_handler, force_processing=force_processing
    )


def task_can_run(dag_handler: DagConfigHandler, task_name: str) -> bool:
    """True when the DAG defines the task and it is enabled with its dependencies done.

    A task a DAG does not define is skipped silently (the two integration DAGs
    differ in their first task).
    """
    return task_name in dag_handler.tasks and dag_handler.can_run(task_name)


# Stage 11: Filter by Neural Quality
def filter_by_neural_quality_flow(
    merged_csv: Path,
    output_csv: Path,
    xlsx_path: Path,
    *,
    force_processing: bool = False,
    discard_from_first_not2use: bool = True,
) -> Path:
    """
    Flow to filter a single block's merged CSV by removing Not2Use trials.
    """
    logger.info(f"[{merged_csv.name}] Filtering by neural quality xlsx: {xlsx_path.name}")
    return filter_block_by_neural_quality(
        input_csv=merged_csv,
        output_csv=output_csv,
        xlsx_path=xlsx_path,
        force_processing=force_processing,
        discard_from_first_not2use=discard_from_first_not2use,
    )


# Stage 12: Filter Contact Depth Field by Neural Quality
def filter_contact_depth_field_by_neural_quality_flow(
    depth_field_path: Path,
    filtered_csv_path: Path,
    output_path: Path,
    *,
    force_processing: bool = False,
) -> Optional[Path]:
    """
    Flow to reduce a block's Space-1 contact depth field to the frames that
    survived the neural-quality filter applied to the merged CSV.
    """
    logger.info(
        f"[{depth_field_path.name}] Filtering depth field by surviving frames "
        f"of {filtered_csv_path.name}"
    )
    return filter_contact_depth_field_by_neural_quality(
        depth_field_path=depth_field_path,
        filtered_csv_path=filtered_csv_path,
        output_path=output_path,
        force_processing=force_processing,
    )


def run_single_session_pipeline(
    config: KinectConfig,
    dag_handler: DagConfigHandler
) -> PipelineResult:
    """
    Processes a single dataset block.
    Returns a PipelineResult object instead of a raw dict.
    """
    block_name = config.source_video.stem
    logger.info(f"🚀 Starting pipeline for block: {block_name}")
    
    is_legacy = resolve_merge_method(dag_handler) == MERGE_METHOD_LEGACY
    paths = resolve_filenames(
        config,
        resolve_merged_root_dirname(dag_handler),
        None if is_legacy else resolve_schema_reference_root_dirname(dag_handler),
    )
    output_file_path = paths["output_path"]

    # --- Stage 5: Data Integration (Block Unification) + Neural Quality Filter ---
    try:
        # The merge step: `unify_dataset` runs the method chosen by `merge_method`.
        task_name = 'unify_dataset'
        if task_can_run(dag_handler, task_name):
            logger.info(f"[{block_name}] ==> Running task: {task_name}")
            options = dag_handler.get_task_options(task_name)
            force = options.get('force_processing', False)

            if resolve_merge_method(dag_handler) == MERGE_METHOD_LEGACY:
                # Validation
                if not paths["kinect_path"].exists():
                    raise FileNotFoundError(f"Kinect data not found: {paths['kinect_path']}")
                if not paths["nerve_path"].exists():
                    raise FileNotFoundError(f"Nerve data not found: {paths['nerve_path']}")

                unify_dataset(
                    kinect_data_path=paths["kinect_path"],
                    nerve_data_path=paths["nerve_path"],
                    output_file_path=output_file_path,
                    force_processing=force
                )
            else:
                run_frame_placement_task(paths, dag_handler, force_processing=force)

            dag_handler.mark_completed(task_name)

        # --- Place frames on the nerve TTL (task of the dedicated frame placement DAG) ---
        task_name = 'place_frames_on_nerve_ttl'
        if task_can_run(dag_handler, task_name):
            logger.info(f"[{block_name}] ==> Running task: {task_name}")
            options = dag_handler.get_task_options(task_name)
            run_frame_placement_task(
                paths, dag_handler, force_processing=options.get('force_processing', False)
            )

            dag_handler.mark_completed(task_name)

        # --- Filter by Neural Quality ---
        task_name = 'filter_by_neural_quality'
        if task_can_run(dag_handler, task_name):
            logger.info(f"[{block_name}] ==> Running task: {task_name}")

            xlsx_param = dag_handler.get_parameter('neural_quality_xlsx')
            if not xlsx_param:
                raise ValueError(f"neural_quality_xlsx parameter is not configured in DAG YAML")

            xlsx_path = Path(xlsx_param)
            if not xlsx_path.is_absolute():
                xlsx_path = config.session_merged_output_dir.parents[1] / xlsx_path
            if not xlsx_path.exists():
                raise FileNotFoundError(f"neural_quality_xlsx not found: {xlsx_path}")

            options = dag_handler.get_task_options(task_name)
            force = options.get('force_processing', False)
            discard_from_first = options.get('discard_from_first_not2use', True)

            filter_by_neural_quality_flow(
                merged_csv=output_file_path,
                output_csv=paths["filtered_csv_path"],
                xlsx_path=xlsx_path,
                force_processing=force,
                discard_from_first_not2use=discard_from_first,
            )

            dag_handler.mark_completed(task_name)

        # --- Filter Contact Depth Field by Neural Quality ---
        task_name = 'filter_contact_depth_field_by_neural_quality'
        if task_can_run(dag_handler, task_name):
            logger.info(f"[{block_name}] ==> Running task: {task_name}")

            options = dag_handler.get_task_options(task_name)
            force = options.get('force_processing', False)

            filter_contact_depth_field_by_neural_quality_flow(
                depth_field_path=paths["depth_field_path"],
                filtered_csv_path=paths["filtered_csv_path"],
                output_path=paths["depth_field_output_path"],
                force_processing=force,
            )

            dag_handler.mark_completed(task_name)

    except Exception as e:
        logger.error(f"❌ Pipeline failed for {block_name}: {e}")
        return PipelineResult(
            status="failed",
            session_id=config.session_id,
            block_name=block_name,
            session_merged_output_dir=paths["session_merged_dir"],
            error=str(e)
        )

    logger.info(f"✅ Pipeline finished successfully for block: {block_name}")
    
    return PipelineResult(
        status="success",
        session_id=config.session_id,
        block_name=block_name,
        session_merged_output_dir=paths["session_merged_dir"],
        block_output_path=output_file_path
    )

# --- Main Dispatcher ---

def run_batch_processing(
    block_files: list[Path],
    project_data_root: Path,
    dag_config_path: Path,
    parallel: bool
):
    """
    Dispatches pipeline runs sequentially for all session configs found in a directory.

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

    dag_handler_template = DagConfigHandler(dag_config_path)

    logger.info(f"🚀 Starting batch processing for {len(block_files)} sessions in SEQUENTIAL mode.")

    for block_file in block_files:
        try:
            config_data = KinectConfigFileHandler.load_and_resolve_config(block_file)
            validated_config = KinectConfig(config_data=config_data, database_path=project_data_root)
            dag_handler_instance = dag_handler_template.copy()

            run_single_session_pipeline(
                config=validated_config,
                dag_handler=dag_handler_instance
            )

        except Exception as e:
            logger.error(f"Failed to initialize config for {block_file}: {e}")

    logger.info("✅ All batch processing tasks have finished.")

# --- Entry Point ---

def setup_environment():
    """Handles filesystem setup and configuration path resolution."""
    project_data_root = path_tools.get_project_data_root()
    configs_dir = Path("configs")
    return project_data_root, configs_dir

def main():
    freeze_support()
    parser = argparse.ArgumentParser()
    parser.add_argument("--dag-config", type=Path, required=True)
    args = parser.parse_args()
    dag_config_path = args.dag_config
    project_data_root, configs_dir = setup_environment()

    print("🛠️  Initializing Merging Pipeline...")

    try:
        main_dag_handler = DagConfigHandler(dag_config_path)
        is_parallel = main_dag_handler.get_parameter('parallel_execution', False)
        entries = main_dag_handler.get_parameter('kinect_configs')
        block_files = resolve_session_configs(entries, configs_dir / "kinect_configs")

    except Exception as e:
        print(f"❌ Initialization Error: {e}")
        exit(1)

    run_batch_processing(
        block_files=block_files,
        project_data_root=project_data_root,
        dag_config_path=dag_config_path,
        parallel=is_parallel
    )

if __name__ == "__main__":
    main()