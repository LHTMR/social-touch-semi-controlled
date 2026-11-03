import argparse
import os
import logging
from pathlib import Path
from datetime import datetime
import time
import traceback
from multiprocessing import Queue, freeze_support

# Setup a basic logger
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

import utils.path_tools as path_tools
from utils import DagConfigHandler, PipelineMonitor, TaskExecutor
from utils.pipeline.pipeline_dependency_error import PipelineDependencyError

# Importing primary processing modules
from primary_processing import (
    KinectConfigFileHandler,
    KinectConfig,
)

from utils.pipeline.session_config_resolver import resolve_session_configs

from _2_primary_processing._2_generate_rgb_depth_video import (
    generate_mkv_stream_analysis,
    extract_depth_to_tiff,
    extract_color_to_mp4
)

from _3_preprocessing._1_sticker_tracking import (
    track_objects_in_video,
    is_2d_stickers_tracking_valid,
    is_correlation_videos_threshold_defined,
    
    generate_standard_roi_size_dataset,
    create_standardized_roi_videos,
    create_color_correlation_videos,
    fit_ellipses_on_correlation_videos,
    adjust_ellipse_centers_to_global_frame,
    consolidate_2d_tracking_data,
    
    extract_stickers_xyz_positions,
    correct_xyz_stickers_motion
)

from _3_preprocessing._2_hand_tracking import (
    track_hands_on_video,
    is_hand_model_valid,
    generate_3d_hand_in_motion
)
from _3_preprocessing._2_hand_tracking.stabilise_hand_motion import stabilise_hand_motion

from _3_preprocessing._3_forearm_extraction import (
    is_forearm_valid,
)

from _3_preprocessing._4_somatosensory_quantification import (
    compute_somatosensory_characteristics,
    label_contact_groups
)

from _3_preprocessing._5_led_tracking import (
    generate_led_roi,
    track_led_states_changes,
    validate_and_correct_led_timing_from_stimuli
)

from _3_preprocessing._6_metadata_matching import (
    calculate_trial_id,
    generate_stimuli_metadata_to_data,
    find_single_touches
)

from _3_preprocessing._7_unification import unify_datasets


# --- 3. Sub-Flows (Formerly Tasks) ---

# Stage 0: Analyse MKV video
def validate_mkv_video(source_video: Path, output_dir: Path, *, force_processing: bool = False) -> Path:
    print(f"[{output_dir.name}] Analysing MKV video...")
    analysis_csv_path = output_dir / "mkv_analysis_report.csv"
    return generate_mkv_stream_analysis(source_video, analysis_csv_path, force_processing=force_processing)

# Stage 1: Generate RGB Video
def generate_rgb_video(source_video: Path, output_dir: Path, *, force_processing: bool = False) -> Path:
    print(f"[{output_dir.name}] Generating RGB video...")
    base_filename = os.path.splitext(os.path.basename(source_video))[0]
    rgb_path = output_dir / f"{base_filename}.mp4"
    rgb_video_path = extract_color_to_mp4(source_video, rgb_path, force_processing=force_processing)
    return Path(rgb_video_path) if not isinstance(rgb_video_path, Path) else rgb_video_path

# Stage 2: Generate Depth Images
def generate_depth_images(source_video: Path, output_dir: Path, *, force_processing: bool = False) -> Path:
    print(f"[{output_dir.name}] Generating depth images...")
    depth_dir = output_dir / source_video.name.replace(".mkv", "_depth")
    extract_depth_to_tiff(source_video, depth_dir, force_processing=force_processing)
    return depth_dir

# Stage 3: Track LED Blinking
def track_led_blinking(video_path: Path, stimulus_metadata: Path, output_dir: Path, *, force_processing: bool = False) -> Path:
    print(f"[{output_dir.name}] Tracking LED blinking...")
    name_baseline = video_path.stem + "_LED"
    
    roi_metadata_path = output_dir / (name_baseline + "_roi_metadata.json")
    roi_video_path = output_dir / (name_baseline + "_roi.mp4")
    # Function usage
    generate_led_roi(video_path, roi_metadata_path, roi_video_path, force_processing=force_processing)
    
    csv_led_path = output_dir / (name_baseline + ".csv")
    metadata_led_state_path = output_dir / (name_baseline + "_metadata.json")
    track_led_states_changes(roi_video_path, csv_led_path, metadata_led_state_path, force_processing=force_processing)

    csv_led_path_corrected = output_dir / (name_baseline + "_corrected.csv")
    validate_and_correct_led_timing_from_stimuli(csv_led_path, stimulus_metadata, csv_led_path_corrected, force_processing=force_processing)

    return csv_led_path_corrected

# Stage 5: Validate Forearm Extraction
def validate_forearm_extraction(session_output_dir: Path) -> Path:
    print(f"[{session_output_dir.name}] Validating forearm extraction...")
    is_valid = is_forearm_valid(session_output_dir / "forearm_pointclouds", verbose=True)
    if not is_valid:
        raise PipelineDependencyError("Forearm needs to be manually extracted first.", "manual (forearm extraction)")
    # Returning the boolean status directly, as it does not produce a file path for downstream tasks.
    return is_valid

# Stage 5: Validate Hand Extraction
def validate_hand_extraction(rgb_video_path: Path, hand_models_dir: Path, expected_labels: list, output_dir: Path) -> Path:
    print(f"[{output_dir.name}] Validating hand extraction...")
    name_baseline = rgb_video_path.stem + "_handmodel"
    metadata_path = output_dir / (name_baseline + "_metadata.json")
    is_valid, errors = is_hand_model_valid(metadata_path, hand_models_dir, expected_labels, verbose=True)
    if not is_valid:
        raise PipelineDependencyError("Hand model needs to be manually extracted first (or generation failed).", "manual (hand model assignment)")
    return is_valid

# --- REFACTORED: Track Stickers Raw Flow ---
# Stage 6a: Track Stickers (Raw 2D)
def track_stickers_raw_flow(
    rgb_video_path: Path, 
    output_dir: Path, 
    *, 
    force_processing: bool = False
) -> tuple[Path, Path]:
    print(f"[{output_dir.name}] Tracking stickers (Raw 2D)...")
    name_baseline = rgb_video_path.stem + "_handstickers"
    metadata_roi_path = output_dir / (name_baseline + "_roi_metadata.json")
    stickers_roi_csv_path = output_dir / (name_baseline + "_roi_tracking.csv")
    
    track_objects_in_video(rgb_video_path, metadata_roi_path, output_path=stickers_roi_csv_path, force_processing=force_processing)
    
    if not is_2d_stickers_tracking_valid(metadata_roi_path):
        raise PipelineDependencyError("2D sticker tracking has not been manually validated. Cannot continue the pipeline.", "manual (review 2D stickers)")

    return stickers_roi_csv_path, metadata_roi_path

# --- REFACTORED: Refine Sticker Features Flow ---
# Stage 6b: Refine Sticker Features
def refine_sticker_features_flow(
    rgb_video_path: Path,
    output_dir: Path,
    stickers_roi_csv_path: Path,
    *,
    force_processing: bool = False,
    monitor: bool = False
) -> tuple[Path | None, bool]:
    print(f"[{output_dir.name}] Refining sticker features...")
    name_baseline = rgb_video_path.stem + "_handstickers"
    
    # Redundant check, but good for safety if run standalone
    metadata_roi_path = output_dir / (name_baseline + "_roi_metadata.json")
    if not metadata_roi_path.exists():
        raise ValueError("Metadata ROI path missing. Ensure raw tracking is complete.")

    roi_unified_csv_path = output_dir / (name_baseline + "_roi_standard_size.csv")
    generate_standard_roi_size_dataset(stickers_roi_csv_path, roi_unified_csv_path)
    corrmap_video_base_path = output_dir / (name_baseline + "_roi_unified.mp4")
    create_standardized_roi_videos(roi_unified_csv_path, rgb_video_path, corrmap_video_base_path, force_processing=force_processing)
    
    metadata_colorspace_path = output_dir / (name_baseline + "_colorspace_metadata.json")
    binary_video_base_path = output_dir / (name_baseline + "_corrmap.mp4")
    create_color_correlation_videos(corrmap_video_base_path, metadata_colorspace_path, binary_video_base_path, force_processing=force_processing, monitor=monitor)
    
    if not is_correlation_videos_threshold_defined(metadata_colorspace_path):
        raise PipelineDependencyError("Correlation videos threshold has not been manually validated.", "manual (review color threshold)")

    fit_ellipses_path = output_dir / (name_baseline + "_ellipses.csv")
    fit_ellipses_on_correlation_videos(
        video_path=binary_video_base_path,
        md_path=metadata_colorspace_path,
        output_path=fit_ellipses_path,
        force_processing=force_processing)
    
    adj_ellipses_path = output_dir / (name_baseline + "_ellipses_center_adjusted.csv")
    adjust_ellipse_centers_to_global_frame(
        roi_unified_csv_path,
        fit_ellipses_path,
        output_csv_path=adj_ellipses_path,
        force_processing=force_processing
    )

    final_csv_path = output_dir / (name_baseline + "_summary_2d_coordinates.csv")
    consolidate_2d_tracking_data(
        roi_unified_csv_path,
        adj_ellipses_path,
        output_csv_path=final_csv_path,
        score_threshold=0.3,
        force_processing=force_processing
    )

    return final_csv_path, True

# Stage 6: Generate XYZ Sticker Positions (3D)
def generate_xyz_stickers(
    stickers_2d_path: Path, 
    source_video: Path, 
    output_dir: Path, 
    *, 
    force_processing: bool = False
) -> Path:
    print(f"[{output_dir.name}] Generating XYZ sticker positions (3D)...")
    name_baseline = stickers_2d_path.stem.replace('_summary_2d_coordinates', '')
    result_csv_path = output_dir / (name_baseline + "_xyz_tracked.csv")
    result_md_path = output_dir / (name_baseline + "_xyz_tracked_metadata.json")
    method = "centroid"

    extract_stickers_xyz_positions(
        source_video, 
        stickers_2d_path,
        method,
        result_csv_path,
        result_md_path,
        force_processing=force_processing
    )
    return result_csv_path

# Stage 6c: Correct XYZ Sticker Motion
def correct_xyz_stickers_motion_flow(
    stickers_xyz_path: Path,
    output_dir: Path,
    *,
    mode: str = "correct",
    filter_method: str = "butterworth",
    filter_params: dict | None = None,
    outlier_detection: dict | None = None,
    force_processing: bool = False,
) -> Path:
    print(f"[{output_dir.name}] Correcting XYZ sticker motion (mode='{mode}')...")
    name_baseline = stickers_xyz_path.stem.replace("_xyz_tracked", "")
    corrected_csv_path = output_dir / (name_baseline + "_xyz_corrected.csv")
    diagnostics_dir = output_dir / "xyz_correction_diagnostics"

    correct_xyz_stickers_motion(
        input_csv_path=stickers_xyz_path,
        output_csv_path=corrected_csv_path,
        diagnostics_dir=diagnostics_dir,
        mode=mode,
        filter_method=filter_method,
        filter_params=filter_params,
        outlier_detection=outlier_detection,
        force_processing=force_processing,
    )

    if mode == "correct":
        return corrected_csv_path
    # Compare mode: no corrected CSV — downstream still uses the raw path
    return stickers_xyz_path


# --- REFACTORED: Track Hands Model Flow ---
# Stage 7a: Track Hands Model
def track_hands_model_flow(
    rgb_video_path: Path,
    output_dir: Path,
    *,
    force_processing: bool = False,
    keep_stale: bool = False,
) -> Path:
    print(f"[{output_dir.name}] Tracking Hands Model...")
    name_baseline = rgb_video_path.stem + "_handmodel"
    tracked_hands_path = output_dir / (name_baseline + "_tracked_hands.pkl")
    roi_path = output_dir / (name_baseline + "_roi.json")

    track_hands_on_video(
        rgb_video_path,
        tracked_hands_path,
        force_processing=force_processing,
        roi_path=roi_path,
        keep_stale=keep_stale,
    )

    return tracked_hands_path

# --- REFACTORED: Generate 3D Hand Motion Flow ---
# Stage 7b: Generate 3D Hand in Motion
def generate_3d_hand_in_motion_flow(
    rgb_video_path: Path, 
    tracked_hands_path: Path, 
    stickers_xyz_path: Path, 
    output_dir: Path, 
    *, 
    force_processing: bool = False
) -> tuple[Path, Path]:
    print(f"[{output_dir.name}] Generating 3D hand motion...")
    name_baseline = rgb_video_path.stem + "_handmodel"
    
    # Check if tracking exists (safety check if run out of order)
    if not tracked_hands_path.exists():
        raise PipelineDependencyError(f"Tracked hands file not found: {tracked_hands_path}", "auto (track hands model)")

    hands_curated_path = output_dir / (name_baseline + "_tracked_hands_curated.pkl")
    if not hands_curated_path.with_name(hands_curated_path.name + ".SUCCESS").exists():
        raise PipelineDependencyError("Hand models need to be manually assessed first.", "manual (curate hand models)")
    
    metadata_path = Path(output_dir / (name_baseline + "_metadata.json"))
    if not metadata_path.exists():
        raise PipelineDependencyError("Stickers location on the hand model must be manually assessed first.", "manual (hand model assignment)")

    out_motion_npz_path = output_dir / (name_baseline + "_motion.npz")
    out_motion_csv_path = output_dir / (name_baseline + "_motion.csv")
    
    generate_3d_hand_in_motion(
        stickers_xyz_path, 
        hands_curated_path, 
        metadata_path, 
        out_motion_npz_path, 
        out_motion_csv_path, 
        force_processing=force_processing)

    return out_motion_npz_path, metadata_path

# Stage 7c: Stabilise Hand Motion
def stabilise_hand_motion_flow(
    hand_motion_npz_path: Path,
    output_dir: Path,
    *,
    filter_method: str = "butterworth",
    filter_params: dict | None = None,
    smooth_anchor: bool = True,
    anchor_filter_method: str = "one_euro",
    anchor_filter_params: dict | None = None,
    force_processing: bool = False,
) -> Path:
    print(f"[{output_dir.name}] Stabilising hand-mesh pose stream...")
    name_baseline = hand_motion_npz_path.stem.replace("_motion", "")
    out_stabilised_npz_path = output_dir / (name_baseline + "_motion_stabilised.npz")

    stabilise_hand_motion(
        input_npz_path=hand_motion_npz_path,
        output_npz_path=out_stabilised_npz_path,
        filter_method=filter_method,
        filter_params=filter_params,
        smooth_anchor=smooth_anchor,
        anchor_filter_method=anchor_filter_method,
        anchor_filter_params=anchor_filter_params,
        force_processing=force_processing,
    )

    return out_stabilised_npz_path

# Stage 8: Generate Somatosensory Characteristics
def compute_somatosensory_characteristics_flow(
    hand_motion_npz_path: Path,
    hand_metadata_path: Path,
    session_processed_dir: Path,
    session_id: str,
    current_video_filename: str,
    output_dir: Path,
    *,
    monitor: bool = False,
    force_processing: bool = False
) -> tuple[Path, Path]:
    print(f"[{output_dir.name}] Generating somatosensory characteristics...")
    name_baseline = Path(current_video_filename).stem
    forearm_pointcloud_dir = session_processed_dir / "forearm_pointclouds"
    forearm_metadata_path = forearm_pointcloud_dir / (session_id + "_arm_roi_metadata.json")

    contact_characteristics_path = output_dir / (name_baseline + "_contact_and_kinematic_data.csv")
    # Per-vertex sidecar of the same stem, in the same directory. Derived from
    # path arithmetic alone so the skip check stays resolvable without opening
    # either artifact.
    contact_depth_field_path = output_dir / (name_baseline + "_contact_depth_field.parquet")
    compute_somatosensory_characteristics(
        hand_motion_npz_path,
        hand_metadata_path,
        forearm_metadata_path,
        forearm_pointcloud_dir,
        current_video_filename,
        contact_characteristics_path,
        contact_depth_field_path,
        monitor=monitor,
        force_processing=force_processing
    )
    # Order matters: the registry binds these positionally, and
    # unify_processed_data consumes the CSV as somatosensory_chars_path.
    return contact_characteristics_path, contact_depth_field_path


def label_contact_groups_flow(
    current_video_filename: str,
    output_dir: Path,
    *,
    cluster_eps_mm: float,
    min_cluster_size: int,
    force_processing: bool = False
) -> Path:
    # Same path arithmetic as compute_somatosensory_characteristics_flow, so
    # this task can run while that one is disabled. A disabled parent leaves
    # the CSV in place; a missing CSV raises in the task.
    print(f"[{output_dir.name}] Labelling contact groups...")
    name_baseline = Path(current_video_filename).stem
    return label_contact_groups(
        output_dir / (name_baseline + "_contact_and_kinematic_data.csv"),
        output_dir / (name_baseline + "_contact_group_ids.parquet"),
        cluster_eps_mm=cluster_eps_mm,
        min_cluster_size=min_cluster_size,
        force_processing=force_processing
    )


# Stage 10: Define Trial IDs
def define_trial_ids_flow(rgb_video_path: Path, output_dir: Path, *, force_processing: bool = False) -> Path:
    print(f"[{output_dir.name}] Defining Trial IDs...")
    name_baseline = Path(rgb_video_path).stem
    trial_chunk_path: Path = output_dir / (name_baseline + "_trial-chunks.csv")
    output_path = output_dir / (name_baseline + "_trial-ids.csv")
    
    calculate_trial_id(
        trial_chunk_path=trial_chunk_path,
        output_path=output_path, 
        force_processing=force_processing
    )
    
    return output_path

# Stage 11: Add Stimuli Metadata
def generate_stimuli_metadata_flow(trial_data_path: Path, stimulus_metadata: Path, output_dir: Path, *, force_processing: bool = False) -> tuple[Path, Path]:
    print(f"[{output_dir.name}] Adding Stimuli Metadata...")
    name_baseline = Path(trial_data_path).stem.replace("_trial_ids_only", "")
    output_path = output_dir / (name_baseline + "_with-stimuli-data.csv")
    aligned_output_path = output_dir / (name_baseline + "_with-stimuli-data_frame-aligned.csv")
    
    generate_stimuli_metadata_to_data(trial_id_path=trial_data_path, 
                                      stimuli_path=stimulus_metadata, 
                                      output_path=output_path, 
                                      aligned_output_path=aligned_output_path, 
                                      force_processing=force_processing)
    return output_path, aligned_output_path

# Stage 12: Find Single Touches
def find_single_touches_flow(trial_data_path: Path, stickers_xyz_path: Path, stimuli_metadata_path: Path, output_dir: Path, *, force_processing: bool = False) -> Path:
    print(f"[{output_dir.name}] Finding Single Touches...")
    name_baseline = Path(trial_data_path).stem.replace("_trial-ids", "")
    output_path = output_dir / (name_baseline + "_single-touches-auto.csv")
    find_single_touches(stickers_xyz_path=stickers_xyz_path, 
                        trial_data_path=trial_data_path, 
                        stimuli_metadata_path=stimuli_metadata_path, 
                        output_path=output_path, 
                        force_processing=force_processing)
    
    final_path = output_dir / (name_baseline + "_single-touches-corrected.csv")
    if not final_path.exists():
        # NOTE: This assumes a manual step exists. If purely automated, this logic flaw persists from original.
        raise PipelineDependencyError("Automatic single touches has not been manually validated yet.", "manual (review single touches)")
    
    return final_path
    
# Stage 13: Unify Processed Data
def unify_processed_data_flow(led_path: Path, 
                              contact_path: Path, 
                              trial_path: Path, 
                              single_touch_path: Path, 
                              stimuli_path: Path, 
                              rgb_video_path: Path,
                              output_dir: Path,
                              *,
                              force_processing: bool = False) -> Path:
    print(f"[{output_dir.name}] Unifying all processed data...")
    final_path = output_dir / (Path(rgb_video_path).stem + "_unified.csv")
    unify_datasets(led_path=led_path, contact_path=contact_path, trial_path=trial_path, single_touch_path=single_touch_path, stimuli_path=stimuli_path, output_path=final_path, force_processing=force_processing)
    return final_path

# --- 4. The "Worker" Flow ---
def run_single_session_pipeline(
    config: KinectConfig,
    dag_handler: DagConfigHandler,
    monitor_queue: Queue = None,
    report_file_path: Path = None
):
    block_name = config.source_video.stem
    print(f"🚀 Starting pipeline for block: {block_name}")

    if monitor_queue is not None:
        monitor = PipelineMonitor(
            report_path=report_file_path, stages=list(dag_handler.tasks.keys()), data_queue=monitor_queue
        )
    else:
        monitor = None

    context = {
        "rgb_video_path": config.video_primary_output_dir / f"{config.source_video.stem}.mp4"
    }

    # REFACTORED PIPELINE STAGES
    # Ordered Topologically according to preprocess_workflow_kinect_auto_dag.yaml
    pipeline_stages = [
        # --- Stage 1: LED Signal Extraction ---
        {"name": "track_led_blinking", 
         "func": track_led_blinking, 
         "params": lambda: {"video_path": context.get("rgb_video_path"), 
                            "stimulus_metadata": config.stimulus_metadata, 
                            "output_dir": config.video_processed_output_dir / "temporal_segmentation/LED"}, 
         "outputs": ["led_tracking_path"]},

        # --- Stage 2: Tracking Extraction ---
        {"name": "validate_forearm_extraction", 
         "func": validate_forearm_extraction, 
         "params": lambda: {"session_output_dir": config.session_processed_output_dir},
         "outputs": []}, 

        # --- REFACTORED: Raw Tracking ---
        {"name": "track_stickers_raw", 
         "func": track_stickers_raw_flow, 
         "params": lambda: {"rgb_video_path": context.get("rgb_video_path"), 
                            "output_dir": config.video_processed_output_dir / "handstickers"}, 
         "outputs": ["raw_stickers_roi_csv", "raw_stickers_metadata"]},

        # --- REFACTORED: Feature Refinement ---
        {"name": "refine_sticker_features", 
         "func": refine_sticker_features_flow, 
         "params": lambda: {"rgb_video_path": context.get("rgb_video_path"), 
                            "output_dir": config.video_processed_output_dir / "handstickers",
                            "stickers_roi_csv_path": context.get("raw_stickers_roi_csv")}, 
         "outputs": ["sticker_2d_tracking_path", None]},
         
        {"name": "generate_xyz_stickers",
         "func": generate_xyz_stickers,
         "params": lambda: {"stickers_2d_path": context.get("sticker_2d_tracking_path"),
                            "source_video": config.source_video,
                            "output_dir": config.video_processed_output_dir / "handstickers"},
         "outputs": ["sticker_3d_tracking_path"]},

        {"name": "correct_xyz_stickers_motion",
         "func": correct_xyz_stickers_motion_flow,
         "params": lambda: {"stickers_xyz_path": context.get("sticker_3d_tracking_path"),
                            "output_dir": config.video_processed_output_dir / "handstickers",
                            "mode": dag_handler.get_task_options("correct_xyz_stickers_motion").get("mode", "correct"),
                            "filter_method": dag_handler.get_task_options("correct_xyz_stickers_motion").get("filter_method", "butterworth"),
                            "filter_params": dag_handler.get_task_options("correct_xyz_stickers_motion").get("filter_params"),
                            "outlier_detection": dag_handler.get_task_options("correct_xyz_stickers_motion").get("outlier_detection")},
         "outputs": ["sticker_3d_tracking_path"]},

        # --- Stage 3: Trial Definition & Analysis ---
        {"name": "define_trial_id", 
         "func": define_trial_ids_flow,
         "params": lambda: {"rgb_video_path": context.get("rgb_video_path"), 
                            "output_dir": config.video_processed_output_dir / "temporal_segmentation"},
         "outputs": ["trial_data_path"]},

        {"name": "generate_stimuli_metadata", 
         "func": generate_stimuli_metadata_flow, 
         "params": lambda: {"trial_data_path": context.get("trial_data_path"), 
                            "stimulus_metadata": config.stimulus_metadata, 
                            "output_dir": config.video_processed_output_dir / "temporal_segmentation"},
         "outputs": ["stimuli_metadata_path", "stimuli_metadata_aligned_path"]},

        # --- Stage 4: Feature Extraction ---
        
        # --- REFACTORED: Track Hands Model ---
        {"name": "track_hands_model",
         "func": track_hands_model_flow,
         "params": lambda: {"rgb_video_path": context.get("rgb_video_path"),
                            "output_dir": config.video_processed_output_dir / "kinematics_analysis",
                            "keep_stale": dag_handler.get_task_options("track_hands_model").get("keep_stale", False)},
         "outputs": ["tracked_hands_path"]},

        # --- REFACTORED: Generate 3D Motion (Consumes Hand Model) ---
        {"name": "generate_3d_hand_in_motion", 
         "func": generate_3d_hand_in_motion_flow, 
         "params": lambda: {"rgb_video_path": context.get("rgb_video_path"), 
                            "tracked_hands_path": context.get("tracked_hands_path"), 
                            "stickers_xyz_path": context.get("sticker_3d_tracking_path"),
                            "output_dir": config.video_processed_output_dir / "kinematics_analysis"}, 
         "outputs": ["hand_motion_npz_path", "hand_metadata_path"]},
         
        {"name": "stabilise_hand_motion",
         "func": stabilise_hand_motion_flow,
         "params": lambda: {"hand_motion_npz_path": context.get("hand_motion_npz_path"),
                            "output_dir": config.video_processed_output_dir / "kinematics_analysis",
                            "filter_method": dag_handler.get_task_options("stabilise_hand_motion").get("filter_method", "butterworth"),
                            "filter_params": dag_handler.get_task_options("stabilise_hand_motion").get("filter_params"),
                            "smooth_anchor": dag_handler.get_task_options("stabilise_hand_motion").get("smooth_anchor", True),
                            "anchor_filter_method": dag_handler.get_task_options("stabilise_hand_motion").get("anchor_filter_method", "one_euro"),
                            "anchor_filter_params": dag_handler.get_task_options("stabilise_hand_motion").get("anchor_filter_params")},
         "outputs": ["hand_motion_stabilised_npz_path"]},

        {"name": "validate_hand_extraction",
         "func": validate_hand_extraction,
         "params": lambda: {"rgb_video_path": context.get("rgb_video_path"),
                            "hand_models_dir": config.hand_models_dir,
                            "expected_labels": config.objects_to_track,
                            "output_dir": config.video_processed_output_dir / "kinematics_analysis"},
         "outputs": []},

        {"name": "compute_somatosensory_characteristics",
         "func": compute_somatosensory_characteristics_flow,
         "params": lambda: {"hand_motion_npz_path": context.get("hand_motion_npz_path"),
                            "hand_metadata_path": context.get("hand_metadata_path"),
                            "session_processed_dir": config.session_processed_output_dir,
                            "session_id": config.session_id,
                            "current_video_filename": context.get("rgb_video_path").name,
                            "output_dir": config.video_processed_output_dir / "kinematics_analysis"},
         "outputs": ["somatosensory_chars_path", "contact_depth_field_path"]},

        # Writes only its own new file. Not an input of any later stage, so it
        # cannot make them stale. Its two options are required, hence [] and
        # not .get(): they must equal the postprocess DAG's (a test checks).
        {"name": "label_contact_groups",
         "func": label_contact_groups_flow,
         "params": lambda: {"current_video_filename": context.get("rgb_video_path").name,
                            "output_dir": config.video_processed_output_dir / "kinematics_analysis",
                            "cluster_eps_mm": dag_handler.get_task_options("label_contact_groups")["cluster_eps_mm"],
                            "min_cluster_size": dag_handler.get_task_options("label_contact_groups")["min_cluster_size"]},
         "outputs": ["contact_group_ids_path"]},

        {"name": "find_single_touches",
         "func": find_single_touches_flow,
         "params": lambda: {"stickers_xyz_path": context.get("sticker_3d_tracking_path"), 
                            "trial_data_path": context.get("trial_data_path"),
                            "stimuli_metadata_path": context.get("stimuli_metadata_path"),
                            "output_dir": config.video_processed_output_dir / "temporal_segmentation"},
         "outputs": ["single_touches_path"]},

        # --- Stage 5: Final Unification ---
        {"name": "unify_processed_data",
         "func": unify_processed_data_flow,
         "params": lambda: {"led_path": context.get("led_tracking_path"),
                            "contact_path": context.get("somatosensory_chars_path"),
                            "trial_path": context.get("trial_data_path"),
                            "single_touch_path": context.get("single_touches_path"),
                            "stimuli_path": context.get("stimuli_metadata_aligned_path"),
                            "rgb_video_path": context.get("rgb_video_path"), 
                            "output_dir": config.video_processed_output_dir},
         "outputs": ["final_data_path"]}
    ]

    for stage_idx, stage in enumerate(pipeline_stages):
        task_name = stage["name"]
    
        executor = TaskExecutor(task_name, block_name, dag_handler, monitor, session_name=block_name)
        with executor:
            if not executor.can_run:
                continue
            options = dag_handler.get_task_options(task_name)
            params = stage["params"]()
            force = options.get('force_processing')
            monitor_opt = options.get('monitor')
            if force is not None:
                params['force_processing'] = force
            if monitor_opt is not None:
                params['monitor'] = monitor_opt
            result = stage["func"](**params)

        # Store outputs
        if "outputs" in stage:
            outputs = stage["outputs"]
            if not isinstance(result, tuple):
                # Ensure result is a tuple if there are outputs to map
                result = (result,)
            
            # Map outputs to context
            for i, key in enumerate(outputs):
                if key and i < len(result):
                    context[key] = result[i]
        
        if task_name in dag_handler.tasks and executor.error_msg:
             all_tasks = list(dag_handler.tasks.keys())
             current_task_index = all_tasks.index(task_name)
             for skipped_task in all_tasks[current_task_index + 1:]:
                 monitor.update(block_name, skipped_task, "SKIPPED", "Skipped due to prior failure.")
             return {"status": "failed", "stage": stage_idx, "error": executor.error_msg}

    print(f"✅ Pipeline finished successfully for session: {block_name}")
    return {"status": "success", "completed_tasks": list(dag_handler.completed_tasks)}


def run_batch_processing(
    block_files: list[Path],
    project_data_root: Path,
    dag_config_path: Path,
    monitor_queue: Queue,
    report_file_path: Path,
    parallel: bool,
):
    # `parallel` is still read from the DAG config so existing YAML stays valid, but
    # the parallel execution path has been removed; enabling it raises immediately.
    if parallel:
        raise NotImplementedError(
            "parallel_execution is not supported: the parallel batch path was removed "
            "along with Prefect. It never functioned -- it was disabled in every shipped "
            "config, unreachable from the GUI, and broken or empty at three of its four "
            "call sites. Set 'parallel_execution: false' in the DAG config. "
            "See docs/development/plans/active/remove-prefect-orchestration.md."
        )

    dag_handler_template = DagConfigHandler(dag_config_path)

    logging.info(f"🚀 Starting batch processing for {len(block_files)} sessions in SEQUENTIAL mode.")

    for block_file in block_files:
        logging.info(f"Preparing session: {block_file.stem}")
        config_data = KinectConfigFileHandler.load_and_resolve_config(block_file)
        validated_config = KinectConfig(config_data=config_data, database_path=project_data_root)
        dag_handler_instance = dag_handler_template.copy()

        try:
            run_single_session_pipeline(
                config=validated_config,
                dag_handler=dag_handler_instance,
                monitor_queue=monitor_queue,
                report_file_path=report_file_path
            )
            logging.info(f"--- Completed session: {block_file.stem} ---")
        except Exception as e:
            logging.error(f"Failed to process session {block_file.stem}. Error: {e}")
            continue

    logging.info("✅ All batch processing tasks have finished.")


def setup_environment():
    project_data_root = path_tools.get_project_data_root()
    configs_dir = Path("configs")

    print("🛠️  Setting up environment...")
    reports_dir = Path("reports")
    reports_dir.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M")
    report_file_path = reports_dir / f"{timestamp}_preprocess_workflow_kinect_auto_status.xlsx"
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
        run_batch_processing(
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