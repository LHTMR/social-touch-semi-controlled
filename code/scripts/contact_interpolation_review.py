"""Contact-interpolation review workflow: interpolate, then render review videos.

``parameters.source`` (required, no default; Decision 39) says where the
contacts of the videos come from:

* ``review_interpolation`` - the harness interpolates on its own (task 1
  below) and renders from its interpolated CSVs;
* ``pipeline_stage`` - the harness renders exactly what the canonical stage
  ``interpolate_contacts_on_forearm`` wrote in
  ``3_merged/<session>/blocks_contact_interpolated/`` (the stage CSV, its
  interpolated parquet streamed one row group at a time, the measured
  sidecar and the stage report). Task 1 is not run: it must be disabled in
  the YAML and task 2 must not depend on it; ``source_stage`` must be
  ``rf_centered`` (the stage's input stage, Decision L). The review folder
  then holds no interpolated CSV.

For every session listed in the DAG YAML (``parameters.kinect_configs``) this
runs two tasks over the matched artefacts of one postprocessing stage
(``parameters.source_stage``: ``rf_centered`` or ``pca_calibrated``):

1. ``interpolate_contacts`` - every block CSV -> ``<block>_contact-interpolated.csv``
   and ``<block>_interpolation_report.json``;
2. ``render_review_videos`` - one side-by-side review mp4 per block (first to
   last Kinect frame, every touch), a chapters CSV per block (where each touch
   starts and ends in the video), and ``review_index.csv`` (one row per block)
   for Basil's verdicts. The video and chapters are named
   ``videos/<block>_<gesture>_<contact size>_review.mp4`` / ``..._chapters.csv``
   (e.g. ``block-order-01_tap_1-finger_review.mp4``), with the slugs from the
   required ``filename_labels`` option; a block mixing gestures or contact
   sizes, or holding an unmapped value, raises.

``render_review_videos.options.touch_filter.speed`` (required, no default;
Decisions 42-45) chooses the touches shown: ``all`` renders the whole block
as above; ``session_max`` renders, per block, only the touches at the
session's highest ``speed_metadata`` (logged), back to back with separator
cards of ``separator_frames`` frames, into
``videos/<block>_<gesture>_<contact size>_max<speed>cms_review.mp4`` (+
chapters) and ``review_index_max_speed.csv``; a block without such a touch
gets no video and an index row with a ``skip_reason``. The full-block files
are never touched in that mode.

Outputs go to ``3_merged/<session>/contact_interpolation_review/``; no
canonical stage folder is written. Every option is required in the YAML.

Usage (from the repository root)::

    python code/scripts/contact_interpolation_review.py \\
        --dag-config configs/contact_interpolation_review_dag.yaml

Plan: docs/development/plans/active/contact-interpolation-import.md (Phase 3).
"""
from __future__ import annotations

import argparse
import logging
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from utils import DagConfigHandler, TaskExecutor, path_tools
from utils.pipeline.session_config_resolver import resolve_session_configs
from utils.should_process_task import clean_task_outputs, should_process_task
from primary_processing import KinectConfig, KinectConfigFileHandler
from postprocessing.depth_field_stage_io import depth_field_path_for_csv
from postprocessing.contact_interpolation.review_stage_source import (
    STAGE_FOLDER,
    StageBlockFiles,
    sidecar_contact_positions,
)
from postprocessing.contact_interpolation import (
    anchor_rows_from_frame_index,
    build_surface_model,
    load_forearm_colours,
    load_forearm_vertices,
)
from postprocessing.contact_interpolation.review_touches import (
    TOUCH_COLS,
    FilenameLabels,
    Touch,
    block_id_from_filename,
    block_touch_label,
    chapters_name,
    require_no_review_entries,
    review_index_row,
    review_video_name,
    skipped_review_index_row,
    touches_from_block,
    write_review_index,
)
from postprocessing.contact_interpolation.review_touch_filter import (
    SKIP_NO_MAX_SPEED_TOUCH,
    SPEED_ALL,
    SPEED_SESSION_MAX,
    VideoCut,
    session_max_speed,
    speed_filter_from_options,
    speed_tag,
    touches_at_speed,
)
from postprocessing.contact_interpolation.review_tasks import (
    CONTACT_COL,
    FRAME_COL,
    InterpolationParams,
    block_penetration_clim,
    interpolate_block_contacts,
    interpolated_csv_name,
    interpolation_report_name,
    read_contact_positions,
    read_review_columns,
    render_block_video,
    render_stage_block_video,
)
from postprocessing.contact_interpolation.review_camera import (
    CameraOptions,
    ReviewCamera,
    auto_pca_camera,
    camera_from_elev_azim,
)
from postprocessing.contact_interpolation.review_video import RenderParams

logger = logging.getLogger("contact_interpolation_review")

SOURCE_STAGES = ("rf_centered", "pca_calibrated")
# Where the contacts of the videos come from (Decision 39); no default.
REVIEW_INTERPOLATION = "review_interpolation"
PIPELINE_STAGE = "pipeline_stage"
SOURCES = (REVIEW_INTERPOLATION, PIPELINE_STAGE)
PIPELINE_STAGE_INPUT = "rf_centered"  # the stage reads blocks_rf_centered (Decision L)
OUTPUT_FOLDER = "contact_interpolation_review"
REVIEW_INDEX_NAME = "review_index.csv"
# The index of the max-speed videos (Decision 45): the full-block index stays intact.
REVIEW_INDEX_NAMES = {SPEED_ALL: REVIEW_INDEX_NAME, SPEED_SESSION_MAX: "review_index_max_speed.csv"}
INTERPOLATE_TASK = "interpolate_contacts"
RENDER_TASK = "render_review_videos"


# ------------------------------------------------------------------- config

def _require(mapping: Mapping, key: str, where: str):
    if key not in mapping or mapping[key] is None:
        raise KeyError(f"required option '{key}' missing from {where} of the DAG config")
    return mapping[key]


@dataclass(frozen=True)
class RenderTaskOptions:
    include_rgb: bool
    render: RenderParams
    camera: CameraOptions
    filename_labels: FilenameLabels
    speed_filter: str  # touch_filter.speed: all | session_max (Decision 42)
    separator_frames: int  # frames of each separator card between touches (Decision 43)
    force_processing: bool


def interpolation_options(dag: DagConfigHandler) -> tuple:
    options = dag.get_task_options(INTERPOLATE_TASK)
    where = f"tasks.{INTERPOLATE_TASK}.options"
    params = InterpolationParams(
        k_neighbours=int(_require(options, "k_neighbours", where)),
        cluster_eps_mm=float(_require(options, "cluster_eps_mm", where)),
        min_cluster_size=int(_require(options, "min_cluster_size", where)),
        contact_mode=str(_require(options, "contact_mode", where)),
        precision_decimals=int(_require(options, "precision_decimals", where)),
        max_surface_distance_mm=float(_require(options, "max_surface_distance_mm", where)),
        geodesic_cache_sources=int(_require(options, "geodesic_cache_sources", where)),
    )
    force = _require(options, "force_processing", where)
    if not isinstance(force, bool):
        raise TypeError(f"{where}.force_processing must be a bool, got {force!r}")
    return params, force


def render_options(dag: DagConfigHandler, interpolation: InterpolationParams) -> RenderTaskOptions:
    options = dag.get_task_options(RENDER_TASK)
    where = f"tasks.{RENDER_TASK}.options"
    include_rgb = _require(options, "include_rgb", where)
    force = _require(options, "force_processing", where)
    for name, value in (("include_rgb", include_rgb), ("force_processing", force)):
        if not isinstance(value, bool):
            raise TypeError(f"{where}.{name} must be a bool, got {value!r}")
    separator_frames = _require(options, "separator_frames", where)
    if (isinstance(separator_frames, bool) or not isinstance(separator_frames, int)
            or separator_frames < 1):
        raise ValueError(f"{where}.separator_frames must be an integer >= 1, "
                         f"got {separator_frames!r}")
    return RenderTaskOptions(
        include_rgb=include_rgb,
        render=RenderParams(
            sample_every_n_rows=int(_require(options, "sample_every_n_rows", where)),
            playback_fps=float(_require(options, "playback_fps", where)),
            colour_by=str(_require(options, "colour_by", where)),
            # The patch colours use the morph's own clustering parameters.
            cluster_eps=interpolation.cluster_eps_mm,
            min_cluster_size=interpolation.min_cluster_size,
        ),
        camera=CameraOptions.from_options(_require(options, "camera", where), f"{where}.camera"),
        filename_labels=FilenameLabels.from_options(
            _require(options, "filename_labels", where), f"{where}.filename_labels"),
        speed_filter=speed_filter_from_options(_require(options, "touch_filter", where),
                                               f"{where}.touch_filter"),
        separator_frames=int(separator_frames),
        force_processing=force,
    )


# --------------------------------------------------------------- stage paths

@dataclass(frozen=True)
class BlockInputs:
    """One block's inputs.

    ``csv`` and ``parquet`` (measured sidecar) are the source stage's in
    ``review_interpolation``, and the pipeline stage's in ``pipeline_stage``,
    where ``stage`` holds all four of its files; ``stage`` is None otherwise.
    """
    block: str
    csv: Path
    parquet: Path
    rgb_mp4: Path
    stage: Optional[StageBlockFiles] = None


@dataclass(frozen=True)
class SessionInputs:
    session: str
    forearm_ply: Path
    blocks: List[BlockInputs]
    output_dir: Path


def resolve_session_inputs(session: str, configs: Sequence[KinectConfig], stage: str,
                           include_rgb: bool, source: str) -> SessionInputs:
    """Every input file of ``session`` for review source ``source``; raises if any is missing.

    ``review_interpolation``: ``blocks_<stage>/`` CSV + sidecar. ``pipeline_stage``:
    the four files of ``blocks_contact_interpolated/`` per block. The forearm
    is ``forearm_<stage>/`` either way (the pipeline stage writes none).
    """
    if source not in SOURCES:
        raise ValueError(f"review source {source!r} not in {SOURCES}")
    if source == PIPELINE_STAGE and stage != PIPELINE_STAGE_INPUT:
        raise ValueError(f"source '{PIPELINE_STAGE}' renders the outputs of "
                         f"interpolate_contacts_on_forearm, whose input stage is "
                         f"'{PIPELINE_STAGE_INPUT}'; source_stage is {stage!r}")
    merged_dirs = {c.session_merged_output_dir for c in configs}
    if len(merged_dirs) != 1 or None in merged_dirs:
        raise ValueError(f"{session}: configs disagree on session_merged_output_dir: {merged_dirs}")
    merged = merged_dirs.pop()
    ply = merged / f"forearm_{stage}" / f"{session}_forearm.ply"
    missing: List[Path] = [] if ply.exists() else [ply]
    blocks = []
    for config in sorted(configs, key=lambda c: c.block_id):
        folder = f"blocks_{stage}" if source == REVIEW_INTERPOLATION else STAGE_FOLDER
        csv = merged / folder / f"{session}_semicontrolled_{config.block_id}_merged_data_pca-xyz.csv"
        parquet = depth_field_path_for_csv(csv)
        stage_files = StageBlockFiles.from_csv(csv) if source == PIPELINE_STAGE else None
        # Same resolution as hand_tracking/gui/handmesh_overlay_exporter.py.
        mp4 = config.video_primary_output_dir / f"{config.source_video.stem}.mp4"
        block = block_id_from_filename(csv.name)
        if block != config.block_id:
            raise ValueError(f"{csv.name}: parsed block {block} != config block {config.block_id}")
        required = stage_files.as_list() if stage_files is not None else [csv, parquet]
        missing += [p for p in required if not p.exists()]
        if include_rgb and not mp4.exists():
            missing.append(mp4)
        blocks.append(BlockInputs(block, csv, parquet, mp4, stage_files))
    if missing:
        raise FileNotFoundError(f"{session}: {source} input file(s) missing: "
                                + ", ".join(str(p) for p in missing))
    return SessionInputs(session, ply, blocks, merged / OUTPUT_FOLDER)


# --------------------------------------------------------------------- tasks

def interpolate_contacts_task(inputs: SessionInputs, params: InterpolationParams,
                              force: bool) -> None:
    surface = None
    totals: Dict[str, int] = defaultdict(int)
    for block in inputs.blocks:
        out_csv = inputs.output_dir / interpolated_csv_name(block.csv)
        out_report = inputs.output_dir / interpolation_report_name(block.csv)
        if not should_process_task(input_paths=[block.csv, block.parquet, inputs.forearm_ply],
                                   output_paths=[out_csv, out_report], force=force):
            logger.info("%s %s: interpolation up to date", inputs.session, block.block)
            continue
        clean_task_outputs([out_csv, out_report])
        if surface is None:  # built once per session, only when a block needs it
            surface = build_surface_model(load_forearm_vertices(inputs.forearm_ply),
                                          k=params.k_neighbours,
                                          max_cached_sources=params.geodesic_cache_sources)
        counts = interpolate_block_contacts(
            block.csv, block.parquet, inputs.forearm_ply, surface, params, out_csv, out_report,
            session=inputs.session, block=block.block,
        )
        for key, value in counts.as_dict().items():
            totals[key] += value
    if totals:
        logger.info("%s: gap counts over the (re)processed blocks: %s", inputs.session, dict(totals))


def block_touches(session: str, block: BlockInputs) -> List[Touch]:
    frame = pd.read_csv(block.csv, usecols=[FRAME_COL, *TOUCH_COLS], low_memory=False)
    rows, _ = anchor_rows_from_frame_index(frame[FRAME_COL], block.csv.name)
    return touches_from_block(frame, rows, session=session, block=block.block)


class SequentialRGBFrames:
    """Kinect RGB frames of one MP4, read forward only, by frame index.

    A whole block is ~3000 frames, too many to hold at full resolution, and a
    seek per frame is slow and not guaranteed frame-exact with mp4v; the
    review asks for frames in non-decreasing order, so one forward pass over
    ``VideoMP4Manager``'s iterator serves them all.
    Read-only colour read, not a depth access (the single-path rule is for depth).
    """

    def __init__(self, mp4: Path):
        # Imported here so the module imports without the preprocessing tree.
        from preprocessing.common.data_access.video_mp4_manager import (
            ColorFormat, VideoMP4Manager,
        )

        self._video = VideoMP4Manager(mp4, color_format=ColorFormat.RGB)
        self._name = mp4.name
        self._frames = iter(self._video)
        self._position = -1
        self._image: Optional[np.ndarray] = None

    def __call__(self, frame_index: int) -> np.ndarray:
        if frame_index < self._position:
            raise ValueError(f"{self._name}: frame {frame_index} requested after "
                             f"{self._position}; frames are read forward only")
        if frame_index >= self._video.total_frames:
            raise IndexError(f"{self._name} has {self._video.total_frames} frames; "
                             f"frame {frame_index} requested")
        while self._position < frame_index:
            try:
                self._image = next(self._frames)
            except StopIteration as exc:
                raise IOError(f"{self._name}: decoding stopped at frame {self._position}, "
                              f"frame {frame_index} requested") from exc
            self._position += 1
        return self._image


@dataclass(frozen=True)
class BlockReview:
    """One block's touches and the paths of its review video and chapters CSV.

    ``skip_reason`` is empty for a block that gets a video, and says why for
    one that does not (Decision 44); its paths are then those it would have.
    """
    block: BlockInputs
    touches: List[Touch]
    video_path: Path
    chapters_path: Path
    skip_reason: str


def block_review(inputs: SessionInputs, block: BlockInputs,
                 labels: FilenameLabels) -> BlockReview:
    """Touches of ``block`` and its output paths, named after its gesture and contact size.

    Raises if the block mixes gestures or contact sizes, or holds a value the
    YAML ``filename_labels`` mapping does not know.
    """
    touches = block_touches(inputs.session, block)
    label = block_touch_label(touches, labels, f"{inputs.session} {block.block}")
    video_dir = inputs.output_dir / "videos"
    return BlockReview(block, touches, video_dir / review_video_name(block.block, label),
                       video_dir / chapters_name(block.block, label), "")


def max_speed_reviews(session: str, reviews: Sequence[BlockReview],
                      labels: FilenameLabels) -> tuple:
    """The session max speed, and each block's review renamed for it (Decisions 42-45).

    The speed is the highest ``speed_metadata`` over every touch of the
    session's block CSVs (a touch with two speeds, or a session without a
    touch, raises). Output names gain the speed tag
    (``<block>_<gesture>_<size>_max<speed>cms_review.mp4``), and a block
    without a touch at that speed is marked skipped.
    """
    speed = session_max_speed([t for r in reviews for t in r.touches], session)
    tag = speed_tag(speed)
    renamed = []
    for review in reviews:
        n_at_max = len(touches_at_speed(review.touches, speed))
        logger.info("%s %s: %d of %d touch(es) at the session max speed %g cm/s", session,
                    review.block.block, n_at_max, len(review.touches), speed)
        label = block_touch_label(review.touches, labels,
                                  f"{session} {review.block.block}") + f"_{tag}"
        renamed.append(BlockReview(review.block, review.touches,
                                   review.video_path.with_name(
                                       review_video_name(review.block.block, label)),
                                   review.chapters_path.with_name(
                                       chapters_name(review.block.block, label)),
                                   "" if n_at_max else SKIP_NO_MAX_SPEED_TOUCH))
    logger.info("%s: session max speed %g cm/s over %d touch(es); %d of %d block(s) have no "
                "touch at it", session, speed, sum(len(r.touches) for r in reviews),
                sum(1 for r in renamed if r.skip_reason), len(renamed))
    return speed, renamed


def session_camera(inputs: SessionInputs, options: CameraOptions,
                   forearm: np.ndarray) -> ReviewCamera:
    """The one camera of every block of the session (Decision K).

    A per-session override gives its elevation/azimuth camera; otherwise
    ``auto_pca`` from the forearm vertices, with the distinct contact
    positions of all the session's blocks deciding the sides.
    """
    override = options.override_for(inputs.session)
    if override is not None:
        logger.info("%s: camera override elev %.1f deg, azim %.1f deg", inputs.session,
                    *override)
        return camera_from_elev_azim(*override)
    if options.mode != "auto_pca":  # CameraOptions admits no other mode
        raise ValueError(f"unknown camera mode {options.mode!r}")
    # Pipeline stage: from the measured sidecars, streamed (Decision 39).
    contacts = np.concatenate([
        sidecar_contact_positions(block.parquet) if block.stage is not None
        else read_contact_positions(block.csv)
        for block in inputs.blocks])
    if not len(contacts):
        raise ValueError(f"{inputs.session}: no contact in any block; the auto_pca camera "
                         "needs contacts to choose its side")
    camera = auto_pca_camera(forearm, np.unique(contacts, axis=0))
    logger.info("%s: auto_pca camera, right %s, viewing %s, up %s", inputs.session,
                np.round(camera.right, 3), np.round(camera.forward, 3),
                np.round(camera.up, 3))
    return camera


def render_block(inputs: SessionInputs, review: BlockReview, options: RenderTaskOptions,
                 forearm: np.ndarray, forearm_colours: np.ndarray, camera: ReviewCamera,
                 interpolation: InterpolationParams, cut: VideoCut):
    """Render one block's video and chapters; returns the RenderedVideo."""
    started = time.perf_counter()
    block, touches = review.block, review.touches
    video_path, chapters_path = review.video_path, review.chapters_path
    rgb = SequentialRGBFrames(block.rgb_mp4) if options.include_rgb else None
    clim = block_penetration_clim(block.parquet)
    logger.info("%s %s: penetration colour range %.3f - %.3f mm", inputs.session, block.block,
                *clim)
    if block.stage is None:
        columns = read_review_columns(block.csv,
                                      inputs.output_dir / interpolated_csv_name(block.csv))
        video = render_block_video(inputs.session, block.block, columns, touches, forearm,
                                   forearm_colours, camera, clim, options.render, video_path,
                                   chapters_path, rgb, cut)
    else:
        video, report = render_stage_block_video(
            inputs.session, block.block, block.stage, touches, inputs.forearm_ply, forearm,
            forearm_colours, camera, clim, options.render, interpolation, video_path,
            chapters_path, rgb, cut)
        logger.info("%s %s: pipeline stage report: %d of %d rows interpolated, %d measured + "
                    "%d filled entries, gap counts %s", inputs.session, block.block,
                    report.n_rows_interpolated, report.n_rows, report.measured_entries,
                    report.filled_entries, report.gap_counts)
    logger.info("%s %s: %d touches in the block (video: %s), %d frames, %.1f min of video, "
                "rendered in %.0f s", inputs.session, block.block, len(touches), cut.mode,
                video.n_frames,
                video.duration_s / 60, time.perf_counter() - started)
    return video


def render_review_videos_task(inputs: SessionInputs, options: RenderTaskOptions,
                              interpolation: InterpolationParams) -> Path:
    index_path = inputs.output_dir / REVIEW_INDEX_NAMES[options.speed_filter]
    input_paths = [inputs.forearm_ply]
    output_paths = [index_path]
    # Output names carry the block's gesture and contact size (and, for
    # session_max, the speed), so the touches are read before the up-to-date check.
    reviews = [block_review(inputs, block, options.filename_labels) for block in inputs.blocks]
    if options.speed_filter == SPEED_SESSION_MAX:
        speed, reviews = max_speed_reviews(inputs.session, reviews, options.filename_labels)
        cut = VideoCut(SPEED_SESSION_MAX, speed, options.separator_frames)
    else:
        cut = VideoCut(SPEED_ALL, None, options.separator_frames)
    for review in reviews:
        block = review.block
        if block.stage is None:
            input_paths += [block.csv, block.parquet,
                            inputs.output_dir / interpolated_csv_name(block.csv)]
        else:
            input_paths += block.stage.as_list()
        if options.include_rgb:
            input_paths.append(block.rgb_mp4)
        if not review.skip_reason:  # a skipped block has no output (Decision 44)
            output_paths += [review.video_path, review.chapters_path]
    if not should_process_task(input_paths=input_paths, output_paths=output_paths,
                               force=options.force_processing):
        logger.info("%s: review videos up to date", inputs.session)
        return index_path
    require_no_review_entries(index_path)
    clean_task_outputs(output_paths)

    forearm = load_forearm_vertices(inputs.forearm_ply)
    forearm_colours = load_forearm_colours(inputs.forearm_ply)  # same file: aligned with vertex_id
    camera = session_camera(inputs, options.camera, forearm)
    rows = []
    for review in reviews:
        if review.skip_reason:
            logger.info("%s %s: no video (%s)", inputs.session, review.block.block,
                        review.skip_reason)
            rows.append(skipped_review_index_row(inputs.session, review.block.block,
                                                 review.touches, review.skip_reason))
            continue
        video = render_block(inputs, review, options, forearm, forearm_colours, camera,
                             interpolation, cut)
        rows.append(review_index_row(inputs.session, review.block.block, review.touches,
                                     video.path, video.duration_s))
    write_review_index(rows, index_path)
    logger.info("%s: %d review video(s); index %s", inputs.session, len(rows), index_path)
    return index_path


# ------------------------------------------------------------------ workflow

def require_source_tasks(dag: DagConfigHandler, source: str) -> None:
    """In ``pipeline_stage``, the interpolation task must be off and not a dependency.

    Raises rather than skipping it silently: the YAML must say that this run
    does not interpolate.
    """
    if source != PIPELINE_STAGE:
        return
    interpolate = dag.tasks.get(INTERPOLATE_TASK, {})
    if interpolate.get("enabled", False):
        raise ValueError(f"source '{PIPELINE_STAGE}' does not interpolate: set "
                         f"tasks.{INTERPOLATE_TASK}.enabled to false")
    if INTERPOLATE_TASK in (dag.tasks.get(RENDER_TASK, {}).get("depends_on") or []):
        raise ValueError(f"source '{PIPELINE_STAGE}': remove {INTERPOLATE_TASK} from "
                         f"tasks.{RENDER_TASK}.depends_on (it does not run)")


def run_session(session: str, configs: List[KinectConfig], dag: DagConfigHandler,
                stage: str, source: str) -> None:
    interpolation, interpolation_force = interpolation_options(dag)
    render = render_options(dag, interpolation)
    inputs = resolve_session_inputs(session, configs, stage, render.include_rgb, source)
    logger.info("%s: %d block(s), source '%s', stage '%s', outputs in %s", session,
                len(inputs.blocks), source, stage, inputs.output_dir)
    stages = [(RENDER_TASK, lambda: render_review_videos_task(inputs, render, interpolation))]
    if source == REVIEW_INTERPOLATION:
        stages.insert(0, (INTERPOLATE_TASK, lambda: interpolate_contacts_task(
            inputs, interpolation, interpolation_force)))
    for task_name, run in stages:
        executor = TaskExecutor(task_name, session, dag, None)
        started = time.perf_counter()
        with executor:
            if not executor.can_run:
                logger.warning("%s: task '%s' disabled or its dependencies did not run; "
                               "skipped", session, task_name)
                continue
            run()
        if executor.error_msg:
            raise RuntimeError(f"{session}: {executor.error_msg}")
        logger.info("%s: task '%s' done in %.0f s", session, task_name,
                    time.perf_counter() - started)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dag-config", type=Path, required=True)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    dag = DagConfigHandler(args.dag_config)
    stage = _require(dag.parameters, "source_stage", "parameters")
    if stage not in SOURCE_STAGES:
        raise ValueError(f"parameters.source_stage {stage!r} not in {SOURCE_STAGES}")
    source = _require(dag.parameters, "source", "parameters")
    if source not in SOURCES:
        raise ValueError(f"parameters.source {source!r} not in {SOURCES}")
    require_source_tasks(dag, source)
    entries = _require(dag.parameters, "kinect_configs", "parameters")
    block_files = resolve_session_configs(entries, Path("configs") / "kinect_configs")
    if not block_files:
        raise ValueError(f"parameters.kinect_configs {entries!r} resolves to no config file")

    data_root = path_tools.get_project_data_root()
    if data_root is None:
        raise RuntimeError("no project data root selected")
    sessions: Dict[str, List[KinectConfig]] = defaultdict(list)
    for block_file in block_files:
        config = KinectConfig(config_data=KinectConfigFileHandler.load_and_resolve_config(block_file),
                              database_path=data_root)
        sessions[config.session_id].append(config)
    logger.info("%d session(s): %s", len(sessions), sorted(sessions))
    camera = render_options(dag, interpolation_options(dag)[0]).camera
    unused = sorted(set(camera.overrides) - set(sessions))
    if unused:
        logger.warning("camera override(s) for session(s) not in this run: %s", unused)

    started = time.perf_counter()
    for session, configs in sessions.items():
        run_session(session, configs, dag.copy(), stage, source)
    logger.info("All sessions done in %.0f s", time.perf_counter() - started)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
