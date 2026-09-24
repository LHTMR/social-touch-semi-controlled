"""File-level tasks of the contact-interpolation review workflow.

Pure processors in the sense of the workflow conventions: they receive resolved
paths and parameters, read their inputs, and write their outputs. Deciding
*whether* to run (idempotency), where files live, and which sessions to run is
the workflow's job (``code/scripts/contact_interpolation_review.py``).

* :func:`interpolate_block_contacts` - one block CSV -> the interpolated CSV
  and the per-block ``interpolation_report.json``;
* :func:`render_block_video` - one block -> one side-by-side mp4 and its
  chapters CSV (one row per touch shown), from the interpolated CSV above
  (review source ``review_interpolation``); the whole block, or only its
  touches at the session max speed (``review_touch_filter.VideoCut``);
* :func:`render_stage_block_video` - the same, from the pipeline stage's
  outputs (review source ``pipeline_stage``, Decision 39): the stage CSV and
  its interpolated parquet, streamed (``review_stage_source``).

:func:`block_penetration_clim` reads the fixed per-block colour range of the
depth colouring from the block's depth-field parquet;
:func:`read_contact_positions` reads a block's distinct contact positions, for
the session camera (``review_camera``).
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .interpolate_contact_points import (
    DEPTH_AGGREGATE,
    interpolate_contact_column,
    read_measured_depths,
    read_parquet_metadata,
)
from .interpolation_params import InterpolationParams  # noqa: F401  (re-exported for the review script)
from .interpolation_rules import (
    GapReasonCounts,
    anchor_rows_from_frame_index,
    check_reference_vertex_count,
    clip_anchors_to_nerve_span,
)
from .review_touches import (
    TOUCH_COL, Touch, anchor_labels, block_labels, chapters_table, clip_touches_to_anchor_rows,
)
from .review_camera import ReviewCamera
from .review_touch_filter import VideoCut
from .review_stage_source import (
    StageBlockFiles, StageReport, check_stage_block, read_stage_columns,
    stage_frame_contacts,
)
from .review_video import (
    RenderParams, RenderedVideo, render_block_review, render_review_frames, segment_rows,
)
from .surface_morph import SurfaceModel, parse_contact_point_cells

logger = logging.getLogger(__name__)

# Merged-CSV schema.
CONTACT_COL = "contact_points"
FRAME_COL = "frame_index"  # non-null exactly on Kinect-frame (anchor) rows
TIME_COL = "time_nerve"
INTERPOLATED_COL = f"{CONTACT_COL}_interpolated"
IS_INTERPOLATED_COL = f"{CONTACT_COL}_is_interpolated"
DEPTH_COL = "contact_depths_interpolated"  # signed depth (mm) of each interpolated-column point
SOURCE_COMMIT = "e4c2649"  # tip of Haonan's origin/dev-haonan-interpolate-contact-point


def interpolated_csv_name(block_csv: Path) -> str:
    return f"{block_csv.stem}_contact-interpolated.csv"


def interpolation_report_name(block_csv: Path) -> str:
    return f"{block_csv.stem}_interpolation_report.json"


def interpolate_block_contacts(
    block_csv: Path,
    depth_field_parquet: Path,
    forearm_ply: Path,
    surface: SurfaceModel,
    params: InterpolationParams,
    out_csv: Path,
    out_report: Path,
    *,
    session: str,
    block: str,
) -> GapReasonCounts:
    """Interpolate one block's contacts; write the CSV and the JSON report.

    The CSV holds ``time_nerve``, ``frame_index``, the interpolated column,
    its flag and the depth of each of its points, row for row with
    ``block_csv``. The depths come from ``depth_field_parquet`` (measured, on
    anchor rows) and are carried through the morph (filled rows). The report
    holds the gap counts (including ``empty_share_single_vertex``), the
    parameters, the inputs and Haonan's source commit.
    """
    started = time.perf_counter()
    check_reference_vertex_count(len(surface.vertices), read_parquet_metadata(depth_field_parquet),
                                 depth_field_parquet.name)
    frame = pd.read_csv(block_csv, low_memory=False)
    for required in (FRAME_COL, TIME_COL, CONTACT_COL, TOUCH_COL):
        if required not in frame.columns:
            raise KeyError(f"'{required}' not found in {block_csv.name}")
    rows, frames = anchor_rows_from_frame_index(frame[FRAME_COL], block_csv.name)
    measured = read_measured_depths(depth_field_parquet)
    result, counts = interpolate_contact_column(
        frame, rows, frames, surface,
        times=frame[TIME_COL].to_numpy(np.float64),
        touch_ids=frame[TOUCH_COL].to_numpy(np.float64),
        touch_scope=params.touch_scope,
        column=CONTACT_COL,
        precision=int(params.precision_decimals),
        contact_mode=params.contact_mode,
        cluster_eps=float(params.cluster_eps_mm),
        min_cluster_size=int(params.min_cluster_size),
        max_surface_distance_mm=float(params.max_surface_distance_mm),
        measured_depths=measured,
        depth_output_column=DEPTH_COL,
        source=f"{session} {block}",
    )
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.concat([frame[[TIME_COL, FRAME_COL]], result], axis=1).to_csv(out_csv, index=False)

    report = {
        "session": session,
        "block": block,
        "created": datetime.now().isoformat(timespec="seconds"),
        "runtime_s": round(time.perf_counter() - started, 1),
        "source_commit": SOURCE_COMMIT,
        "inputs": {"block_csv": str(block_csv), "depth_field_parquet": str(depth_field_parquet),
                   "forearm_ply": str(forearm_ply)},
        "forearm_vertex_count": int(len(surface.vertices)),
        "n_rows": int(len(frame)),
        "n_anchor_rows": int(len(rows)),
        "gap_counts": counts.as_dict(),
        "params": asdict(params),
        "depth": {"column": DEPTH_COL, "units": "mm", "sign": "negative_is_penetrating",
                  "per_vertex_aggregate": DEPTH_AGGREGATE,
                  "along_path": "linear blend of the two endpoint depths"},
        "output_csv": str(out_csv),
    }
    out_report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("%s %s: wrote %s and %s (%.0f s)", session, block, out_csv.name, out_report.name,
                report["runtime_s"])
    return counts


def read_review_columns(block_csv: Path, interpolated_csv: Path) -> pd.DataFrame:
    """The columns the renderer needs, row-aligned, with an alignment check."""
    original = pd.read_csv(block_csv, usecols=[TIME_COL, FRAME_COL, CONTACT_COL], low_memory=False)
    filled = pd.read_csv(interpolated_csv, low_memory=False)
    for required in (TIME_COL, FRAME_COL, INTERPOLATED_COL, IS_INTERPOLATED_COL, DEPTH_COL):
        if required not in filled.columns:
            raise KeyError(f"'{required}' not found in {interpolated_csv.name}")
    if len(original) != len(filled):
        raise ValueError(f"{interpolated_csv.name} has {len(filled)} rows, "
                         f"{block_csv.name} has {len(original)}")
    same_frames = original[FRAME_COL].fillna(-1).to_numpy() == filled[FRAME_COL].fillna(-1).to_numpy()
    if not same_frames.all():
        raise ValueError(f"{interpolated_csv.name} and {block_csv.name} disagree on "
                         f"{FRAME_COL} at row {int(np.flatnonzero(~same_frames)[0])}")
    if filled[IS_INTERPOLATED_COL].dtype != bool:
        raise ValueError(f"{IS_INTERPOLATED_COL} of {interpolated_csv.name} is "
                         f"{filled[IS_INTERPOLATED_COL].dtype}, expected bool")
    return pd.DataFrame({
        TIME_COL: original[TIME_COL].to_numpy(np.float64),
        FRAME_COL: original[FRAME_COL].to_numpy(),
        CONTACT_COL: original[CONTACT_COL].to_numpy(dtype=object),
        INTERPOLATED_COL: filled[INTERPOLATED_COL].to_numpy(dtype=object),
        DEPTH_COL: filled[DEPTH_COL].to_numpy(dtype=object),
        IS_INTERPOLATED_COL: filled[IS_INTERPOLATED_COL].to_numpy(dtype=bool),
    })


def penetration_clim(signed_depth_mm: np.ndarray, source: str) -> tuple:
    """The fixed colour range of the penetration depth over one block.

    Penetration is ``-signed_depth_mm``; negation reverses order, so the range
    is ``(-max(signed), -min(signed))``. Same rule as
    ``merging/contact_depth_field_series.py`` (replicated: that module pulls in
    the preprocessing tree). Fixed per block, never per frame, so a colour
    means the same depth throughout the video.
    """
    signed = np.asarray(signed_depth_mm, dtype=np.float64)
    if signed.size == 0:
        raise ValueError(f"{source}: no depth values, so no colour range")
    low, high = -float(np.max(signed)), -float(np.min(signed))
    if not (np.isfinite(low) and np.isfinite(high)):
        raise ValueError(f"{source}: non-finite signed_depth_mm; no colour range")
    if not high > low:
        raise ValueError(f"{source}: every depth equals {low} mm; the colour range is empty")
    return low, high


def block_penetration_clim(depth_field_parquet: Path) -> tuple:
    """:func:`penetration_clim` over a block's depth-field parquet."""
    measured = read_measured_depths(depth_field_parquet)
    return penetration_clim(measured.signed_depth_mm, depth_field_parquet.name)


def read_contact_positions(block_csv: Path) -> np.ndarray:
    """The distinct measured contact positions of one block, (M, 3).

    Every non-empty ``contact_points`` cell is parsed (fail-fast parser) and the
    positions are de-duplicated: contacts sit on forearm vertices, so the set
    stays bounded by the vertex count however long the block is. Used for the
    side rules of the session camera (``review_camera.auto_pca_camera``).
    """
    cells = pd.read_csv(block_csv, usecols=[CONTACT_COL], low_memory=False)[CONTACT_COL]
    cells = cells[cells.notna()]
    if not len(cells):
        return np.empty((0, 3))
    coords, _ = parse_contact_point_cells(cells.tolist(), [f"{block_csv.name} row {i}"
                                                          for i in cells.index])
    return np.unique(coords, axis=0) if len(coords) else np.empty((0, 3))


NO_TOUCH_LABEL = "no touch"


def _review_span(session: str, block: str, columns: pd.DataFrame, touches: Sequence[Touch]):
    """The anchors inside the nerve-recorded span and the touches clipped to them.

    The rule the interpolation uses (Decision J,
    ``interpolation_rules.clip_anchors_to_nerve_span``); omitted or truncated
    touches are counted in the log.
    """
    all_rows, all_frames = anchor_rows_from_frame_index(columns[FRAME_COL], block)
    span = clip_anchors_to_nerve_span(columns[TIME_COL].to_numpy(np.float64), all_rows,
                                      all_frames, f"{session} {block}")
    touches, n_omitted, n_truncated = clip_touches_to_anchor_rows(touches, span.rows)
    if span.no_nerve_time_rows:
        logger.warning(
            "%s %s: review video limited to the nerve-recorded span, rows %d-%d: %d row(s) "
            "and %d anchor(s) without a nerve time left out; %d touch(es) omitted, %d "
            "truncated", session, block, span.span_start, span.span_stop - 1,
            span.no_nerve_time_rows, span.no_nerve_time_anchors, n_omitted, n_truncated)
    return span, touches


def _block_line(session: str, block: str, touches: Sequence[Touch], note: Optional[str]) -> str:
    line = (f"{session}   {block}   {len(touches)} touches   "
            f"{block_labels(touches, 'gesture')} / {block_labels(touches, 'contact_size')}")
    return line if note is None else f"{line}   {note}"


def render_block_video(
    session: str,
    block: str,
    columns: pd.DataFrame,
    touches: Sequence[Touch],
    forearm_vertices: np.ndarray,
    forearm_colours_rgb: np.ndarray,
    camera: ReviewCamera,
    penetration_clim_mm: tuple,
    params: RenderParams,
    out_video: Path,
    out_chapters: Path,
    rgb_frame: Optional[Callable[[int], np.ndarray]],
    cut: VideoCut,
) -> RenderedVideo:
    """Render one block and write its chapters table (one row per touch shown).

    Review source ``review_interpolation``. ``columns`` comes from
    :func:`read_review_columns`; ``touches`` from
    ``review_touches.touches_from_block`` on the same block;
    ``penetration_clim_mm`` from :func:`block_penetration_clim`; ``camera``
    is the session's (``review_camera``).

    The video covers the nerve-recorded span only (Decision J): anchors
    without a nerve time are left out by the rule the interpolation uses
    (``interpolation_rules.clip_anchors_to_nerve_span``). A touch wholly
    outside the span is omitted from the header and the chapters, a touch
    partly outside it is truncated to its anchors inside; both are counted
    in the log.

    ``cut`` (``review_touch_filter``) says what the video shows: the whole
    block (``all``), or only the touches at the session max speed, back to
    back with separator cards (``session_max``); the chapters list the touches
    shown.
    """
    span, touches = _review_span(session, block, columns, touches)
    segments, shown, note = cut.plan(span.rows, touches, params.sample_every_n_rows,
                                     f"{session} {block}")
    out_video.parent.mkdir(parents=True, exist_ok=True)
    video = render_block_review(
        out_video,
        original_cells=columns[CONTACT_COL].to_numpy(dtype=object),
        interpolated_cells=columns[INTERPOLATED_COL].to_numpy(dtype=object),
        depth_cells=columns[DEPTH_COL].to_numpy(dtype=object),
        is_interpolated=columns[IS_INTERPOLATED_COL].to_numpy(dtype=bool),
        time_s=columns[TIME_COL].to_numpy(np.float64),
        anchor_rows=span.rows,
        anchor_frames=span.frames,
        anchor_labels=anchor_labels(span.rows, touches, NO_TOUCH_LABEL),
        forearm_vertices=forearm_vertices,
        forearm_colours_rgb=forearm_colours_rgb,
        camera=camera,
        penetration_clim_mm=penetration_clim_mm,
        block_line=_block_line(session, block, shown, note),
        params=params,
        rgb_frame=rgb_frame,
        segments=segments,
    )
    chapters_table(shown, video.frame_rows, params.playback_fps).to_csv(out_chapters,
                                                                        index=False)
    return video


def render_stage_block_video(
    session: str,
    block: str,
    files: StageBlockFiles,
    touches: Sequence[Touch],
    forearm_ply: Path,
    forearm_vertices: np.ndarray,
    forearm_colours_rgb: np.ndarray,
    camera: ReviewCamera,
    penetration_clim_mm: tuple,
    params: RenderParams,
    interpolation: InterpolationParams,
    out_video: Path,
    out_chapters: Path,
    rgb_frame: Optional[Callable[[int], np.ndarray]],
    cut: VideoCut,
) -> Tuple[RenderedVideo, StageReport]:
    """Render one block from the pipeline stage's outputs (review source ``pipeline_stage``).

    Same video, chapters, span rule and ``cut`` as :func:`render_block_video`, but the
    contacts are what ``interpolate_contacts_on_forearm`` wrote: the held
    panel shows the parquet's measured entries of the last anchor, the
    interpolated panel the parquet entries of each sampled row
    (``review_stage_source``). The outputs are checked against each other
    and against the stage report first (``check_stage_block``, every row
    group), then the parquet is streamed one row group at a time, skipping
    the groups that hold no row of the video; no whole block is loaded.

    Returns:
        The video and the stage report of the block.
    """
    columns = read_stage_columns(files.csv)
    span, touches = _review_span(session, block, columns, touches)
    report = check_stage_block(files, columns, span.rows, forearm_ply, len(forearm_vertices),
                               interpolation, f"{session} {block}")
    flags = columns[IS_INTERPOLATED_COL].to_numpy(dtype=bool)
    times = columns[TIME_COL].to_numpy(np.float64)
    del columns  # the contact strings are not needed for the frames
    segments, shown, note = cut.plan(span.rows, touches, params.sample_every_n_rows,
                                     f"{session} {block}")
    frames = stage_frame_contacts(files.interpolated, anchor_rows=span.rows,
                                  is_interpolated=flags, sampled_rows=segment_rows(segments))
    out_video.parent.mkdir(parents=True, exist_ok=True)
    video = render_review_frames(
        out_video,
        frames=frames,
        time_s=times,
        anchor_rows=span.rows,
        anchor_frames=span.frames,
        anchor_labels=anchor_labels(span.rows, touches, NO_TOUCH_LABEL),
        forearm_vertices=forearm_vertices,
        forearm_colours_rgb=forearm_colours_rgb,
        camera=camera,
        penetration_clim_mm=penetration_clim_mm,
        block_line=_block_line(session, block, shown, note),
        params=params,
        rgb_frame=rgb_frame,
        segments=segments,
    )
    chapters_table(shown, video.frame_rows, params.playback_fps).to_csv(out_chapters,
                                                                        index=False)
    return video, report
