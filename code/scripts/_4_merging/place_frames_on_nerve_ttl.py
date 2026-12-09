"""Per-block frame placement on the nerve TTL: I/O task and sidecar writer.

Thin I/O shell around :mod:`merging.frame_placement`. For one block it reads
the unified camera CSV (``frame_index``, ``led_on``), the nerve CSV
(``Sec_FromStart``, ``TTL_Aut``) and the LED ROI clip, places the frames
coarsely with the existing TTL cross-correlation (``get_correlation``, TTL
only, no fallback), fits the frame offset ``a`` and writes a one-row sidecar
CSV with the fit, the acceptance verdict and the parameters used.

For a block that does not fail acceptance it can also write the merged block
CSV in the layout and column order of the existing merge: rows are the nerve
samples (no padding), frame ``k`` sits on the nerve row nearest
``a + k*P``, the TTL is unshifted, and spikes and frequency are read from the
pre-adjustment nerve CSV and moved earlier by the conduction lag rounded to
the nearest sample.

All paths are resolved by the caller and every threshold comes from the stage
configuration (``configs/merging_pipeline_frame_placement_dag.yaml``). A
block-level problem (bad input, high coarse lag ratio, failed acceptance) does
not stop the loop in :func:`place_frames_on_nerve_ttl_blocks`: every block is
evaluated, then one :class:`FramePlacementError` lists every failure.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from merging.frame_placement import (
    CLASS_DOUBLE,
    CLASS_NONE,
    CLASS_SINGLE,
    CLASS_UNDETERMINED,
    REASON_GLITCH,
    REASON_LOW_CONTRAST,
    REASON_NAN,
    REASON_TOO_FEW_CLEAN,
    STATUS_FAIL,
    STATUS_WARN,
    EDGE_SOURCE_BOUNDARY,
    FramePlacementParams,
    FrameRowPlacement,
    TransitionEdge,
    advance_by_samples,
    classify_transitions,
    coarse_offset_from_lag,
    conduction_lag_samples,
    evaluate_acceptance,
    fit_block_placement,
    led_state_on_sample_grid,
    linearised_roi_mean,
    list_glitch_frames,
    normalise_led,
    place_frames_on_sample_rows,
    robust_levels,
    ttl_edges,
    validate_frame_index,
)
from utils.should_process_task import clean_task_outputs, should_process_task

from .merge_neural_and_kinect_data import get_correlation

logger = logging.getLogger(__name__)

# Input schema (column names of the upstream CSVs, shared with the existing merge).
CAMERA_FRAME_INDEX_COLUMN = "frame_index"
CAMERA_LED_STATE_COLUMN = "led_on"
NERVE_TIME_S_COLUMN = "Sec_FromStart"
NERVE_TTL_COLUMN = "TTL_Aut"
MS_PER_S = 1000.0
CM_PER_M = 100.0
GREEN_CHANNEL = 1  # channel index of green in an RGB frame

# Merged output schema, shared with the existing merge (merge_neural_and_kinect_data.py).
CAMERA_TIME_COLUMN = "time"
NERVE_SPIKE_COLUMN = "Nervespike1"
NERVE_FREQ_COLUMN = "Freq"
MERGED_TIME_COLUMN = "time"
MERGED_CAMERA_TIME_COLUMN = "time_kinect"
MERGED_NERVE_TIME_COLUMN = "time_nerve"
MERGED_NERVE_COLUMNS = {
    NERVE_SPIKE_COLUMN: "Nerve_spike",
    NERVE_FREQ_COLUMN: "Nerve_freq",
    NERVE_TTL_COLUMN: "Nerve_TTL",
}
# Conduction-velocity step (adjust_nerve_conduction_velocity.py): the columns it
# moves earlier by the conduction lag and the value given to the vacated tail.
CONDUCTION_SHIFTED_COLUMNS = (NERVE_SPIKE_COLUMN, NERVE_FREQ_COLUMN)
CONDUCTION_SHIFT_FILL = 0
# Unit metadata schema (same file and columns as the conduction-velocity step).
METADATA_UNIT_COLUMN = "Unit_name"
METADATA_VELOCITY_COLUMN = "conduction_velocity (m/s)"
METADATA_DISTANCE_COLUMN = "electrode_endorgan_distance (cm)"

# Configuration key of each FramePlacementParams field.
_PARAM_KEYS = {
    "frame_period_ms": "camera_frame_period_ms",
    "exposure_ms": "exposure_ms",
    "lit_fraction_exponent": "lit_fraction_exponent",
    "lit_fraction_bounds": "lit_fraction_bounds",
    "min_edge_contrast": "min_edge_contrast",
    "glitch_factor": "glitch_factor",
    "local_level_frames": "local_level_frames",
    "min_local_level_frames": "min_local_level_frames",
    "pairing_window_ms": "pairing_window_ms",
    "min_usable_edges": "min_usable_edges",
    "warn_residual_sd_ms": "warn_residual_sd_ms",
    "max_residual_sd_ms": "max_residual_sd_ms",
    "slope_alert_n_se": "slope_alert_n_se",
    "boundary_fallback": "boundary_fallback",
    "boundary_fallback_below_subframe_edges": "boundary_fallback_below_subframe_edges",
    "boundary_min_stable_frames": "boundary_min_stable_frames",
}
_TASK_KEYS = ("gamma", "coarse_correlation_downsampling", "max_coarse_lag_ratio")

# Sidecar columns compared with the current configuration before an existing
# sidecar is reused (a changed parameter forces a refit).
_PROVENANCE_COLUMNS = (
    "period_ms",
    "exposure_ms",
    "lit_fraction_exponent",
    "gamma",
    "lit_fraction_low",
    "lit_fraction_high",
    "min_edge_contrast",
    "glitch_factor",
    "local_level_frames",
    "min_local_level_frames",
    "pairing_window_ms",
    "min_usable_edges",
    "warn_residual_sd_ms",
    "max_residual_sd_ms",
    "slope_alert_n_se",
    "boundary_fallback",
    "boundary_fallback_below_subframe_edges",
    "boundary_min_stable_frames",
    "coarse_correlation_downsampling",
    "max_coarse_lag_ratio",
)
_TEXT_COLUMNS = ("failures", "warnings", "glitch_frames", "notes")


class FramePlacementError(RuntimeError):
    """Raised after the block loop when one or more blocks failed.

    Attributes:
        failures: ``(block label, reason)`` for every failed block.
        records: sidecar rows of every block that produced one (passed,
            warned and failed acceptance), for reporting.
    """

    def __init__(self, failures: Sequence[tuple[str, str]], records: Sequence[dict]):
        self.failures = list(failures)
        self.records = list(records)
        lines = [f"  - {label}: {reason}" for label, reason in self.failures]
        super().__init__(f"Frame placement failed for {len(self.failures)} block(s):\n" + "\n".join(lines))


@dataclass(frozen=True)
class FramePlacementTaskConfig:
    """Everything the task needs from the stage configuration."""

    params: FramePlacementParams
    gamma: float
    coarse_correlation_downsampling: float
    max_coarse_lag_ratio: float

    @classmethod
    def from_parameters(cls, parameters: Mapping) -> FramePlacementTaskConfig:
        """Build from the DAG ``parameters`` mapping; raises listing every missing key."""
        missing = [k for k in (*_PARAM_KEYS.values(), *_TASK_KEYS) if k not in parameters]
        if missing:
            raise KeyError(f"frame placement configuration is missing: {', '.join(missing)}")
        values = {name: parameters[key] for name, key in _PARAM_KEYS.items()}
        values["lit_fraction_bounds"] = tuple(float(v) for v in values["lit_fraction_bounds"])
        values["boundary_fallback"] = bool(values["boundary_fallback"])
        return cls(
            params=FramePlacementParams(**values),
            gamma=float(parameters["gamma"]),
            coarse_correlation_downsampling=float(parameters["coarse_correlation_downsampling"]),
            max_coarse_lag_ratio=float(parameters["max_coarse_lag_ratio"]),
        )

    def provenance(self) -> dict:
        """Parameter values written into every sidecar row."""
        p = self.params
        return {
            "period_ms": p.frame_period_ms,
            "exposure_ms": p.exposure_ms,
            "lit_fraction_exponent": p.lit_fraction_exponent,
            "gamma": self.gamma,
            "lit_fraction_low": p.lit_fraction_bounds[0],
            "lit_fraction_high": p.lit_fraction_bounds[1],
            "min_edge_contrast": p.min_edge_contrast,
            "glitch_factor": p.glitch_factor,
            "local_level_frames": p.local_level_frames,
            "min_local_level_frames": p.min_local_level_frames,
            "pairing_window_ms": p.pairing_window_ms,
            "min_usable_edges": p.min_usable_edges,
            "warn_residual_sd_ms": p.warn_residual_sd_ms,
            "max_residual_sd_ms": p.max_residual_sd_ms,
            "slope_alert_n_se": p.slope_alert_n_se,
            "boundary_fallback": int(p.boundary_fallback),
            "boundary_fallback_below_subframe_edges": p.boundary_fallback_below_subframe_edges,
            "boundary_min_stable_frames": p.boundary_min_stable_frames,
            "coarse_correlation_downsampling": self.coarse_correlation_downsampling,
            "max_coarse_lag_ratio": self.max_coarse_lag_ratio,
        }


@dataclass(frozen=True)
class MergedOutputConfig:
    """Layout settings of the merged block CSV (same behaviour as the existing merge)."""

    forward_filled_columns: tuple[str, ...]
    forward_fill_leading_value: int

    @classmethod
    def from_parameters(cls, parameters: Mapping) -> MergedOutputConfig:
        """Build from the DAG ``parameters`` mapping; raises listing every missing key."""
        keys = ("forward_filled_columns", "forward_fill_leading_value")
        missing = [k for k in keys if k not in parameters]
        if missing:
            raise KeyError(f"merged output configuration is missing: {', '.join(missing)}")
        return cls(
            forward_filled_columns=tuple(str(c) for c in parameters["forward_filled_columns"]),
            forward_fill_leading_value=int(parameters["forward_fill_leading_value"]),
        )


@dataclass(frozen=True)
class MergedBlockFiles:
    """Resolved paths and identity needed to write one block's merged CSV.

    Attributes:
        merged_csv: output path of the merged CSV.
        schema_reference_csv: an existing merged CSV whose header (names and
            order) the new CSV must reproduce; only its header is read.
        nerve_metadata_csv: unit metadata with the conduction velocity and the
            electrode to end-organ distance.
        unit_name: the unit's row in the metadata (``Unit_name``).
    """

    merged_csv: Path
    schema_reference_csv: Path
    nerve_metadata_csv: Path
    unit_name: str


@dataclass(frozen=True)
class BlockFiles:
    """Resolved input and output paths of one block.

    ``label`` names the block in logs, the sidecar and the final error.
    ``merge`` is required when the run writes merged CSVs.
    """

    label: str
    camera_csv: Path
    nerve_csv: Path
    roi_clip: Path
    sidecar_csv: Path
    merge: MergedBlockFiles | None = None


# ---------------------------------------------------------------------------
# Readers
# ---------------------------------------------------------------------------


def read_camera_led_state(camera_csv: Path) -> np.ndarray:
    """``led_on`` per frame from the unified camera CSV (frame index checked contiguous)."""
    frames = pd.read_csv(camera_csv, usecols=[CAMERA_FRAME_INDEX_COLUMN, CAMERA_LED_STATE_COLUMN])
    validate_frame_index(frames[CAMERA_FRAME_INDEX_COLUMN].to_numpy())
    led_on = frames[CAMERA_LED_STATE_COLUMN].to_numpy(dtype=float)
    if not np.isfinite(led_on).all():
        raise ValueError(f"{camera_csv.name}: {CAMERA_LED_STATE_COLUMN} has missing values")
    return led_on.astype(int)


def read_nerve_ttl(nerve_csv: Path) -> tuple[np.ndarray, np.ndarray]:
    """Nerve sample times (ms) and the binary TTL from the nerve CSV."""
    nerve = pd.read_csv(nerve_csv, usecols=[NERVE_TIME_S_COLUMN, NERVE_TTL_COLUMN])
    time_ms = nerve[NERVE_TIME_S_COLUMN].to_numpy(dtype=float) * MS_PER_S
    if time_ms.size < 2 or not np.all(np.diff(time_ms) > 0):
        raise ValueError(f"{nerve_csv.name}: {NERVE_TIME_S_COLUMN} must be strictly increasing")
    return time_ms, nerve[NERVE_TTL_COLUMN].to_numpy(dtype=float)


def read_roi_green(roi_clip: Path) -> np.ndarray:
    """Green channel of every frame of the LED ROI clip, shape (frames, height, width).

    Decoded with the repository video reader. Imported here because
    ``preprocessing.common`` loads heavy C extensions that the other merging
    tasks do not need; this module does not use CuPy.
    """
    from preprocessing.common.data_access.video_mp4_manager import ColorFormat, VideoMP4Manager

    frames = list(VideoMP4Manager(roi_clip, color_format=ColorFormat.RGB))
    if not frames:
        raise ValueError(f"{roi_clip.name}: no frame decoded")
    return np.stack([f[:, :, GREEN_CHANNEL] for f in frames])


# ---------------------------------------------------------------------------
# One block
# ---------------------------------------------------------------------------


def coarse_frame_offset_ms(
    led_on: np.ndarray,
    time_ms: np.ndarray,
    ttl: np.ndarray,
    config: FramePlacementTaskConfig,
) -> dict:
    """Coarse ``a`` from the TTL cross-correlation; raises on a high lag ratio.

    Only the TTL branch of the existing merge is used: no contact-area
    fallback and no zero-lag default.
    """
    sample_period_ms = float(np.mean(np.diff(time_ms)))
    led_grid = led_state_on_sample_grid(led_on, config.params.frame_period_ms, sample_period_ms)
    match_score, lag = get_correlation(led_grid, ttl, downsampling=config.coarse_correlation_downsampling)
    lag_ratio = abs(lag) / led_grid.size
    if lag_ratio > config.max_coarse_lag_ratio:
        raise ValueError(f"coarse TTL lag ratio {lag_ratio:.3f} > {config.max_coarse_lag_ratio} (lag {lag} samples)")
    offset = coarse_offset_from_lag(lag, float(time_ms[0]), sample_period_ms, config.params.frame_period_ms)
    return {
        "coarse_offset_ms": offset,
        "coarse_lag_samples": int(lag),
        "coarse_lag_ratio": lag_ratio,
        "coarse_match_score": float(match_score),
    }


def _class_counts(led_edges: Sequence[TransitionEdge]) -> dict:
    counts = {"n_led_edges": len(led_edges)}
    for name in (CLASS_SINGLE, CLASS_NONE, CLASS_DOUBLE, CLASS_UNDETERMINED):
        counts[f"n_class_{name}"] = sum(e.edge_class == name for e in led_edges)
    for name in (REASON_NAN, REASON_GLITCH, REASON_TOO_FEW_CLEAN, REASON_LOW_CONTRAST):
        counts[f"n_excluded_{name}"] = sum(e.reason == name for e in led_edges)
    counts["n_led_edges_usable"] = sum(e.usable for e in led_edges)
    return counts


def fit_block_record(
    green: np.ndarray,
    led_on: np.ndarray,
    time_ms: np.ndarray,
    ttl: np.ndarray,
    config: FramePlacementTaskConfig,
) -> dict:
    """Fit one block from in-memory arrays and return its sidecar fields."""
    if green.shape[0] != led_on.size:
        raise ValueError(f"ROI clip has {green.shape[0]} frames but the camera CSV has {led_on.size}")
    params = config.params
    x = linearised_roi_mean(green, config.gamma)
    off_level, on_level = robust_levels(x, led_on)
    r = normalise_led(x, off_level, on_level)
    glitches = list_glitch_frames(r, params.glitch_factor)
    led_edges = classify_transitions(r, led_on, glitches, params)
    coarse = coarse_frame_offset_ms(led_on, time_ms, ttl, config)
    ttl_t, ttl_p = ttl_edges(ttl, time_ms)
    placement = fit_block_placement(
        led_edges, ttl_t, ttl_p, coarse["coarse_offset_ms"], params, glitches, r[glitches]
    )
    fit = placement.fit
    verdict = evaluate_acceptance(fit, params)
    notes = (
        f"frame-boundary fallback: {placement.n_boundary_edges} boundary edges (no sub-frame edge), "
        f"edge time uncertainty +-{placement.boundary_half_width_ms:.1f} ms"
        if placement.edge_source == EDGE_SOURCE_BOUNDARY
        else ""
    )
    return {
        "status": verdict.status,
        "failures": "; ".join(verdict.failures),
        "warnings": "; ".join(verdict.warnings),
        "notes": notes,
        "edge_source": placement.edge_source,
        "n_subframe_edges": placement.n_subframe_edges,
        "n_boundary_edges": placement.n_boundary_edges,
        "n_boundary_eligible": placement.n_boundary_eligible,
        "boundary_half_width_ms": placement.boundary_half_width_ms,
        "a_ms": fit.offset_ms,
        "n_edges_used": fit.n_edges,
        "n_on_used": fit.n_on,
        "n_off_used": fit.n_off,
        "residual_sd_ms": fit.residual_sd_ms,
        "on_residual_mean_ms": fit.on_residual_mean_ms,
        "off_residual_mean_ms": fit.off_residual_mean_ms,
        "on_minus_off_ms": fit.on_minus_off_ms,
        "residual_slope_ms_per_s": fit.residual_slope_ms_per_s,
        "residual_slope_se_ms_per_s": fit.residual_slope_se_ms_per_s,
        "n_frames": int(led_on.size),
        "n_ttl_edges": int(ttl_t.size),
        **_class_counts(led_edges),
        "off_level": off_level,
        "on_level": on_level,
        "n_glitch_frames": len(fit.glitch_frames),
        "glitch_frames": ";".join(f"{k}:{v:.3f}" for k, v in zip(fit.glitch_frames, fit.glitch_values)),
        **coarse,
        **config.provenance(),
    }


# ---------------------------------------------------------------------------
# Merged block CSV
# ---------------------------------------------------------------------------


def read_conduction_lag_s(metadata_csv: Path, unit_name: str) -> float:
    """Conduction lag (s) of a unit: electrode to end-organ distance over conduction velocity.

    Same inputs and formula as the conduction-velocity step.
    """
    metadata = pd.read_csv(metadata_csv)
    rows = metadata[metadata[METADATA_UNIT_COLUMN] == unit_name]
    if rows.empty:
        raise ValueError(f"unit '{unit_name}' not found in {metadata_csv.name}")
    velocity_m_s = float(rows[METADATA_VELOCITY_COLUMN].iloc[0])
    distance_cm = float(rows[METADATA_DISTANCE_COLUMN].iloc[0])
    if not velocity_m_s > 0:
        raise ValueError(f"conduction velocity of unit '{unit_name}' must be positive, got {velocity_m_s}")
    return (distance_cm / CM_PER_M) / velocity_m_s


def read_schema_columns(schema_reference_csv: Path) -> list[str]:
    """Column names, in order, of an existing merged CSV (header only)."""
    return list(pd.read_csv(schema_reference_csv, nrows=0).columns)


def check_merged_columns(columns: Sequence[str], expected: Sequence[str]) -> None:
    """Raise unless ``columns`` equals ``expected`` (names and order)."""
    if list(columns) == list(expected):
        return
    missing = [c for c in expected if c not in columns]
    extra = [c for c in columns if c not in expected]
    raise ValueError(
        f"merged columns differ from the reference schema (missing {missing}, extra {extra}"
        + (", same names in another order)" if not missing and not extra else ")")
    )


def assemble_merged_block(
    camera: pd.DataFrame,
    nerve: pd.DataFrame,
    placement: FrameRowPlacement,
    lag_samples: int,
    merge_config: MergedOutputConfig,
) -> pd.DataFrame:
    """Merged rows of one block: nerve rows of the span, camera frames on their placed rows.

    Rows are the nerve samples ``[first_row, stop_row)``; nothing is padded.
    Frame ``k`` sits on ``placement.frame_rows[k]`` and frames outside the nerve
    recording are dropped. As in the existing merge, camera columns are NaN
    between frame rows except the forward-filled state flags, ``time_kinect``
    is the camera time on frame rows, ``time`` counts seconds from the first
    row, ``time_nerve`` is the nerve clock (s) and the TTL is unshifted; spikes
    and frequency are moved earlier by the conduction lag (``lag_samples``).
    """
    if len(camera) != placement.frame_rows.size:
        raise ValueError(f"placement covers {placement.frame_rows.size} frames, camera table has {len(camera)}")
    rows = np.arange(placement.first_row, placement.stop_row)
    placed = np.flatnonzero(placement.frame_rows >= 0)
    frames = camera.iloc[placed].set_axis(placement.frame_rows[placed] - placement.first_row)
    merged = frames.reindex(np.arange(rows.size))
    with pd.option_context("future.no_silent_downcasting", True):
        for column in merge_config.forward_filled_columns:
            filled = merged[column].ffill().fillna(merge_config.forward_fill_leading_value)
            merged[column] = filled.astype(int)
    merged = merged.rename(columns={CAMERA_TIME_COLUMN: MERGED_CAMERA_TIME_COLUMN})

    nerve_time_s = nerve[NERVE_TIME_S_COLUMN].to_numpy()[rows]
    merged[MERGED_NERVE_TIME_COLUMN] = nerve_time_s
    merged[MERGED_TIME_COLUMN] = nerve_time_s - nerve_time_s[0]
    for source, target in MERGED_NERVE_COLUMNS.items():
        values = nerve[source].to_numpy()
        if source in CONDUCTION_SHIFTED_COLUMNS:
            values = advance_by_samples(values, lag_samples, CONDUCTION_SHIFT_FILL)
        merged[target] = values[rows]
    leading = [MERGED_TIME_COLUMN, MERGED_CAMERA_TIME_COLUMN, MERGED_NERVE_TIME_COLUMN]
    return merged[leading + [c for c in merged.columns if c not in leading]]


def write_merged_block(
    block: BlockFiles,
    offset_ms: float,
    config: FramePlacementTaskConfig,
    merge_config: MergedOutputConfig,
    *,
    force_processing: bool = False,
) -> dict:
    """Write the merged CSV of one fitted block; return a short report.

    Skipped when the merged CSV is newer than its inputs (camera CSV, nerve
    CSV, unit metadata, sidecar). The column names and order are checked
    against the reference merged CSV before anything is written.
    """
    files = block.merge
    if files is None:
        raise ValueError(f"[{block.label}] no merged output paths given")
    inputs = [block.camera_csv, block.nerve_csv, files.nerve_metadata_csv, block.sidecar_csv]
    report = {"merged_csv": files.merged_csv.name}
    if not should_process_task(output_paths=files.merged_csv, input_paths=inputs, force=force_processing):
        logger.info(f"[{block.label}] merged CSV up to date: {files.merged_csv.name}")
        return {**report, "merged_written": False}

    camera = pd.read_csv(block.camera_csv)
    validate_frame_index(camera[CAMERA_FRAME_INDEX_COLUMN].to_numpy())
    nerve = pd.read_csv(block.nerve_csv, usecols=[NERVE_TIME_S_COLUMN, *MERGED_NERVE_COLUMNS])
    time_ms = nerve[NERVE_TIME_S_COLUMN].to_numpy(dtype=float) * MS_PER_S
    placement = place_frames_on_sample_rows(len(camera), offset_ms, config.params.frame_period_ms, time_ms)
    fs_hz = MS_PER_S / float(np.mean(np.diff(time_ms)))
    lag_s = read_conduction_lag_s(files.nerve_metadata_csv, files.unit_name)
    lag_samples = conduction_lag_samples(lag_s, fs_hz)
    merged = assemble_merged_block(camera, nerve, placement, lag_samples, merge_config)
    check_merged_columns(merged.columns, read_schema_columns(files.schema_reference_csv))

    if placement.n_frames_outside:
        logger.warning(f"[{block.label}] {placement.n_frames_outside} frame(s) outside the nerve recording dropped")
    clean_task_outputs(files.merged_csv)
    files.merged_csv.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(files.merged_csv, index=False)
    return {
        **report,
        "merged_written": True,
        "merged_rows": len(merged),
        "merged_first_nerve_row": placement.first_row,
        "n_frames_outside_nerve": placement.n_frames_outside,
        "conduction_lag_s": lag_s,
        "conduction_lag_samples": lag_samples,
    }


def _reusable_sidecar(block: BlockFiles, config: FramePlacementTaskConfig, force: bool) -> dict | None:
    """The existing sidecar row if it is up to date and was made with the current parameters."""
    inputs = [block.camera_csv, block.nerve_csv, block.roi_clip]
    if should_process_task(output_paths=block.sidecar_csv, input_paths=inputs, force=force):
        return None
    row = pd.read_csv(block.sidecar_csv).iloc[0].to_dict()
    row.update({k: "" for k in _TEXT_COLUMNS if pd.isna(row.get(k))})
    current = config.provenance()
    if any(not np.isclose(float(row.get(k, np.nan)), float(current[k])) for k in _PROVENANCE_COLUMNS):
        logger.info(f"[{block.label}] sidecar parameters differ from the configuration; refitting")
        return None
    return row


def place_frames_on_nerve_ttl(
    block: BlockFiles,
    config: FramePlacementTaskConfig,
    *,
    force_processing: bool = False,
) -> dict:
    """Fit one block and write its sidecar; return the sidecar row.

    An up-to-date sidecar made with the same parameters is read back instead
    of refitting. A block that fails acceptance still gets its sidecar
    (``status == "fail"``); input errors raise.
    """
    reused = _reusable_sidecar(block, config, force_processing)
    if reused is not None:
        logger.info(f"[{block.label}] sidecar up to date: {block.sidecar_csv.name}")
        return reused
    led_on = read_camera_led_state(block.camera_csv)
    green = read_roi_green(block.roi_clip)
    time_ms, ttl = read_nerve_ttl(block.nerve_csv)
    record = {
        "block": block.label,
        **fit_block_record(green, led_on, time_ms, ttl, config),
        "camera_csv": block.camera_csv.name,
        "nerve_csv": block.nerve_csv.name,
        "roi_clip": block.roi_clip.name,
    }
    clean_task_outputs(block.sidecar_csv)
    block.sidecar_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([record]).to_csv(block.sidecar_csv, index=False)
    return record


def place_frames_on_nerve_ttl_blocks(
    blocks: Sequence[BlockFiles],
    config: FramePlacementTaskConfig,
    merge_config: MergedOutputConfig | None = None,
    *,
    force_processing: bool = False,
) -> list[dict]:
    """Run every block, then raise one error listing all failed blocks.

    With ``merge_config``, every block that does not fail acceptance also gets
    its merged CSV (a failed block gets none); the returned records then carry
    the merge report next to the sidecar fields. Returns the records when no
    block failed.
    """
    if merge_config is not None:
        unresolved = [b.label for b in blocks if b.merge is None]
        if unresolved:
            raise ValueError(f"merged output paths missing for: {', '.join(unresolved)}")
    records: list[dict] = []
    failures: list[tuple[str, str]] = []
    for block in blocks:
        try:
            record = place_frames_on_nerve_ttl(block, config, force_processing=force_processing)
        except Exception as exc:  # noqa: BLE001 - every block must be evaluated (D4)
            logger.error(f"[{block.label}] frame placement failed: {exc}")
            failures.append((block.label, f"{type(exc).__name__}: {exc}"))
            continue
        records.append(record)
        if record["status"] == STATUS_FAIL:
            logger.error(f"[{block.label}] acceptance failed: {record['failures']}")
            failures.append((block.label, str(record["failures"])))
            continue
        if record["status"] == STATUS_WARN:
            logger.warning(f"[{block.label}] acceptance warning: {record['warnings']}")
        if merge_config is None:
            continue
        try:
            record.update(
                write_merged_block(
                    block, float(record["a_ms"]), config, merge_config, force_processing=force_processing
                )
            )
        except Exception as exc:  # noqa: BLE001 - every block must be evaluated (D4)
            logger.error(f"[{block.label}] merged output failed: {exc}")
            failures.append((block.label, f"merged output: {type(exc).__name__}: {exc}"))
    if failures:
        raise FramePlacementError(failures, records)
    return records
