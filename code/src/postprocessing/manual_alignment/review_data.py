"""Signals of one block for the alignment review window (no Qt, no matplotlib).

Reads only the columns the review lanes need from the block CSV and returns
them as arrays on the nerve clock. Nerve arrays (TTL, spikes, rate) and camera
arrays (LED, contact, hand motion) are kept apart because the shift moves only
the camera ones.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .touch_delay import DelayParams, TouchOnsets, find_single_touch_onsets

TIME_COLUMN = "time_nerve"
TTL_COLUMN = "Nerve_TTL"
SPIKE_COLUMN = "Nerve_spike"
RATE_COLUMN = "Nerve_freq"
LED_COLUMN = "led_on"
FRAME_COLUMN = "frame_index"
CONTACT_COLUMN = "contact_detected"
DEPTH_COLUMN = "contact_depth"
DEPTH_NORMAL_COLUMN = "contact_depth_along_normal"
DEPTH_1KHZ_COLUMN = "contact_depth_1khz"
AREA_COLUMN = "contact_area"
TOUCH_COLUMN = "single_touch_id"
TRIAL_COLUMN = "trial_id"
HAND_STICKER_COLUMNS = tuple(f"sticker_{color}_position_{axis}"
                             for color in ("green", "yellow") for axis in "xyz")
BASE_REVIEW_COLUMNS = (TIME_COLUMN, TTL_COLUMN, SPIKE_COLUMN, RATE_COLUMN, LED_COLUMN, FRAME_COLUMN,
                  CONTACT_COLUMN, DEPTH_COLUMN, DEPTH_NORMAL_COLUMN, DEPTH_1KHZ_COLUMN, AREA_COLUMN,
                  TOUCH_COLUMN, TRIAL_COLUMN) + HAND_STICKER_COLUMNS


@dataclass
class BlockSignals:
    # nerve clock, seconds (never shifted)
    time_s: np.ndarray
    ttl: np.ndarray
    rate: np.ndarray
    spikes_s: np.ndarray
    # camera, 1 kHz rows (shifted by the decision)
    led_on: np.ndarray
    depth_1khz: np.ndarray
    edge_flag: np.ndarray         # per row, True on edge-projected rows (all False without the column)
    # camera, per frame; times are the nerve times of the frame rows at shift 0
    frame_index: np.ndarray
    frame_time_s: np.ndarray
    frame_led: np.ndarray
    frame_depth: np.ndarray
    frame_area: np.ndarray
    frame_speed: np.ndarray
    led_edge_s: np.ndarray        # mid-gap time of each LED state change between frames
    onsets: TouchOnsets
    gesture_counts: dict = field(default_factory=dict)    # gesture value -> number of single touches
    frame_touch_id: np.ndarray = field(default_factory=lambda: np.zeros(0))   # single_touch_id per camera frame (0 = none)
    contact_spans: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))  # (start_s, end_s) where contact_detected == 1

    @property
    def n_approved_touches(self) -> int:
        ids = np.nan_to_num(self.frame_touch_id, nan=0.0)
        return int(len(np.unique(ids[ids > 0])))


def touch_bands(frame_time_s: np.ndarray, frame_touch_id: np.ndarray, tail_s: float) -> np.ndarray:
    """One ``(start_s, end_s, touch_id)`` row per run of frames sharing a ``single_touch_id`` > 0.

    The band runs from the first frame of the touch to its last frame plus ``tail_s`` (one frame period),
    as in the single-touch review GUI. Frames with id 0 belong to no band.
    """
    ids = np.nan_to_num(np.asarray(frame_touch_id, float), nan=0.0)
    t = np.asarray(frame_time_s, float)
    if len(ids) == 0:
        return np.zeros((0, 3))
    cuts = np.flatnonzero(np.diff(ids) != 0) + 1
    starts, ends = np.concatenate(([0], cuts)), np.concatenate((cuts, [len(ids)]))
    keep = ids[starts] > 0
    return np.column_stack([t[starts[keep]], t[ends[keep] - 1] + tail_s, ids[starts[keep]]]) if keep.any()         else np.zeros((0, 3))


def contact_spans_from_rows(time_s: np.ndarray, contact: np.ndarray) -> np.ndarray:
    """``(start_s, end_s)`` of each run where ``contact_detected`` is 1, at the resolution of the block rows.

    The column may hold values only on camera-frame rows (NaN between): a value is held until the next
    one, so explicit 1 rows at 1 kHz (edge-projected ramps) are covered exactly and frame-rate values
    cover their frame period. ``end_s`` is the time of the first row after the run.
    """
    t = np.asarray(time_s, float)
    c = pd.Series(np.asarray(contact, float)).ffill().fillna(0.0).to_numpy() > 0
    if not len(c):
        return np.zeros((0, 2))
    edges = np.flatnonzero(np.diff(np.concatenate(([0], c.astype(int), [0]))))
    starts, ends = edges[0::2], edges[1::2]
    return np.column_stack([t[starts], t[np.minimum(ends, len(t) - 1)]]) if len(starts) else np.zeros((0, 2))


def gesture_label(counts: dict) -> str:
    """'tap', 'stroke', 'mixed (n tap / m stroke)' or 'type ?' from the touches' gesture values."""
    counts = {k: v for k, v in counts.items() if v}
    if not counts:
        return "type ?"
    if len(counts) == 1:
        return next(iter(counts))
    parts = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return "mixed (" + " / ".join(f"{n} {name}" for name, n in parts) + ")"


def hand_speed_mm_s(frame_index: np.ndarray, frame_time_s: np.ndarray, stickers: np.ndarray) -> np.ndarray:
    """Speed of the mid-point of the green and yellow stickers between consecutive frames."""
    centre = 0.5 * (stickers[:, :3] + stickers[:, 3:])
    speed = np.full(len(frame_index), np.nan)
    if len(frame_index) > 1:
        gap = np.diff(frame_index)
        dt = np.diff(frame_time_s)
        with np.errstate(divide="ignore", invalid="ignore"):
            speed[1:] = np.linalg.norm(np.diff(centre, axis=0), axis=1) / dt
        speed[1:][gap != 1] = np.nan
    return speed


def led_edges_between_frames(frame_time_s: np.ndarray, frame_led: np.ndarray) -> np.ndarray:
    """Mid-gap times of the LED state changes between consecutive frames.

    A frame-gap time, not a fitted sub-frame edge: it is good to about half a
    frame (16 ms), which is enough to see a shift of the camera against the TTL.
    """
    led = np.nan_to_num(frame_led, nan=0.0) > 0
    changed = np.flatnonzero(led[1:] != led[:-1])
    return 0.5 * (frame_time_s[changed] + frame_time_s[changed + 1])


def load_block_signals(csv_path, params: DelayParams) -> BlockSignals:
    wanted = set(BASE_REVIEW_COLUMNS) | {params.edge_projected_column, params.gesture_column}
    present = [c for c in pd.read_csv(csv_path, nrows=0).columns if c in wanted]
    try:      # the pyarrow reader is several times faster on these 1 kHz tables
        frame = pd.read_csv(csv_path, usecols=present, engine="pyarrow")
    except (ImportError, ValueError):
        frame = pd.read_csv(csv_path, usecols=present, low_memory=False)
    missing = [c for c in (TIME_COLUMN, TTL_COLUMN, SPIKE_COLUMN, LED_COLUMN, FRAME_COLUMN) if c not in frame]
    if missing:
        raise KeyError(f"{csv_path}: review columns missing: {missing}")

    def col(name: str) -> np.ndarray:
        return frame[name].to_numpy(float) if name in frame else np.full(len(frame), np.nan)

    time_s = col(TIME_COLUMN)
    on_frame = frame[FRAME_COLUMN].notna().to_numpy()
    first = (~frame.loc[on_frame, FRAME_COLUMN].duplicated()).to_numpy()
    rows = np.flatnonzero(on_frame)[first]
    frame_index = col(FRAME_COLUMN)[rows]
    frame_time = time_s[rows]
    stickers = np.column_stack([col(c)[rows] for c in HAND_STICKER_COLUMNS])
    frame_led = col(LED_COLUMN)[rows]
    edge_flag = None   # no edge-projected column (data from before edge projection): no projected start
    if params.edge_projected_column in frame:
        edge_flag = (frame[params.edge_projected_column].astype(str).str.lower() == "true").to_numpy()
    onsets = find_single_touch_onsets(
        frame_index, frame_time, col(CONTACT_COLUMN)[rows], col(DEPTH_NORMAL_COLUMN)[rows],
        col(TOUCH_COLUMN)[rows], col(TRIAL_COLUMN)[rows], params,
        frame_row=rows, edge_flag=edge_flag, row_time_s=time_s)
    gesture_counts = {}
    if params.gesture_column in frame:
        touches = frame.loc[frame[TOUCH_COLUMN] > 0, [TOUCH_COLUMN, params.gesture_column]].dropna()
        gesture_counts = touches.groupby(TOUCH_COLUMN)[params.gesture_column].first().astype(str).value_counts().to_dict()
    return BlockSignals(
        contact_spans=contact_spans_from_rows(time_s, col(CONTACT_COLUMN)), frame_touch_id=np.nan_to_num(col(TOUCH_COLUMN)[rows], nan=0.0), gesture_counts=gesture_counts, time_s=time_s, ttl=col(TTL_COLUMN), rate=np.nan_to_num(col(RATE_COLUMN), nan=0.0),
        spikes_s=time_s[np.nan_to_num(col(SPIKE_COLUMN), nan=0.0) > 0],
        led_on=col(LED_COLUMN), depth_1khz=col(DEPTH_1KHZ_COLUMN),
        edge_flag=np.zeros(len(frame), bool) if edge_flag is None else edge_flag,
        frame_index=frame_index, frame_time_s=frame_time, frame_led=frame_led,
        frame_depth=col(DEPTH_COLUMN)[rows], frame_area=col(AREA_COLUMN)[rows],
        frame_speed=hand_speed_mm_s(frame_index, frame_time, stickers),
        led_edge_s=led_edges_between_frames(frame_time, frame_led), onsets=onsets)
