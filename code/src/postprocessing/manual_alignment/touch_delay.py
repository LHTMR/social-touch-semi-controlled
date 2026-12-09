"""Contact-to-first-spike delay of the single touches of a block, for a given shift.

Used by the review window as a live reading while the shift changes; it is a
reading for the reviewer, never an input of the apply stage.

Onsets, per single touch (first contact frame after a no-contact frame, the two
frames consecutive, the contact run at least ``min_run_frames`` long):

* projected contact start (default reading): the earliest row of the
  edge-projected run between the previous frame and the first contact frame,
  i.e. the pipeline's own estimate of when the contact began (rows flagged in
  ``edge_projected_column``). A touch without such a run falls back to the
  extrapolated onset, and the summary says how many touches did.

* first-frame onset: the time of the first contact frame. It lags the true
  contact by up to one frame, so it is an upper bound on the onset time and a
  lower bound on the delay.
* extrapolated onset: the first contact frame time plus ``-depth / slope``,
  with depth the normal depth of the first contact frame and slope the depth
  change of the first two contact frames per second, clipped to at most one
  frame period earlier (and never later) than the first contact frame.

Delay: the first spike in ``spike_window_s`` after the first-contact-frame
time, taken relative to the onset of each definition; a touch counts only if no
spike falls in ``quiet_window_s`` (relative to the first contact frame). Delays
outside ``valid_delay_ms`` are dropped as mismatches. All times are seconds
unless the name says ms; the shift moves the camera times, never the spikes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Optional

import numpy as np

MS_PER_S = 1000.0


@dataclass(frozen=True)
class DelayParams:
    quiet_window_s: tuple
    spike_window_s: tuple
    valid_delay_ms: tuple
    min_run_frames: int
    suggestion_trial_quantile: float
    suggestion_min_trials: int
    edge_projected_column: str
    gesture_column: str = "type_metadata"      # block CSV column holding each touch's gesture (tap / stroke)
    onset_fallback: str = "none"               # "single_touch_segment": touches without a detected contact onset start at their segment

    @classmethod
    def from_options(cls, options: Mapping) -> "DelayParams":
        keys = ("quiet_window_s", "spike_window_s", "valid_delay_ms", "min_run_frames",
                "suggestion_trial_quantile", "suggestion_min_trials", "edge_projected_column")
        missing = [k for k in keys if k not in options]
        if missing:
            raise KeyError(f"manual alignment review options missing {missing}; set them in the DAG config")
        return cls(tuple(options["quiet_window_s"]), tuple(options["spike_window_s"]),
                   tuple(options["valid_delay_ms"]), int(options["min_run_frames"]),
                   float(options["suggestion_trial_quantile"]), int(options["suggestion_min_trials"]),
                   str(options["edge_projected_column"]), str(options.get("gesture_column", "type_metadata")),
                   str(options.get("onset_fallback", "none")))


@dataclass(frozen=True)
class TouchOnsets:
    """Single-touch onsets at shift 0 (camera times on the nerve clock, seconds)."""

    touch_id: np.ndarray
    trial_id: np.ndarray
    first_frame_s: np.ndarray
    extrapolation_s: np.ndarray   # <= 0, NaN where the slope is not positive
    projection_s: np.ndarray      # <= 0 offset of the projected contact start, NaN without a projected run
    from_segment: np.ndarray = None   # True where the onset is the touch's segment start (no contact onset found)

    def __post_init__(self) -> None:
        if self.from_segment is None:
            object.__setattr__(self, "from_segment", np.zeros(len(self.touch_id), bool))

    @property
    def default_offset_s(self) -> np.ndarray:
        """Projected start where the touch has one, else the extrapolated onset."""
        return np.where(np.isfinite(self.projection_s), self.projection_s, self.extrapolation_s)

    def __len__(self) -> int:
        return len(self.touch_id)


@dataclass(frozen=True)
class DelayStats:
    n: int
    negative_share: float
    median_ms: float
    n_fallback: int = 0       # touches of the default reading that used the extrapolated onset


@dataclass(frozen=True)
class DelaySummary:
    shift_ms: float
    n_touches: int
    projected: DelayStats      # default reading: projected start, extrapolated onset as fallback
    extrapolated: DelayStats
    first_frame: DelayStats


@dataclass(frozen=True)
class ShiftSuggestion:
    shift_ms: Optional[int]       # None: not enough trials
    n_trials: int
    exceeds_bound: bool


def find_single_touch_onsets(frame_index, frame_time_s, contact, depth_normal, touch_id, trial_id,
                             params: DelayParams, *, frame_row=None, edge_flag=None,
                             row_time_s=None) -> TouchOnsets:
    """Onsets from per-frame arrays (one entry per camera frame, in frame order).

    ``frame_row`` (row of the block of each frame), ``edge_flag`` (per row, True
    on edge-projected rows) and ``row_time_s`` (per row) give the projected
    contact start; without them every touch has none.
    """
    k = np.asarray(frame_index, float)
    t = np.asarray(frame_time_s, float)
    c = np.nan_to_num(np.asarray(contact, float), nan=0.0) > 0
    dn = np.asarray(depth_normal, float)
    tid = np.asarray(touch_id, float)
    trial = np.asarray(trial_id, float)
    seen: set = set()
    out = {"touch": [], "trial": [], "t": [], "ext": [], "proj": [], "seg": []}
    have_rows = frame_row is not None and edge_flag is not None and row_time_s is not None
    if have_rows:
        frame_row = np.asarray(frame_row, int)
        edge_flag = np.asarray(edge_flag, bool)
        row_time_s = np.asarray(row_time_s, float)
    for i in range(1, len(k)):
        if not (c[i] and not c[i - 1] and k[i] - k[i - 1] == 1):
            continue
        j = i
        while j + 1 < len(k) and c[j + 1] and k[j + 1] - k[j] == 1:
            j += 1
        if j - i + 1 < params.min_run_frames:
            continue
        touch = np.nan_to_num(tid[i], nan=0.0)
        if touch <= 0 or np.nan_to_num(trial[i], nan=0.0) <= 0 or touch in seen:
            continue
        seen.add(touch)
        period = t[i] - t[i - 1]
        slope = (dn[i + 1] - dn[i]) / (t[i + 1] - t[i]) if i + 1 < len(k) and k[i + 1] == k[i] + 1 else math.nan
        if math.isfinite(slope) and slope > 0 and math.isfinite(dn[i]):
            ext = float(np.clip(-dn[i] / slope, -period, 0.0))
        else:
            ext = math.nan
        proj = math.nan
        if have_rows:
            flagged = np.flatnonzero(edge_flag[frame_row[i - 1] + 1:frame_row[i]])
            if len(flagged):
                proj = min(0.0, float(row_time_s[frame_row[i - 1] + 1 + flagged[0]] - t[i]))
        out["proj"].append(proj)
        out["seg"].append(False)
        out["touch"].append(touch)
        out["trial"].append(trial[i])
        out["t"].append(t[i])
        out["ext"].append(ext)
    if params.onset_fallback == "single_touch_segment":
        # a touch with no detectable contact onset (no no-contact frame before its first contact frame) starts
        # where its single-touch segment starts; offsets 0 make all three delay readings relative to that start
        for touch in np.unique(tid[np.nan_to_num(tid, nan=0.0) > 0]):
            if touch in seen:
                continue
            i = int(np.flatnonzero(tid == touch)[0])
            seen.add(touch)
            for key, value in (("touch", touch), ("trial", trial[i]), ("t", t[i]), ("ext", 0.0), ("proj", 0.0),
                               ("seg", True)):
                out[key].append(value)
    return TouchOnsets(*(np.asarray(out[key], float) for key in ("touch", "trial", "t", "ext", "proj")),
                       from_segment=np.asarray(out["seg"], bool))


def delays_ms(onsets: TouchOnsets, spikes_s: np.ndarray, shift_ms: float, params: DelayParams):
    """``(default, extrapolated, first_frame)`` delays in ms per touch; NaN where a touch does not count.

    ``default`` is relative to the projected contact start, or to the
    extrapolated onset where the touch has no projected run.
    """
    spikes = np.sort(np.asarray(spikes_s, float))
    first = np.full(len(onsets), np.nan)
    ext = np.full(len(onsets), np.nan)
    default = np.full(len(onsets), np.nan)
    lo_valid, hi_valid = params.valid_delay_ms
    offsets = onsets.default_offset_s
    for n in range(len(onsets)):
        origin = onsets.first_frame_s[n] + shift_ms / MS_PER_S
        qa, qb = (np.searchsorted(spikes, origin + w, side="right") for w in params.quiet_window_s)
        if qb > qa:   # a spike in the quiet period
            continue
        sa = np.searchsorted(spikes, origin + params.spike_window_s[0], side="right")
        sb = np.searchsorted(spikes, origin + params.spike_window_s[1], side="right")
        if sb <= sa:
            continue
        lat_first = (spikes[sa] - origin) * MS_PER_S
        if lo_valid < lat_first < hi_valid:
            first[n] = lat_first
        for target, offset in ((ext, onsets.extrapolation_s[n]), (default, offsets[n])):
            if np.isfinite(offset):
                lat = lat_first - offset * MS_PER_S
                if lo_valid < lat < hi_valid:
                    target[n] = lat
    return default, ext, first


def _stats(values: np.ndarray, n_fallback: int = 0) -> DelayStats:
    v = values[np.isfinite(values)]
    if len(v) == 0:
        return DelayStats(0, math.nan, math.nan, n_fallback)
    return DelayStats(len(v), float((v < 0).mean()), float(np.median(v)), n_fallback)


def summarize_delays(onsets: TouchOnsets, spikes_s: np.ndarray, shift_ms: float,
                     params: DelayParams, delays=None) -> DelaySummary:
    """Per-reading statistics at ``shift_ms``; pass ``delays`` (the ``delays_ms`` result) to avoid recomputing."""
    default, ext, first = delays if delays is not None else delays_ms(onsets, spikes_s, shift_ms, params)
    counted = np.isfinite(default)
    n_fallback = int((counted & ~np.isfinite(onsets.projection_s)).sum())
    return DelaySummary(shift_ms, len(onsets), _stats(default, n_fallback), _stats(ext), _stats(first))


def suggest_shift(onsets: TouchOnsets, spikes_s: np.ndarray, params: DelayParams,
                  max_abs_shift_ms: Optional[float]) -> ShiftSuggestion:
    """Smallest shift (<= 0: camera earlier) making the chosen quantile of trial means >= 0.

    Trial means are of the default-reading delay at shift 0 (projected contact
    start, extrapolated onset where a touch has none). A shift ``s``
    lowers every delay by ``s``, so the answer is ``min(0, floor(quantile))``.
    A suggestion only: it is shown to the reviewer and never applied.
    """
    ext, _, _ = delays_ms(onsets, spikes_s, 0.0, params)   # default reading: projected start
    ok = np.isfinite(ext)
    trials = onsets.trial_id[ok]
    if len(np.unique(trials)) < params.suggestion_min_trials:
        return ShiftSuggestion(None, int(len(np.unique(trials))), False)
    means = np.array([ext[ok][trials == tr].mean() for tr in np.unique(trials)])
    q = float(np.quantile(means, params.suggestion_trial_quantile))
    shift = int(min(0, math.floor(round(q, 6))))
    return ShiftSuggestion(shift, len(means), max_abs_shift_ms is not None and abs(shift) > max_abs_shift_ms)
