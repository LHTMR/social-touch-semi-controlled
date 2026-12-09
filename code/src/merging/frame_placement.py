"""Place camera frames on the nerve clock from LED-versus-TTL edges.

Pure numerical core of the frame-placement stage. Every function takes arrays
and a :class:`FramePlacementParams` record and returns arrays or frozen
records; nothing here reads files, decodes video, knows about pipeline tasks
or about sessions, blocks or neurons. The I/O task injects all of that.

Conventions (all times in nerve-clock milliseconds)
---------------------------------------------------
* Frame time ``T_k = a + k*P``: the mid-point of the exposure of frame ``k``
  (Azure Kinect device timestamps mark mid-exposure). ``k`` is the 0-based,
  contiguous frame index, so array position equals frame index.
* ``P`` is one shared camera frame period and ``E`` the exposure window used
  to place an edge inside a partly lit frame. Both come from configuration.
* The nerve TTL is the fixed reference: only the frame offset ``a`` is fitted.
* Polarity: ``+1`` for an on-edge (LED / TTL switching on), ``-1`` for an
  off-edge.

Sub-frame edge position
-----------------------
A frame whose exposure window ``[T_k - E/2, T_k + E/2]`` straddles an LED edge
is partly lit; its lit fraction ``f`` is the share of the window during which
the LED was on. Hence

* on-edge:  the LED switched on at ``T_k + (0.5 - f) * E``
  (lit for the last ``f*E`` of the window);
* off-edge: the LED switched off at ``T_k + (f - 0.5) * E``
  (lit for the first ``f*E`` of the window).

The measured lit fraction (from brightness) is not proportional to the lit
share of the exposure. Before the conversion to time it is corrected with
``f = f_meas ** g`` (one exponent ``g`` for both polarities), the calibration
fitted from nerve TTL pulse durations; ``g`` and ``E`` come from configuration.

The offset fit is ordinary least squares for a single intercept over both
polarities: ``a = mean(ttl_i - (k_i*P + s_i))`` where ``s_i`` is the sub-frame
term above. Pooling the polarities cancels a constant on/off asymmetry in
``a``; the per-polarity residual means are reported so the asymmetry stays
visible.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

import numpy as np

__all__ = [
    "OFF_EDGE",
    "ON_EDGE",
    "USABLE",
    "BlockAcceptance",
    "BlockFit",
    "BlockPlacement",
    "EdgePair",
    "FramePlacementParams",
    "FrameRowPlacement",
    "TransitionEdge",
    "EDGE_SOURCE_BOUNDARY",
    "EDGE_SOURCE_SUBFRAME",
    "advance_by_samples",
    "boundary_edge_uncertainty_ms",
    "boundary_eligible",
    "classify_transitions",
    "coarse_offset_from_lag",
    "conduction_lag_samples",
    "corrected_lit_fraction",
    "evaluate_acceptance",
    "fit_block_offset",
    "fit_block_placement",
    "frame_gap_midpoint_ms",
    "fit_offset",
    "led_state_on_sample_grid",
    "linearised_roi_mean",
    "list_glitch_frames",
    "nearest_sample_rows",
    "normalise_led",
    "pair_edges",
    "place_frames_on_sample_rows",
    "robust_levels",
    "subframe_edge_offset_ms",
    "ttl_edges",
    "validate_frame_index",
]

ON_EDGE = 1
OFF_EDGE = -1

# Edge classes (number of frames of the transition pair with an accepted lit
# fraction: one, zero, two) and exclusion reasons. ``USABLE`` marks an edge
# that may enter the fit once paired with a TTL edge.
CLASS_SINGLE = "single"
CLASS_NONE = "none"
CLASS_DOUBLE = "double"
CLASS_UNDETERMINED = "undetermined"

USABLE = ""
REASON_NAN = "nan"
REASON_GLITCH = "glitch"
REASON_TOO_FEW_CLEAN = "too_few_clean_frames"
REASON_LOW_CONTRAST = "low_contrast"
REASON_NONE = "no_partly_lit_frame"
REASON_DOUBLE = "two_partly_lit_frames"

EDGE_SOURCE_SUBFRAME = "subframe"
EDGE_SOURCE_BOUNDARY = "boundary"

STATUS_PASS = "pass"
STATUS_WARN = "warn"
STATUS_FAIL = "fail"


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FramePlacementParams:
    """All thresholds of the edge model and the acceptance check.

    Every value is read from the stage configuration
    (``configs/merging_pipeline_frame_placement_dag.yaml``); no field has a
    default so that no number is decided in code.

    Attributes:
        frame_period_ms: shared camera frame period ``P``.
        exposure_ms: exposure window ``E`` used for sub-frame placement.
        lit_fraction_exponent: ``g`` in the lit-fraction correction
            ``f = f_meas ** g`` applied before the conversion to time.
        lit_fraction_bounds: open interval ``(low, high)`` of an accepted lit
            fraction.
        min_edge_contrast: minimum ``on_local - off_local`` (normalised units).
        glitch_factor: ``K`` in the glitch rule ``r > 1 + K``.
        local_level_frames: number of frames inspected on each side of a
            transition pair for its local levels.
        min_local_level_frames: minimum clean frames required on each side.
        pairing_window_ms: maximum ``|TTL - LED|`` distance for a pair.
        min_usable_edges: a block with fewer usable edges fails (a block with
            none always fails).
        warn_residual_sd_ms: residual SD at or above this is a warning.
        max_residual_sd_ms: residual SD at or above this fails the block.
        slope_alert_n_se: a residual-vs-time slope whose magnitude exceeds this
            many standard errors is listed as a warning.
        boundary_fallback: allow the frame-boundary fallback (see
            :func:`fit_block_placement`).
        boundary_fallback_below_subframe_edges: the fallback runs when the
            block has fewer usable sub-frame edges than this.
        boundary_min_stable_frames: a boundary edge needs at least this many
            contiguous frames of the same LED state on each side.
    """

    frame_period_ms: float
    exposure_ms: float
    lit_fraction_exponent: float
    lit_fraction_bounds: tuple[float, float]
    min_edge_contrast: float
    glitch_factor: float
    local_level_frames: int
    min_local_level_frames: int
    pairing_window_ms: float
    min_usable_edges: int
    warn_residual_sd_ms: float
    max_residual_sd_ms: float
    slope_alert_n_se: float
    boundary_fallback: bool
    boundary_fallback_below_subframe_edges: int
    boundary_min_stable_frames: int

    def __post_init__(self) -> None:
        low, high = self.lit_fraction_bounds
        if not 0.0 <= low < high <= 1.0:
            raise ValueError(f"lit_fraction_bounds must satisfy 0 <= low < high <= 1, got {self.lit_fraction_bounds}")
        if self.frame_period_ms <= 0 or self.exposure_ms <= 0:
            raise ValueError("frame_period_ms and exposure_ms must be positive")
        if self.lit_fraction_exponent <= 0:
            raise ValueError("lit_fraction_exponent must be positive")
        if not 1 <= self.min_local_level_frames <= self.local_level_frames:
            raise ValueError("need 1 <= min_local_level_frames <= local_level_frames")
        if self.warn_residual_sd_ms > self.max_residual_sd_ms:
            raise ValueError("warn_residual_sd_ms must not exceed max_residual_sd_ms")
        if self.boundary_fallback_below_subframe_edges < 1 or self.boundary_min_stable_frames < 1:
            raise ValueError("boundary_fallback_below_subframe_edges and boundary_min_stable_frames must be >= 1")
        if self.exposure_ms >= self.frame_period_ms:
            raise ValueError("exposure_ms must be shorter than frame_period_ms (there is no gap between exposures)")


@dataclass(frozen=True)
class TransitionEdge:
    """One ``led_on`` flip between frames ``j-1`` and ``j``.

    Attributes:
        transition_frame: ``j``, the first frame in the new ``led_on`` state.
        polarity: ``ON_EDGE`` or ``OFF_EDGE``.
        edge_class: ``single`` / ``none`` / ``double``, or ``undetermined``
            when the edge was excluded before the lit fractions were judged.
        reason: ``USABLE`` (empty) or the exclusion reason.
        off_local, on_local: local levels (normalised units), NaN if unknown.
        contrast: ``on_local - off_local``, NaN if unknown.
        lit_fraction_prev, lit_fraction_next: ``f`` of frames ``j-1`` and ``j``.
        frame_k: the partly lit frame of a ``single`` edge, else -1.
        lit_fraction: measured ``f`` of ``frame_k``, else NaN.
        corrected_lit_fraction: ``lit_fraction ** g``, the lit share of the
            exposure used for the edge time, else NaN.
        subframe_offset_ms: edge time minus ``a`` (``k*P + s``) for a
            ``single`` edge, else NaN.
        pairing_time_rel_ms: edge time minus ``a`` used for pairing: the
            sub-frame time when known, else the boundary between frames
            ``j-1`` and ``j`` (``(j - 0.5) * P``).
    """

    transition_frame: int
    polarity: int
    edge_class: str
    reason: str
    off_local: float
    on_local: float
    contrast: float
    lit_fraction_prev: float
    lit_fraction_next: float
    frame_k: int
    lit_fraction: float
    corrected_lit_fraction: float
    subframe_offset_ms: float
    pairing_time_rel_ms: float
    stable_frames_before: int = 0
    stable_frames_after: int = 0

    @property
    def usable(self) -> bool:
        return self.reason == USABLE


@dataclass(frozen=True)
class EdgePair:
    """A TTL edge matched to an LED edge (indices into the caller's arrays)."""

    ttl_index: int
    led_index: int
    distance_ms: float


@dataclass(frozen=True)
class BlockFit:
    """Result of the one-parameter offset fit for one block.

    Residuals are ``ttl_i - (a + k_i*P + s_i)``. Statistics that need more
    edges than available are NaN (SD needs 2, slope SE needs 3).
    """

    offset_ms: float
    n_edges: int
    n_on: int
    n_off: int
    residual_sd_ms: float
    on_residual_mean_ms: float
    off_residual_mean_ms: float
    on_minus_off_ms: float
    residual_slope_ms_per_s: float
    residual_slope_se_ms_per_s: float
    period_ms: float
    exposure_ms: float
    lit_fraction_exponent: float
    residuals_ms: tuple[float, ...]
    glitch_frames: tuple[int, ...]
    glitch_values: tuple[float, ...]


@dataclass(frozen=True)
class BlockAcceptance:
    """Acceptance verdict of one block: ``pass`` / ``warn`` / ``fail``."""

    status: str
    failures: tuple[str, ...]
    warnings: tuple[str, ...]

    @property
    def failed(self) -> bool:
        return self.status == STATUS_FAIL


# ---------------------------------------------------------------------------
# 1.1 LED signal: linearisation, robust normalisation, glitches
# ---------------------------------------------------------------------------


def validate_frame_index(frame_index: Sequence[int]) -> None:
    """Raise unless ``frame_index`` is ``0, 1, ..., n-1`` (no gap, no repeat)."""
    idx = np.asarray(frame_index)
    expected = np.arange(idx.size)
    if idx.size == 0:
        raise ValueError("frame index is empty")
    mismatch = np.flatnonzero(idx != expected)
    if mismatch.size:
        raise ValueError(f"frame index must be 0-based and contiguous; first mismatch at position {int(mismatch[0])}")


def linearised_roi_mean(green_pixels: np.ndarray, gamma: float) -> np.ndarray:
    """Per-frame ROI mean of gamma-linearised green, ``mean(g**gamma)``.

    ``green_pixels`` has the frame on axis 0 and any pixel layout after it.
    The display full-scale factor is omitted on purpose: it multiplies every
    frame by the same constant, which :func:`normalise_led` removes.
    """
    g = np.asarray(green_pixels, dtype=float)
    if g.ndim < 2:
        raise ValueError("green_pixels must have the frame on axis 0 and pixels after it")
    return np.power(g, gamma).reshape(g.shape[0], -1).mean(axis=1)


def _as_led_state(led_on: np.ndarray) -> np.ndarray:
    state = np.asarray(led_on)
    if not np.isin(state, (0, 1)).all():
        raise ValueError("led_on must contain only 0 and 1")
    return state.astype(int)


def robust_levels(led_signal: np.ndarray, led_on: np.ndarray) -> tuple[float, float]:
    """Block off and on levels: medians of frames with ``led_on`` 0 and 1.

    Medians, never min/max: a handful of corrupted white frames must not set
    the scale. NaN frames are ignored. Raises if either state has no finite
    frame or if the on level is not above the off level.
    """
    x = np.asarray(led_signal, dtype=float)
    state = _as_led_state(led_on)
    if x.shape != state.shape:
        raise ValueError("led_signal and led_on must have the same shape")
    off_vals = x[(state == 0) & np.isfinite(x)]
    on_vals = x[(state == 1) & np.isfinite(x)]
    if off_vals.size == 0 or on_vals.size == 0:
        raise ValueError("robust levels need finite frames in both LED states")
    off_level, on_level = float(np.median(off_vals)), float(np.median(on_vals))
    if not on_level > off_level:
        raise ValueError(f"on level ({on_level}) is not above off level ({off_level})")
    return off_level, on_level


def normalise_led(led_signal: np.ndarray, off_level: float, on_level: float) -> np.ndarray:
    """``r = (x - off_level) / (on_level - off_level)``."""
    if not on_level > off_level:
        raise ValueError("on_level must be above off_level")
    return (np.asarray(led_signal, dtype=float) - off_level) / (on_level - off_level)


def list_glitch_frames(r: np.ndarray, glitch_factor: float) -> np.ndarray:
    """Indices of isolated frames with ``r > 1 + glitch_factor``.

    A frame is a glitch when it exceeds the threshold and every existing
    neighbour is below it (a first or last frame has one neighbour). A NaN
    neighbour is not "below", so such a frame is not listed. Glitches are only
    listed here; the caller records them, nothing is removed.
    """
    r = np.asarray(r, dtype=float)
    threshold = 1.0 + glitch_factor
    above = r > threshold
    below = r < threshold  # False for NaN
    prev_below = np.concatenate(([True], below[:-1]))
    next_below = np.concatenate((below[1:], [True]))
    return np.flatnonzero(above & prev_below & next_below)


# ---------------------------------------------------------------------------
# 1.2 Transition classification
# ---------------------------------------------------------------------------


def _local_level(
    r: np.ndarray,
    state: np.ndarray,
    is_glitch: np.ndarray,
    frames: np.ndarray,
    expected_state: int,
    min_frames: int,
) -> float:
    """Median of the clean frames in ``frames``, NaN if fewer than ``min_frames``.

    Clean: inside the array, finite, not a glitch, ``led_on == expected_state``.
    """
    frames = frames[(frames >= 0) & (frames < r.size)]
    clean = frames[np.isfinite(r[frames]) & ~is_glitch[frames] & (state[frames] == expected_state)]
    return float(np.median(r[clean])) if clean.size >= min_frames else float("nan")


def _excluded_edge(
    j: int,
    polarity: int,
    reason: str,
    period: float,
    edge_class: str = CLASS_UNDETERMINED,
    **levels: float,
) -> TransitionEdge:
    nan = float("nan")
    return TransitionEdge(
        transition_frame=j,
        polarity=polarity,
        edge_class=edge_class,
        reason=reason,
        off_local=levels.get("off_local", nan),
        on_local=levels.get("on_local", nan),
        contrast=levels.get("contrast", nan),
        lit_fraction_prev=levels.get("lit_fraction_prev", nan),
        lit_fraction_next=levels.get("lit_fraction_next", nan),
        frame_k=-1,
        lit_fraction=nan,
        corrected_lit_fraction=nan,
        subframe_offset_ms=nan,
        pairing_time_rel_ms=(j - 0.5) * period,
    )


def corrected_lit_fraction(lit_fraction: float, exponent: float) -> float:
    """Lit share of the exposure from the measured lit fraction, ``f_meas ** g``.

    Same exponent for on- and off-edges. An accepted partly lit frame has
    ``f_meas`` in ``(0, 1)``, so the result stays in ``(0, 1)``.
    """
    return float(lit_fraction) ** float(exponent)


def subframe_edge_offset_ms(lit_share: float, polarity: int, exposure_ms: float) -> float:
    """Edge time minus the frame time ``T_k`` for a frame lit during ``lit_share`` of ``E``.

    On-edge: lit for the last ``lit_share*E`` of the window -> ``(0.5 - lit_share) * E``.
    Off-edge: lit for the first ``lit_share*E`` of the window -> ``(lit_share - 0.5) * E``.
    """
    sign = 1.0 if polarity == ON_EDGE else -1.0
    return sign * (0.5 - lit_share) * exposure_ms


def _classify_one(
    r: np.ndarray,
    state: np.ndarray,
    is_glitch: np.ndarray,
    j: int,
    params: FramePlacementParams,
) -> TransitionEdge:
    polarity = ON_EDGE if state[j] == 1 else OFF_EDGE
    period = params.frame_period_ms
    pair = np.array([j - 1, j])
    guard = np.arange(j - 2, j + 2)
    guard = guard[(guard >= 0) & (guard < r.size)]

    if not np.isfinite(r[pair]).all():
        return _excluded_edge(j, polarity, REASON_NAN, period)
    if is_glitch[guard].any():
        return _excluded_edge(j, polarity, REASON_GLITCH, period)

    n = params.local_level_frames
    n_min = params.min_local_level_frames
    before = _local_level(r, state, is_glitch, np.arange(j - 1 - n, j - 1), state[j - 1], n_min)
    after = _local_level(r, state, is_glitch, np.arange(j + 1, j + 1 + n), state[j], n_min)
    if not (np.isfinite(before) and np.isfinite(after)):
        return _excluded_edge(j, polarity, REASON_TOO_FEW_CLEAN, period)

    off_local, on_local = (before, after) if polarity == ON_EDGE else (after, before)
    contrast = on_local - off_local
    levels = {"off_local": off_local, "on_local": on_local, "contrast": contrast}
    if not contrast >= params.min_edge_contrast:
        return _excluded_edge(j, polarity, REASON_LOW_CONTRAST, period, **levels)

    f_prev, f_next = (float(v) for v in (r[pair] - off_local) / contrast)
    low, high = params.lit_fraction_bounds
    partial = [low < f < high for f in (f_prev, f_next)]
    levels.update(lit_fraction_prev=f_prev, lit_fraction_next=f_next)
    if sum(partial) == 0:
        return _excluded_edge(j, polarity, REASON_NONE, period, CLASS_NONE, **levels)
    if sum(partial) == 2:
        return _excluded_edge(j, polarity, REASON_DOUBLE, period, CLASS_DOUBLE, **levels)

    k, f = (j - 1, f_prev) if partial[0] else (j, f_next)
    f_true = corrected_lit_fraction(f, params.lit_fraction_exponent)
    edge_rel = k * period + subframe_edge_offset_ms(f_true, polarity, params.exposure_ms)
    return TransitionEdge(
        transition_frame=j,
        polarity=polarity,
        edge_class=CLASS_SINGLE,
        reason=USABLE,
        off_local=off_local,
        on_local=on_local,
        contrast=contrast,
        lit_fraction_prev=f_prev,
        lit_fraction_next=f_next,
        frame_k=int(k),
        lit_fraction=f,
        corrected_lit_fraction=f_true,
        subframe_offset_ms=edge_rel,
        pairing_time_rel_ms=edge_rel,
    )


def classify_transitions(
    r: np.ndarray,
    led_on: np.ndarray,
    glitch_frames: np.ndarray,
    params: FramePlacementParams,
) -> list[TransitionEdge]:
    """Classify every ``led_on`` flip and place the usable ones sub-frame.

    Exclusion reasons are checked in this order: NaN in the transition pair,
    a glitch in frames ``j-2..j+1``, fewer than ``min_local_level_frames``
    clean frames on either side (among ``local_level_frames`` frames beyond
    the pair), contrast below ``min_edge_contrast``, then the edge class
    (``none`` / ``double`` excluded, ``single`` usable). Edges at the start or
    end of the block fail the clean-frame count and are returned (counted),
    not dropped.
    """
    r = np.asarray(r, dtype=float)
    state = _as_led_state(led_on)
    if r.shape != state.shape or r.ndim != 1:
        raise ValueError("r and led_on must be 1-D arrays of the same length")
    is_glitch = np.zeros(r.size, dtype=bool)
    is_glitch[np.asarray(glitch_frames, dtype=int)] = True
    flips = np.flatnonzero(np.diff(state) != 0) + 1
    bounds = np.concatenate(([0], flips, [state.size]))
    edges = []
    for n, j in enumerate(flips):
        edge = _classify_one(r, state, is_glitch, int(j), params)
        edges.append(
            replace(
                edge,
                stable_frames_before=int(bounds[n + 1] - bounds[n]),
                stable_frames_after=int(bounds[n + 2] - bounds[n + 1]),
            )
        )
    return edges


# ---------------------------------------------------------------------------
# 1.3 TTL edges and pairing
# ---------------------------------------------------------------------------


def ttl_edges(ttl_state: np.ndarray, time_ms: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Edges of a binary TTL: (time of the first sample in the new state, polarity).

    ``ttl_state`` holds 0, 1 or NaN. A change between two samples is an edge
    only if both samples are finite, so a change across, into or out of a
    NaN sample is not an edge.
    """
    ttl = np.asarray(ttl_state, dtype=float)
    t = np.asarray(time_ms, dtype=float)
    if ttl.shape != t.shape or ttl.ndim != 1:
        raise ValueError("ttl_state and time_ms must be 1-D arrays of the same length")
    finite = np.isfinite(ttl)
    if not np.isin(ttl[finite], (0.0, 1.0)).all():
        raise ValueError("ttl_state must contain only 0, 1 or NaN")
    both_finite = finite[1:] & finite[:-1]
    with np.errstate(invalid="ignore"):
        changed = np.diff(ttl) != 0
    idx = np.flatnonzero(both_finite & changed) + 1
    polarity = np.where(ttl[idx] == 1.0, ON_EDGE, OFF_EDGE).astype(int)
    return t[idx], polarity


def pair_edges(
    ttl_times_ms: np.ndarray,
    ttl_polarity: np.ndarray,
    led_times_ms: np.ndarray,
    led_polarity: np.ndarray,
    window_ms: float,
) -> list[EdgePair]:
    """Match TTL edges to same-polarity LED edges within ``window_ms``.

    Candidates are assigned greedily from the smallest distance up, so each
    TTL edge gets its nearest free LED edge and no LED edge is used twice.
    Returned pairs are sorted by TTL index; ``distance_ms`` is TTL minus LED.
    """
    tt, tp = np.asarray(ttl_times_ms, dtype=float), np.asarray(ttl_polarity)
    lt, lp = np.asarray(led_times_ms, dtype=float), np.asarray(led_polarity)
    if tt.shape != tp.shape or lt.shape != lp.shape:
        raise ValueError("times and polarities must have matching shapes")
    distance = np.abs(tt[:, None] - lt[None, :])
    candidate = (tp[:, None] == lp[None, :]) & (distance <= window_ms)
    ti, li = np.nonzero(candidate)
    order = np.argsort(distance[ti, li], kind="stable")
    used_ttl: set[int] = set()
    used_led: set[int] = set()
    pairs: list[EdgePair] = []
    for t_i, l_i in zip(ti[order].tolist(), li[order].tolist()):
        if t_i in used_ttl or l_i in used_led:
            continue
        used_ttl.add(t_i)
        used_led.add(l_i)
        pairs.append(EdgePair(t_i, l_i, float(tt[t_i] - lt[l_i])))
    led_used = [p.led_index for p in pairs]
    assert len(led_used) == len(set(led_used)), "an LED edge was paired twice"
    return sorted(pairs, key=lambda p: p.ttl_index)


# ---------------------------------------------------------------------------
# Coarse placement helpers (the cross-correlation itself is the caller's)
# ---------------------------------------------------------------------------


def led_state_on_sample_grid(led_on: np.ndarray, frame_period_ms: float, sample_period_ms: float) -> np.ndarray:
    """Frame-held ``led_on`` on a regular sample grid, frame 0 starting at row 0.

    Frame ``k`` holds rows ``round(k*P/dt)`` up to the next frame's first row;
    the grid covers ``round(n*P/dt)`` rows. A state step at the row of frame
    ``j`` stands for the boundary between frames ``j-1`` and ``j``.
    """
    state = _as_led_state(led_on)
    if state.ndim != 1 or state.size == 0:
        raise ValueError("led_on must be a non-empty 1-D array")
    if frame_period_ms <= 0 or sample_period_ms <= 0:
        raise ValueError("frame_period_ms and sample_period_ms must be positive")
    ratio = frame_period_ms / sample_period_ms
    first_rows = np.round(np.arange(state.size) * ratio).astype(int)
    n_rows = round(state.size * ratio)
    frame_of_row = np.searchsorted(first_rows, np.arange(n_rows), side="right") - 1
    return state[frame_of_row].astype(float)


def coarse_offset_from_lag(
    lag_samples: int,
    first_sample_ms: float,
    sample_period_ms: float,
    frame_period_ms: float,
) -> float:
    """Coarse ``a`` from a cross-correlation lag of the grid of :func:`led_state_on_sample_grid`.

    Lag convention of the existing correlation helper: grid row ``r`` matches
    nerve sample ``r - lag``. Row 0 (start of frame 0) is then at nerve time
    ``first_sample_ms - lag*dt``, and the mid-exposure of frame 0 is half a
    frame period later.
    """
    return first_sample_ms - lag_samples * sample_period_ms + 0.5 * frame_period_ms


# ---------------------------------------------------------------------------
# 1.4 Offset fit and acceptance
# ---------------------------------------------------------------------------


def _residual_slope(t_ms: np.ndarray, residuals: np.ndarray) -> tuple[float, float]:
    """OLS slope of residual on time (ms per s) and its SE; NaN when undefined."""
    nan = float("nan")
    if residuals.size < 2:
        return nan, nan
    tc = t_ms / 1000.0
    tc = tc - tc.mean()
    sxx = float(np.sum(tc**2))
    if sxx == 0.0:
        return nan, nan
    slope = float(np.sum(tc * (residuals - residuals.mean())) / sxx)
    if residuals.size < 3:
        return slope, nan
    fitted = residuals.mean() + slope * tc
    s2 = float(np.sum((residuals - fitted) ** 2) / (residuals.size - 2))
    return slope, float(np.sqrt(s2 / sxx))


def fit_offset(
    ttl_times_ms: np.ndarray,
    led_rel_times_ms: np.ndarray,
    polarity: np.ndarray,
    params: FramePlacementParams,
    glitch_frames: Sequence[int] = (),
    glitch_values: Sequence[float] = (),
) -> BlockFit:
    """One-intercept least-squares fit of ``a`` over paired usable edges.

    ``led_rel_times_ms`` are ``k_i*P + s_i`` (the LED edge time minus ``a``),
    so ``a = mean(ttl_i - led_rel_i)``. With no edge, ``a`` and all
    statistics are NaN and ``n_edges == 0``; :func:`evaluate_acceptance`
    fails such a block, so every block yields a record.
    """
    tt = np.asarray(ttl_times_ms, dtype=float)
    lr = np.asarray(led_rel_times_ms, dtype=float)
    pol = np.asarray(polarity)
    if not (tt.shape == lr.shape == pol.shape):
        raise ValueError("ttl_times_ms, led_rel_times_ms and polarity must have the same shape")
    nan = float("nan")
    n = int(tt.size)
    offset = float(np.mean(tt - lr)) if n else nan
    residuals = tt - (offset + lr)
    on, off = residuals[pol == ON_EDGE], residuals[pol == OFF_EDGE]
    on_mean = float(on.mean()) if on.size else nan
    off_mean = float(off.mean()) if off.size else nan
    slope, slope_se = _residual_slope(tt, residuals)
    return BlockFit(
        offset_ms=offset,
        n_edges=n,
        n_on=int(on.size),
        n_off=int(off.size),
        residual_sd_ms=float(np.std(residuals, ddof=1)) if n >= 2 else nan,
        on_residual_mean_ms=on_mean,
        off_residual_mean_ms=off_mean,
        on_minus_off_ms=on_mean - off_mean,
        residual_slope_ms_per_s=slope,
        residual_slope_se_ms_per_s=slope_se,
        period_ms=params.frame_period_ms,
        exposure_ms=params.exposure_ms,
        lit_fraction_exponent=params.lit_fraction_exponent,
        residuals_ms=tuple(float(v) for v in residuals),
        glitch_frames=tuple(int(g) for g in glitch_frames),
        glitch_values=tuple(float(v) for v in glitch_values),
    )


def _fit_at_offset(
    led_edges: Sequence[TransitionEdge],
    ttl_times_ms: np.ndarray,
    ttl_polarity: np.ndarray,
    offset_ms: float,
    params: FramePlacementParams,
    glitch_frames: Sequence[int],
    glitch_values: Sequence[float],
    eligible: Callable[[TransitionEdge], bool] | None = None,
    rel_time_ms: Callable[[TransitionEdge], float] | None = None,
) -> tuple[BlockFit, list[EdgePair]]:
    """Pair every LED edge placed at ``offset_ms``, then fit the eligible pairs.

    By default an edge is eligible when usable and enters at its sub-frame
    time; the boundary fallback passes its own two functions.
    """
    if eligible is None:
        eligible = _is_usable
    if rel_time_ms is None:
        rel_time_ms = _subframe_time
    led_times = np.array([e.pairing_time_rel_ms for e in led_edges], dtype=float) + offset_ms
    led_pol = np.array([e.polarity for e in led_edges], dtype=int)
    pairs = pair_edges(ttl_times_ms, ttl_polarity, led_times, led_pol, params.pairing_window_ms)
    pairs = [p for p in pairs if eligible(led_edges[p.led_index])]
    ttl_sel = ttl_times_ms[[p.ttl_index for p in pairs]]
    led_rel = np.array([rel_time_ms(led_edges[p.led_index]) for p in pairs], dtype=float)
    pol = np.array([led_edges[p.led_index].polarity for p in pairs], dtype=int)
    return fit_offset(ttl_sel, led_rel, pol, params, glitch_frames, glitch_values), pairs


def _is_usable(edge: TransitionEdge) -> bool:
    return edge.usable


def _subframe_time(edge: TransitionEdge) -> float:
    return edge.subframe_offset_ms


def fit_block_offset(
    led_edges: Sequence[TransitionEdge],
    ttl_times_ms: np.ndarray,
    ttl_polarity: np.ndarray,
    coarse_offset_ms: float,
    params: FramePlacementParams,
    glitch_frames: Sequence[int] = (),
    glitch_values: Sequence[float] = (),
) -> tuple[BlockFit, list[EdgePair]]:
    """Pair at the coarse offset, fit, re-pair at the fitted offset, refit once.

    Every LED edge takes part in pairing (an unusable one at its frame
    boundary time), so a TTL edge whose true LED partner is unusable is
    paired with it and dropped rather than matched to a wrong edge. Only
    pairs with a usable LED edge enter the fit. Returns the final fit and the
    usable pairs behind it.
    """
    tt = np.asarray(ttl_times_ms, dtype=float)
    tp = np.asarray(ttl_polarity, dtype=int)
    fit, pairs = _fit_at_offset(led_edges, tt, tp, coarse_offset_ms, params, glitch_frames, glitch_values)
    if fit.n_edges == 0:
        return fit, pairs
    return _fit_at_offset(led_edges, tt, tp, fit.offset_ms, params, glitch_frames, glitch_values)


# ---------------------------------------------------------------------------
# Frame-boundary fallback
# ---------------------------------------------------------------------------


def frame_gap_midpoint_ms(transition_frame: int, params: FramePlacementParams) -> float:
    """Edge time minus ``a`` for an LED flip that fell in the gap between two exposures.

    Frame ``k`` is exposed over ``[T_k - E/2, T_k + E/2]`` with ``T_k = a + k*P``.
    A flip between frames ``j-1`` and ``j`` lies in the gap from the end of the
    exposure of ``j-1`` to the start of that of ``j``; the midpoint of that gap
    is the edge time (relative to ``a``).
    """
    j, period, exposure = transition_frame, params.frame_period_ms, params.exposure_ms
    gap_start = (j - 1) * period + 0.5 * exposure
    gap_end = j * period - 0.5 * exposure
    return 0.5 * (gap_start + gap_end)


def boundary_edge_uncertainty_ms(params: FramePlacementParams) -> float:
    """Half-width of the time a boundary edge can have: half the gap plus the lit-fraction margin.

    The gap is ``P - E``. An edge classified as having no partly lit frame may
    still lie inside an exposure by as much as the lowest accepted lit
    fraction, whose share of the exposure is ``low ** g`` (same correction as a
    sub-frame edge).
    """
    low = params.lit_fraction_bounds[0]
    return 0.5 * (params.frame_period_ms - params.exposure_ms) + params.exposure_ms * low**params.lit_fraction_exponent


def boundary_eligible(edge: TransitionEdge, params: FramePlacementParams) -> bool:
    """True for a flip that may be timed at a frame boundary.

    The flip has no partly lit frame (class ``none``, both frames outside the
    accepted lit fractions with a clean contrast) and each side holds at least
    ``boundary_min_stable_frames`` contiguous frames of one LED state. A flip
    in a burst of short pulses fails the second condition: the frame grid
    quantises such a pulse, so its edges carry errors far above the gap.
    """
    return (
        edge.edge_class == CLASS_NONE
        and edge.reason == REASON_NONE
        and min(edge.stable_frames_before, edge.stable_frames_after) >= params.boundary_min_stable_frames
    )


@dataclass(frozen=True)
class BlockPlacement:
    """Fit of one block together with where its edge times came from.

    Attributes:
        fit, pairs: the final fit and the pairs behind it.
        edge_source: ``subframe`` or ``boundary``.
        n_subframe_edges: usable sub-frame edges paired with a TTL edge.
        n_boundary_edges: boundary edges in the fit (0 unless the fallback ran).
        n_boundary_eligible: boundary-eligible flips in the block.
        boundary_half_width_ms: edge-time uncertainty of a boundary edge.
    """

    fit: BlockFit
    pairs: list[EdgePair]
    edge_source: str
    n_subframe_edges: int
    n_boundary_edges: int
    n_boundary_eligible: int
    boundary_half_width_ms: float


def fit_block_placement(
    led_edges: Sequence[TransitionEdge],
    ttl_times_ms: np.ndarray,
    ttl_polarity: np.ndarray,
    coarse_offset_ms: float,
    params: FramePlacementParams,
    glitch_frames: Sequence[int] = (),
    glitch_values: Sequence[float] = (),
) -> BlockPlacement:
    """Sub-frame fit; when it has too few edges, the frame-boundary fallback.

    The sub-frame fit is :func:`fit_block_offset`, unchanged. Only when it has
    fewer than ``boundary_fallback_below_subframe_edges`` edges (and the
    fallback is enabled) is the block refitted on boundary edges alone, never
    mixed with sub-frame edges; the boundary fit replaces the sub-frame fit
    only if it uses more edges. A block with enough sub-frame edges returns
    exactly the :func:`fit_block_offset` result.
    """
    tt = np.asarray(ttl_times_ms, dtype=float)
    tp = np.asarray(ttl_polarity, dtype=int)
    fit, pairs = fit_block_offset(led_edges, tt, tp, coarse_offset_ms, params, glitch_frames, glitch_values)
    eligible = [boundary_eligible(e, params) for e in led_edges]
    half_width = boundary_edge_uncertainty_ms(params)
    subframe = BlockPlacement(fit, pairs, EDGE_SOURCE_SUBFRAME, fit.n_edges, 0, sum(eligible), half_width)
    if not params.boundary_fallback or fit.n_edges >= params.boundary_fallback_below_subframe_edges:
        return subframe

    def is_boundary(edge: TransitionEdge) -> bool:
        return boundary_eligible(edge, params)

    def gap_time(edge: TransitionEdge) -> float:
        return frame_gap_midpoint_ms(edge.transition_frame, params)

    bfit, bpairs = _fit_at_offset(
        led_edges, tt, tp, coarse_offset_ms, params, glitch_frames, glitch_values, is_boundary, gap_time
    )
    if bfit.n_edges == 0:
        return subframe
    bfit, bpairs = _fit_at_offset(
        led_edges, tt, tp, bfit.offset_ms, params, glitch_frames, glitch_values, is_boundary, gap_time
    )
    if bfit.n_edges <= fit.n_edges:
        return subframe
    return BlockPlacement(bfit, bpairs, EDGE_SOURCE_BOUNDARY, fit.n_edges, bfit.n_edges, sum(eligible), half_width)


def evaluate_acceptance(fit: BlockFit, params: FramePlacementParams) -> BlockAcceptance:
    """Acceptance of one block fit.

    Fail: no usable edge or fewer than ``min_usable_edges``, or residual SD
    ``>= max_residual_sd_ms``. Warning: residual SD in
    ``[warn_residual_sd_ms, max_residual_sd_ms)``, residual SD not computable
    (one edge), or a residual-vs-time slope beyond ``slope_alert_n_se``
    standard errors (an error in the shared period showing as drift).
    """
    failures: list[str] = []
    warnings: list[str] = []
    required = max(params.min_usable_edges, 1)
    if fit.n_edges < required:
        failures.append(f"usable edges {fit.n_edges} < {required}")
    sd = fit.residual_sd_ms
    if fit.n_edges > 0:
        if not np.isfinite(sd):
            warnings.append("residual SD not computable (fewer than 2 edges)")
        elif sd >= params.max_residual_sd_ms:
            failures.append(f"residual SD {sd:.2f} ms >= {params.max_residual_sd_ms} ms")
        elif sd >= params.warn_residual_sd_ms:
            warnings.append(f"residual SD {sd:.2f} ms >= {params.warn_residual_sd_ms} ms")
    slope, se = fit.residual_slope_ms_per_s, fit.residual_slope_se_ms_per_s
    if np.isfinite(slope) and np.isfinite(se) and se > 0 and abs(slope) > params.slope_alert_n_se * se:
        warnings.append(f"residual slope {slope:.4f} ms/s exceeds {params.slope_alert_n_se} SE ({se:.4f} ms/s)")
    status = STATUS_FAIL if failures else (STATUS_WARN if warnings else STATUS_PASS)
    return BlockAcceptance(status=status, failures=tuple(failures), warnings=tuple(warnings))


# ---------------------------------------------------------------------------
# Conduction lag
# ---------------------------------------------------------------------------


def conduction_lag_samples(lag_s: float, fs: float) -> int:
    """Conduction lag in samples, rounded to the nearest sample (not truncated)."""
    return round(fs * lag_s)


def advance_by_samples(values: np.ndarray, n_samples: int, fill_value: float) -> np.ndarray:
    """Move a sampled signal ``n_samples`` earlier: position ``i`` takes ``values[i + n]``.

    The last ``n_samples`` positions take ``fill_value``. Same result as
    ``pandas.Series.shift(-n_samples, fill_value=fill_value)``, the operation of
    the conduction-velocity step (a spike recorded at the electrode is moved
    back to the time it left the end organ).
    """
    if n_samples < 0:
        raise ValueError(f"n_samples must be non-negative, got {n_samples}")
    v = np.asarray(values)
    if v.ndim != 1:
        raise ValueError("values must be 1-D")
    out = np.full(v.shape, fill_value, dtype=np.result_type(v, np.asarray(fill_value)))
    if n_samples < v.size:
        out[: v.size - n_samples] = v[n_samples:]
    return out


# ---------------------------------------------------------------------------
# Frames on the rows of the nerve clock (merged output layout)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FrameRowPlacement:
    """Camera frames placed on the rows of a sampled clock.

    Attributes:
        first_row: first sample row of the output span (the row of the first
            frame that falls inside the sampled range).
        stop_row: end of the span, exclusive: the row nearest ``a + n*P`` (the
            start of the slot after the last frame), or the number of samples
            when that time lies beyond the last sample.
        frame_rows: sample row of every frame, -1 for a frame outside the
            sampled range (such frames are dropped, never padded).
    """

    first_row: int
    stop_row: int
    frame_rows: np.ndarray

    @property
    def n_frames_outside(self) -> int:
        return int(np.count_nonzero(self.frame_rows < 0))


def _nearest_rows(times_ms: np.ndarray, sample_times_ms: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Nearest sample index of each time (ties to the earlier sample) and an outside mask.

    A time is outside when it lies more than half a sample interval before the
    first or after the last sample.
    """
    s = np.asarray(sample_times_ms, dtype=float)
    t = np.asarray(times_ms, dtype=float)
    if s.ndim != 1 or s.size < 2 or not np.all(np.diff(s) > 0):
        raise ValueError("sample times must be a strictly increasing 1-D array of at least 2 samples")
    if not np.isfinite(t).all():
        raise ValueError("times must be finite")
    right = np.clip(np.searchsorted(s, t), 1, s.size - 1)
    left = right - 1
    rows = np.where(t - s[left] <= s[right] - t, left, right)
    outside = (t < s[0] - (s[1] - s[0]) / 2) | (t > s[-1] + (s[-1] - s[-2]) / 2)
    return rows, outside


def nearest_sample_rows(times_ms: np.ndarray, sample_times_ms: np.ndarray) -> np.ndarray:
    """Index of the sample nearest each time; -1 for a time outside the sampled range.

    On a regular 1 ms grid starting at 0 this is ``round(t)``. Ties go to the
    earlier sample; outside means more than half a sample interval before the
    first or after the last sample.
    """
    rows, outside = _nearest_rows(times_ms, sample_times_ms)
    return np.where(outside, -1, rows)


def place_frames_on_sample_rows(
    n_frames: int,
    offset_ms: float,
    frame_period_ms: float,
    sample_times_ms: np.ndarray,
) -> FrameRowPlacement:
    """Put frame ``k`` on the sample row nearest ``T_k = a + k*P``.

    The output span starts at the first frame inside the sampled range and
    ends at the row nearest ``a + n*P`` (exclusive), so a span never holds a
    row before its first frame and never extends beyond the samples. Raises if
    no frame falls inside the samples or if two frames share a row.
    """
    if n_frames < 1:
        raise ValueError("n_frames must be at least 1")
    if not np.isfinite(offset_ms) or frame_period_ms <= 0:
        raise ValueError("offset_ms must be finite and frame_period_ms positive")
    s = np.asarray(sample_times_ms, dtype=float)
    frame_rows = nearest_sample_rows(offset_ms + np.arange(n_frames) * frame_period_ms, s)
    placed = frame_rows[frame_rows >= 0]
    if placed.size == 0:
        raise ValueError("no frame falls inside the sampled time range")
    if np.any(np.diff(placed) <= 0):
        raise ValueError("two frames fall on the same sample row")
    end_row, end_outside = _nearest_rows(np.array([offset_ms + n_frames * frame_period_ms]), s)
    stop_row = s.size if end_outside[0] else int(end_row[0])
    return FrameRowPlacement(first_row=int(placed[0]), stop_row=stop_row, frame_rows=frame_rows)
