"""Which touches a block's review video shows, and how they are cut together.

Decisions 42-45 of docs/development/plans/active/contact-interpolation-import.md.
The review YAML option ``touch_filter: {speed: all | session_max}`` (required,
no default) chooses:

* ``all`` - the whole block, first to last anchor, as before (one segment);
* ``session_max`` - only the touches at the session's highest
  ``speed_metadata`` (:func:`session_max_speed`), back to back in time order,
  each from its first to its last anchor at the block's own row sampling,
  with a separator card of ``separator_frames`` frames between two touches
  ("next: touch <id> (<speed> cm/s, <force>)"). A block without such a touch
  gets no video (:data:`SKIP_NO_MAX_SPEED_TOUCH`). Its files carry a speed
  tag (:func:`speed_tag`).

This module knows touches (``review_touches.Touch``) and the renderer's
segments (``review_video.VideoSegment``). It knows nothing about files,
folders, the DAG, idempotency or drawing.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .review_touches import Touch
from .review_video import SeparatorCard, VideoSegment, aligned_sample_rows, whole_span_segments

SPEED_ALL = "all"
SPEED_SESSION_MAX = "session_max"
SPEED_FILTERS = (SPEED_ALL, SPEED_SESSION_MAX)
TOUCH_FILTER_KEYS = ("speed",)
SKIP_NO_MAX_SPEED_TOUCH = "no touch at session max speed"


def speed_filter_from_options(options: Mapping, where: str) -> str:
    """The ``touch_filter`` option: ``{speed: all | session_max}``, nothing else."""
    if not isinstance(options, Mapping):
        raise TypeError(f"{where} must be a mapping, got {options!r}")
    unknown = set(options) - set(TOUCH_FILTER_KEYS)
    if unknown:
        raise KeyError(f"{where}: unknown key(s) {sorted(unknown)}; expected {list(TOUCH_FILTER_KEYS)}")
    if "speed" not in options or options["speed"] is None:
        raise KeyError(f"{where}.speed is required ({' | '.join(SPEED_FILTERS)})")
    speed = options["speed"]
    if speed not in SPEED_FILTERS:
        raise ValueError(f"{where}.speed {speed!r} not in {SPEED_FILTERS}")
    return str(speed)


def session_max_speed(touches: Iterable[Touch], where: str) -> float:
    """The highest ``speed_metadata`` over the touches of a session.

    Each touch already carries exactly one speed (``touches_from_block``
    raises on a touch with more than one). Raises if the session holds no
    touch, or a speed is not finite and positive.
    """
    speeds = np.array([t.speed_cm_s for t in touches], dtype=np.float64)
    if not len(speeds):
        raise ValueError(f"{where}: no touch, so no speed value; the session max speed "
                         "is undefined")
    if not (np.isfinite(speeds).all() and (speeds > 0).all()):
        raise ValueError(f"{where}: speed values must be finite and > 0, found "
                         f"{sorted(set(speeds.tolist()))}")
    return float(speeds.max())


def touches_at_speed(touches: Sequence[Touch], speed_cm_s: float) -> List[Touch]:
    """The touches whose speed equals ``speed_cm_s``, in time order (first anchor)."""
    return sorted((t for t in touches if t.speed_cm_s == speed_cm_s),
                  key=lambda t: int(t.anchor_rows[0]))


def speed_tag(speed_cm_s: float) -> str:
    """File-name tag of a speed, e.g. ``'max24cms'`` (``'max1p5cms'`` for 1.5)."""
    if not (np.isfinite(speed_cm_s) and speed_cm_s > 0):
        raise ValueError(f"speed {speed_cm_s!r} must be finite and > 0")
    return f"max{format(float(speed_cm_s), 'g').replace('.', 'p')}cms"


def separator_text(touch: Touch) -> str:
    return f"next: touch {touch.single_touch_id} ({touch.speed_cm_s:g} cm/s, {touch.force})"


def touch_segments(touches: Sequence[Touch], block_rows: np.ndarray,
                   separator_frames: int) -> List[VideoSegment]:
    """One segment per touch: its first to last anchor, cut out of ``block_rows``.

    ``block_rows`` is the whole block's row sampling (``aligned_sample_rows``
    of its anchors), so each touch keeps the frames it has in the full-block
    video. Every touch but the first is led in by a separator card.

    Raises:
        ValueError: if no touch is given, ``separator_frames`` < 1, a touch's
            first or last anchor is not a sampled row, or two touches overlap
            or are out of time order.
    """
    if not len(touches):
        raise ValueError("no touch to cut out")
    if int(separator_frames) < 1:
        raise ValueError(f"separator_frames must be >= 1, got {separator_frames!r}")
    block_rows = np.asarray(block_rows, dtype=np.int64)
    segments: List[VideoSegment] = []
    previous_last = -1
    for touch in touches:
        first, last = int(touch.anchor_rows[0]), int(touch.anchor_rows[-1])
        start, end = np.searchsorted(block_rows, [first, last])
        if (end >= len(block_rows) or block_rows[start] != first or block_rows[end] != last):
            raise ValueError(f"{touch.block} touch {touch.single_touch_id}: its first or last "
                             "anchor is not a sampled row of the block")
        if first <= previous_last:
            raise ValueError(f"{touch.block} touch {touch.single_touch_id} starts at row {first}, "
                             f"not after the previous touch (ends at row {previous_last})")
        lead_in = None if not segments else SeparatorCard(separator_text(touch),
                                                          int(separator_frames))
        segments.append(VideoSegment(block_rows[start:end + 1], lead_in))
        previous_last = last
    return segments


@dataclass(frozen=True)
class VideoCut:
    """What a block's video shows: the whole block, or the touches at one speed.

    ``speed_cm_s`` is ``None`` for ``all`` and the session max speed for
    ``session_max``; ``separator_frames`` is the length of each separator card
    (unused by ``all``).
    """

    mode: str
    speed_cm_s: Optional[float]
    separator_frames: int

    def __post_init__(self):
        if self.mode not in SPEED_FILTERS:
            raise ValueError(f"video cut mode {self.mode!r} not in {SPEED_FILTERS}")
        if (self.mode == SPEED_ALL) != (self.speed_cm_s is None):
            raise ValueError(f"mode {self.mode!r} takes "
                             f"{'no' if self.mode == SPEED_ALL else 'a'} speed, "
                             f"got {self.speed_cm_s!r}")
        if self.speed_cm_s is not None:
            speed_tag(self.speed_cm_s)  # finite and > 0
        if int(self.separator_frames) < 1:
            raise ValueError(f"separator_frames must be >= 1, got {self.separator_frames!r}")

    def plan(self, anchor_rows: np.ndarray, touches: Sequence[Touch], sample_every_n_rows: int,
             where: str) -> Tuple[List[VideoSegment], List[Touch], Optional[str]]:
        """The segments, the touches of the chapters and a header note for one block.

        ``anchor_rows`` are the anchors the video may show (the nerve-recorded
        span) and ``touches`` the block's touches clipped to them. The note is
        ``None`` for ``all``, else "max-speed touches only (<speed> cm/s)".

        Raises:
            ValueError: in ``session_max``, if no touch of the block is left at
                the speed (the caller skips blocks without one before, so this
                means the nerve span removed them all).
        """
        if self.mode == SPEED_ALL:
            return whole_span_segments(anchor_rows, sample_every_n_rows), list(touches), None
        selected = touches_at_speed(touches, self.speed_cm_s)
        if not selected:
            raise ValueError(f"{where}: no touch at {self.speed_cm_s:g} cm/s inside the "
                             "nerve-recorded span")
        block_rows = aligned_sample_rows(anchor_rows, sample_every_n_rows)
        return (touch_segments(selected, block_rows, self.separator_frames), selected,
                f"max-speed touches only ({self.speed_cm_s:g} cm/s)")
