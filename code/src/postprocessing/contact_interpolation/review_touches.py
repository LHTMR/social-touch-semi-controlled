"""The touches of a block, their chapters in the review video, and the review index.

Part of the whole-block review harness (Phase 3 of
``docs/development/plans/active/contact-interpolation-import.md``). One review
video covers one block; this module

1. groups a block's anchor rows into *touches* (the anchor rows that share one
   ``single_touch_id``, NaN and 0 excluded), each carrying exactly one value per
   label column (a touch with more than one value, or none, raises);
2. turns the touches into a chapters table (where each touch starts and ends in
   the video) so Basil can jump to a given speed;
3. writes ``review_index.csv`` (one row per block: its video, or an empty
   ``video_path`` and a ``skip_reason`` when the block gets none) and refuses
   to overwrite one that already holds a verdict or a note;
4. names the block's video and chapters files after its gesture and contact
   size (``<block>_<gesture>_<contact size>_review.mp4``), with the slugs taken
   from a mapping supplied by the caller (the review YAML).

It knows the merged-CSV label columns (the schema below) and the file names of
a block's video and chapters, but nothing about folders, the DAG, the
interpolation algorithm or rendering.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterable, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd

# Merged-CSV schema (label columns are set on anchor rows only).
TOUCH_COL = "single_touch_id"
GESTURE_COL = "type_metadata"
CONTACT_SIZE_COL = "contact_area_metadata"  # the label, not the measured contact_area
SPEED_COL = "speed_metadata"
FORCE_COL = "force_metadata"
TRIAL_COL = "trial_id"
LABEL_COLS = (GESTURE_COL, CONTACT_SIZE_COL, SPEED_COL, FORCE_COL, TRIAL_COL)
TOUCH_COLS = (TOUCH_COL,) + LABEL_COLS

BLOCK_ID_PATTERN = re.compile(r"block-order-(\d+)")

REVIEW_INDEX_COLUMNS = (
    "session", "block", "gesture", "contact_size", "video_path", "video_duration",
    "skip_reason", "verdict", "notes",
)
REVIEWER_COLUMNS = ("verdict", "notes")
CHAPTER_COLUMNS = (
    "single_touch_id", "trial", "gesture", "contact_size", "speed_cm_s", "force",
    "video_start", "video_end", "n_anchors",
)


def block_id_from_filename(name: str) -> str:
    """``'block-order-NN'`` parsed from a block file name; raises if absent or ambiguous."""
    found = BLOCK_ID_PATTERN.findall(name)
    if len(found) != 1:
        raise ValueError(
            f"cannot parse the block id from {name!r}: expected exactly one "
            f"'block-order-NN', found {len(found)}"
        )
    return f"block-order-{found[0]}"


def format_video_time(seconds: float) -> str:
    """``mm:ss.s`` (minutes may exceed 59)."""
    if seconds < 0:
        raise ValueError(f"negative video time {seconds}")
    tenths = int(round(seconds * 10))
    minutes, tenths = divmod(tenths, 600)
    return f"{minutes:02d}:{tenths // 10:02d}.{tenths % 10}"


# ------------------------------------------------------------------ touches

@dataclass(frozen=True, eq=False)
class Touch:
    """One touch of one block: its anchor rows and its labels."""

    session: str
    block: str
    single_touch_id: int
    trial_id: int
    gesture: str
    contact_size: str
    speed_cm_s: float
    force: str
    anchor_rows: np.ndarray  # positional rows of the block, increasing

    @property
    def label(self) -> str:
        """Header text for the review video."""
        return (f"touch {self.single_touch_id}   trial {self.trial_id}   "
                f"{self.gesture} / {self.contact_size} / {self.speed_cm_s:g} cm/s / "
                f"force {self.force}")


def touches_from_block(
    frame: pd.DataFrame,
    anchor_rows: np.ndarray,
    *,
    session: str,
    block: str,
) -> List[Touch]:
    """The touches of one block, in touch-id order.

    Args:
        frame: The block, rows in file order, holding :data:`TOUCH_COLS`.
        anchor_rows: Positional rows that carry a kinect frame, increasing.
        session, block: Carried into each :class:`Touch` and error messages.

    Raises:
        KeyError: if a touch column is missing.
        ValueError: if a touch holds more than one value (or a missing value)
            in a label column, or a touch id is not an integer.
    """
    missing = [c for c in TOUCH_COLS if c not in frame.columns]
    if missing:
        raise KeyError(f"{session} {block}: columns {missing} not found")
    anchor_rows = np.asarray(anchor_rows, dtype=np.int64)
    anchors = frame.iloc[anchor_rows][list(TOUCH_COLS)].reset_index(drop=True)
    touch_ids = pd.to_numeric(anchors[TOUCH_COL], errors="raise").to_numpy(np.float64)
    in_touch = ~np.isnan(touch_ids) & (touch_ids != 0)

    touches: List[Touch] = []
    for tid in np.unique(touch_ids[in_touch]):
        if tid != np.round(tid):
            raise ValueError(f"{session} {block}: {TOUCH_COL} {tid} is not an integer")
        members = np.flatnonzero(touch_ids == tid)
        values = {}
        for column in LABEL_COLS:
            series = anchors[column].iloc[members]
            if series.isna().any():
                raise ValueError(
                    f"{session} {block} touch {int(tid)}: {int(series.isna().sum())} of "
                    f"{len(series)} anchor row(s) have no '{column}'"
                )
            distinct = series.unique()
            if len(distinct) != 1:
                raise ValueError(
                    f"{session} {block} touch {int(tid)}: '{column}' takes "
                    f"{len(distinct)} values {list(distinct)}; a touch must carry one"
                )
            values[column] = distinct[0]
        touches.append(Touch(
            session=session,
            block=block,
            single_touch_id=int(tid),
            trial_id=int(values[TRIAL_COL]),
            gesture=str(values[GESTURE_COL]),
            contact_size=str(values[CONTACT_SIZE_COL]),
            speed_cm_s=float(values[SPEED_COL]),
            force=str(values[FORCE_COL]),
            anchor_rows=anchor_rows[members],
        ))
    return touches


def anchor_labels(anchor_rows: np.ndarray, touches: Sequence[Touch], no_touch: str) -> List[str]:
    """The header label of every anchor row: its touch's label, else ``no_touch``."""
    position = {int(r): k for k, r in enumerate(np.asarray(anchor_rows).tolist())}
    labels = [no_touch] * len(position)
    for touch in touches:
        for row in touch.anchor_rows.tolist():
            if row not in position:
                raise ValueError(f"{touch.block} touch {touch.single_touch_id}: row {row} "
                                 "is not an anchor row")
            labels[position[row]] = touch.label
    return labels


def clip_touches_to_anchor_rows(
    touches: Sequence[Touch], anchor_rows: np.ndarray,
) -> Tuple[List[Touch], int, int]:
    """Restrict each touch to its anchors among ``anchor_rows``.

    Used for the nerve-recorded span (Decision J): ``anchor_rows`` are the
    anchors the review shows. A touch with no anchor left is omitted, a touch
    with some left is truncated to them.

    Returns:
        ``(kept, n_omitted, n_truncated)``.
    """
    allowed = np.asarray(anchor_rows, dtype=np.int64)
    kept: List[Touch] = []
    n_omitted = n_truncated = 0
    for touch in touches:
        rows = touch.anchor_rows[np.isin(touch.anchor_rows, allowed)]
        if rows.size == 0:
            n_omitted += 1
            continue
        if rows.size < touch.anchor_rows.size:
            n_truncated += 1
            touch = replace(touch, anchor_rows=rows)
        kept.append(touch)
    return kept, n_omitted, n_truncated


def block_labels(touches: Sequence[Touch], attribute: str) -> str:
    """The distinct values of ``attribute`` over the block's touches, joined by ' + '."""
    values = sorted({str(getattr(t, attribute)) for t in touches})
    if not values:
        raise ValueError("the block holds no touch")
    return " + ".join(values)


# ----------------------------------------------------------- output names

FILENAME_LABEL_KEYS = ("gesture", "contact_size")
SLUG_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9-]*")


@dataclass(frozen=True)
class FilenameLabels:
    """Label value -> filename slug, per touch characteristic (from the review YAML).

    ``gesture`` maps ``type_metadata`` values (e.g. ``'tap' -> 'tap'``);
    ``contact_size`` maps ``contact_area_metadata`` values
    (e.g. ``'one finger tip' -> '1-finger'``). No mapping is built in.
    """

    gesture: Mapping[str, str]
    contact_size: Mapping[str, str]

    @classmethod
    def from_options(cls, options: Mapping, where: str) -> "FilenameLabels":
        """Validate the ``filename_labels`` option: two non-empty maps of safe slugs."""
        if not isinstance(options, Mapping):
            raise TypeError(f"{where} must be a mapping, got {options!r}")
        unknown = set(options) - set(FILENAME_LABEL_KEYS)
        if unknown:
            raise KeyError(f"{where}: unknown key(s) {sorted(unknown)}; "
                           f"expected {list(FILENAME_LABEL_KEYS)}")
        maps = {}
        for key in FILENAME_LABEL_KEYS:
            mapping = options.get(key)
            if not isinstance(mapping, Mapping) or not mapping:
                raise KeyError(f"{where}.{key} must be a non-empty mapping, got {mapping!r}")
            for value, slug in mapping.items():
                if not isinstance(slug, str) or not SLUG_PATTERN.fullmatch(slug):
                    raise ValueError(f"{where}.{key}[{value!r}] = {slug!r} is not a filename "
                                     f"slug (pattern {SLUG_PATTERN.pattern})")
            maps[key] = {str(value): slug for value, slug in mapping.items()}
        return cls(**maps)


def _single_slug(values: Iterable, mapping: Mapping[str, str], what: str, where: str) -> str:
    distinct = sorted({str(v) for v in values})
    if len(distinct) != 1:
        raise ValueError(f"{where}: the block holds {len(distinct)} {what} value(s) "
                         f"{distinct}; a block must hold exactly one to be named")
    if distinct[0] not in mapping:
        raise KeyError(f"{where}: {what} {distinct[0]!r} has no filename label; "
                       f"mapped values: {sorted(mapping)}")
    return mapping[distinct[0]]


def block_filename_label(gestures: Iterable, contact_sizes: Iterable, labels: FilenameLabels,
                         where: str) -> str:
    """``'<gesture>_<contact size>'`` slug of one block, e.g. ``'tap_1-finger'``.

    Raises if the block holds zero or more than one gesture or contact size, or
    a value the mapping does not know.
    """
    return (_single_slug(gestures, labels.gesture, "gesture", where) + "_"
            + _single_slug(contact_sizes, labels.contact_size, "contact size", where))


def block_touch_label(touches: Sequence[Touch], labels: FilenameLabels, where: str) -> str:
    """:func:`block_filename_label` over the touches of one block."""
    return block_filename_label([t.gesture for t in touches],
                                [t.contact_size for t in touches], labels, where)


def review_video_name(block: str, label: str) -> str:
    """``<block>_<label>_review.mp4``."""
    return f"{block}_{label}_review.mp4"


def chapters_name(block: str, label: str) -> str:
    """``<block>_<label>_chapters.csv``."""
    return f"{block}_{label}_chapters.csv"


# ----------------------------------------------------------------- chapters

def chapters_table(touches: Sequence[Touch], frame_rows: np.ndarray, fps: float) -> pd.DataFrame:
    """Where each touch starts and ends in the video (``mm:ss.s``).

    ``frame_rows`` is the block row shown by each video frame, in order, with
    ``-1`` on a frame that shows no row (a separator card); the rows of the
    other frames must be strictly increasing. The first and last anchor of
    every touch must be frames of the video (see
    ``review_video.aligned_sample_rows``).
    """
    frame_rows = np.asarray(frame_rows, dtype=np.int64)
    positions = np.flatnonzero(frame_rows >= 0)
    sampled_rows = frame_rows[positions]
    if (frame_rows[frame_rows < 0] != -1).any() or (np.diff(sampled_rows) <= 0).any():
        raise ValueError("frame rows must be -1 (no row) or strictly increasing block rows")
    records = []
    for touch in sorted(touches, key=lambda t: int(t.anchor_rows[0])):
        first, last = int(touch.anchor_rows[0]), int(touch.anchor_rows[-1])
        start = int(np.searchsorted(sampled_rows, first))
        end = int(np.searchsorted(sampled_rows, last))
        if (start >= len(sampled_rows) or sampled_rows[start] != first
                or end >= len(sampled_rows) or sampled_rows[end] != last):
            raise ValueError(f"{touch.block} touch {touch.single_touch_id}: its anchor rows "
                             "are not frames of the video")
        start, end = int(positions[start]), int(positions[end])
        records.append({
            "single_touch_id": touch.single_touch_id,
            "trial": touch.trial_id,
            "gesture": touch.gesture,
            "contact_size": touch.contact_size,
            "speed_cm_s": touch.speed_cm_s,
            "force": touch.force,
            "video_start": format_video_time(start / fps),
            "video_end": format_video_time((end + 1) / fps),
            "n_anchors": len(touch.anchor_rows),
        })
    return pd.DataFrame.from_records(records, columns=list(CHAPTER_COLUMNS))


# ------------------------------------------------------------- review index

def review_index_row(session: str, block: str, touches: Sequence[Touch], video_path: Path,
                     duration_s: float) -> dict:
    """One row of ``review_index.csv``; ``verdict``, ``notes`` and ``skip_reason`` left empty."""
    return {
        "session": session,
        "block": block,
        "gesture": block_labels(touches, "gesture"),
        "contact_size": block_labels(touches, "contact_size"),
        "video_path": str(video_path),
        "video_duration": format_video_time(duration_s),
        "skip_reason": "",
        "verdict": "",
        "notes": "",
    }


def skipped_review_index_row(session: str, block: str, touches: Sequence[Touch],
                             skip_reason: str) -> dict:
    """The index row of a block that gets no video: no path or duration, a reason."""
    if not skip_reason:
        raise ValueError(f"{session} {block}: a skipped block needs a skip reason")
    row = review_index_row(session, block, touches, Path(), 0.0)
    row.update(video_path="", video_duration="", skip_reason=skip_reason)
    return row


def require_no_review_entries(index_path: Path) -> None:
    """Raise if an existing ``review_index.csv`` already holds a verdict or note.

    Re-running the render task would otherwise delete Basil's review. The file
    has to be moved away by hand first.
    """
    if not index_path.exists():
        return
    existing = pd.read_csv(index_path, dtype=str, keep_default_na=False)
    for column in REVIEWER_COLUMNS:
        if column in existing.columns and (existing[column].str.strip() != "").any():
            raise RuntimeError(
                f"{index_path} already holds reviewer entries in '{column}'. Refusing to "
                "overwrite them: move or rename the file first, then re-run."
            )


def write_review_index(rows: Sequence[dict], index_path: Path) -> Path:
    """Write ``review_index.csv`` with :data:`REVIEW_INDEX_COLUMNS`, in that order."""
    table = pd.DataFrame(list(rows), columns=list(REVIEW_INDEX_COLUMNS))
    if table.isna().any().any():
        raise ValueError(f"review index rows are incomplete: {table[table.isna().any(axis=1)]}")
    index_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(index_path, index=False)
    return index_path
