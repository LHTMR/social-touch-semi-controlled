"""Which blocks the review window offers, and where their files are."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Optional, Sequence

from .alignment_decision import (
    STATUS_REVIEW_COMPLETED,
    AlignmentLimits,
    block_label_of,
    decision_path,
    read_decision,
)

FRAME_PLACEMENT_DIRNAME = "frame_placement"
FRAME_PLACEMENT_SUFFIX = "_frame_placement.csv"


@dataclass(frozen=True)
class BlockEntry:
    """One block to review and where its files live."""

    label: str
    csv_path: Path
    decisions_dir: Path
    frame_placement_csv: Path


def discover_blocks(session_dirs: Sequence[Path], options: Mapping) -> list[BlockEntry]:
    """Every block CSV found under ``<session>/<review input dir>``, sessions then block order.

    ``options`` is the ``apply_manual_alignment`` task options block: it names
    the review input directory and glob (``review.input_dirname`` /
    ``review.csv_glob``) and the decisions directory (``decisions_dirname``).
    """
    review = options["review"]
    entries: list[BlockEntry] = []
    for session_dir in sorted({Path(d) for d in session_dirs}):
        for csv in sorted((session_dir / str(review["input_dirname"])).glob(str(review["csv_glob"]))):
            label = block_label_of(csv)
            entries.append(BlockEntry(
                label=label, csv_path=csv,
                decisions_dir=session_dir / str(options["decisions_dirname"]),
                frame_placement_csv=session_dir / FRAME_PLACEMENT_DIRNAME / f"{label}{FRAME_PLACEMENT_SUFFIX}"))
    return entries


def first_unreviewed_index(entries: Sequence[BlockEntry], limits: AlignmentLimits) -> int:
    """Index of the first block without a ``review_completed`` decision (0 if all are done)."""
    for i, entry in enumerate(entries):
        path = decision_path(entry.decisions_dir, entry.label)
        try:
            if not path.exists() or read_decision(path, limits).status != STATUS_REVIEW_COMPLETED:
                return i
        except ValueError:
            return i
    return 0


def next_unreviewed_index(entries: Sequence[BlockEntry], limits: AlignmentLimits, after: int) -> Optional[int]:
    """Next block after ``after`` (wrapping round, never ``after`` itself) without a ``review_completed`` decision."""
    n = len(entries)
    for step in range(1, n):
        i = (after + step) % n
        path = decision_path(entries[i].decisions_dir, entries[i].label)
        try:
            if not path.exists() or read_decision(path, limits).status != STATUS_REVIEW_COMPLETED:
                return i
        except ValueError:
            return i
    return None


def first_unreviewed_of(entries: Sequence[BlockEntry], limits: AlignmentLimits) -> Optional[int]:
    """Index of the first block without a ``review_completed`` decision, or ``None`` when all are done."""
    for i, entry in enumerate(entries):
        path = decision_path(entry.decisions_dir, entry.label)
        try:
            if not path.exists() or read_decision(path, limits).status != STATUS_REVIEW_COMPLETED:
                return i
        except ValueError:
            return i
    return None
