"""
Block selection for postprocessing, driven by the frame placement sidecar.

A block whose frame placement fails acceptance gets a sidecar (status ``fail``,
reasons in ``failures``) but no merged CSV, so the postprocess dispatcher would
stop at it. This module lists such blocks, plus any block named in the DAG's
manual exclusion list, so the caller can leave them out with a logged reason.
Nothing is deleted: dropping a name from the DAG config brings the block back.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

STATUS_FAIL = "fail"


@dataclass(frozen=True)
class ExcludedBlock:
    label: str
    reason: str


def block_label(session_id: str, block_id: str) -> str:
    """Block name used in file names, e.g. ``2022-06-17_ST16-05_semicontrolled_block-order-02``."""
    return f"{session_id}_semicontrolled_{block_id}"


def sidecar_path(session_merged_dir: Path, label: str) -> Path:
    return session_merged_dir / "frame_placement" / f"{label}_frame_placement.csv"


def read_placement_status(sidecar: Path) -> Optional[Tuple[str, str]]:
    """(status, failures) of a sidecar, or None when there is no sidecar."""
    if not sidecar.exists():
        return None
    with open(sidecar, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 1 or "status" not in rows[0]:
        raise ValueError(f"{sidecar}: expected one row with a 'status' column")
    return rows[0]["status"], rows[0].get("failures") or ""


def exclusion_reason(
    session_merged_dir: Path,
    label: str,
    *,
    exclude_failed_placement: bool,
    manually_excluded: Iterable[str],
) -> Optional[str]:
    """Why the block is left out of postprocessing, or None when it is kept."""
    if label in set(manually_excluded):
        return "listed in excluded_blocks"
    if exclude_failed_placement:
        found = read_placement_status(sidecar_path(session_merged_dir, label))
        if found is not None and found[0] == STATUS_FAIL:
            return f"frame placement failed: {found[1] or 'no reason recorded'}"
    return None


def split_blocks(
    blocks: Sequence[Tuple[str, Path]],
    *,
    exclude_failed_placement: bool,
    manually_excluded: Sequence[str],
) -> Tuple[List[str], List[ExcludedBlock]]:
    """
    Split (label, session merged dir) pairs into kept labels and excluded blocks.

    A missing sidecar never excludes a block: that block was not placed at all, and
    the postprocess input check reports it instead of hiding it.
    """
    kept: List[str] = []
    excluded: List[ExcludedBlock] = []
    for label, session_dir in blocks:
        reason = exclusion_reason(
            session_dir, label,
            exclude_failed_placement=exclude_failed_placement,
            manually_excluded=manually_excluded,
        )
        if reason is None:
            kept.append(label)
        else:
            excluded.append(ExcludedBlock(label, reason))
    return kept, excluded
