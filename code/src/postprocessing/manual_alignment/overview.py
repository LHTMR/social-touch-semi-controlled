"""Review state of every neuron x block, read from the decision files (no Qt).

Feeds the window's Overview tab. Rows are the neurons of the configured order
(``review.overview.neurons``: neuron number, session folder, label, type),
columns the block numbers found on disk. A session's data are *ready* when its
block CSVs carry the edge-projected column (they were rewritten by the edge
projection); the Overview shows the cells of a session that is not, but the
window does not navigate to it.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Sequence

import pandas as pd

from .alignment_decision import (
    STATUS_PENDING_REVIEW,
    STATUS_REVIEW_COMPLETED,
    AlignmentDecisionError,
    AlignmentLimits,
    decision_path,
    read_decision,
)
from .review_blocks import discover_blocks

STATE_MISSING_BLOCK = "missing_block"     # the block does not exist
STATE_NOT_REVIEWED = "not_reviewed"
STATE_PENDING = "pending_draft"
STATE_APPROVED_ZERO = "approved_zero"
STATE_APPROVED_SHIFT = "approved_shift"
STATES = (STATE_MISSING_BLOCK, STATE_NOT_REVIEWED, STATE_PENDING, STATE_APPROVED_ZERO, STATE_APPROVED_SHIFT)

BLOCK_NUMBER = re.compile(r"block-order-(\d+)")


@dataclass(frozen=True)
class NeuronRow:
    neuron: int
    session_id: str       # session folder name, e.g. 2022-06-17_ST16-05
    label: str            # short session label, e.g. 16-05
    neuron_type: str


@dataclass(frozen=True)
class Cell:
    state: str
    shift_ms: int
    tooltip: str


@dataclass
class OverviewData:
    rows: list
    block_numbers: list
    cells: dict = field(default_factory=dict)        # (neuron, block number) -> Cell
    ready: dict = field(default_factory=dict)        # neuron -> bool (session data updated)
    found: dict = field(default_factory=dict)        # neuron -> bool (session folder available)


def neurons_from_options(options: Mapping) -> list[NeuronRow]:
    return [NeuronRow(int(n["neuron"]), str(n["session"]), str(n["label"]), str(n["type"]))
            for n in options["overview"]["neurons"]]


def block_number_of(label: str) -> int:
    return int(BLOCK_NUMBER.search(label).group(1))


def cell_for_entry(entry, limits: AlignmentLimits) -> Cell:
    """The Overview cell of one block, from its decision file alone (cheap)."""
    path = decision_path(entry.decisions_dir, entry.label)
    if not path.exists():
        return Cell(STATE_NOT_REVIEWED, 0, "Not reviewed")
    try:
        d = read_decision(path, limits)
    except AlignmentDecisionError as exc:
        return Cell(STATE_NOT_REVIEWED, 0, f"Unreadable decision file: {exc}")
    tip = (f"Status: {d.status}\nShift: {d.shift_ms:+d} ms\nReason: {d.reason or '-'}\n"
           f"Reviewer: {d.reviewer or '-'}\nSaved: {d.timestamp or '-'}")
    if d.status == STATUS_REVIEW_COMPLETED:
        return Cell(STATE_APPROVED_ZERO if d.shift_ms == 0 else STATE_APPROVED_SHIFT, d.shift_ms, tip)
    if d.status == STATUS_PENDING_REVIEW:
        return Cell(STATE_PENDING, d.shift_ms, tip)
    return Cell(STATE_NOT_REVIEWED, 0, tip)


class ReadyCache:
    """Remembers each session's "data updated" check, repeating it at most every ``ttl_s`` seconds.

    The check reads a block CSV header, which can be slow on a busy network
    drive; a save must never trigger it.
    """

    def __init__(self, ttl_s: float, clock=time.monotonic) -> None:
        self._ttl_s, self._clock = float(ttl_s), clock
        self._items: dict = {}

    def get(self, key, compute) -> bool:
        now = self._clock()
        hit = self._items.get(key)
        if hit is not None and now - hit[0] < self._ttl_s:
            return hit[1]
        value = bool(compute())
        self._items[key] = (now, value)
        return value


def _session_ready(entries, edge_column: str) -> bool:
    if not entries:
        return False
    return edge_column in pd.read_csv(entries[0].csv_path, nrows=0).columns


def scan_overview(neurons: Sequence[NeuronRow], session_dirs: Sequence[Path], options: Mapping,
                  limits: AlignmentLimits, ready_cache: "ReadyCache | None" = None) -> OverviewData:
    """Read the decisions of every configured neuron from disk (fresh at each call)."""
    by_name = {Path(d).name: Path(d) for d in session_dirs}
    edge_column = str(options["review"]["edge_projected_column"])
    data = OverviewData(rows=list(neurons), block_numbers=[])
    numbers: set = set()
    for row in neurons:
        directory = by_name.get(row.session_id)
        data.found[row.neuron] = directory is not None
        entries = discover_blocks([directory], options) if directory is not None else []
        check = lambda e=entries: _session_ready(e, edge_column)
        data.ready[row.neuron] = check() if ready_cache is None else ready_cache.get(row.session_id, check)
        for entry in entries:
            number = block_number_of(entry.label)
            numbers.add(number)
            data.cells[(row.neuron, number)] = cell_for_entry(entry, limits)
    data.block_numbers = sorted(numbers)
    return data
