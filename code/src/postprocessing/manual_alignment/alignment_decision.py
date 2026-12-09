"""Per-block manual alignment decision: model, bound check and JSON sidecar I/O.

One decision per neuron x block: a single constant shift, in milliseconds, of
every camera-derived signal relative to the nerve signals. Positive moves the
camera signals later on the nerve clock (row ``r`` takes the value that sat on
row ``r - shift``). The default is 0, the shift is bounded (the bound comes
from configuration, see :class:`AlignmentLimits`), and a non-zero shift needs a
free-text reason once the block is approved (status ``review_completed``).

The sidecar also keeps the automatic frame placement values of the block (read
from the frame placement sidecar CSV), so the decision is read against the fit
it amends. This module knows nothing about columns, GUIs or the workflow.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Mapping, Optional, Sequence

import pandas as pd

SCHEMA_VERSION = 1

STATUS_TO_BE_DEFINED = "to_be_defined"      # no sidecar yet (never written to disk)
STATUS_PENDING_REVIEW = "pending_review"    # draft saved, not approved
STATUS_REVIEW_COMPLETED = "review_completed"
STATUSES = (STATUS_TO_BE_DEFINED, STATUS_PENDING_REVIEW, STATUS_REVIEW_COMPLETED)

DECISION_SUFFIX = "_manual_alignment.json"
BLOCK_LABEL = re.compile(r"^(?P<label>.+_semicontrolled_block-order-\d+)(?:_|\.|$)")
SESSION_OF_LABEL = re.compile(r"^(?P<session>.+)_semicontrolled_block-order-\d+$")

# Frame placement sidecar columns copied into the decision.
AUTO_FIELDS = {
    "a_ms": "a_ms",
    "period_ms": "period_ms",
    "status": "status",
    "residual_sd_ms": "residual_sd_ms",
}


class AlignmentDecisionError(ValueError):
    """An invalid decision (bound, reason, status) or an unreadable sidecar."""


class UnreviewedBlocksError(RuntimeError):
    """The apply stage met blocks whose decision is not ``review_completed``."""


DEFAULT_SLIDER_RANGE_MS = 200.0
DEFAULT_SLIDER_LINEAR_MS = 8.0
DEFAULT_SLIDER_POSITIONS = 1000
DEFAULT_SLIDER_TICKS_MS = (-200, -50, -20, -5, 0, 5, 20, 50, 200)


@dataclass(frozen=True)
class AlignmentLimits:
    """Bound, step and slider range of the shift, all from configuration.

    ``max_abs_shift_ms`` ``None`` means no bound: any whole number of ms is a
    valid shift. ``slider_range_ms`` is only the span of the window's slider
    (it widens for a larger stored shift); it never limits a decision.
    """

    max_abs_shift_ms: Optional[float]
    step_ms: float
    slider_range_ms: float = DEFAULT_SLIDER_RANGE_MS
    slider_log_linear_ms: float = DEFAULT_SLIDER_LINEAR_MS
    slider_positions: int = DEFAULT_SLIDER_POSITIONS
    slider_tick_labels_ms: tuple = DEFAULT_SLIDER_TICKS_MS

    def __post_init__(self) -> None:
        if self.max_abs_shift_ms is not None and not (
                math.isfinite(self.max_abs_shift_ms) and self.max_abs_shift_ms >= 0):
            raise AlignmentDecisionError(
                f"max_abs_shift_ms must be null (no bound) or a finite value >= 0, got {self.max_abs_shift_ms!r}")
        if not (math.isfinite(self.step_ms) and self.step_ms > 0):
            raise AlignmentDecisionError(f"step_ms must be a finite value > 0, got {self.step_ms!r}")
        if not (math.isfinite(self.slider_range_ms) and self.slider_range_ms > 0):
            raise AlignmentDecisionError(f"slider_range_ms must be a finite value > 0, got {self.slider_range_ms!r}")
        if not (math.isfinite(self.slider_log_linear_ms) and self.slider_log_linear_ms > 0):
            raise AlignmentDecisionError(
                f"slider_log_linear_ms must be a finite value > 0, got {self.slider_log_linear_ms!r}")
        if self.slider_positions < 1:
            raise AlignmentDecisionError(f"slider_positions must be >= 1, got {self.slider_positions!r}")

    @classmethod
    def from_options(cls, options: Mapping) -> "AlignmentLimits":
        if "shift_step_ms" not in options:
            raise KeyError("manual alignment options missing ['shift_step_ms']; set it in the DAG config")
        bound = options.get("max_abs_shift_ms")        # absent or null: no bound
        slider = options.get("slider_range_ms")
        linear = options.get("slider_log_linear_ms")
        positions = options.get("slider_positions")
        ticks = options.get("slider_tick_labels_ms")
        return cls(None if bound is None else float(bound), float(options["shift_step_ms"]),
                   DEFAULT_SLIDER_RANGE_MS if slider is None else float(slider),
                   DEFAULT_SLIDER_LINEAR_MS if linear is None else float(linear),
                   DEFAULT_SLIDER_POSITIONS if positions is None else int(positions),
                   DEFAULT_SLIDER_TICKS_MS if ticks is None else tuple(int(t) for t in ticks))


@dataclass
class AutoPlacement:
    """Automatic frame placement values of the block (from its sidecar CSV)."""

    a_ms: Optional[float] = None
    period_ms: Optional[float] = None
    status: Optional[str] = None
    residual_sd_ms: Optional[float] = None


@dataclass
class AlignmentDecision:
    block: str
    shift_ms: int = 0
    reason: str = ""
    status: str = STATUS_TO_BE_DEFINED
    reviewer: str = ""
    timestamp: str = ""
    auto: AutoPlacement = field(default_factory=AutoPlacement)
    schema_version: int = SCHEMA_VERSION

    @property
    def session_id(self) -> str:
        found = SESSION_OF_LABEL.match(self.block)
        return found.group("session") if found else ""


def block_label_of(path: Path) -> str:
    """``<session>_semicontrolled_block-order-NN`` from any block file name."""
    found = BLOCK_LABEL.match(Path(path).name)
    if found is None:
        raise AlignmentDecisionError(
            f"{Path(path).name}: no '<session>_semicontrolled_block-order-NN' prefix, so the "
            "block's alignment decision cannot be located")
    return found.group("label")


def decision_path(decisions_dir: Path, block: str) -> Path:
    return Path(decisions_dir) / f"{block}{DECISION_SUFFIX}"


def validate_decision(decision: AlignmentDecision, limits: AlignmentLimits) -> None:
    """Raise :class:`AlignmentDecisionError` if the decision breaks a rule."""
    if decision.status not in STATUSES:
        raise AlignmentDecisionError(f"{decision.block}: unknown status {decision.status!r}")
    if isinstance(decision.shift_ms, bool) or not isinstance(decision.shift_ms, int):
        raise AlignmentDecisionError(
            f"{decision.block}: shift_ms must be a whole number of milliseconds "
            f"(one 1 kHz row), got {decision.shift_ms!r}")
    if limits.max_abs_shift_ms is not None and abs(decision.shift_ms) > limits.max_abs_shift_ms:
        raise AlignmentDecisionError(
            f"{decision.block}: shift {decision.shift_ms} ms is outside the allowed "
            f"+/-{limits.max_abs_shift_ms:g} ms")
    if decision.status == STATUS_REVIEW_COMPLETED:
        if decision.shift_ms != 0 and not decision.reason.strip():
            raise AlignmentDecisionError(
                f"{decision.block}: a non-zero shift ({decision.shift_ms} ms) needs a reason")
        if not decision.reviewer.strip():
            raise AlignmentDecisionError(f"{decision.block}: an approved decision needs a reviewer")


def decision_to_dict(decision: AlignmentDecision) -> dict:
    return asdict(decision)


def decision_from_dict(data: Mapping) -> AlignmentDecision:
    try:
        auto = AutoPlacement(**{k: data["auto"].get(k) for k in AUTO_FIELDS})
        return AlignmentDecision(
            block=data["block"], shift_ms=data["shift_ms"], reason=data.get("reason", ""),
            status=data["status"], reviewer=data.get("reviewer", ""),
            timestamp=data.get("timestamp", ""), auto=auto,
            schema_version=data.get("schema_version", SCHEMA_VERSION))
    except (KeyError, TypeError, AttributeError) as exc:
        raise AlignmentDecisionError(f"malformed alignment decision: {exc!r}") from exc


_LOG = logging.getLogger(__name__)


def write_decision(path: Path, decision: AlignmentDecision, limits: AlignmentLimits) -> Path:
    """Validate and write the decision atomically."""
    validate_decision(decision, limits)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".partial")
    try:
        t0 = time.perf_counter()
        temp.write_text(json.dumps(decision_to_dict(decision), indent=2, ensure_ascii=False),
                        encoding="utf-8")
        t1 = time.perf_counter()
        os.replace(temp, path)
        _LOG.info("decision write %s: temp file %.3f s, rename %.3f s", path.name, t1 - t0, time.perf_counter() - t1)
    finally:
        if temp.exists():
            temp.unlink()
    return path


def read_decision(path: Path, limits: AlignmentLimits) -> AlignmentDecision:
    """Read and validate a sidecar; raise if it is missing, malformed or invalid."""
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AlignmentDecisionError(f"{path.name}: unreadable alignment decision: {exc}") from exc
    decision = decision_from_dict(data)
    validate_decision(decision, limits)
    return decision


def load_or_default(decisions_dir: Path, block: str, limits: AlignmentLimits,
                    auto: Optional[AutoPlacement] = None) -> AlignmentDecision:
    """The block's stored decision, or a ``to_be_defined`` shift-0 placeholder (not written)."""
    path = decision_path(decisions_dir, block)
    if path.exists():
        return read_decision(path, limits)
    return AlignmentDecision(block=block, auto=auto or AutoPlacement())


def read_auto_placement(frame_placement_csv: Path) -> AutoPlacement:
    """The automatic placement values of a block from its frame placement sidecar CSV."""
    frame_placement_csv = Path(frame_placement_csv)
    if not frame_placement_csv.exists():
        return AutoPlacement()
    row = pd.read_csv(frame_placement_csv).iloc[0]

    def number(key: str) -> Optional[float]:
        value = row.get(key)
        return None if value is None or pd.isna(value) else float(value)

    status = row.get("status")
    return AutoPlacement(a_ms=number("a_ms"), period_ms=number("period_ms"),
                         status=None if status is None or pd.isna(status) else str(status),
                         residual_sd_ms=number("residual_sd_ms"))


def now_timestamp() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def unreviewed_blocks(decisions_dir: Path, blocks: Sequence[str],
                      limits: AlignmentLimits) -> dict[str, str]:
    """Blocks without a ``review_completed`` decision, mapped to why (status or error)."""
    missing: dict[str, str] = {}
    for block in blocks:
        path = decision_path(decisions_dir, block)
        if not path.exists():
            missing[block] = STATUS_TO_BE_DEFINED
            continue
        try:
            decision = read_decision(path, limits)
        except AlignmentDecisionError as exc:
            missing[block] = f"invalid ({exc})"
            continue
        if decision.status != STATUS_REVIEW_COMPLETED:
            missing[block] = decision.status
    return missing


def require_all_reviewed(decisions_dir: Path, blocks: Sequence[str],
                         limits: AlignmentLimits) -> dict[str, AlignmentDecision]:
    """Decisions of every block, or raise :class:`UnreviewedBlocksError` listing the unreviewed.

    There is no way to treat a missing or unreviewed decision as shift 0: every
    block must be reviewed, a shift of 0 included.
    """
    missing = unreviewed_blocks(decisions_dir, blocks, limits)
    if missing:
        lines = "\n".join(f"  {block}: {why}" for block, why in sorted(missing.items()))
        raise UnreviewedBlocksError(
            f"{len(missing)} block(s) have no 'review_completed' manual alignment decision; "
            f"review them with the alignment review window (scripts/review_manual_alignment.py) "
            f"and approve each, shift 0 included:\n{lines}")
    return {block: read_decision(decision_path(decisions_dir, block), limits) for block in blocks}
