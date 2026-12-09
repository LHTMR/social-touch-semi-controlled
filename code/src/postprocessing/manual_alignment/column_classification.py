"""Which block-CSV columns are camera-derived and which are nerve-derived.

The manual alignment shift moves the camera-derived columns against the
nerve-derived ones, so every column must be classed. The rule is explicit and
comes from configuration: an exact-name list per side, plus prefix and suffix
rules for the camera side. A column that matches nothing, or both sides, raises:
nothing is guessed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

SIDE_CAMERA = "camera"
SIDE_NERVE = "nerve"


class ColumnClassificationError(ValueError):
    """A column is unclassified or ambiguous."""


@dataclass(frozen=True)
class ColumnRules:
    nerve_columns: frozenset
    camera_columns: frozenset
    camera_prefixes: tuple
    camera_suffixes: tuple
    required_nerve_columns: tuple = ()

    @classmethod
    def from_options(cls, options: Mapping) -> "ColumnRules":
        missing = [k for k in ("nerve_columns", "camera_columns") if k not in options]
        if missing:
            raise KeyError(f"manual alignment options missing {missing}; set them in the DAG config")
        return cls(
            nerve_columns=frozenset(options["nerve_columns"]),
            camera_columns=frozenset(options["camera_columns"]),
            camera_prefixes=tuple(options.get("camera_column_prefixes", []) or []),
            camera_suffixes=tuple(options.get("camera_column_suffixes", []) or []),
            required_nerve_columns=tuple(options.get("required_nerve_columns", []) or []),
        )

    def _camera_matches(self, column: str) -> bool:
        return (column in self.camera_columns
                or any(column.startswith(p) for p in self.camera_prefixes)
                or any(column.endswith(s) for s in self.camera_suffixes))

    def side_of(self, column: str) -> str:
        is_camera = self._camera_matches(column)
        is_nerve = column in self.nerve_columns
        if is_camera and is_nerve:
            raise ColumnClassificationError(f"column {column!r} matches both the camera and the nerve rules")
        if is_camera:
            return SIDE_CAMERA
        if is_nerve:
            return SIDE_NERVE
        raise ColumnClassificationError(f"column {column!r} is neither camera- nor nerve-derived")


def classify_columns(columns: Sequence[str], rules: ColumnRules) -> dict[str, list[str]]:
    """``{'camera': [...], 'nerve': [...]}`` in file order; raise on every unknown or ambiguous column."""
    result = {SIDE_CAMERA: [], SIDE_NERVE: []}
    problems = []
    for column in columns:
        try:
            result[rules.side_of(column)].append(column)
        except ColumnClassificationError as exc:
            problems.append(str(exc))
    absent = [c for c in rules.required_nerve_columns if c not in columns]
    if absent:
        problems.append(f"required nerve column(s) absent: {absent}")
    if problems:
        raise ColumnClassificationError(
            "cannot classify the block columns; add each to 'nerve_columns', 'camera_columns' or a "
            "camera prefix/suffix rule in the DAG config:\n  " + "\n  ".join(problems))
    return result
