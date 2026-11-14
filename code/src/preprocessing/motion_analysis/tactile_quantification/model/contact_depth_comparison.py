"""One frame of the old and new contact depth, side by side, from stored outputs.

The model half of the old-versus-new viewer: no Qt, no PyVista, no file paths.

- OLD is ``contact_depth`` / ``signed_depth_mm``: from each touched forearm vertex,
  the distance to the nearest hand surface point (``contact_depth_field``).
- NEW is ``contact_depth_along_normal`` / ``depth_along_normal_mm``: from each touched
  forearm vertex, along the scan's mean normal, behind the skin
  (``directional_contact_depth``).

Every printed number is a stored value.  The lines are recomputed for the frame on
display, with the same functions the pipeline stage uses, and a line that disagrees
with its stored value raises: a drawn line that does not measure the printed number
would be worse than no line.

No BLAS calls, as in ``directional_contact_depth``: numpy's ``dot`` and ``matmul`` are
not reliably loadable after Open3D in this project's environment.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import open3d as o3d
import pandas as pd
from scipy.spatial import cKDTree

from .directional_contact_depth import (
    DEPTH_LIMIT_MM,
    POSE_JUMP_LIMIT_MM,
    REASON_DEPTH_PAST_LIMIT,
    REASON_FINGER_UNDER_SKIN,
    REASON_POSE_JUMP,
    REASON_SEPARATOR,
    UNDER_SKIN_LIMIT_MM,
    depth_along_direction_mm,
    forearm_mean_normal,
)

__all__ = [
    "FIELD_COLUMNS",
    "FRAME_COLUMNS",
    "INSTRUCTION_COLUMNS",
    "ComparisonBlock",
    "ComparisonFrame",
    "StoredDepthMismatch",
    "check_instruction_table",
    "check_stored_block",
    "first_contact_frame",
    "frame_readout_lines",
    "instruction_at",
    "instruction_lines",
    "lines_to_draw",
    "match_points_to_scan",
    "nearest_hand_surface_points",
    "no_value_dashes",
    "parse_reasons",
    "reason_text",
]

#: The columns of the kinematic CSV the viewer reads.
FRAME_COLUMNS: Tuple[str, ...] = (
    "frame_index",
    "time",
    "contact_detected",
    "contact_depth",
    "contact_area",
    "contact_depth_along_normal",
    "contact_depth_along_normal_no_value_count",
    "contact_depth_along_normal_incomplete_count",
    "implausible_geometry",
    "implausible_geometry_reasons",
)

#: The columns of the per-vertex sidecar the viewer reads.
FIELD_COLUMNS: Tuple[str, ...] = (
    "frame_index",
    "x",
    "y",
    "z",
    "signed_depth_mm",
    "depth_along_normal_mm",
)

#: What the toucher was instructed, one row per frame, as stored by
#: ``generate_stimuli_metadata`` (the ``*_metadata`` columns, values as text, no units in
#: the source) beside ``calculate_trial_id``'s two columns.
INSTRUCTION_COLUMNS: Tuple[str, ...] = (
    "type_metadata",
    "speed_metadata",
    "contact_area_metadata",
    "force_metadata",
)
_TRIAL_COLUMNS: Tuple[str, ...] = ("trial_on", "trial_id")

#: Largest difference between a CSV cell and the same value in the sidecar.  Both are
#: written from one float, so anything above text round-off means two different runs.
_STORED_TOLERANCE_MM: float = 1e-6

#: A sidecar vertex (float32) and its scan vertex (float64 cast on writing) are one
#: point; about ten times the float32 step at 600 mm.
_SCAN_MATCH_TOLERANCE_MM: float = 1e-3

#: Largest difference between a recomputed line and its stored depth.  The engine is
#: float32 and a closest point comes back in float32 coordinates: about 1e-4 mm per
#: coordinate at Kinect distances.
_LINE_TOLERANCE_MM: float = 2e-3


class StoredDepthMismatch(ValueError):
    """The viewer's values disagree with the stored columns, or with each other."""


# =============================================================================
# Lines
# =============================================================================


def nearest_hand_surface_points(
    hand_mesh: o3d.geometry.TriangleMesh, points: np.ndarray
) -> np.ndarray:
    """Return, for each point, the nearest point on the hand's surface.

    The distance to this point is what ``signed_contact_depth_mm`` stores: its sign
    comes from elsewhere, its magnitude from this same closest-point query.

    Raises:
        ValueError: On empty or non-finite input, or a hand with no triangles.
    """
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) == 0:
        raise ValueError(f"points must be (N, 3) with N > 0, got shape {points.shape}.")
    if not np.all(np.isfinite(points)):
        raise ValueError("points contains non-finite values.")
    if hand_mesh is None or len(hand_mesh.triangles) == 0:
        raise ValueError("hand_mesh has no triangles; it has no surface to measure to.")
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(
        o3d.core.Tensor.from_numpy(np.asarray(hand_mesh.vertices).astype(np.float32)),
        o3d.core.Tensor.from_numpy(np.asarray(hand_mesh.triangles).astype(np.uint32)),
    )
    closest = scene.compute_closest_points(o3d.core.Tensor.from_numpy(points.astype(np.float32)))
    return closest["points"].numpy().astype(np.float64)


def lines_to_draw(usable: np.ndarray, emphasis: Optional[int], max_lines: int) -> np.ndarray:
    """Return the positions of the thin lines to draw: evenly spaced, at most ``max_lines``.

    The emphasised line is left out, as it has its own actor and is always drawn.

    Raises:
        ValueError: If ``max_lines`` is below 1.
    """
    if max_lines < 1:
        raise ValueError(f"max_lines must be at least 1, got {max_lines}.")
    indices = np.flatnonzero(usable)
    if emphasis is not None:
        indices = indices[indices != emphasis]
    stride = int(np.ceil(len(indices) / max_lines)) if len(indices) else 1
    return indices[::stride]


def no_value_dashes(
    points: np.ndarray,
    direction: np.ndarray,
    *,
    length_mm: float = 20.0,
    dash_mm: float = 2.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return dashed segments along ``-direction`` from each no-value vertex.

    A no-value line has no end to draw, so it is drawn as a fixed-length dashed probe
    showing where the line went.  The length carries no measurement.

    Returns:
        ``(starts, ends)``, both ``(M, 3)``.
    """
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    direction = np.asarray(direction, dtype=np.float64)
    offsets = np.arange(0.0, length_mm, 2.0 * dash_mm)
    starts = (points[:, None, :] - offsets[None, :, None] * direction).reshape(-1, 3)
    return starts, starts - dash_mm * direction


def match_points_to_scan(points: np.ndarray, scan_tree: cKDTree) -> np.ndarray:
    """Return each sidecar point's vertex id in the scan it was measured on.

    The sidecar in ``kinematics_analysis`` has no ``vertex_id`` column, so identity is
    recovered from position.  A point that is not a scan vertex means the sidecar and
    the scan are not from the same run.

    Raises:
        StoredDepthMismatch: If a point is further than the tolerance from every vertex.
    """
    distance, ids = scan_tree.query(np.asarray(points, dtype=np.float64))
    worst = float(distance.max())
    if worst > _SCAN_MATCH_TOLERANCE_MM:
        raise StoredDepthMismatch(
            f"A sidecar vertex lies {worst:.4f} mm from the nearest vertex of the scan in "
            f"effect (tolerance {_SCAN_MATCH_TOLERANCE_MM} mm): the sidecar was not measured "
            "on this forearm scan."
        )
    return ids


# =============================================================================
# Stored values
# =============================================================================


_REASON_TEXT: Dict[str, str] = {
    REASON_FINGER_UNDER_SKIN: (
        "finger under the skin: on the deepest line the hand's top surface lies more "
        f"than {UNDER_SKIN_LIMIT_MM:g} mm behind the skin"
    ),
    REASON_POSE_JUMP: (
        f"pose jump: a hand vertex moved more than {POSE_JUMP_LIMIT_MM:g} mm since the "
        "previous frame"
    ),
    REASON_DEPTH_PAST_LIMIT: f"depth past the limit: the new depth exceeds {DEPTH_LIMIT_MM:g} mm",
}


def reason_text(reason: str) -> str:
    """Return one stored reason in clear text.

    Raises:
        ValueError: On a reason this viewer has no text for.
    """
    if reason not in _REASON_TEXT:
        raise ValueError(
            f"Unknown implausible_geometry reason {reason!r}; known: {sorted(_REASON_TEXT)}."
        )
    return _REASON_TEXT[reason]


def parse_reasons(cell: object) -> Tuple[str, ...]:
    """Split a stored ``implausible_geometry_reasons`` cell; empty or NaN gives none."""
    if cell is None or (isinstance(cell, float) and np.isnan(cell)) or cell == "":
        return ()
    return tuple(str(cell).split(REASON_SEPARATOR))


def check_stored_block(rows: pd.DataFrame, field: pd.DataFrame, *, label: str) -> None:
    """Raise unless the frame columns and the per-vertex sidecar tell one story.

    This is the check on load.  Printed values are read from ``rows``, colours from
    ``field``; if they disagreed, the numbers and the picture would describe different
    results.  What is checked, on every frame of the block:

    - frames are numbered ``0 .. N-1``, one row each;
    - the sidecar holds a frame exactly when the row says contact;
    - ``contact_depth`` equals the field's largest ``|signed_depth_mm|``;
    - ``contact_depth_along_normal`` equals the field's largest ``depth_along_normal_mm``,
      and is empty only when the whole field is;
    - the no-value count equals the field's NaN count;
    - a frame with no contact holds zero depths and zero counts;
    - the flag is set exactly when reasons are present, and every reason is known.

    Args:
        rows: The kinematic CSV's :data:`FRAME_COLUMNS`.
        field: The sidecar's :data:`FIELD_COLUMNS`.
        label: Names the block in the message.

    Raises:
        StoredDepthMismatch: On the first class of disagreement, naming the first frames.
    """

    def fail(what: str, frames: np.ndarray) -> None:
        raise StoredDepthMismatch(
            f"{label}: {what}. {len(frames)} frame(s), first: {frames[:5].tolist()}."
        )

    for name, table, wanted in (("frame", rows, FRAME_COLUMNS), ("sidecar", field, FIELD_COLUMNS)):
        missing = [c for c in wanted if c not in table.columns]
        if missing:
            raise StoredDepthMismatch(
                f"{label}: the {name} table has no column(s) {missing}; it was written before "
                "the depth along the mean normal existed, or by another stage."
            )

    frames = rows["frame_index"].to_numpy()
    if not np.array_equal(frames, np.arange(len(frames))):
        raise StoredDepthMismatch(f"{label}: frame_index is not 0 .. {len(frames) - 1} in order.")

    contact = rows["contact_detected"].to_numpy() == 1
    in_field = np.zeros(len(frames), dtype=bool)
    field_frames = field["frame_index"].to_numpy()
    outside = np.setdiff1d(field_frames, frames)
    if len(outside):
        fail("the sidecar holds frames the CSV does not", outside)
    in_field[field_frames] = True
    if (contact != in_field).any():
        fail("the CSV's contact flag and the sidecar's frames disagree", frames[contact != in_field])

    old = rows["contact_depth"].to_numpy(dtype=np.float64)
    new = rows["contact_depth_along_normal"].to_numpy(dtype=np.float64)
    no_value = rows["contact_depth_along_normal_no_value_count"].to_numpy(dtype=np.float64)
    incomplete = rows["contact_depth_along_normal_incomplete_count"].to_numpy(dtype=np.float64)

    silent = ~contact
    if (old[silent] != 0.0).any() or (new[silent] != 0.0).any():
        fail(
            "a frame with no contact holds a non-zero depth",
            frames[silent & ((old != 0.0) | (new != 0.0))],
        )
    if (no_value[silent] != 0).any() or (incomplete[silent] != 0).any():
        fail(
            "a frame with no contact holds a non-zero line count",
            frames[silent & ((no_value != 0) | (incomplete != 0))],
        )

    grouped = pd.DataFrame(
        {
            "frame_index": field_frames,
            "old": np.abs(field["signed_depth_mm"].to_numpy(dtype=np.float64)),
            "new": field["depth_along_normal_mm"].to_numpy(dtype=np.float64),
        }
    ).groupby("frame_index", sort=True)
    field_old = grouped["old"].max().reindex(frames).to_numpy()
    field_new = grouped["new"].max().reindex(frames).to_numpy()  # skips NaN
    field_nan = grouped["new"].apply(lambda s: int(s.isna().sum())).reindex(frames).to_numpy()

    wrong = contact & ~(np.abs(old - field_old) <= _STORED_TOLERANCE_MM)
    if wrong.any():
        first = int(frames[wrong][0])
        fail(
            f"contact_depth differs from the field's largest |signed_depth_mm| "
            f"(frame {first}: {old[first]} against {field_old[first]})",
            frames[wrong],
        )
    both_empty = np.isnan(new) & np.isnan(field_new)
    wrong = contact & ~both_empty & ~(np.abs(new - field_new) <= _STORED_TOLERANCE_MM)
    if wrong.any():
        first = int(frames[wrong][0])
        fail(
            f"contact_depth_along_normal differs from the field's largest "
            f"depth_along_normal_mm (frame {first}: {new[first]} against {field_new[first]})",
            frames[wrong],
        )
    wrong = contact & (no_value != field_nan)
    if wrong.any():
        first = int(frames[wrong][0])
        fail(
            f"the no-value count differs from the field's NaN count "
            f"(frame {first}: {no_value[first]} against {field_nan[first]})",
            frames[wrong],
        )

    flag = rows["implausible_geometry"].to_numpy(dtype=np.float64)
    parsed = [parse_reasons(cell) for cell in rows["implausible_geometry_reasons"]]
    has_reason = np.array([bool(p) for p in parsed], dtype=bool)
    if ((flag == 1) != has_reason).any():
        fail("implausible_geometry and its reasons disagree", frames[(flag == 1) != has_reason])
    for reasons in set(parsed):
        for reason in reasons:
            reason_text(reason)


def check_instruction_table(instructions: pd.DataFrame, n_frames: int, *, label: str) -> None:
    """Raise unless a block's instruction table can answer for each of its frames.

    A blank row must mean "outside any trial".  A frame inside a trial with a blank or
    partial instruction would otherwise read as "no trial", so it raises.

    Args:
        instructions: :data:`_TRIAL_COLUMNS` and :data:`INSTRUCTION_COLUMNS`, one row per
            frame, in frame order.
        n_frames: The block's frame count.
        label: Names the block in the message.

    Raises:
        StoredDepthMismatch: If a column is missing, the row count differs, or a row's
            instruction disagrees with its trial flag.
    """
    wanted = (*_TRIAL_COLUMNS, *INSTRUCTION_COLUMNS)
    missing = [c for c in wanted if c not in instructions.columns]
    if missing:
        raise StoredDepthMismatch(f"{label}: the instruction table has no column(s) {missing}.")
    if len(instructions) != n_frames:
        raise StoredDepthMismatch(
            f"{label}: the instruction table has {len(instructions)} rows for {n_frames} frames."
        )
    blank = instructions[list(INSTRUCTION_COLUMNS)].isna().to_numpy()
    in_trial = instructions["trial_on"].astype(float).to_numpy() == 1
    wrong = (blank.any(axis=1) & ~blank.all(axis=1)) | (in_trial == blank.all(axis=1))
    if wrong.any():
        frames = np.flatnonzero(wrong)
        raise StoredDepthMismatch(
            f"{label}: the instruction is blank or partial inside a trial, or present outside "
            f"one. {len(frames)} frame(s), first: {frames[:5].tolist()}."
        )


def instruction_at(instructions: pd.DataFrame, frame_index: int) -> Optional[Dict[str, str]]:
    """Return a frame's stored instruction, by the source's column names; ``None`` = no trial.

    Raises:
        IndexError: If the frame is outside the table.
    """
    if not 0 <= frame_index < len(instructions):
        raise IndexError(f"Frame {frame_index} is not in the instruction table of {len(instructions)} rows.")
    row = instructions.iloc[frame_index]
    if float(row["trial_on"]) != 1:
        return None
    return {name: str(row[name]) for name in ("trial_id", *INSTRUCTION_COLUMNS)}


def instruction_lines(instruction: Optional[Dict[str, str]]) -> List[str]:
    """Return a frame's instruction as printed; values as stored, with no units added."""
    if instruction is None:
        return ["Instruction: no trial"]
    return [
        f"Instruction, trial_id {instruction['trial_id']}: "
        f"type_metadata = {instruction['type_metadata']}, "
        f"speed_metadata = {instruction['speed_metadata']},",
        f"contact_area_metadata = {instruction['contact_area_metadata']}, "
        f"force_metadata = {instruction['force_metadata']}",
    ]


# =============================================================================
# One frame
# =============================================================================


@dataclass(frozen=True)
class ComparisonFrame:
    """Everything the viewer draws and prints for one frame.  Data only.

    Attributes:
        frame_index: Kinect frame index.
        time_s: Stored frame time.
        contact: Stored contact flag.
        old_depth_mm: Stored ``contact_depth``.
        new_depth_mm: Stored ``contact_depth_along_normal``; ``NaN`` when empty.
        contact_area_mm2: Stored ``contact_area``.
        n_no_value: Stored no-value count.
        n_incomplete: Stored incomplete count.
        implausible: Stored flag.
        reasons: Stored reasons.
        instruction: Stored instruction by the source's names; ``None`` outside any trial.
        forearm_key: Key of the scan in effect, the frame from which it applies.
        mean_normal: ``(3,)`` the scan's unit mean normal.
        hand_vertices: ``(H, 3)`` the hand after vertex removal, as it was measured.
        hand_triangles: ``(T, 3)`` the hand's triangles.
        vertex_ids: ``(N,)`` the touched vertices' ids in the scan.
        points: ``(N, 3)`` the touched vertices.
        old_field_mm: ``(N,)`` stored penetration, ``-signed_depth_mm``.
        new_field_mm: ``(N,)`` stored depth along the normal; ``NaN`` = no value.
        old_ends: ``(N, 3)`` nearest hand surface point of each touched vertex.
        new_ends: ``(N, 3)`` where each new depth was measured; ``NaN`` = no value.
        old_emphasis: Position in ``points`` of the vertex setting the old depth,
            ``None`` with no contact.
        new_emphasis: The same for the new depth, ``None`` when no line has a value.
    """

    frame_index: int
    time_s: float
    contact: bool
    old_depth_mm: float
    new_depth_mm: float
    contact_area_mm2: float
    n_no_value: int
    n_incomplete: int
    implausible: bool
    reasons: Tuple[str, ...]
    instruction: Optional[Dict[str, str]]
    forearm_key: int
    mean_normal: np.ndarray
    hand_vertices: np.ndarray
    hand_triangles: np.ndarray
    vertex_ids: np.ndarray
    points: np.ndarray
    old_field_mm: np.ndarray
    new_field_mm: np.ndarray
    old_ends: np.ndarray
    new_ends: np.ndarray
    old_emphasis: Optional[int]
    new_emphasis: Optional[int]

    @property
    def no_value_mask(self) -> np.ndarray:
        """Which touched vertices have no value on the new side."""
        return np.isnan(self.new_field_mm)


def frame_readout_lines(frame: ComparisonFrame) -> List[str]:
    """Return the frame's printed values, stored values only, as text lines."""
    new = "no value on any line" if np.isnan(frame.new_depth_mm) else f"{frame.new_depth_mm:.2f} mm"
    lines = [
        f"Frame {frame.frame_index}, t = {frame.time_s:.3f} s, "
        + ("contact" if frame.contact else "no contact"),
        *instruction_lines(frame.instruction),
        f"Old depth (contact_depth): {frame.old_depth_mm:.2f} mm",
        f"New depth (contact_depth_along_normal): {new}",
        f"Contact area: {frame.contact_area_mm2:.1f} mm², touched vertices: {len(frame.points)}",
        f"Lines with no value: {frame.n_no_value}, stopped early: {frame.n_incomplete}",
    ]
    if frame.implausible:
        lines.append("implausible_geometry: YES")
        lines.extend(f"  - {reason_text(reason)}" for reason in frame.reasons)
    else:
        lines.append("implausible_geometry: no")
    return lines


class ComparisonBlock:
    """One block's stored values and geometry; builds a frame on demand.

    Construction runs :func:`check_stored_block`.  :meth:`frame` then checks the drawn
    lines against the stored per-vertex values on the frame it builds.

    Args:
        rows: The kinematic CSV's :data:`FRAME_COLUMNS`.
        field: The sidecar's :data:`FIELD_COLUMNS`.
        forearm_meshes: Scans keyed by the frame from which each applies; key ``0`` is
            required, as the pipeline stage guarantees.
        hand_mesh_provider: ``frame -> hand after vertex removal``, as it was measured.
        instructions: The block's instruction table, see :func:`check_instruction_table`.
        label: Names the block in messages and on screen.

    Raises:
        StoredDepthMismatch: If the stored values disagree.
        ValueError: If the forearm dictionary has no key ``0``.
    """

    def __init__(
        self,
        rows: pd.DataFrame,
        field: pd.DataFrame,
        forearm_meshes: Dict[int, o3d.geometry.TriangleMesh],
        hand_mesh_provider: Callable[[int], o3d.geometry.TriangleMesh],
        *,
        instructions: pd.DataFrame,
        label: str,
    ) -> None:
        check_stored_block(rows, field, label=label)
        check_instruction_table(instructions, len(rows), label=label)
        if 0 not in forearm_meshes:
            raise ValueError(f"{label}: no forearm scan applies from frame 0: {sorted(forearm_meshes)}.")
        self.label = label
        self._rows = rows.reset_index(drop=True)
        self._instructions = instructions.reset_index(drop=True)
        self._forearm_meshes = forearm_meshes
        self._forearm_keys: List[int] = sorted(forearm_meshes)
        self._hand_mesh_provider = hand_mesh_provider
        self._mean_normals: Dict[int, np.ndarray] = {}
        self._trees: Dict[int, cKDTree] = {}

        ordered = field.sort_values("frame_index", kind="stable")
        self._field_frames = ordered["frame_index"].to_numpy()
        self._field_points = ordered[["x", "y", "z"]].to_numpy(dtype=np.float64)
        self._field_signed = ordered["signed_depth_mm"].to_numpy(dtype=np.float64)
        self._field_new = ordered["depth_along_normal_mm"].to_numpy(dtype=np.float64)

    # --- Block-level values ---------------------------------------------------

    def __len__(self) -> int:
        return len(self._rows)

    @property
    def old_trace_mm(self) -> np.ndarray:
        """Stored old depth per frame."""
        return self._rows["contact_depth"].to_numpy(dtype=np.float64)

    @property
    def new_trace_mm(self) -> np.ndarray:
        """Stored new depth per frame."""
        return self._rows["contact_depth_along_normal"].to_numpy(dtype=np.float64)

    @property
    def flagged_frames(self) -> np.ndarray:
        """Frames with the implausible-geometry flag set."""
        flag = self._rows["implausible_geometry"].to_numpy(dtype=np.float64)
        return np.flatnonzero(flag == 1)

    @property
    def contact_frames(self) -> np.ndarray:
        """Frames in contact."""
        return np.flatnonzero(self._rows["contact_detected"].to_numpy() == 1)

    def forearm_key_at(self, frame_index: int) -> int:
        """Return the key of the scan in effect on a frame.

        Same rule as the stage's controller: a scan applies from its key until the next.
        """
        return self._forearm_keys[bisect.bisect_right(self._forearm_keys, frame_index) - 1]

    def forearm_mesh(self, key: int) -> o3d.geometry.TriangleMesh:
        """Return a scan by key."""
        return self._forearm_meshes[key]

    def mean_normal(self, key: int) -> np.ndarray:
        """Return a scan's mean normal, computed once."""
        if key not in self._mean_normals:
            self._mean_normals[key] = forearm_mean_normal(self._forearm_meshes[key])
        return self._mean_normals[key]

    def _tree(self, key: int) -> cKDTree:
        if key not in self._trees:
            self._trees[key] = cKDTree(np.asarray(self._forearm_meshes[key].vertices))
        return self._trees[key]

    # --- One frame ------------------------------------------------------------

    def frame(self, frame_index: int) -> ComparisonFrame:
        """Build one frame: stored values, plus its lines, recomputed and checked.

        Raises:
            IndexError: If the frame is not in the block.
            StoredDepthMismatch: If a recomputed line differs from its stored depth.
        """
        if not 0 <= frame_index < len(self._rows):
            raise IndexError(f"{self.label}: frame {frame_index} is not in 0 .. {len(self._rows) - 1}.")
        row = self._rows.iloc[frame_index]
        key = self.forearm_key_at(frame_index)
        normal = self.mean_normal(key)
        hand = self._hand_mesh_provider(frame_index)
        hand_vertices = np.asarray(hand.vertices).copy()
        if not np.all(np.isfinite(hand_vertices)):
            raise ValueError(f"{self.label}: frame {frame_index}: the hand pose is not finite.")

        start = int(np.searchsorted(self._field_frames, frame_index, side="left"))
        end = int(np.searchsorted(self._field_frames, frame_index, side="right"))
        empty_points = np.empty((0, 3), dtype=np.float64)
        points, vertex_ids = empty_points, np.empty((0,), dtype=np.int64)
        signed = new_field = np.empty((0,), dtype=np.float64)
        old_ends = new_ends = empty_points
        old_emphasis = new_emphasis = None

        if end > start:
            vertex_ids = match_points_to_scan(self._field_points[start:end], self._tree(key))
            # The scan's own float64 vertices: the same query points the stage used.
            points = np.asarray(self._forearm_meshes[key].vertices)[vertex_ids].copy()
            signed = self._field_signed[start:end]
            new_field = self._field_new[start:end]
            old_ends, new_ends = self._lines(frame_index, hand, points, signed, new_field, normal, row)
            old_emphasis = int(np.argmax(np.abs(signed)))
            if not np.isnan(new_field).all():
                new_emphasis = int(np.nanargmax(new_field))

        return ComparisonFrame(
            frame_index=frame_index,
            time_s=float(row["time"]),
            contact=int(row["contact_detected"]) == 1,
            old_depth_mm=float(row["contact_depth"]),
            new_depth_mm=float(row["contact_depth_along_normal"]),
            contact_area_mm2=float(row["contact_area"]),
            n_no_value=int(row["contact_depth_along_normal_no_value_count"]),
            n_incomplete=int(row["contact_depth_along_normal_incomplete_count"]),
            implausible=int(row["implausible_geometry"]) == 1,
            reasons=parse_reasons(row["implausible_geometry_reasons"]),
            instruction=instruction_at(self._instructions, frame_index),
            forearm_key=key,
            mean_normal=normal,
            hand_vertices=hand_vertices,
            hand_triangles=np.asarray(hand.triangles).copy(),
            vertex_ids=vertex_ids,
            points=points,
            old_field_mm=-signed,
            new_field_mm=new_field,
            old_ends=old_ends,
            new_ends=new_ends,
            old_emphasis=old_emphasis,
            new_emphasis=new_emphasis,
        )

    def _lines(
        self,
        frame_index: int,
        hand: o3d.geometry.TriangleMesh,
        points: np.ndarray,
        signed: np.ndarray,
        new_field: np.ndarray,
        normal: np.ndarray,
        row: pd.Series,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Recompute both line sets and raise unless they measure the stored values."""
        where = f"{self.label}, frame {frame_index}"

        old_ends = nearest_hand_surface_points(hand, points)
        step = old_ends - points
        length = np.sqrt((step * step).sum(axis=1))
        error = np.abs(length - np.abs(signed))
        if error.max() > _LINE_TOLERANCE_MM:
            worst = int(np.argmax(error))
            raise StoredDepthMismatch(
                f"{where}: the line to the nearest hand point measures {length[worst]:.4f} mm "
                f"where the sidecar stores |signed_depth_mm| = {abs(signed[worst]):.4f} mm. The hand "
                "or the scan on screen is not the one that was measured."
            )

        recomputed = depth_along_direction_mm(hand, points, normal)
        if not np.array_equal(np.isnan(recomputed.depth_mm), np.isnan(new_field)):
            raise StoredDepthMismatch(
                f"{where}: the recomputed rays have {int(np.isnan(recomputed.depth_mm).sum())} "
                f"no-value lines where the sidecar has {int(np.isnan(new_field).sum())}, and "
                "not on the same vertices."
            )
        with_value = ~np.isnan(new_field)
        if with_value.any():
            error = np.abs(recomputed.depth_mm[with_value] - new_field[with_value])
            if error.max() > _LINE_TOLERANCE_MM:
                raise StoredDepthMismatch(
                    f"{where}: a recomputed ray differs from depth_along_normal_mm by "
                    f"{error.max():.4f} mm. The hand or the scan on screen is not the one measured."
                )
        if recomputed.n_incomplete != int(row["contact_depth_along_normal_incomplete_count"]):
            raise StoredDepthMismatch(
                f"{where}: the recomputed rays stop early on {recomputed.n_incomplete} lines; the "
                f"CSV stores {int(row['contact_depth_along_normal_incomplete_count'])}."
            )

        new_ends = points - new_field[:, None] * normal  # NaN stays NaN: no value.
        return old_ends, new_ends


def first_contact_frame(block: ComparisonBlock) -> int:
    """Return the block's first contact frame.

    Raises:
        ValueError: If the block has no contact, so the caller must name a frame.
    """
    frames: Sequence[int] = block.contact_frames
    if len(frames) == 0:
        raise ValueError(f"{block.label}: the block has no contact frame; name a frame.")
    return int(frames[0])
