"""Contact depth per touched forearm vertex, along the forearm scan's mean normal.

Plan: ``docs/development/plans/active/contact-depth-along-fixed-direction.md``.
This sits beside ``contact_depth_field.py`` and adds a second measure; it does
not replace the signed depth field, which still defines the contact patch.

Definition
----------
``n`` is the unit mean of all the scan's vertex normals (:func:`forearm_mean_normal`),
one direction per scan.  From each touched forearm vertex ``p`` a line runs along
``-n``, behind the skin.  It passes through a hand solid (an entering then a
leaving surface; if ``p`` is already inside, the first surface met is the leaving
one) and carries on across a gap to the next solid while that gap is at most
``max_hand_gap_mm``.  The depth at ``p`` is the distance to the last leaving
surface reached.  Rays are tested against the hand's triangles: no value is ever
computed for or stored on a hand vertex.

Enter or leave comes from the triangle normal against the ray: a ray travelling
along the outward normal is leaving.  So the hand's winding matters, and
:func:`_assert_hand_winding_outward` refuses an inverted hand.

No value
--------
A line that meets no leaving surface reads ``NaN``, the explicit no-value marker,
and is counted.  A line stopped by a surface it cannot pair keeps the last
complete reading and is counted in ``n_incomplete``:

- a later solid with no leaving surface (the plan's rule), and
- a leaving surface with no entering one further than ``max_hand_gap_mm`` past
  the last leaving surface (the same event seen on an open shell, whose entering
  face was removed).  Within ``max_hand_gap_mm`` it is accepted, because whatever
  solid owns it starts inside the allowed gap or overlaps the previous one.

Depth past a limit is flagged, not raised: such frames exist in real data, and
flagged frames keep their values.  Raising stays for what is broken: non-finite
values and inverted winding.

Purity contract
---------------
As ``contact_depth_field.py``: numpy and the geometry half of Open3D only; no
files, config, DataFrames or session identity.  ``RaycastingScene`` is a float32
engine, so distances are good to about 1e-4 mm at Kinect coordinates of 600 mm.
No BLAS calls: numpy's ``dot`` and ``matmul`` are not reliably loadable after
Open3D in this project's environment.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import open3d as o3d

__all__ = [
    "DEPTH_LIMIT_MM",
    "MAX_HAND_GAP_MM",
    "POSE_JUMP_LIMIT_MM",
    "REASON_DEPTH_PAST_LIMIT",
    "REASON_FINGER_UNDER_SKIN",
    "REASON_POSE_JUMP",
    "REASON_SEPARATOR",
    "UNDER_SKIN_LIMIT_MM",
    "DirectionalDepth",
    "depth_along_direction_mm",
    "forearm_mean_normal",
    "forearm_vertices_in_line_with_hand",
    "implausible_geometry_reasons",
    "max_vertex_step_mm",
]

#: Largest gap between hand solids a line crosses, in millimetres.  Meant to
#: bridge neighbouring fingers; a thumb on the far side of the arm stays out.
#: Working proposal; the value is Basil's to change.
MAX_HAND_GAP_MM: float = 5.0

#: "Finger under the skin": on the deepest line, the hand's top surface lies more
#: than this behind the skin.  Working proposal.
UNDER_SKIN_LIMIT_MM: float = 2.0

#: "Pose jump": a hand vertex moves more than this between consecutive frames.
#: Working proposal.
POSE_JUMP_LIMIT_MM: float = 20.0

#: "Depth past the limit": the frame's depth exceeds this.  Working proposal.
DEPTH_LIMIT_MM: float = 40.0

REASON_FINGER_UNDER_SKIN: str = "finger_under_skin"
REASON_POSE_JUMP: str = "pose_jump"
REASON_DEPTH_PAST_LIMIT: str = "depth_past_limit"
#: Joins several reasons in the one per-frame text cell.
REASON_SEPARATOR: str = ";"

#: Two hits of one sign closer than this are one surface met twice on a shared
#: triangle edge, in millimetres; about ten times the float32 step at 600 mm.
_DUPLICATE_HIT_TOLERANCE_MM: float = 1e-3


@dataclass(frozen=True)
class DirectionalDepth:
    """One frame's depth along a direction.  Data only.

    Attributes:
        depth_mm: ``(N,)`` float64, one value per queried vertex and index-aligned
            with the query points.  Positive magnitude; ``NaN`` means no value.
        max_depth_mm: The frame number: the field's largest value, ``NaN`` when
            every line has no value.
        n_no_value: Lines with no value.
        n_incomplete: Lines that kept a reading but were stopped by a surface they
            could not pair (see the module docstring).
        hand_top_behind_skin_mm: On the deepest line, how far behind the skin the
            hand's first surface lies; ``0.0`` when the line starts inside the
            hand, and ``NaN`` when no line has a value.
    """

    depth_mm: np.ndarray
    max_depth_mm: float
    n_no_value: int
    n_incomplete: int
    hand_top_behind_skin_mm: float


def forearm_mean_normal(forearm_mesh: o3d.geometry.TriangleMesh) -> np.ndarray:
    """Return the unit mean of all the scan's vertex normals, facing the camera.

    Normals are computed afresh on a copy, from the triangles, so the result does
    not depend on what the mesh file stored and the caller's mesh is untouched.
    The camera is the origin of the mesh frame, so "faces the camera" means the
    direction points from the scan's centre back towards the origin.

    Raises:
        ValueError: On a mesh with no triangles or with non-finite vertices, if
            the normals cancel out, or if the direction does not face the camera
            (an inverted scan winding, or a mesh in another frame).
    """
    if forearm_mesh is None or len(forearm_mesh.triangles) == 0:
        raise ValueError("forearm_mesh has no triangles; it has no mean normal.")
    vertices = np.asarray(forearm_mesh.vertices)
    if not np.all(np.isfinite(vertices)):
        raise ValueError("forearm_mesh contains non-finite vertices.")

    copy = o3d.geometry.TriangleMesh(forearm_mesh)
    copy.compute_vertex_normals()
    mean_normal = np.asarray(copy.vertex_normals).mean(axis=0)
    norm = float(np.sqrt((mean_normal * mean_normal).sum()))
    if not np.isfinite(norm) or norm < 1e-9:
        raise ValueError(f"The scan's vertex normals cancel out (|mean| = {norm!r}).")
    unit = mean_normal / norm

    towards_scan = float((unit * vertices.mean(axis=0)).sum())
    if towards_scan >= 0.0:
        raise ValueError(
            f"The scan's mean normal {unit.tolist()} does not face the camera at the "
            f"origin (dot with the scan's centre = {towards_scan}). Its winding is "
            "inverted, or the mesh is not in the camera frame."
        )
    return unit


def _assert_hand_winding_outward(vertices: np.ndarray, triangles: np.ndarray) -> None:
    """Raise when the hand's triangles wind inwards, which swaps enter and leave.

    Uses the signed volume seen from the vertices' centre: positive for an
    outward-wound closed solid and for the open shells contact processing leaves,
    which still surround that centre.
    """
    relative = vertices - vertices.mean(axis=0)
    a, b, c = (relative[triangles[:, i]] for i in range(3))
    signed_volume = float((a * np.cross(b, c)).sum()) / 6.0
    if not signed_volume > 0.0:
        raise ValueError(
            f"The hand mesh has signed volume {signed_volume} about its centre: its "
            "winding is inverted, which would swap entering and leaving surfaces. "
            "See bug-contact-detection-winding-inversion.md."
        )


def _walk_line(
    distances: list, leaving: list, max_hand_gap_mm: float
) -> Tuple[float, bool, float]:
    """Return ``(depth, incomplete, first surface distance)`` of one line.

    Args:
        distances: Hit distances along the line, ascending.
        leaving: For each hit, whether the ray leaves the hand there.
        max_hand_gap_mm: Largest gap crossed.
    """
    depth = float("nan")
    inside = 0
    previous_t = previous_leaving = None
    first_entry = 0.0 if not distances or leaving[0] else distances[0]
    for t, is_leaving in zip(distances, leaving):
        if (
            previous_t is not None
            and is_leaving == previous_leaving
            and t - previous_t < _DUPLICATE_HIT_TOLERANCE_MM
        ):
            continue
        previous_t, previous_leaving = t, is_leaving
        if is_leaving:
            if inside == 0 and depth == depth and t - depth > max_hand_gap_mm:
                return depth, True, first_entry
            inside = max(inside - 1, 0)
            depth = t
        else:
            if inside == 0 and depth == depth and t - depth > max_hand_gap_mm:
                return depth, False, first_entry
            inside += 1
    return depth, inside > 0, first_entry


def depth_along_direction_mm(
    hand_mesh: o3d.geometry.TriangleMesh,
    points: np.ndarray,
    direction: np.ndarray,
    *,
    max_hand_gap_mm: float = MAX_HAND_GAP_MM,
) -> DirectionalDepth:
    """Return the depth at each point along ``-direction``.

    Args:
        hand_mesh: The hand in the same frame as ``points``, after vertex removal.
        points: ``(N, 3)`` touched forearm vertices, the patch's ``points``.
        direction: The unit mean normal from :func:`forearm_mean_normal`.  Lines
            run along its negative, behind the skin.
        max_hand_gap_mm: Largest gap crossed between hand solids.

    Raises:
        ValueError: On non-finite input, an empty ``points``, a ``direction`` that
            is not a unit 3-vector, a hand with no triangles or inverted winding,
            or non-finite hit distances.
    """
    points = np.asarray(points, dtype=np.float64)
    direction = np.asarray(direction, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) == 0:
        raise ValueError(f"points must be (N, 3) with N > 0, got shape {points.shape}.")
    if not np.all(np.isfinite(points)):
        raise ValueError("points contains non-finite values.")
    if direction.shape != (3,) or not np.all(np.isfinite(direction)):
        raise ValueError(f"direction must be a finite 3-vector, got {direction!r}.")
    if abs(float((direction * direction).sum()) - 1.0) > 1e-6:
        raise ValueError(f"direction must be a unit vector, got {direction!r}.")
    if not np.isfinite(max_hand_gap_mm) or max_hand_gap_mm < 0.0:
        raise ValueError(f"max_hand_gap_mm must be finite and >= 0, got {max_hand_gap_mm!r}.")
    if hand_mesh is None or len(hand_mesh.triangles) == 0:
        raise ValueError("hand_mesh has no triangles; cannot build a raycasting scene.")
    vertices = np.asarray(hand_mesh.vertices)
    if not np.all(np.isfinite(vertices)):
        raise ValueError("hand_mesh contains non-finite vertices.")
    triangles = np.asarray(hand_mesh.triangles)
    _assert_hand_winding_outward(vertices, triangles)

    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(
        o3d.core.Tensor.from_numpy(vertices.astype(np.float32)),
        o3d.core.Tensor.from_numpy(triangles.astype(np.uint32)),
    )
    ray = -direction
    rays = np.hstack([points, np.tile(ray, (len(points), 1))]).astype(np.float32)
    hits = scene.list_intersections(o3d.core.Tensor.from_numpy(rays), nthreads=1)
    ray_ids = hits["ray_ids"].numpy().astype(np.int64)
    t_hit = hits["t_hit"].numpy().astype(np.float64)
    primitive_ids = hits["primitive_ids"].numpy().astype(np.int64)
    if not np.all(np.isfinite(t_hit)):
        raise ValueError("list_intersections returned non-finite hit distances.")

    a, b, c = (vertices[triangles[primitive_ids, i]] for i in range(3))
    is_leaving = (np.cross(b - a, c - a) * ray).sum(axis=1) > 0.0

    # The engine's order along a ray is not documented, so it is imposed here.
    order = np.lexsort((t_hit, ray_ids))
    ray_ids, t_hit, is_leaving = ray_ids[order], t_hit[order], is_leaving[order]
    splits = np.searchsorted(ray_ids, np.arange(len(points) + 1))
    t_list, leaving_list = t_hit.tolist(), is_leaving.tolist()

    depth = np.full(len(points), np.nan, dtype=np.float64)
    first_entry = np.zeros(len(points), dtype=np.float64)
    n_incomplete = 0
    for i, (start, end) in enumerate(zip(splits[:-1].tolist(), splits[1:].tolist())):
        if start == end:
            continue
        depth[i], incomplete, first_entry[i] = _walk_line(
            t_list[start:end], leaving_list[start:end], max_hand_gap_mm
        )
        n_incomplete += bool(incomplete) and depth[i] == depth[i]

    has_value = np.isfinite(depth)
    if not has_value.any():
        return DirectionalDepth(depth, float("nan"), len(points), 0, float("nan"))
    deepest = int(np.nanargmax(depth))
    return DirectionalDepth(
        depth_mm=depth,
        max_depth_mm=float(depth[deepest]),
        n_no_value=int((~has_value).sum()),
        n_incomplete=int(n_incomplete),
        hand_top_behind_skin_mm=float(first_entry[deepest]),
    )


def forearm_vertices_in_line_with_hand(
    forearm_vertices: np.ndarray, hand_vertices: np.ndarray, direction: np.ndarray
) -> np.ndarray:
    """Return the forearm vertices whose line along ``direction`` can meet the hand.

    Those within the hand's largest sideways reach from its centre, seen along
    ``direction``.  An axis-aligned box of the hand would not do: a hand wholly
    behind the skin has no forearm vertex inside its box.
    """
    centre = hand_vertices.mean(axis=0)

    def sideways_squared(points: np.ndarray) -> np.ndarray:
        relative = points - centre
        along = (relative * direction).sum(axis=1, keepdims=True)
        sideways = relative - along * direction
        return (sideways * sideways).sum(axis=1)

    return forearm_vertices[sideways_squared(forearm_vertices) <= sideways_squared(hand_vertices).max()]


def max_vertex_step_mm(previous_vertices: np.ndarray, vertices: np.ndarray) -> float:
    """Return the largest move of any hand vertex between two frames, in mm.

    Raises:
        ValueError: If the two frames differ in shape or hold non-finite values.
    """
    previous_vertices = np.asarray(previous_vertices, dtype=np.float64)
    vertices = np.asarray(vertices, dtype=np.float64)
    if previous_vertices.shape != vertices.shape:
        raise ValueError(
            f"Hand vertices changed shape between frames: {previous_vertices.shape} "
            f"then {vertices.shape}; a pose jump cannot be measured."
        )
    step = vertices - previous_vertices
    largest = float(np.sqrt((step * step).sum(axis=1)).max())
    if not np.isfinite(largest):
        raise ValueError("Hand vertices hold non-finite values; a failed pose fit.")
    return largest


def implausible_geometry_reasons(
    *,
    max_depth_mm: float,
    hand_top_behind_skin_mm: float,
    vertex_step_mm: Optional[float],
    under_skin_limit_mm: float = UNDER_SKIN_LIMIT_MM,
    pose_jump_limit_mm: float = POSE_JUMP_LIMIT_MM,
    depth_limit_mm: float = DEPTH_LIMIT_MM,
) -> Tuple[str, ...]:
    """Return the frame's reasons for the implausible-geometry flag, possibly none.

    ``NaN`` readings compare false, so a frame with no value is not flagged for
    its depth; that frame's no-value count already says so.

    Args:
        max_depth_mm: The frame's depth.
        hand_top_behind_skin_mm: As :attr:`DirectionalDepth.hand_top_behind_skin_mm`.
        vertex_step_mm: :func:`max_vertex_step_mm` against the previous frame,
            ``None`` on a block's first frame, which has none.
        under_skin_limit_mm: Limit of the under-skin reason.
        pose_jump_limit_mm: Limit of the pose-jump reason.
        depth_limit_mm: Limit of the depth reason.
    """
    reasons = []
    if hand_top_behind_skin_mm > under_skin_limit_mm:
        reasons.append(REASON_FINGER_UNDER_SKIN)
    if vertex_step_mm is not None and vertex_step_mm > pose_jump_limit_mm:
        reasons.append(REASON_POSE_JUMP)
    if max_depth_mm > depth_limit_mm:
        reasons.append(REASON_DEPTH_PAST_LIMIT)
    return tuple(reasons)
