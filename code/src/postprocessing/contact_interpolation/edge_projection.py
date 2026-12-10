"""Per-point projection of the contact set from the first and last contact frame of a touch.

Part of the postprocess DAG task ``project_contact_edges`` (plan
``camera-frame-placement-on-nerve-ttl``, edge projection).

The contact-point morph fills a gap only between two contact frames, so a touch begins
abruptly at its first contact frame and ends abruptly after its last. This module fills the two
edge gaps of each touch with a physical model.

Model. The hand mesh is rigid and moves at a constant velocity ``v`` relative to the forearm
across one frame gap (translation only). For a forearm vertex ``i`` in contact at the edge frame
(time ``t_e``) with depth ``d_i > 0`` (the magnitude of the measured, negative, signed depth) and
inward unit normal ``n_i`` (pointing into the skin), the depth along time is linear with rate
``s_i = v . n_i`` (positive = the hand presses into the skin there):

* onset gap (before the first contact frame): ``d_i(t) = d_i - s_i (t_e - t)``; vertex ``i`` has
  been in contact since ``t_i = t_e - d_i / s_i`` and is in contact at every gap row
  ``t >= t_i``;
* offset gap (after the last contact frame): ``d_i(t) = d_i - s_i (t - t_e)`` with ``s_i`` the
  withdrawing speed (``-v . n_i``, positive = the hand leaves the skin), the mirror of the onset; contact ends at
  ``t_i = t_e + d_i / s_i`` and the vertex is in contact at every gap row ``t <= t_i``.

Rules (each is counted, never silent):

* ``s_i <= min_normal_speed_mm_s``: the vertex is tangential or receding, no projection is
  possible. Policy ``exclude`` (default): it appears at the edge frame only, as today.
  Policy ``midpoint``: it is in contact over the half of the gap next to the edge frame, at
  its measured depth.
* ``t_i`` outside the gap (earlier than the neighbouring non-contact frame for an onset, later
  for an offset) contradicts that frame's measured "no contact": it is clamped to the
  neighbouring frame's time. The share of clamped vertices is the model's consistency check.
* When more than ``rescale_if_clamped_share_above`` of an edge's projectable vertices would be
  clamped (a nearly stopped hand: the normal speed is too small to reach depth 0 within the gap),
  the velocity model is not reliable for that edge and clamping would pile the ends up at the next
  frame. Instead every ``d_i / s_i`` of the edge is multiplied by one factor ``k < 1`` so that the
  latest end (earliest onset) falls exactly on the neighbouring frame: each vertex then goes
  linearly from its measured depth to 0 at its rescaled time (rate ``s_i / k``), the order of the
  ends is kept (deeper or slower vertices last), and no vertex is clamped. The edge is recorded
  as rescaled with ``k``. Below the share only the outlier vertices are clamped. A share of 1.0
  switches the rescaling off.
* An edge is projected only when the neighbouring frame exists, is the adjacent Kinect frame
  and holds no contact; a velocity exists (finite translations of both frames, else the
  one-sided difference inside the touch); the edge frame has measured depths.
* Each gap is projected from its own edge frame only; a single non-contact frame between two
  touches is a neighbour of both and the two projections never overlap.

The 1 kHz scalar features of an edge row derive from the projected vertex set with the
definitions of the per-frame features: ``contact_depth`` is the largest ``d_i(t)`` and
``contact_area`` the area of the triangles of the forearm mesh whose three vertices are all in
contact (scaled by measured area / the same estimate at the edge frame, because the postprocess
mesh is not the mesh the per-frame area was computed on).

This module knows arrays, a forearm mesh and the output tables of the stage. It must not know
the DAG.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

UNPROJECTABLE_POLICIES = ("exclude", "midpoint")
SIDES = ("onset", "offset")

# Vertex classes (EdgeProjection.vertex_class).
CLASS_PROJECTED = 0
CLASS_CLAMPED = 1
CLASS_UNPROJECTABLE = 2


@dataclass(frozen=True)
class EdgeProjectionParams:
    """Options of the edge projection; all required, validated once at the DAG edge."""

    min_normal_speed_mm_s: float
    unprojectable: str
    rescale_if_clamped_share_above: float

    @classmethod
    def from_options(cls, options, where: str) -> "EdgeProjectionParams":
        names = ["min_normal_speed_mm_s", "unprojectable", "rescale_if_clamped_share_above"]
        missing = [n for n in names if n not in options or options[n] is None]
        if missing:
            raise KeyError(f"{where}: required option(s) {missing} missing")
        unknown = sorted(set(options) - set(names))
        if unknown:
            raise KeyError(f"{where}: unknown option(s) {unknown}; expected exactly {names}")
        speed, policy, share = (options[n] for n in names)
        if isinstance(speed, bool) or not isinstance(speed, (int, float)):
            raise TypeError(f"{where}.min_normal_speed_mm_s must be a number, got {speed!r}")
        if not float(speed) > 0.0:
            raise ValueError(f"{where}.min_normal_speed_mm_s must be > 0, got {speed}")
        if policy not in UNPROJECTABLE_POLICIES:
            raise ValueError(f"{where}.unprojectable {policy!r} not in {UNPROJECTABLE_POLICIES}")
        if isinstance(share, bool) or not isinstance(share, (int, float)):
            raise TypeError(f"{where}.rescale_if_clamped_share_above must be a number, got {share!r}")
        if not 0.0 < float(share) <= 1.0:
            raise ValueError(f"{where}.rescale_if_clamped_share_above must be in (0, 1] "
                             f"(1 = never rescale), got {share}")
        return cls(min_normal_speed_mm_s=float(speed), unprojectable=str(policy),
                   rescale_if_clamped_share_above=float(share))


@dataclass(frozen=True)
class EdgeProjection:
    """The projection of one edge gap.

    Attributes:
        side: ``onset`` or ``offset``.
        in_contact: ``(G, V)`` bool, vertex ``v`` in contact at gap row ``g``.
        depth_mm: ``(G, V)`` float64, positive depth where ``in_contact`` (0 elsewhere).
        vertex_class: ``(V,)`` int, ``CLASS_*``.
        delay_fraction: ``(V,)`` float64, how far into the gap the vertex's contact begins (onset)
            or ends (offset), measured from the neighbouring frame: 0 = at the neighbour,
            1 = at the edge frame; NaN for unprojectable vertices under ``exclude``.
        t_event: ``(V,)`` the (clamped or rescaled) time of contact onset / end of each vertex,
            NaN if none.
        rescaled: True if the edge was time-rescaled; ``scale`` is the factor ``k`` (1.0 if not).
        clamp_share_before: share of the projectable vertices whose unrescaled time fell outside
            the gap.
    """

    side: str
    in_contact: np.ndarray
    depth_mm: np.ndarray
    vertex_class: np.ndarray
    delay_fraction: np.ndarray
    t_event: np.ndarray
    rescaled: bool = False
    scale: float = 1.0
    clamp_share_before: float = 0.0


def project_edge(side: str, depths_mm: np.ndarray, normal_speed_mm_s: np.ndarray,
                 t_edge: float, t_neighbour: float, row_times: np.ndarray,
                 min_normal_speed_mm_s: float, unprojectable: str,
                 rescale_if_clamped_share_above: float) -> EdgeProjection:
    """Project the edge frame's contact vertices over the rows of its gap.

    Args:
        side: ``onset`` (``t_neighbour < t_edge``, the gap precedes the edge frame) or ``offset``.
        depths_mm: ``(V,)`` positive depth of each contacted vertex at the edge frame.
        normal_speed_mm_s: ``(V,)`` ``s_i = v . n_i`` (positive = pressing in), mm/s.
        t_edge, t_neighbour: Times of the edge frame and of the neighbouring non-contact frame (s).
        row_times: ``(G,)`` times of the gap rows, strictly between the two frames, increasing.
        min_normal_speed_mm_s, unprojectable, rescale_if_clamped_share_above: As
            :class:`EdgeProjectionParams`.
    """
    if side not in SIDES:
        raise ValueError(f"side {side!r} not in {SIDES}")
    if unprojectable not in UNPROJECTABLE_POLICIES:
        raise ValueError(f"unprojectable {unprojectable!r} not in {UNPROJECTABLE_POLICIES}")
    d = np.asarray(depths_mm, dtype=np.float64)
    s = np.asarray(normal_speed_mm_s, dtype=np.float64)
    if not 0.0 < rescale_if_clamped_share_above <= 1.0:
        raise ValueError("rescale_if_clamped_share_above must be in (0, 1]")
    t = np.asarray(row_times, dtype=np.float64)
    if d.shape != s.shape or d.ndim != 1:
        raise ValueError("depths and normal speeds must be 1-D and of equal length")
    if (d < 0).any() or not np.isfinite(d).all() or not np.isfinite(s).all():
        raise ValueError("depths must be finite and >= 0, normal speeds finite")
    onset = side == "onset"
    if onset != (t_neighbour < t_edge):
        raise ValueError(f"{side}: neighbour at {t_neighbour} s, edge at {t_edge} s")
    if len(t) and not (min(t_neighbour, t_edge) < t[0] and t[-1] < max(t_neighbour, t_edge)):
        raise ValueError("gap rows must lie strictly between the two frames")

    n_vertex = len(d)
    projectable = s > min_normal_speed_mm_s
    safe = np.where(projectable, s, 1.0)
    span = d / safe                                    # s: time the vertex needs to reach depth 0
    gap_s = abs(t_edge - t_neighbour)
    n_proj = int(projectable.sum())
    beyond = projectable & (span > gap_s)              # contact before / after the neighbouring frame
    share = float(beyond.sum()) / n_proj if n_proj else 0.0
    rescaled = n_proj > 0 and share > rescale_if_clamped_share_above
    scale = float(gap_s / span[projectable].max()) if rescaled else 1.0
    rate = np.where(projectable, safe / scale, 1.0)    # rescaled: each vertex reaches 0 at span * k
    span = d / rate
    t_event = np.full(n_vertex, np.nan)
    klass = np.full(n_vertex, CLASS_PROJECTED, dtype=np.int8)
    sign = -1.0 if onset else 1.0
    t_event[projectable] = (t_edge + sign * span)[projectable]
    late = np.zeros(n_vertex, bool) if rescaled else beyond
    t_event[late] = t_neighbour
    mid = 0.5 * (t_neighbour + t_edge)
    if rescaled:   # the latest end lands on the neighbouring frame (exact, not 1 ulp off)
        last = np.flatnonzero(projectable)[np.argmax(span[projectable])]
        t_event[last] = t_neighbour
    klass[late] = CLASS_CLAMPED
    klass[~projectable] = CLASS_UNPROJECTABLE
    if unprojectable == "midpoint":
        t_event[~projectable] = mid

    n_row = len(t)
    in_contact = np.zeros((n_row, n_vertex), dtype=bool)
    depth = np.zeros((n_row, n_vertex), dtype=np.float64)
    has_event = np.isfinite(t_event)
    if onset:
        in_contact[:, has_event] = t[:, None] >= t_event[None, has_event]
        along = d[None, :] - rate[None, :] * (t_edge - t[:, None])
    else:
        in_contact[:, has_event] = t[:, None] <= t_event[None, has_event]
        along = d[None, :] - rate[None, :] * (t[:, None] - t_edge)
    moving = projectable[None, :]
    value = np.where(moving, np.maximum(along, 0.0), d[None, :])   # midpoint: held at the edge depth
    depth[in_contact] = value[in_contact]
    gap = abs(t_edge - t_neighbour)
    frac = np.full(n_vertex, np.nan)
    frac[has_event] = np.abs(t_event[has_event] - t_neighbour) / gap
    # delay_fraction: 0 = at the neighbouring frame, 1 = at the edge frame
    return EdgeProjection(side=side, in_contact=in_contact, depth_mm=depth, vertex_class=klass,
                          delay_fraction=frac, t_event=t_event, rescaled=bool(rescaled),
                          scale=scale, clamp_share_before=share)


def triangle_area_series(projection: EdgeProjection, tri_local: np.ndarray,
                         tri_area: np.ndarray) -> np.ndarray:
    """Area of the mesh triangles whose three vertices are all in contact, per gap row.

    Args:
        projection: The edge's projection (V contact vertices).
        tri_local: ``(T, 3)`` triangles as indices into the V vertices (only triangles whose
            three vertices are among them).
        tri_area: ``(T,)`` triangle areas.
    """
    n_row = projection.in_contact.shape[0]
    if len(tri_local) == 0:
        return np.zeros(n_row)
    inside = projection.in_contact[:, tri_local].all(axis=2)    # (G, T)
    return inside @ np.asarray(tri_area, dtype=np.float64)


def local_triangles(vertex_ids: np.ndarray, triangles: np.ndarray, vertices: np.ndarray
                    ) -> Tuple[np.ndarray, np.ndarray]:
    """The mesh triangles with all three vertices in ``vertex_ids``: local indices and areas."""
    ids = np.asarray(vertex_ids, dtype=np.int64)
    order = np.argsort(ids)
    sorted_ids = ids[order]
    pos = np.searchsorted(sorted_ids, triangles)
    pos = np.minimum(pos, len(sorted_ids) - 1)
    hit = sorted_ids[pos] == triangles
    keep = hit.all(axis=1)
    local = order[pos[keep]]
    tri = triangles[keep]
    a, b, c = vertices[tri[:, 0]], vertices[tri[:, 1]], vertices[tri[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    return local.astype(np.int64), area
